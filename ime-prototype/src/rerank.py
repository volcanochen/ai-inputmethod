# -*- coding: utf-8 -*-
"""LLM 上下文重排器:用真实本地模型(Qwen2.5-0.5B)计算 log P(候选句 | 前文)

M2.5 延迟优化(针对实测瓶颈设计):
1. 前缀 KV 复用 —— 前文只做一次前向,各候选只前向自己的尾部,精度零损失;
2. CUDA Graph —— 实测 Windows/WDDM 下 kernel 发射开销 ~26us/次,单次前向固定
   ~35ms 开销;把整条打分计算录成一张静态图一次发射,延迟从 50ms 级降到
   个位数 ms;
3. int8 量化(weight-only, torchao)—— 权重显存减半;本机瓶颈在发射而非算力,
   故取 int8 的显存收益。
对外入口 score_batch:优先走图加速(形状分桶,超出上限回落动态 KV 复用路径);
score_batch_full 保留 M2 全量重算实现,作延迟/精度对照基线。
"""
import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # 模型已本地缓存,离线加载避免联网超时

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B"

# 图加速的静态形状分桶上限(超出则回落动态路径)
GRAPH_MAX_CTX = 96   # 前文 token 上限(桶内 pad 到 8 的倍数)
GRAPH_MAX_CAND = 48  # 最长候选 token 上限(桶内 pad 到 4 的倍数)
GRAPH_MAX_BATCH = 24


class _Int8WeightOnlyLinear(torch.nn.Module):
    """weight-only int8 线性层:权重逐行对称量化存储,前向时反量化为 fp16 参与计算。

    注:torchao 0.18 在本环境(torch 2.14.1+cu126/Windows)动态与 weight-only
    量化均输出 NaN,故手写实现;显存约减半,延迟基本持平。
    """

    def __init__(self, lin: torch.nn.Linear):
        super().__init__()
        w = lin.weight.data.float()  # (out, in)
        scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
        q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
        self.register_buffer("qweight", q)
        self.register_buffer("scale", scale.to(torch.float16))
        self.bias = lin.bias
        self.out_features = lin.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.qweight.to(x.dtype) * self.scale.to(x.dtype)
        return torch.nn.functional.linear(x, w, self.bias)


def _quantize_weight_only_int8(model: torch.nn.Module) -> None:
    """把模型里所有 nn.Linear 原地替换为 weight-only int8 版本"""
    for name, child in list(model.named_children()):
        if isinstance(child, torch.nn.Linear):
            setattr(model, name, _Int8WeightOnlyLinear(child))
        else:
            _quantize_weight_only_int8(child)


class _GraphBucket:
    """一组静态形状缓冲 + 录制好的 CUDA Graph(前缀前向→KV扩批→尾部前向→打分)"""

    def __init__(self, rr, L_CTX, B, LC, pad_id):
        dev = rr.device
        self.L_CTX, self.B, self.LC = L_CTX, B, LC
        self.ctx_buf = torch.zeros((1, L_CTX), dtype=torch.long, device=dev)
        self.ctx_att = torch.zeros((1, L_CTX), dtype=torch.long, device=dev)
        self.ctx_pos = torch.zeros((1, L_CTX), dtype=torch.long, device=dev)
        self.new_ids = torch.full((B, LC), pad_id, dtype=torch.long, device=dev)
        self.att = torch.zeros((B, L_CTX + LC), dtype=torch.long, device=dev)
        self.pos = torch.zeros((B, LC), dtype=torch.long, device=dev)
        self.tgt = torch.full((B, LC), pad_id, dtype=torch.long, device=dev)
        self.valid = torch.zeros((B, LC), dtype=torch.bool, device=dev)
        self.pad_n = torch.zeros(B, dtype=torch.long, device=dev)
        self._ar_LC = torch.arange(LC, device=dev)
        self._ar_B = torch.arange(B, device=dev)
        self._q = self._ar_LC.view(1, LC, 1)
        self._k = self._ar_LC.view(1, 1, LC)
        self._neg = torch.finfo(torch.float16).min

        def body():
            # 前文一次前向(左填充被 mask,真实 token 右对齐),KV 缓存并扩到 batch B
            out = rr.model(input_ids=self.ctx_buf, attention_mask=self.ctx_att,
                           position_ids=self.ctx_pos, use_cache=True)
            past = out.past_key_values
            past.batch_repeat_interleave(B)
            # HF 5.26 带 past KV 时忽略 2D mask 的 past 列(实测填充列会被 attend),
            # 因此后缀前向必须传自建 4D mask 屏蔽前文填充列
            att_b = self.att.bool()
            past_ok = att_b[:, None, :L_CTX].expand(B, LC, L_CTX)
            new_ok = att_b[:, None, L_CTX:] & (self._k <= self._q)
            m4 = torch.where(torch.cat([past_ok, new_ok], dim=-1).unsqueeze(1),
                             0.0, self._neg).to(torch.float16)
            out2 = rr.model(input_ids=self.new_ids, attention_mask=m4,
                            position_ids=self.pos, past_key_values=past)
            # 图内打分:gather logits 后减去稳定 logsumexp,避免 (B,L,V) 大 fp32 临时
            ctx_last = out.logits[0, -1]                     # (V,) fp16
            ctx_lse = rr._stable_lse(ctx_last.unsqueeze(0))[0]
            lse = rr._stable_lse(out2.logits)                # (B, LC)
            pred_pos = (self._ar_LC.unsqueeze(0) + self.pad_n.unsqueeze(1) - 1).clamp(0, LC - 1)
            ar = self._ar_B.unsqueeze(1)
            logp = out2.logits[ar, pred_pos, self.tgt].float() - lse[ar, pred_pos]
            logp[:, 0] = ctx_last[self.tgt[:, 0]].float() - ctx_lse
            return (logp * self.valid).sum(dim=1)

        # 捕获前先在旁路 stream 上热身
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(3):
                body()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=rr._graph_pool), torch.no_grad():
            self.out = body()


class LLMReranker:
    def __init__(self, device=None, quant="none", use_graph=True):
        """quant: "none"=fp16(默认) | "int8"=weight-only int8(torchao,显存减半)"""
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.quant = quant
        self.use_graph = use_graph and self.device == "cuda"
        self._graphs = {}
        self._graph_pool = None
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype)
        self.model.to(self.device).eval()
        if quant == "int8":
            _quantize_weight_only_int8(self.model)
            self.model.to(self.device).eval()

    # ---------- 公共分词 ----------

    def _prepare(self, context: str, candidates: list):
        ctx_ids = self.tok.encode(context, add_special_tokens=False)
        if not ctx_ids:
            ctx_ids = [self.tok.eos_token_id]  # 空前文兜底,实际场景不会走到
        cand_ids_list = [self.tok.encode(c, add_special_tokens=False) for c in candidates]
        pad_id = self.tok.pad_token_id or self.tok.eos_token_id
        return ctx_ids, cand_ids_list, pad_id

    # ---------- M2 对照:全量重算 ----------

    @torch.no_grad()
    def score_batch_full(self, context: str, candidates: list) -> list:
        """M2 原始实现:每个候选完整重算同样前文。留作延迟/精度对照基线。"""
        ctx_ids, cand_ids_list, pad_id = self._prepare(context, candidates)
        if not cand_ids_list:
            return []
        max_len = max(len(ctx_ids) + len(c) for c in cand_ids_list)

        input_ids, cand_starts, cand_lens, attn = [], [], [], []
        for c in cand_ids_list:
            seq = ctx_ids + c
            pad_n = max_len - len(seq)
            input_ids.append([pad_id] * pad_n + seq)
            attn.append([0] * pad_n + [1] * len(seq))
            # 左填充后,候选实际起始位置 = max_len - 候选长度
            cand_starts.append(max_len - len(c))
            cand_lens.append(len(c))

        ids = torch.tensor(input_ids, device=self.device)
        att = torch.tensor(attn, device=self.device)
        logits = self.model(input_ids=ids, attention_mask=att).logits.float()
        logprobs = torch.log_softmax(logits, dim=-1)

        scores = []
        for b, (s, ln) in enumerate(zip(cand_starts, cand_lens)):
            # 预测 token t 的 logit 位于位置 t-1
            tgt = ids[b, s:s + ln]
            lp = logprobs[b, s - 1:s + ln - 1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            scores.append(lp.sum().item())
        return scores

    # ---------- 稳定 logsumexp(分块,避免 (B,L,V) 大 fp32 临时) ----------

    @staticmethod
    def _stable_lse(x: torch.Tensor, chunk: int = 32768) -> torch.Tensor:
        """x: (..., V),返回 (...,) float32 的 logsumexp(逐 max 稳定)"""
        m = x.amax(-1, keepdim=True)
        acc = None
        for st in range(0, x.shape[-1], chunk):
            e = torch.exp(x[..., st:st + chunk].float() - m)
            part = e.sum(-1)
            acc = part if acc is None else acc + part
        return m.float().squeeze(-1) + acc.log()

    # ---------- M2.5 入口:优先图加速,回落动态 KV 复用 ----------

    @torch.no_grad()
    def score_batch(self, context: str, candidates: list) -> list:
        """前文 KV 只算一次,候选尾部批内并行。返回每个候选的 sum logP(越大越好)。"""
        ctx_ids, cand_ids_list, pad_id = self._prepare(context, candidates)
        B = len(cand_ids_list)
        if B == 0:
            return []
        if self.use_graph and B <= GRAPH_MAX_BATCH:
            L, Lm = len(ctx_ids), max(len(c) for c in cand_ids_list)
            if L <= GRAPH_MAX_CTX and Lm <= GRAPH_MAX_CAND:
                return self._score_graph(ctx_ids, cand_ids_list, pad_id)
        return self._score_dynamic(ctx_ids, cand_ids_list, pad_id)

    def _score_dynamic(self, ctx_ids: list, cand_ids_list: list, pad_id: int) -> list:
        """动态形状的 KV 复用实现(图路径的语义参考实现)"""
        B = len(cand_ids_list)
        L_ctx = len(ctx_ids)
        Lc = max(len(c) for c in cand_ids_list)

        # 1) 前文一次前向:缓存 KV 并扩到 batch B
        ctx = torch.tensor([ctx_ids], device=self.device)
        out = self.model(input_ids=ctx, attention_mask=torch.ones_like(ctx), use_cache=True)
        past = out.past_key_values
        past.batch_repeat_interleave(B)
        ctx_last = out.logits[0, -1].float()
        ctx_last_logp = ctx_last - self._stable_lse(ctx_last)

        # 2) 候选尾部批量前向(新块内左填充,真实 token 右对齐)
        lens = torch.tensor([len(c) for c in cand_ids_list], device=self.device)
        pad_n = Lc - lens
        new_ids = torch.full((B, Lc), pad_id, dtype=torch.long, device=self.device)
        tgt = torch.full((B, Lc), pad_id, dtype=torch.long, device=self.device)
        for b, c in enumerate(cand_ids_list):
            t = torch.tensor(c, dtype=torch.long, device=self.device)
            new_ids[b, pad_n[b]:] = t
            tgt[b, :len(c)] = t
        att = torch.ones((B, L_ctx + Lc), dtype=torch.long, device=self.device)
        att[:, L_ctx:] = (torch.arange(Lc, device=self.device).unsqueeze(0) >= pad_n.unsqueeze(1)).long()
        pos = (torch.arange(Lc, device=self.device).unsqueeze(0) - pad_n.unsqueeze(1)).clamp(min=0) + L_ctx

        out2 = self.model(input_ids=new_ids, attention_mask=att, position_ids=pos, past_key_values=past)

        # 3) 打分:候选第 j 个 token 由新块第 pad_n+j-1 位置的 logits 预测;
        #    首 token 由前文末位置预测;i>=len(c) 的无效位置被 valid 掩掉(位置截断防越界)
        pred_pos = (torch.arange(Lc, device=self.device).unsqueeze(0) + pad_n.unsqueeze(1) - 1).clamp(min=0, max=Lc - 1)
        ar = torch.arange(B, device=self.device).unsqueeze(1)
        sel_logit = out2.logits[ar, pred_pos, tgt].float()
        sel_lse = self._stable_lse(out2.logits)[ar, pred_pos]
        sel = sel_logit - sel_lse
        sel[:, 0] = ctx_last_logp[tgt[:, 0]]
        valid = torch.arange(Lc, device=self.device).unsqueeze(0) < lens.unsqueeze(1)
        return (sel * valid).sum(dim=1).tolist()

    # ---------- 图加速 ----------

    def _get_bucket(self, B, L_CTX, LC, pad_id) -> _GraphBucket:
        key = (B, L_CTX, LC)
        bucket = self._graphs.get(key)
        if bucket is None:
            if self._graph_pool is None:
                self._graph_pool = torch.cuda.graph_pool_handle()
            bucket = _GraphBucket(self, L_CTX, B, LC, pad_id)
            self._graphs[key] = bucket
        return bucket

    @torch.no_grad()
    def _score_graph(self, ctx_ids: list, cand_ids_list: list, pad_id: int) -> list:
        B = len(cand_ids_list)
        L, LC_raw = len(ctx_ids), max(len(c) for c in cand_ids_list)
        L_CTX = max(8, (L + 7) // 8 * 8)
        LC = max(4, (LC_raw + 3) // 4 * 4)
        bucket = self._get_bucket(B, L_CTX, LC, pad_id)
        dev = self.device

        # 填充静态缓冲:CPU 一次组装后单次 H2D 传输(WDDM 下多次小传输开销大)
        ni = torch.full((B, LC), pad_id, dtype=torch.long)
        tg = torch.full((B, LC), pad_id, dtype=torch.long)
        for b, c in enumerate(cand_ids_list):
            t = torch.tensor(c, dtype=torch.long)
            ni[b, LC - len(c):] = t
            tg[b, :len(c)] = t
        bucket.new_ids.copy_(ni, non_blocking=True)
        bucket.tgt.copy_(tg, non_blocking=True)
        lens_t = torch.tensor([len(c) for c in cand_ids_list], device=dev)
        pad_n_t = (LC - lens_t).clamp(min=0)
        ctx_t = torch.tensor(ctx_ids, device=dev)
        bucket.ctx_buf.zero_()
        bucket.ctx_buf[0, L_CTX - L:] = ctx_t
        bucket.ctx_att.zero_()
        bucket.ctx_att[0, L_CTX - L:] = 1
        bucket.ctx_pos.copy_((torch.arange(L_CTX, device=dev) - (L_CTX - L)).clamp(min=0))
        bucket.att.zero_()
        bucket.att[:, :L_CTX] = bucket.ctx_att
        bucket.att[:, L_CTX:] = (bucket._ar_LC.unsqueeze(0) >= pad_n_t.unsqueeze(1)).long()
        # 位置必须基于真实前文长度 L(past key 的 RoPE 位置是 0..L-1),
        # 若用 L_CTX 会让 query 相对距离整体偏移,分数系统性错误
        bucket.pos.copy_((bucket._ar_LC.unsqueeze(0) - pad_n_t.unsqueeze(1)).clamp(min=0) + L)
        bucket.pad_n.copy_(pad_n_t)
        bucket.valid.copy_(bucket._ar_LC.unsqueeze(0) < lens_t.unsqueeze(1))

        bucket.graph.replay()
        return bucket.out.tolist()
