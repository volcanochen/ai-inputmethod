# -*- coding: utf-8 -*-
"""LLM 上下文重排器:用真实本地模型(Qwen2.5-0.5B)计算 log P(候选句 | 前文)"""
import math
import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # 模型已本地缓存,离线加载避免联网超时

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B"


class LLMReranker:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def score_batch(self, context: str, candidates: list) -> list:
        """返回每个候选的 sum logP(candidate | context),越大越好"""
        ctx_ids = self.tok.encode(context, add_special_tokens=False)
        cand_ids_list = [self.tok.encode(c, add_special_tokens=False) for c in candidates]
        max_len = max(len(ctx_ids) + len(c) for c in cand_ids_list)
        pad_id = self.tok.pad_token_id or self.tok.eos_token_id

        input_ids, cand_starts, cand_lens, attn = [], [], [], []
        for c in cand_ids_list:
            seq = ctx_ids + c
            pad_n = max_len - len(seq)
            # 左填充
            input_ids.append([pad_id] * pad_n + seq)
            attn.append([0] * pad_n + [1] * len(seq))
            # 左填充后,候选实际起始位置 = 填充偏移 + 上文长度 = max_len - 候选长度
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
