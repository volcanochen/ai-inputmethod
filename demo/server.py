# -*- coding: utf-8 -*-
"""独立演示网站:可视化输入法流水线每一步的输入输出与耗时。

独立于引擎目录运行:引擎代码取自 ../ime-prototype/src,页面为本目录 index.html。
启动:.venv\Scripts\python demo\server.py  →  http://127.0.0.1:8765
项目约定:引擎/词库/模型的任何改动,都必须在此 demo 中可演示验证。
"""
import os
import sys
import threading
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ime-prototype", "src")))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from fastapi import FastAPI
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel
from pypinyin import lazy_pinyin
import uvicorn

from decoder import Decoder
from rerank import LLMReranker

DEMO_DIR = os.path.dirname(__file__)
PORT = 8765

app = FastAPI(title="IME Demo")

print("加载词库...")
DEC = Decoder()
print("加载本地 LLM...")
RR = LLMReranker()
# 预热,避免首请求计入 CUDA 初始化
RR.score_batch("预热。", ["预热文本"])
print("引擎就绪")

# 标准拼音音节表(声母 x 韵母)
_VALID_SYLS = set()
for ini in ['', 'b', 'p', 'm', 'f', 'd', 't', 'n', 'l', 'g', 'k', 'h', 'j', 'q', 'x',
            'zh', 'ch', 'sh', 'r', 'z', 'c', 's', 'y', 'w']:
    for fin in ['a', 'o', 'e', 'i', 'u', 'v', 'ai', 'ei', 'ui', 'ao', 'ou', 'iu', 'ie', 've',
                'er', 'an', 'en', 'in', 'un', 'vn', 'ang', 'eng', 'ing', 'ong',
                'ia', 'iao', 'ian', 'iang', 'iong', 'ua', 'uo', 'uai', 'uan', 'uang',
                'ue', 'un', 'ueng']:
        _VALID_SYLS.add(ini + fin)


def segment_pinyin(s: str):
    out, i = [], 0
    while i < len(s):
        matched = None
        for ln in range(min(6, len(s) - i), 0, -1):
            piece = s[i:i + ln]
            if piece in _VALID_SYLS:
                matched = piece
                break
        if matched is None:
            matched = s[i]
        out.append(matched)
        i += len(matched)
    return out


class Req(BaseModel):
    context: str = ""
    pinyin: str
    use_llm: bool = True


EXAMPLES = [
    {"title": "股票升值", "context": "股票市场今天波动很大。", "target": "这只股票连续三天持续升值"},
    {"title": "做人食言", "context": "他答应过母亲的承诺从未忘记。", "target": "做人从来不会食言"},
    {"title": "实在过分", "context": "楼上的装修声吵得没法睡。", "target": "周末也不让人休息实在过分"},
    {"title": "老家办酒席", "context": "我表哥下个月结婚。", "target": "婚礼定在老家办酒席三十桌"},
    {"title": "渐渐模糊", "context": "列车缓缓驶出站台。", "target": "窗外的田野在暮色中渐渐模糊"},
    {"title": "生殖系统", "context": "生物课上老师讲到了细胞分裂。", "target": "这种病毒会影响人类的生殖系统"},
    {"title": "减少看手机", "context": "医生说我最近用眼过度。", "target": "看来得减少看手机的时间了"},
    {"title": "快很多倍", "context": "硬盘的读取速度决定了开机时间。", "target": "固态硬盘比机械硬盘快很多倍"},
]
for e in EXAMPLES:
    e["pinyin"] = "".join(lazy_pinyin(e["target"], errors="ignore"))
# 简拼示例(手工指定输入码;声母歧义由 LLM 上下文判别)
EXAMPLES.append({"title": "简拼tc→天才", "context": "他的智商很高，是个",
                 "target": "天才", "pinyin": "tc"})
EXAMPLES.append({"title": "简拼tianc→天才", "context": "他的智商很高，是个",
                 "target": "天才", "pinyin": "tianc"})


@app.get("/api/examples")
def examples():
    return EXAMPLES


@app.post("/api/candidates")
def candidates(req: Req):
    steps = []

    # Step 1: 音节切分
    t0 = time.perf_counter()
    syls = segment_pinyin(req.pinyin.replace(" ", "").lower())
    steps.append({
        "name": "音节切分", "icon": "🔤",
        "input": req.pinyin or "(空)",
        "output": syls,
        "ms": round((time.perf_counter() - t0) * 1000, 2),
    })
    if not syls:
        return {"steps": steps, "baseline": [], "rerank": [], "total_ms": steps[0]["ms"]}

    # Step 2: 词格解码(基线,无上下文;含简拼段的补充声母索引高频词)
    t0 = time.perf_counter()
    baseline = DEC.decode(syls, topk=10)
    if any(len(s) == 1 for s in syls) and len(syls) <= 4:
        seen = set(baseline)
        for w in DEC.initial_words(syls, 32):
            if w not in seen:
                baseline.append(w)
                seen.add(w)
    dec_ms = round((time.perf_counter() - t0) * 1000, 2)
    steps.append({
        "name": "词格解码(基线)", "icon": "🕸️",
        "input": " ".join(syls) + f"({len(syls)} 个音节)",
        "output": baseline,
        "ms": dec_ms,
        "note": "Beam 词格解码 + unigram 词频 + 句内 bigram PPMI(M2),不使用前文",
    })

    # Step 3: LLM 上下文重排
    rerank = list(baseline)
    rank_changes = []
    if req.use_llm and baseline:
        t0 = time.perf_counter()
        scores = RR.score_batch(req.context or "(无前文)", baseline)
        llm_ms = round((time.perf_counter() - t0) * 1000, 2)
        rerank = [c for _, c in sorted(zip(scores, baseline), key=lambda x: -x[0])]
        base_rank = {c: i for i, c in enumerate(baseline)}
        rank_changes = [{"cand": c, "score": round(s, 2), "from": base_rank[c] + 1,
                         "to": i + 1} for i, (s, c) in enumerate(zip(scores, rerank))]
        steps.append({
            "name": "LLM 上下文重排", "icon": "🧠",
            "input": f"前文:「{req.context or '(无)'}」 + {len(baseline)} 个候选",
            "output": rank_changes,
            "ms": llm_ms,
            "note": "Qwen2.5-0.5B 本地推理,按 log P(候选|前文) 排序(M2.5: 前缀KV复用 + CUDA Graph 加速)",
        })

    total = round(sum(s["ms"] for s in steps), 2)
    return {"steps": steps, "baseline": baseline, "rerank": rerank, "total_ms": total}


@app.get("/")
def index():
    return FileResponse(os.path.join(DEMO_DIR, "index.html"))


# ---------------- M3: IME 通道(Rime/lua_translator 经 HTTP 调用) ----------------
# 前文滑窗 = 经本输入法上屏的文本持续回流(commit);override 供外部注入(如 demo 演示
# 外部应用文本场景;UIA 自动读取留作 M3.5)
IME = {"ctx": "", "ver": 0, "override": None, "last_ms": 0.0, "last_ctx": ""}
IME_CTX_MAX = 200  # 前文滑窗字符数(与 LLMReranker 96 token 窗口对应,留余量)
_ENGINE_LOCK = threading.Lock()  # CUDA Graph 分桶缓存非线程安全,HTTP 与文件桥共用


def _ime_stage_decode(pinyin_raw: str):
    """阶段1:音节切分 + 词格解码(约 2ms,必有结果,含简拼段)。
    含简拼段时补充声母索引高频词(beam 的 unigram 偏置会漏掉低频正确词),
    池子扩到 ~34 交给 LLM 上下文判别。"""
    pinyin = pinyin_raw.replace(" ", "").replace("'", "").lower()
    t0 = time.perf_counter()
    syls = segment_pinyin(pinyin)
    if not syls:
        return [], 0.0
    baseline = DEC.decode(syls, topk=10)
    if any(len(s) == 1 for s in syls) and len(syls) <= 4:
        seen = set(baseline)
        for w in DEC.initial_words(syls, 32):
            if w not in seen:
                baseline.append(w)
                seen.add(w)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    return baseline, ms


def _ime_stage_rerank(baseline):
    """阶段2:LLM 上下文重排(约 15~40ms,新桶首查 300ms+;无前文时跳过)。
    返回 (结果, 耗时, 实际参与重排的前文)"""
    context = IME["override"] or IME["ctx"]
    IME["last_ctx"] = context
    t0 = time.perf_counter()
    final = list(baseline)
    if baseline and context:
        with _ENGINE_LOCK:
            scores = RR.score_batch(context, baseline)
        final = [c for _, c in sorted(zip(scores, baseline), key=lambda x: -x[0])]
    ms = round((time.perf_counter() - t0) * 1000, 1)
    return final, ms, context


def _ime_lines(cands):
    return [(c, "AI" if i == 0 else f"第{i + 1}") for i, c in enumerate(cands)]


def _write_bridge_resp(req: str, stage: str, ms: float, cands, xctx: str = ""):
    """原子写桥响应;p/MS/S 三行头 + 可选 X=实际使用前文 + C= 候选行"""
    tmp = RESP_F + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(f"p={req}\nMS={ms}\nS={stage}\n")
        if xctx:
            f.write(f"X={xctx}\n")
        for t, n in _ime_lines(cands):
            f.write(f"C={t}\t{n}\n")
    os.replace(tmp, RESP_F)


@app.get("/api/ime/translate")
def ime_translate(p: str):
    """Lua Translator 兼容通道(同步两阶段):返回纯文本候选行,含 X=使用前文,末行 MS"""
    if not p.strip():
        return PlainTextResponse("MS\t0")
    baseline, ms1 = _ime_stage_decode(p)
    final, ms2, ctx_used = _ime_stage_rerank(baseline)
    ms = round(ms1 + ms2, 1)
    IME["last_ms"] = ms
    out = [f"{t}\t{n}" for t, n in _ime_lines(final)]
    if ctx_used:
        out.append(f"X={ctx_used[-30:]}")
    out.append(f"MS\t{ms}")
    return PlainTextResponse("\n".join(out))


@app.get("/api/ime/commit")
def ime_commit(t: str):
    """上屏回流:Lua commit_notifier 上报,追加到前文滑窗"""
    if t:
        IME["ctx"] = (IME["ctx"] + t)[-IME_CTX_MAX:]
        IME["ver"] += 1
    return PlainTextResponse(f"ok ver={IME['ver']}")


@app.get("/api/ime/context")
def ime_context():
    """前文滑窗状态(demo 展示)"""
    return {"ctx": IME["ctx"], "ver": IME["ver"], "override": IME["override"],
            "last_ms": IME["last_ms"], "last_ctx": IME["last_ctx"]}


class OverrideReq(BaseModel):
    override: str = ""


@app.post("/api/ime/override")
def ime_override(req: OverrideReq):
    """注入外部前文(模拟"光标前已有内容",M3.5 UIA 将自动完成)"""
    IME["override"] = req.override or None
    return {"ok": True, "override": IME["override"]}


# ---------------- M3 文件桥:替代 Lua 内 io.popen/curl(导致 WeaselServer 挂死) ----------------
# Lua 每次按键写 request.txt;看门狗 15ms 轮询,变化即计算并原子替换 response.txt;
# Lua 上屏时追加 commit.txt,看门狗读增量回流前文滑窗。Lua 侧只做本地文件读写,
# 无进程 spawn、无网络阻塞,从根上消除输入服务死锁。
BRIDGE_DIR = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "Rime", "ai_bridge")
REQ_F = os.path.join(BRIDGE_DIR, "request.txt")
RESP_F = os.path.join(BRIDGE_DIR, "response.txt")
COMMIT_F = os.path.join(BRIDGE_DIR, "commit.txt")
os.makedirs(BRIDGE_DIR, exist_ok=True)
for _f in (REQ_F, RESP_F, COMMIT_F):
    if not os.path.exists(_f):
        open(_f, "w", encoding="utf-8").close()


def _ime_bridge_worker():
    last_key = None
    commit_off = 0
    while True:
        try:
            # 上屏回流(增量读)
            if os.path.exists(COMMIT_F):
                with open(COMMIT_F, "r", encoding="utf-8", errors="ignore") as f:
                    f.seek(commit_off)
                    data = f.read()
                    commit_off = f.tell()
                for chunk in data.splitlines():
                    if chunk:
                        IME["ctx"] = (IME["ctx"] + chunk)[-IME_CTX_MAX:]
                        IME["ver"] += 1
            # 候选计算(请求或前文变化才算,只算最新);两阶段:基线先写,
            # LLM 完成后替换——单字/新桶首查时 Lua 也能立即拿到基线候选
            if os.path.exists(REQ_F):
                with open(REQ_F, "r", encoding="utf-8", errors="ignore") as f:
                    req = f.read().strip()
                key = f"{req}|{IME['ver']}|{IME['override'] or ''}"
                if req and key != last_key:
                    baseline, ms1 = _ime_stage_decode(req)
                    # 基线立即写(2ms),LLM 重排放后台线程——看门狗永不被阻塞,
                    # 新按键的基线总能在 Lua 窗口内到达(修复候选窗偶发消失)
                    _write_bridge_resp(req, "base", ms1, baseline)
                    last_key = key

                    def _finalize(req=req, baseline=baseline, ms1=ms1):
                        try:
                            final, ms2, ctx_used = _ime_stage_rerank(baseline)
                            ms = round(ms1 + ms2, 1)
                            _write_bridge_resp(req, "final", ms, final, ctx_used[-30:])
                            IME["last_ms"] = ms
                        except Exception:
                            pass

                    threading.Thread(target=_finalize, daemon=True).start()
        except Exception:
            pass
        time.sleep(0.015)


if __name__ == "__main__":
    threading.Thread(target=_ime_bridge_worker, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
