# -*- coding: utf-8 -*-
"""独立演示网站:可视化输入法流水线每一步的输入输出与耗时。

独立于引擎目录运行:引擎代码取自 ../ime-prototype/src,页面为本目录 index.html。
启动:.venv\Scripts\python demo\server.py  →  http://127.0.0.1:8765
项目约定:引擎/词库/模型的任何改动,都必须在此 demo 中可演示验证。
"""
import os
import sys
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

    # Step 2: 词格解码(基线,无上下文)
    t0 = time.perf_counter()
    baseline = DEC.decode(syls, topk=20)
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


@app.get("/api/ime/translate")
def ime_translate(p: str, ctx: str = None):
    """Lua Translator 通道:返回纯文本行 "候选\t注释",末行 MS\t<总耗时>"""
    pinyin = p.replace(" ", "").replace("'", "").lower()
    context = (ctx if ctx is not None else IME["override"]) or IME["ctx"]
    IME["last_ctx"] = context
    if not pinyin:
        return PlainTextResponse("MS\t0")
    t0 = time.perf_counter()
    syls = segment_pinyin(pinyin)
    if not syls:
        return PlainTextResponse("MS\t0")
    baseline = DEC.decode(syls, topk=10)
    if baseline and context:
        scores = RR.score_batch(context, baseline)
        baseline = [c for _, c in sorted(zip(scores, baseline), key=lambda x: -x[0])]
    ms = round((time.perf_counter() - t0) * 1000, 1)
    IME["last_ms"] = ms
    lines = []
    for i, c in enumerate(baseline):
        note = "AI" if i == 0 else f"第{i + 1}"
        lines.append(f"{c}\t{note}")
    lines.append(f"MS\t{ms}")
    return PlainTextResponse("\n".join(lines))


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


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
