# -*- coding: utf-8 -*-
"""独立演示网站:可视化输入法流水线每一步的输入输出与耗时。

独立于引擎目录运行:引擎代码取自 ../ime-prototype/src,页面为本目录 index.html。
启动:.venv\Scripts\python demo\server.py  →  http://127.0.0.1:8765
项目约定:引擎/词库/模型的任何改动,都必须在此 demo 中可演示验证。
"""
import asyncio
import ctypes
import os
import sys
import threading
import time
from ctypes import wintypes

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ime-prototype", "src")))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from fastapi import FastAPI
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel
from pypinyin import lazy_pinyin
import uvicorn

from decoder import Decoder
from rerank import LLMReranker, GRAPH_MAX_CTX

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


# ---------------- M3: IME 通道(Rime/lua_translator 经文件桥调用) ----------------
# 上下文来源(用户反馈修正):不使用上屏回流(可能含错误输入),改为读取焦点
# 控件中"光标前已有的内容"——UIA TextPattern,按控件(hwnd)隔离缓存。
IME = {"ver": 0, "override": None, "last_ms": 0.0, "last_ctx": "", "win_key": ""}
_ENGINE_LOCK = threading.Lock()  # CUDA Graph 分桶缓存非线程安全,HTTP 与文件桥共用
CTX_TAIL = 200  # 控件上下文取光标前文本的末 N 字
CUR_CTRL = {"key": "", "label": "", "text": "", "ts": 0.0}  # 当前焦点控件缓存
CTX_VER = 0  # 控件上下文变化计数(进请求键,保证重排不取旧上下文)
_last_req_ts = 0.0
_latest_key = ""  # 最新请求键(finalize 跳过积压,只算最新)

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_user32.SendMessageTimeoutW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM,
                                        wintypes.LPARAM, wintypes.UINT, wintypes.UINT,
                                        ctypes.POINTER(wintypes.DWORD)]


def _wm_gettext(hwnd) -> str:
    """WM_GETTEXT 读控件全文(无 TextPattern 的控件回落方案,超时防挂)"""
    if not hwnd:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(4096)
        res = wintypes.DWORD()
        _user32.SendMessageTimeoutW(hwnd, 0x000E, 0, 0, 0x0002, 200, ctypes.byref(res))  # GETTEXTLENGTH
        n = min(res.value or 0, 4095)
        if not n:
            return ""
        _user32.SendMessageTimeoutW(hwnd, 0x000D, n + 1, ctypes.addressof(buf),
                                    0x0002, 200, ctypes.byref(res))
        return buf.value[:n]
    except Exception:
        return ""


# ---------------- OCR 兜底(用户反馈:读不到文本框可能是经常的事情) ----------------
# UIA/WM_GETTEXT 都读不到时,截焦点窗口客户区顶部区域 → Windows.Media.Ocr
# 识别(zh-Hans-CN 系统内置)作为上下文;按识别耗时定节流频率(活跃 0.8s/空闲 3s)。
_OCR_STATE = {"engine": None, "tried": False, "loop": None, "last": 0.0}
_gdi32 = ctypes.WinDLL("gdi32")


def _get_ocr_engine():
    if not _OCR_STATE["tried"]:
        _OCR_STATE["tried"] = True
        try:
            from winrt.windows.media.ocr import OcrEngine
            from winrt.windows.globalization import Language
            eng = OcrEngine.try_create_from_language(Language("zh-Hans-CN"))
            if eng is None:
                eng = OcrEngine.try_create_from_user_profile_languages()
            _OCR_STATE["engine"] = eng
            _OCR_STATE["loop"] = asyncio.new_event_loop()
            print("[ocr] 引擎就绪" if eng else "[ocr] 系统无可用识别语言包")
        except Exception as e:
            print("[ocr] 初始化失败:", e)
    return _OCR_STATE["engine"]


def _gdi_capture(x: int, y: int, w: int, h: int) -> bytes:
    """GDI BitBlt 截屏区域 → BGRA 像素字节"""
    import ctypes as _c
    hdc = _user32.GetDC(None)
    try:
        mem = _gdi32.CreateCompatibleDC(hdc)
        class BMIH(_c.Structure):
            _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG),
                        ("biHeight", wintypes.LONG), ("biPlanes", wintypes.WORD),
                        ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
                        ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD),
                        ("biClrImportant", wintypes.DWORD)]
        bmi = BMIH()
        bmi.biSize = _c.sizeof(BMIH)
        bmi.biWidth, bmi.biHeight = w, -h
        bmi.biPlanes, bmi.biBitCount = 1, 32
        bmi.biCompression = 0
        pv = _c.c_void_p()
        hbm = _gdi32.CreateDIBSection(hdc, _c.byref(bmi), 0, _c.byref(pv), None, 0)
        old = _gdi32.SelectObject(mem, hbm)
        _gdi32.BitBlt(mem, 0, 0, w, h, hdc, x, y, 0x00CC0020)  # SRCCOPY
        data = _c.string_at(pv, w * h * 4)
        _gdi32.SelectObject(mem, old)
        _gdi32.DeleteObject(hbm)
        _gdi32.DeleteDC(mem)
        return data
    finally:
        _user32.ReleaseDC(None, hdc)


def _ocr_window_top(hwnd) -> str:
    """OCR 焦点窗口客户区顶部 800x300(标题区已排除;候选窗通常在光标下方,少遮挡)"""
    eng = _get_ocr_engine()
    if eng is None or not hwnd:
        return ""
    try:
        import ctypes as _c
        rc = wintypes.RECT()
        if not _user32.GetClientRect(hwnd, _c.byref(rc)):
            return ""
        pt = wintypes.POINT(0, 0)
        _user32.ClientToScreen(hwnd, _c.byref(pt))
        w = min(rc.right, 800)
        h = min(rc.bottom, 300)
        if w < 50 or h < 30:
            return ""
        bgra = _gdi_capture(pt.x, pt.y, w, h)
        from winrt.windows.security.cryptography import CryptographicBuffer
        from winrt.windows.graphics.imaging import (SoftwareBitmap,
                                                    BitmapPixelFormat)
        buf = CryptographicBuffer.create_from_byte_array(bgra)
        sb = SoftwareBitmap(BitmapPixelFormat.BGRA8, w, h)
        sb.copy_from_buffer(buf)
        op = eng.recognize_async(sb)
        res = _OCR_STATE["loop"].run_until_complete(op)
        return (res.text or "").replace(" ", "").replace("\u3000", "")[-CTX_TAIL:]
    except Exception as e:
        dbg_hint = str(e)[:80]
        CUR_CTRL["dbg"] = {"how": "ocr-error", "err": dbg_hint}
        return ""


def _ocr_maybe(hwnd, dbg: dict, active: bool) -> str:
    """节流触发 OCR:活跃期 0.8s/次,空闲 3s/次(按识别耗时 ~100-400ms 定)"""
    now = time.time()
    interval = 0.8 if active else 3.0
    if now - _OCR_STATE["last"] < interval:
        return ""
    _OCR_STATE["last"] = now
    t0 = time.perf_counter()
    text = _ocr_window_top(hwnd)
    dbg["ocr_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    if text:
        dbg["how"] = (dbg.get("how", "") + "+OCR").lstrip("+")
    return text


def _arr_items(arr):
    """UIA 数组指针(IUIAutomationTextRangeArray 等)统一取元素列表"""
    try:
        n = arr.GetLength()
        return [arr.GetElement(i) for i in range(n)]
    except Exception:
        try:
            return list(arr)
        except Exception:
            return []


def _read_text_uia(uia, mod, el, dbg: dict):
    """读焦点控件光标前文本:沿祖先链(≤5 层)找 TextPattern(Chromium/Electron 把
    TextPattern 暴露在文档节点而非叶子输入框),再 ValuePattern 兜底(单行输入框)。"""
    try:
        walker = uia.ControlViewWalker
    except Exception:
        walker = None
    node, depth = el, 0
    while node is not None and depth < 6:
        try:
            tp = node.GetCurrentPattern(10014).QueryInterface(
                mod.IUIAutomationTextPattern)  # UIA_TextPatternId=10014
            sel = _arr_items(tp.GetSelection())
            if sel:
                # 有光标/选区(正在输入位置):取光标前文本
                r = sel[0].Clone()
                r.MoveEndpointByUnit(0, 0, -CTX_TAIL)  # start 回退 200 字符
                t = r.GetText(-1) or ""
                if t:
                    dbg["how"] = f"TextPattern@{depth}"
                    return t
                # 无选区 = 焦点不在文本输入位置(如浏览网页),不可把整个文档当上下文
        except Exception:
            pass
        try:
            vp = node.GetCurrentPattern(10002).QueryInterface(
                mod.IUIAutomationValuePattern)  # UIA_ValuePatternId=10002
            t = vp.CurrentValue or ""
            # Chromium 窗口包装节点的 Value 是页面 URL,不是输入内容
            if t and "://" not in t[:40]:
                dbg["how"] = f"ValuePattern@{depth}"
                return t[-CTX_TAIL:]
        except Exception:
            pass
        if walker is None or depth >= 5:
            break
        try:
            node = walker.GetParentElement(node)
        except Exception:
            break
        depth += 1
    dbg["how"] = "none"
    return ""


def _uia_worker():
    """焦点控件上下文读取线程(UIA 祖先链+Value 兜底,再回落 WM_GETTEXT)。
    独立线程:UIA 跨进程调用可能较慢/挂起,不能阻塞看门狗主链路。"""
    global CTX_VER
    try:
        import comtypes
        import comtypes.client as cc
        comtypes.CoInitialize()
        mod = cc.GetModule(r"C:\Windows\System32\UIAutomationCore.dll")
        uia = cc.CreateObject("{ff48dba4-60ef-4201-aa87-54103eef594e}",
                              interface=mod.IUIAutomation)
    except Exception as e:
        print("[uia] 初始化失败,控件上下文不可用:", e)
        return
    last_key, last_text = "", ""
    while True:
        try:
            el = uia.GetFocusedElement()
            if el:
                dbg = {}
                try:
                    hwnd = el.CurrentNativeWindowHandle or 0
                except Exception:
                    hwnd = 0
                try:
                    cls = el.CurrentClassName or ""
                except Exception:
                    cls = ""
                dbg["cls"] = cls[:40]
                dbg["hwnd"] = hwnd
                key = f"h{hwnd}:{cls[:24]}"
                if not hwnd:
                    try:
                        rid = _arr_items(el.GetRuntimeId())
                        key = "rt" + "-".join(str(x) for x in rid[:4]) + f":{cls[:24]}"
                    except Exception:
                        key = f"n{cls[:24]}"
                text = ""
                try:
                    text = _read_text_uia(uia, mod, el, dbg)
                except Exception:
                    text = ""
                dbg["len"] = len(text)
                if not text:
                    text = _wm_gettext(hwnd)
                    if text:
                        dbg["how"] = dbg.get("how", "") + "+WM_GETTEXT"
                if not text and hwnd:
                    # UIA/WM_GETTEXT 都读不到(经常发生)→ 截图 OCR 兜底
                    dbg["uia_failed"] = True
                    text = _ocr_maybe(hwnd, dbg, time.time() - _last_req_ts < 2)
                text = (text or "")[-CTX_TAIL:]
                dbg["tail"] = text[:30]
                CUR_CTRL["dbg"] = dbg
                if key != last_key or text != last_text:
                    CUR_CTRL.update(key=key, label=(cls[:40] or "焦点控件"), text=text, ts=time.time())
                    last_key, last_text = key, text
                    CTX_VER += 1
        except Exception:
            pass
        # 活跃期(2s 内有请求)快轮询,空闲慢轮询
        time.sleep(0.04 if time.time() - _last_req_ts < 2 else 0.4)


def _ime_stage_decode(pinyin_raw: str):
    """阶段1:音节切分 + 词格解码(约 2ms,必有结果,含简拼段)。
    topk=20 支持翻页(每页 5 个 × 4 页,第一页 AI 排序);简拼段补充声母索引词。"""
    pinyin = pinyin_raw.replace(" ", "").replace("'", "").lower()
    t0 = time.perf_counter()
    syls = segment_pinyin(pinyin)
    if not syls:
        return [], 0.0
    baseline = DEC.decode(syls, topk=20)
    seen = set(baseline)
    # zh/ch/sh 双重歧义:贪心切分把 "sh" 当 she/shen 的声母;但 "sh" 也是
    # shehui(s+h) 的双声母简拼 → 补充全声母切分变体(beam + 声母索引池)
    if 2 <= len(pinyin) <= 6 and all(ch in "bpmfdtnlgkhjqxrzcsyw" for ch in pinyin):
        syls_alt = list(pinyin)
        if syls_alt != syls:
            for w in DEC.decode(syls_alt, topk=10):
                if w not in seen:
                    baseline.append(w)
                    seen.add(w)
            for w in DEC.initial_words(syls_alt, 24):
                if w not in seen:
                    baseline.append(w)
                    seen.add(w)
    if any(len(s) == 1 for s in syls) and len(syls) <= 4:
        for w in DEC.initial_words(syls, 24):
            if w not in seen:
                baseline.append(w)
                seen.add(w)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    return baseline, ms


def _ime_stage_rerank(baseline, ctrl_text: str = ""):
    """阶段2:LLM 上下文重排。上下文 = 外部注入 或 焦点控件光标前文本(用户反馈:
    不使用上屏回流,避免错误输入污染)。排序策略:第一页(5 个)AI 排序是关键,
    翻页内容用基线(词频)顺序,不做 AI 计算。"""
    context = IME["override"] or ctrl_text
    IME["last_ctx"] = context
    t0 = time.perf_counter()
    final = list(baseline)
    if baseline and context:
        # 只重排基线前 10(batch 10 图桶常热,final 更快回到 Lua 窗口内);
        # AI 从中选出第一页 5 个,翻页内容由基线序补齐
        pool = baseline[:10]
        with _ENGINE_LOCK:
            scores = RR.score_batch(context, pool)
        ranked = [c for _, c in sorted(zip(scores, pool), key=lambda x: -x[0])]
        ai = ranked[:5]
        final = (ai + [c for c in baseline if c not in ai])[:20]
    else:
        final = list(baseline)[:20]
    ms = round((time.perf_counter() - t0) * 1000, 1)
    return final, ms, context


def _ime_lines(cands, ai_n: int = 5):
    """候选注释:前 ai_n 个标 AI(第一页),其余为词频序(翻页内容)"""
    return [(c, ("AI·" if i < ai_n else "频·") + str(i + 1)) for i, c in enumerate(cands)]


def _write_bridge_resp(req: str, stage: str, ms: float, cands, xctx: str = "", ai_n: int = 5):
    """原子写桥响应;p/MS/S 三行头 + 可选 X=实际使用前文 + C= 候选行。
    base 阶段 ai_n=0(纯词频,注释 频·n)且带 X= 当前上下文(注释标 AI计算中)。"""
    tmp = RESP_F + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(f"p={req}\nMS={ms}\nS={stage}\n")
        if xctx:
            f.write(f"X={xctx}\n")
        for t, n in _ime_lines(cands, ai_n):
            f.write(f"C={t}\t{n}\n")
    os.replace(tmp, RESP_F)


@app.get("/api/ime/translate")
def ime_translate(p: str):
    """Lua Translator 兼容通道(同步两阶段):返回纯文本候选行,含 X=使用前文,末行 MS"""
    if not p.strip():
        return PlainTextResponse("MS\t0")
    baseline, ms1 = _ime_stage_decode(p)
    final, ms2, ctx_used = _ime_stage_rerank(baseline, CUR_CTRL.get("text", ""))
    ms = round(ms1 + ms2, 1)
    IME["last_ms"] = ms
    out = [f"{t}\t{n}" for t, n in _ime_lines(final, 5 if ctx_used else 0)]
    if ctx_used:
        out.append(f"X={ctx_used[-30:]}")
    out.append(f"MS\t{ms}")
    return PlainTextResponse("\n".join(out))


@app.get("/api/ime/commit")
def ime_commit(t: str):
    """上屏回流上报(兼容 Lua 旧 HTTP 通道)。上屏文本已自然出现在焦点控件中,
    由 UIA 线程随控件内容更新纳入上下文;此处仅使请求键失效。"""
    if t:
        IME["ver"] += 1
    return PlainTextResponse(f"ok ver={IME['ver']}")


@app.get("/api/ime/context")
def ime_context():
    """当前焦点控件上下文(demo 展示)"""
    return {"ctx": CUR_CTRL.get("text", ""), "win_key": CUR_CTRL.get("label") or CUR_CTRL.get("key", ""),
            "ver": IME["ver"], "override": IME["override"],
            "last_ms": IME["last_ms"], "last_ctx": IME["last_ctx"]}


@app.get("/api/ime/debug")
def ime_debug():
    """UIA 读取诊断:当前焦点控件的 class/hwnd/命中的模式/文本长度"""
    return CUR_CTRL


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
    global _last_req_ts, _latest_key
    while True:
        try:
            # 上屏回流(增量读):文本已自然出现在焦点控件中,由 UIA 线程纳入上下文;
            # 此处仅使请求键失效(旧的重排结果不再复用)
            if os.path.exists(COMMIT_F):
                with open(COMMIT_F, "r", encoding="utf-8", errors="ignore") as f:
                    f.seek(commit_off)
                    data = f.read()
                    commit_off = f.tell()
                if data.strip():
                    IME["ver"] += 1
            # 候选计算(请求/控件上下文/注入变化才算,只算最新);两阶段:基线先写,
            # LLM 完成后替换——单字/新桶首查时 Lua 也能立即拿到基线候选
            if os.path.exists(REQ_F):
                with open(REQ_F, "r", encoding="utf-8", errors="ignore") as f:
                    req = f.read().strip()
                key = f"{req}|{IME['ver']}|{CTX_VER}|{IME['override'] or ''}"
                if req and key != last_key:
                    baseline, ms1 = _ime_stage_decode(req)
                    ctrl_text = CUR_CTRL.get("text", "")
                    _last_req_ts = time.time()
                    # 基线立即写(2ms,词频序注释 频·n,带当前上下文标 AI计算中);
                    # LLM 重排放后台线程——看门狗永不被阻塞,新按键的基线总能在
                    # Lua 窗口内到达(修复候选窗偶发消失);final 赶上则整体替换
                    _write_bridge_resp(req, "base", ms1, baseline[:20],
                                       ctrl_text[-30:], ai_n=0)
                    last_key = key
                    _latest_key = key

                    def _finalize(req=req, baseline=baseline, ms1=ms1,
                                  ctrl_text=ctrl_text, key=key):
                        # 连打时跳过积压请求,只算最新——保证最后一键的 final
                        # 及时算完(用户停止输入时,首选一定是 AI 排序结果)
                        if key != _latest_key:
                            return
                        try:
                            final, ms2, ctx_used = _ime_stage_rerank(baseline, ctrl_text)
                            ms = round(ms1 + ms2, 1)
                            _write_bridge_resp(req, "final", ms, final, ctx_used[-30:],
                                               ai_n=5 if ctx_used else 0)
                            IME["last_ms"] = ms
                        except Exception:
                            pass

                    threading.Thread(target=_finalize, daemon=True).start()
        except Exception:
            pass
        time.sleep(0.015)


def _warmup():
    """CUDA Graph 分桶预热:遍历常用形状组合建桶(ctx 8 的倍数 × 候选 4 的倍数,
    批=10 重排池),消除新桶首查 ~300ms 卡顿——final 几乎总能赶在 Lua 窗口内,
    用户停止输入时首选也一定是 AI 排序结果。逐桶加锁让路用户请求。"""
    time.sleep(3)
    n = 0
    try:
        pad_id = RR.tok.pad_token_id or RR.tok.eos_token_id
        for lctx in range(8, GRAPH_MAX_CTX + 1, 8):
            for lc in (4, 8, 12, 16, 20):
                with _ENGINE_LOCK:
                    RR._get_bucket(10, lctx, lc, pad_id)
                n += 1
                time.sleep(0.05)
        print(f"[warmup] 图桶预热完成 {n} 桶", flush=True)
    except Exception as e:
        print(f"[warmup] 预热失败(已建 {n} 桶):", e, flush=True)


if __name__ == "__main__":
    threading.Thread(target=_uia_worker, daemon=True).start()
    threading.Thread(target=_ime_bridge_worker, daemon=True).start()
    threading.Thread(target=_warmup, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
