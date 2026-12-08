# -*- coding: utf-8 -*-
"""独立演示网站:可视化输入法流水线每一步的输入输出与耗时。

独立于引擎目录运行:引擎代码取自 ../ime-prototype/src,页面为本目录 index.html。
启动:.venv\Scripts\python demo\server.py  →  http://127.0.0.1:8765
项目约定:引擎/词库/模型的任何改动,都必须在此 demo 中可演示验证。
"""
import asyncio
import ctypes
import os
import re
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
_last_rerank_ms = 0.0  # 上次重排纯计算耗时(>120ms 时看门狗退回两阶段异步)
IME_LOG = []  # 最近请求日志(诊断"无候选"问题:/api/ime/debug)
_LAST_RESP = {}  # 最后一次桥响应缓存(同键重复请求时立即重写,见看门狗)
IME_CFG = {"ctx_priority": "auto", "sort_ai": 1, "sort_freq": 1, "ocr_auto": 0,
           "ocr_overlay": 1, "ocr_w": 800, "ocr_h": 300}
# ctx_priority: auto=UIA→WM→OCR / ocr_first=OCR 优先 / ocr=仅OCR
# sort_ai/sort_freq: 候选排序自由组合(AI 上下文排序 / 词频排序;都勾=AI前5+词频补齐)
# ocr_auto: 自动截屏识别上下文(1开/0关;0=默认仅手动:Win+` 热键或 demo 立即识别)
# ocr_overlay: OCR 截取区域红框预览(1开/0关); ocr_w/ocr_h: 截取区域宽高(像素)
CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
OCR_HUD = {"state": "待机", "text": "", "region": None}  # HUD/红框浮窗内容(HUD 线程定时读)
_LAST_SORT = {"freq": [], "final": [], "moves": ""}  # 最近排序对比:词频序/final序/AI位置调整
_LAST_SGL = {"syl": "", "chars": [], "front": False}  # 首音节单字候选(逐字上屏用)
RARE_WORD_FR = 300  # 整词候选最大词频低于此值 → 判定生僻词,单字候选前置


def _load_cfg():
    """配置持久化:重启后保持用户设置(如 ctx_priority=ocr)"""
    try:
        import json
        with open(CFG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        for k, v in data.items():
            if k in IME_CFG:
                IME_CFG[k] = v
    except Exception:
        pass


def _save_cfg():
    try:
        import json
        with open(CFG_PATH, "w", encoding="utf-8") as f:
            json.dump(IME_CFG, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_user32.GetAsyncKeyState.restype = ctypes.c_short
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


class _GUITHREADINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("flags", wintypes.DWORD),
                ("hwndActive", wintypes.HWND), ("hwndFocus", wintypes.HWND),
                ("hwndCapture", wintypes.HWND), ("hwndImeInUse", wintypes.HWND),
                ("hwndCaret", wintypes.HWND), ("rcCaret", wintypes.RECT)]


def _caret_rect():
    """前台线程光标屏幕坐标(GUITHREADINFO);拿不到返回 None"""
    try:
        ti = _GUITHREADINFO()
        ti.cbSize = ctypes.sizeof(ti)
        if not _user32.GetGUIThreadInfo(0, ctypes.byref(ti)) or not ti.hwndCaret:
            return None
        rc = ti.rcCaret
        if rc.left == rc.right and rc.top == rc.bottom:
            return None
        pt = wintypes.POINT(0, 0)
        _user32.ClientToScreen(ti.hwndCaret, ctypes.byref(pt))
        return (pt.x + rc.left, pt.y + rc.top)
    except Exception:
        return None


def _gdi_capture(x: int, y: int, w: int, h: int) -> bytes:
    """GDI BitBlt 屏幕区域直抓 → BGRA 像素字节(小区域 ~5ms,远快于整窗渲染)"""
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


def _ocr_pick_text(res) -> str:
    """OCR 结果按行过滤(用户反馈识别混入 UI 噪声如 'Worked for 8s'):
    丢弃无中文且短(≤24 字符)的行——按钮/状态/图标文字;保留含中文的正文行"""
    try:
        lines = list(res.lines)
    except Exception:
        lines = []
    out = []
    for ln in lines:
        t = (ln.text or "").replace(" ", "").replace("\u3000", "")
        if not t:
            continue
        has_cn = any("\u4e00" <= ch <= "\u9fff" for ch in t)
        if has_cn or len(t) > 24:
            out.append(t)
    if not lines:
        # 无行结构时退回全文
        return (res.text or "").replace(" ", "").replace("\u3000", "")
    return "".join(out)


def _ocr_window_top(hwnd, full: bool = False) -> str:
    """OCR 目标窗口内容。full=True(热键手动刷新):整窗口客户区,PrintWindow
    渲染;常规:裁剪区(光标/鼠标上方一行),BitBlt 屏幕直抓 ~5ms(候选窗在
    光标下方,上方区域极少被遮挡,红框可见可判断)。同进程窗口跳过。"""
    eng = _get_ocr_engine()
    if eng is None or not hwnd:
        return ""
    try:
        import ctypes as _c
        # 引擎自身窗口(HUD 浮窗)必无用户文本,跳过——否则会把自己的状态文本
        # 识别成上下文(实测发生过)
        OCR_HUD["region"] = None
        _pid = wintypes.DWORD()
        _user32.GetWindowThreadProcessId(hwnd, _c.byref(_pid))
        if _pid.value == os.getpid():
            return ""
        hwnd = _user32.GetAncestor(hwnd, 2) or hwnd  # GA_ROOT 顶层窗口
        wr = wintypes.RECT()
        if not _user32.GetWindowRect(hwnd, _c.byref(wr)):
            return ""
        w, h = wr.right - wr.left, wr.bottom - wr.top
        if w < 80 or h < 60 or w > 4000 or h > 4000:
            return ""
        # 客户区相对窗口原点的偏移
        cpt = wintypes.POINT(0, 0)
        _user32.ClientToScreen(hwnd, _c.byref(cpt))
        ox, oy = max(0, cpt.x - wr.left), max(0, cpt.y - wr.top)
        # 裁剪区:优先光标上方一行(GUITHREADINFO 光标屏幕坐标 → 窗口内坐标),
        # 拿不到光标(Chromium 系常见)退化为鼠标位置,再不行才用窗口顶部;
        # 区域大小可配置(ocr_w/ocr_h),并上报屏幕坐标供红框预览
        caret = _caret_rect()
        if caret:
            cx, cy = caret[0] - wr.left, caret[1] - wr.top
        else:
            cpt2 = wintypes.POINT()
            if _user32.GetCursorPos(_c.byref(cpt2)):
                cx, cy = cpt2.x - wr.left, cpt2.y - wr.top
            else:
                cx, cy = None, None
        ow = int(IME_CFG.get("ocr_w", 1200))
        oh = int(IME_CFG.get("ocr_h", 600))
        if full:
            # 热键手动刷新:整窗口客户区(不受小框限制)
            ox, oy = 0, 0
            cw, ch = min(w, 2000), min(h, 1200)
        elif cx is not None:
            ox = max(0, cx - ow // 2)
            oy = max(0, cy - (oh - 30))
            cw = min(w - ox, ow)
            ch = min(h - oy, oh)
        else:
            cw, ch = min(w, ow), min(h, oh)
        if cw < 50 or ch < 30:
            return ""
        OCR_HUD["region"] = [wr.left + ox, wr.top + oy, cw, ch]
        if full:
            # 整窗渲染:PrintWindow(避免遮挡窗口污染)
            hdc = _user32.GetDC(None)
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
            _user32.PrintWindow(hwnd, mem, 2)  # PW_RENDERFULLCONTENT(支持 Chromium/DWM)
            data = _c.string_at(pv, w * h * 4)
            _gdi32.SelectObject(mem, old)
            _gdi32.DeleteObject(hbm)
            _gdi32.DeleteDC(mem)
            _user32.ReleaseDC(None, hdc)
            crop = b"".join(data[(oy + y) * w * 4 + ox * 4:(oy + y) * w * 4 + ox * 4 + cw * 4]
                            for y in range(ch))
        else:
            # 小区域提速:BitBlt 屏幕直抓(~5ms;区域在光标上方,极少被遮挡)
            crop = _gdi_capture(wr.left + ox, wr.top + oy, cw, ch)
            if not crop:
                return ""
        from winrt.windows.security.cryptography import CryptographicBuffer
        from winrt.windows.graphics.imaging import (SoftwareBitmap,
                                                    BitmapPixelFormat)
        buf = CryptographicBuffer.create_from_byte_array(crop)
        sb = SoftwareBitmap(BitmapPixelFormat.BGRA8, cw, ch)
        sb.copy_from_buffer(buf)
        op = eng.recognize_async(sb)
        res = _OCR_STATE["loop"].run_until_complete(op)
        return _ocr_pick_text(res)[-CTX_TAIL:]
    except Exception as e:
        dbg_hint = str(e)[:80]
        CUR_CTRL["dbg"] = {"how": "ocr-error", "err": dbg_hint}
        return ""


def _ocr_maybe(hwnd, dbg: dict, active: bool, manual: bool = False) -> str:
    """节流触发 OCR:活跃期 0.5s/次,空闲 2s/次(单次识别 ~100-400ms)。
    节流窗口内返回上次识别结果(ocr_first 模式下当作实时上下文用)。
    ocr_auto=0(默认)时仅手动触发(热键/ocr_now),自动路径只回放上次结果。
    状态同步到 OCR_HUD 浮窗。"""
    now = time.time()
    if not manual and not IME_CFG.get("ocr_auto", 0):
        OCR_HUD["state"] = "手动模式(按 Win+` 截取上下文)"
        return _OCR_STATE.get("last_text", "")
    interval = 0.8 if active else 2.5  # 打字卡顿反馈:活跃期放宽,OCR 让路打字
    if now - _OCR_STATE["last"] < interval:
        return _OCR_STATE.get("last_text", "")
    _OCR_STATE["last"] = now
    OCR_HUD["state"] = "截屏中…(PrintWindow 目标窗口)"
    t0 = time.perf_counter()
    text = _ocr_window_top(hwnd)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    dbg["ocr_ms"] = ms
    if text:
        dbg["how"] = (dbg.get("how", "") + "+OCR").lstrip("+")
        _OCR_STATE["last_text"] = text
        OCR_HUD["state"] = f"识别完成 {ms}ms"
        OCR_HUD["text"] = text
    else:
        OCR_HUD["state"] = f"识别完成 {ms}ms(无文字)"
        OCR_HUD["text"] = ""
    return text


@app.post("/api/ime/ocr_now")
def ime_ocr_now():
    """手动立即截图识别(跳过节流):读不到控件时从 demo 点一下,马上更新上下文"""
    global CTX_VER
    hwnd = _user32.GetForegroundWindow() or (CUR_CTRL.get("dbg") or {}).get("hwnd")
    dbg = {"how": "manual"}
    _OCR_STATE["last"] = 0
    text = _ocr_maybe(hwnd, dbg, True, manual=True)
    if text:
        CUR_CTRL["text"] = text[-CTX_TAIL:]
        CUR_CTRL["src"] = "OCR"
        CUR_CTRL["dbg"] = {"how": "OCR-manual", "hwnd": hwnd, "len": len(text)}
        CTX_VER += 1
    return {"ok": bool(text), "ctx": CUR_CTRL.get("text", ""), "ocr_ms": dbg.get("ocr_ms", 0)}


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
                prio = IME_CFG.get("ctx_priority", "auto")
                active = time.time() - _last_req_ts < 2
                if prio in ("ocr_first", "ocr"):
                    # OCR 优先/仅 OCR(用户配置):节流窗口内直接用上次识别结果
                    CUR_CTRL["ocr_busy"] = True
                    OCR_HUD["state"] = "OCR 优先模式"
                    try:
                        text = _ocr_maybe(hwnd, dbg, active)
                    finally:
                        CUR_CTRL["ocr_busy"] = False
                    if text:
                        CUR_CTRL["src"] = "OCR"
                if not text and prio != "ocr":
                    try:
                        text = _read_text_uia(uia, mod, el, dbg)
                    except Exception:
                        text = ""
                    dbg["len"] = len(text)
                    if text:
                        CUR_CTRL["src"] = "UIA"
                    if not text:
                        text = _wm_gettext(hwnd)
                        if text:
                            CUR_CTRL["src"] = "WM"
                            dbg["how"] = dbg.get("how", "") + "+WM_GETTEXT"
                    if not text and hwnd:
                        # UIA/WM_GETTEXT 都读不到(经常发生)→ 截图 OCR 兜底
                        dbg["uia_failed"] = True
                        CUR_CTRL["ocr_busy"] = True
                        try:
                            text = _ocr_maybe(hwnd, dbg, active)
                        finally:
                            CUR_CTRL["ocr_busy"] = False
                        if text:
                            CUR_CTRL["src"] = "OCR"
                if not text:
                    OCR_HUD["state"] = f"待机({prio})"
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


def _sh_variant(p: str):
    """zh/ch/sh 作声母段、其余按完整音节贪心的混合切分(shme → ["sh","me"],
    声母序列 "sm" → 什么;贪心切分会把 shme 切成 s/h/me 三段而查不到)"""
    segs, i = [], 0
    while i < len(p):
        if p[i:i + 2] in ("zh", "ch", "sh"):
            segs.append(p[i:i + 2])
            i += 2
        else:
            matched = None
            for ln in range(min(6, len(p) - i), 0, -1):
                if p[i:i + ln] in _VALID_SYLS:
                    matched = p[i:i + ln]
                    break
            segs.append(matched or p[i])
            i += len(matched) if matched else 1
    return segs


def _ime_stage_decode(pinyin_raw: str):
    """阶段1:音节切分 + 词格解码(约 2ms,必有结果,含简拼段)。
    topk=20 支持翻页(每页 5 个 × 4 页,第一页 AI 排序);简拼段补充声母索引词。"""
    pinyin = pinyin_raw.replace(" ", "").replace("'", "").lower()
    t0 = time.perf_counter()
    syls = segment_pinyin(pinyin)
    if not syls:
        return [], 0.0
    # u/v 混用(用户反馈):词库 ü 记作 v(lv/nv),但用户 lv/lu、nv/nu 随手打——
    # 生成互补变体合并候选(nu→nv 出女、nv→nu 出努),交给词频/上下文判别
    variants = [pinyin]
    if "v" in pinyin:
        variants.append(pinyin.replace("v", "u"))
    variants.append(re.sub(r"([nl])u", lambda m: m.group(1) + "v", pinyin))
    merged, mseen = [], set()
    for pv in variants:
        if not pv:
            continue
        try:
            pv_syls = segment_pinyin(pv)
        except Exception:
            pv_syls = []
        if not pv_syls:
            continue
        for w in DEC.decode(pv_syls, topk=20 if pv == pinyin else 10):
            if w not in mseen:
                merged.append(w)
                mseen.add(w)
    beam = merged
    seen = set(beam)
    pref = []  # 简拼变体词:输入含声母缩写 = 意图明确,前插进重排池(否则池 [:10] 取不到)
    # zh/ch/sh 双重歧义:贪心切分把 "sh" 当 she/shen 的声母;但 "sh" 也是
    # shehui(s+h) 的双声母简拼 → 补充全声母切分变体(beam + 声母索引池)
    if 2 <= len(pinyin) <= 6 and all(ch in "bpmfdtnlgkhjqxrzcsyw" for ch in pinyin):
        syls_alt = list(pinyin)
        if syls_alt != syls:
            for w in DEC.initial_words(syls_alt, 8):
                if w not in seen:
                    pref.append(w)
                    seen.add(w)
    # 变体 C:sh(en)+me 类混合缩写(shme→什么),混合段校验:
    # zh/ch/sh 段前缀匹配、完整音节段全等(说明 shuo+ming 被剔除)
    if 3 <= len(pinyin) <= 8:
        alt2 = _sh_variant(pinyin)
        if len(alt2) <= 4 and alt2 != syls:
            for w in DEC.words_for_segments(alt2, 8):
                if w not in seen:
                    pref.append(w)
                    seen.add(w)
    baseline = pref[:6] + [w for w in beam if w not in pref[:6]]
    if any(len(s) == 1 for s in syls) and len(syls) <= 4:
        for w in DEC.initial_words(syls, 24):
            if w not in seen:
                baseline.append(w)
                seen.add(w)
    if not baseline and syls:
        # 兜底(用户反馈:存在无候选输出情况):beam/变体全空时按声母序列取词,
        # 仍空则放开长度限制取声母词,保证任何输入都有候选
        for w in DEC.initial_words(syls, 24):
            if w not in seen:
                baseline.append(w)
                seen.add(w)
        if not baseline and len(syls) > 1:
            for w in DEC.initial_words(syls[:1], 20):
                if w not in seen:
                    baseline.append(w)
                    seen.add(w)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    # 单字逐选(用户反馈:偏僻词候选里没有,允许按音节逐字上屏,选两次构成词):
    # 查首音节单字(含 u/v 变体);整词最大词频低于阈值判定生僻 → 单字前置,
    # 否则附在词候选尾部(翻页可达)。Lua 收到注释"单"的候选只覆盖首音节,
    # 选中后剩余拼音继续组字(截→ping→屏 = 截屏)
    _LAST_SGL["syl"] = syls[0] if syls else ""
    _LAST_SGL["chars"] = []
    _LAST_SGL["front"] = False
    if len(syls) >= 2:
        fs_set = {syls[0]}
        if "v" in syls[0]:
            fs_set.add(syls[0].replace("v", "u"))
        m = re.fullmatch(r"([nl])u", syls[0])
        if m:
            fs_set.add(m.group(1) + "v")
        pool = {}
        for fs in fs_set:
            entries = list(DEC.by_key.get((fs, 1), [])) + list(DEC.singles.get(fs, []))
            for w, fr in entries:
                if len(w) == 1 and w not in baseline and fr > pool.get(w, 0):
                    pool[w] = fr
        sgl = [w for w, _ in sorted(pool.items(), key=lambda x: (-x[1], x[0]))][:16]
        if sgl:
            full_fr = DEC.by_key.get(("".join(syls), len(syls)), [])
            best_fr = max((fr for _, fr in full_fr), default=0)
            _LAST_SGL["chars"] = sgl
            _LAST_SGL["front"] = best_fr < RARE_WORD_FR
    IME_LOG.append({"ts": round(time.time(), 1), "p": pinyin,
                    "n": len(baseline), "ms": ms})
    return baseline, ms


def _ime_stage_rerank(baseline, ctrl_text: str = "", lock_timeout: float = None):
    """阶段2:LLM 上下文重排。上下文 = 外部注入 或 焦点控件光标前文本(用户反馈:
    不使用上屏回流,避免错误输入污染)。排序策略:第一页(5 个)AI 排序是关键,
    翻页内容用基线(词频)顺序,不做 AI 计算。
    lock_timeout:等待 GPU 锁的超时(秒);拿不到锁返回 ok=False,调用方走异步路径。
    返回 (结果, 纯计算耗时, 实际使用的前文, 是否完成)"""
    context = IME["override"] or ctrl_text
    IME["last_ctx"] = context
    if lock_timeout is None:
        got = _ENGINE_LOCK.acquire()
    else:
        got = _ENGINE_LOCK.acquire(timeout=lock_timeout)
    if not got:
        return None, 0.0, context, False
    try:
        t0 = time.perf_counter()
        final = list(baseline)[:20]
        sort_ai = bool(IME_CFG.get("sort_ai", 1))
        sort_freq = bool(IME_CFG.get("sort_freq", 1))
        _LAST_SORT["moves"] = ""
        if baseline and context and sort_ai:
            # 排序自由组合(用户配置):AI+频率=AI 选第一页 5 个+词频序补齐(默认);
            # 只勾 AI=全池按 AI 分数序;只勾频率/都不勾=词频基线序,不调 LLM
            pool = baseline[:(10 if sort_freq else 20)]
            scores = RR.score_batch(context, pool)
            ranked = [c for _, c in sorted(zip(scores, pool), key=lambda x: -x[0])]
            if sort_freq:
                ai = ranked[:5]
                final = (ai + [c for c in baseline if c not in ai])[:20]
            else:
                final = ranked[:20]
            # 对比:AI 相对词频序移动了哪些候选(↑提前/↓推后,含移动位数)
            _LAST_SORT["freq"] = list(baseline)[:20]
            _LAST_SORT["final"] = list(final)
            fpos = {c: i for i, c in enumerate(final)}
            mv = []
            for i, c in enumerate(_LAST_SORT["freq"]):
                if c in fpos and fpos[c] != i:
                    d = fpos[c] - i
                    mv.append(f"{c}{'↑' if d < 0 else '↓'}{abs(d)}")
            _LAST_SORT["moves"] = "、".join(mv[:8])
        else:
            _LAST_SORT["freq"] = final
            _LAST_SORT["final"] = final
            _LAST_SORT["moves"] = ""
        ms = round((time.perf_counter() - t0) * 1000, 1)
        return final, ms, context, True
    finally:
        _ENGINE_LOCK.release()


def _ime_lines(cands, ai_n: int = 5, sgl=None, sgl_front: bool = False):
    """组合 词候选 + 首音节单字候选,生成 (text, 注释) 列表。
    单字恒标"单"(Lua 据此只覆盖首音节,实现逐字上屏);词候选按 ai_n
    标 AI·n / 频·n(n = 词在词候选中的序位)。sgl_front=True 时单字排在最前。"""
    combined = ([(c, True) for c in (sgl or [])] + [(w, False) for w in cands]) if sgl_front \
        else ([(w, False) for w in cands] + [(c, True) for c in (sgl or [])])
    out, ai_left, ai_pos, fr_pos = [], ai_n, 0, 0
    for t, is_sgl in combined:
        if is_sgl:
            out.append((t, "单"))
        elif ai_left > 0:
            ai_pos += 1
            out.append((t, f"AI·{ai_pos}"))
            ai_left -= 1
        else:
            fr_pos += 1
            out.append((t, f"频·{fr_pos}"))
    return out


def _write_bridge_resp(req: str, stage: str, ms: float, cands, xctx: str = "", ai_n: int = 5,
                       moves: str = "", sgl=None, sgl_front: bool = False, syl_first: str = ""):
    """原子写桥响应;p/MS/S 三行头 + 可选 X=实际使用前文 + Y=首音节 + C=候选行
    (单字候选注释"单",Lua 据此只覆盖首音节实现逐字上屏) + M= AI 排序相对词频
    序的位置调整(Lua 只按前缀解析 C=/X=/Y=/MS=/S=,未知行安全忽略)。
    base 阶段 ai_n=0(纯词频,注释 频·n)且带 X= 当前上下文(注释标 AI计算中)。
    Lua 轮询是密集自旋,os.replace 会撞上对方打开读(Windows 句柄互斥)——
    重试 ~50ms,成功则缓存到 _LAST_RESP(同键重复请求时立即重写)。"""
    global _LAST_RESP
    tmp = RESP_F + ".tmp"
    data = f"p={req}\nMS={ms}\nS={stage}\n"
    if xctx:
        data += f"X={xctx}\n"
    if syl_first:
        data += f"Y={syl_first}\n"
    if moves:
        data += f"M={moves}\n"
    for t, n in _ime_lines(cands, ai_n, sgl=sgl, sgl_front=sgl_front):
        data += f"C={t}\t{n}\n"
    for _ in range(10):
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(data)
            os.replace(tmp, RESP_F)
            _LAST_RESP = {"p": req, "stage": stage, "ms": ms,
                          "cands": list(cands), "xctx": xctx, "ai_n": ai_n,
                          "moves": moves, "sgl": list(sgl or []),
                          "sgl_front": sgl_front, "syl": syl_first}
            return True
        except OSError:
            time.sleep(0.005)
    return False


@app.get("/api/ime/translate")
def ime_translate(p: str):
    """Lua Translator 兼容通道(同步两阶段):返回纯文本候选行,含 X=使用前文,末行 MS"""
    if not p.strip():
        return PlainTextResponse("MS\t0")
    baseline, ms1 = _ime_stage_decode(p)
    sgl, sgl_front, syl0 = _LAST_SGL["chars"], _LAST_SGL["front"], _LAST_SGL["syl"]
    final, ms2, ctx_used, _ok = _ime_stage_rerank(baseline, CUR_CTRL.get("text", ""))
    ms = round(ms1 + ms2, 1)
    IME["last_ms"] = ms
    out = [f"{t}\t{n}" for t, n in _ime_lines(
        final, (5 if IME_CFG.get("sort_freq", 1) else 20)
        if (ctx_used and IME_CFG.get("sort_ai", 1)) else 0,
        sgl=sgl, sgl_front=sgl_front)]
    xtag = _ctx_tag(ctx_used, CUR_CTRL.get("src", ""))
    if xtag:
        out.append(f"X={xtag}")
    if syl0:
        out.append(f"Y={syl0}")
    if _LAST_SORT.get("moves"):
        out.append(f"M={_LAST_SORT['moves']}")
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
    """诊断:焦点控件读取 + 最近请求日志(定位"无候选"情况)"""
    return {"ctrl": CUR_CTRL, "cfg": IME_CFG, "log": list(IME_LOG)[-20:],
            "last_ms": IME.get("last_ms"), "last_rerank_ms": _last_rerank_ms,
            "hotkey": _HK_STATE, "sort": _LAST_SORT}


@app.get("/api/ime/config")
def ime_config_get():
    return IME_CFG


class ConfigReq(BaseModel):
    ctx_priority: str = "auto"
    sort_ai: int = 1
    sort_freq: int = 1
    ocr_auto: int = 0
    ocr_overlay: int = 1
    ocr_w: int = 800
    ocr_h: int = 300


@app.post("/api/ime/config")
def ime_config(req: ConfigReq):
    """设置并持久化到 demo/config.json,重启保持:
    ctx_priority=auto|ocr_first|ocr;sort_ai/sort_freq=1/0(排序自由组合);
    ocr_auto=1/0(自动截屏识别,默认0仅手动);ocr_overlay=1/0(区域红框);ocr_w/ocr_h=截取区域宽高"""
    ok = False
    if req.ctx_priority in ("auto", "ocr_first", "ocr"):
        IME_CFG["ctx_priority"] = req.ctx_priority
        ok = True
    IME_CFG["sort_ai"] = 1 if req.sort_ai else 0
    IME_CFG["sort_freq"] = 1 if req.sort_freq else 0
    IME_CFG["ocr_auto"] = 1 if req.ocr_auto else 0
    IME_CFG["ocr_overlay"] = 1 if req.ocr_overlay else 0
    IME_CFG["ocr_w"] = max(200, min(2000, int(req.ocr_w)))
    IME_CFG["ocr_h"] = max(100, min(1200, int(req.ocr_h)))
    if ok:
        _save_cfg()
        IME["ver"] += 1
    return IME_CFG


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


def _ctx_tag(ctx_used, src=""):
    """X 行加来源标签([UIA]/[OCR]/[WM]/[注入]),让用户知道前文出处"""
    if ctx_used and IME["override"]:
        return "[注入]" + ctx_used[-30:]
    if ctx_used and src:
        return f"[{src}]" + ctx_used[-30:]
    return ctx_used


def _ime_bridge_worker():
    last_key = None
    commit_off = 0
    global _last_req_ts, _latest_key, _last_rerank_ms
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
            # 候选计算(请求/控件上下文/注入变化才算,只算最新)
            # 同步优先:GPU 锁空闲时直接算完 final 一次写(典型 ~30ms,Lua 单轮拿到,
            # 从根上消除"AI计算中"卡住);锁忙(预热/上一请求占 GPU)才退回两阶段异步
            if os.path.exists(REQ_F):
                with open(REQ_F, "r", encoding="utf-8", errors="ignore") as f:
                    req = f.read().strip()
                key = f"{req}|{IME['ver']}|{CTX_VER}|{IME['override'] or ''}"
                if req and key == last_key and _LAST_RESP.get("p") == req:
                    # 同键重复请求(用户删字重打/Rime 重发):看门狗跳过重算,
                    # 但必须立即重写缓存响应——否则 response 里是别的输入的旧
                    # 响应,Lua 匹配不到自己的 p,等满窗口超时 → 无候选空窗
                    _write_bridge_resp(req, _LAST_RESP["stage"], _LAST_RESP["ms"],
                                       _LAST_RESP["cands"], _LAST_RESP["xctx"],
                                       _LAST_RESP["ai_n"], _LAST_RESP.get("moves", ""),
                                       _LAST_RESP.get("sgl"), _LAST_RESP.get("sgl_front", False),
                                       _LAST_RESP.get("syl", ""))
                elif req and key != last_key:
                    baseline, ms1 = _ime_stage_decode(req)
                    ctrl_text = CUR_CTRL.get("text", "")
                    ctrl_src = CUR_CTRL.get("src", "")
                    _last_req_ts = time.time()
                    last_key = key
                    _latest_key = key
                    final = None
                    if _last_rerank_ms <= 120:
                        # 只等 20ms:拿不到锁立即写 base(看门狗线程不被阻塞——
                        # 之前等锁 0.25s 期间新请求排队,Lua 300ms 窗口内什么
                        # 都拿不到,即"不出候选字";base 2ms 必达,永不空窗)
                        final, ms2, ctx_used, ok = _ime_stage_rerank(
                            baseline, ctrl_text, lock_timeout=0.02)
                        if ok:
                            _last_rerank_ms = ms2
                            ms = round(ms1 + ms2, 1)
                            _write_bridge_resp(req, "final", ms, final,
                                               _ctx_tag(ctx_used, ctrl_src),
                                               ai_n=(5 if IME_CFG.get("sort_freq", 1) else 20)
                                               if (ctx_used and IME_CFG.get("sort_ai", 1)) else 0,
                                               moves=_LAST_SORT.get("moves", ""),
                                               sgl=_LAST_SGL["chars"], sgl_front=_LAST_SGL["front"],
                                               syl_first=_LAST_SGL["syl"])
                            IME["last_ms"] = ms
                    if final is None:
                        # 慢路径(锁忙/上次重排 >120ms):基线立即写,LLM 后台算完替换
                        bx = _ctx_tag(ctrl_text, ctrl_src) or (
                            "[OCR截屏中…]" if CUR_CTRL.get("ocr_busy") else "")
                        _write_bridge_resp(req, "base", ms1, baseline[:20],
                                           bx, ai_n=0,
                                           sgl=_LAST_SGL["chars"], sgl_front=_LAST_SGL["front"],
                                           syl_first=_LAST_SGL["syl"])

                        def _finalize(req=req, baseline=baseline, ms1=ms1,
                                      ctrl_text=ctrl_text, ctrl_src=ctrl_src, key=key,
                                      sgl=_LAST_SGL["chars"], sgl_front=_LAST_SGL["front"],
                                      syl_first=_LAST_SGL["syl"]):
                            # 连打时跳过积压请求,只算最新——保证最后一键的 final
                            # 及时算完(用户停止输入时,首选一定是 AI 排序结果)
                            if key != _latest_key:
                                return
                            try:
                                f2, ms2, ctx_used, ok = _ime_stage_rerank(baseline, ctrl_text)
                                if ok:
                                    _last_rerank_ms = min(ms2, 150)
                                    ms = round(ms1 + ms2, 1)
                                    _write_bridge_resp(req, "final", ms, f2,
                                                       _ctx_tag(ctx_used, ctrl_src),
                                                       ai_n=(5 if IME_CFG.get("sort_freq", 1) else 20)
                                                       if (ctx_used and IME_CFG.get("sort_ai", 1)) else 0,
                                                       moves=_LAST_SORT.get("moves", ""),
                                                       sgl=sgl, sgl_front=sgl_front,
                                                       syl_first=syl_first)
                                    IME["last_ms"] = ms
                            except Exception:
                                pass

                        threading.Thread(target=_finalize, daemon=True).start()
        except Exception:
            pass
        time.sleep(0.015)


def _hud_worker():
    """OCR 状态浮窗(置顶小窗):实时显示截屏/识别状态与最近识别内容。
    tkinter 在后台线程运行,崩溃不影响引擎主链路。"""
    try:
        import tkinter as tk
        root = tk.Tk()
        root.title("AI 输入法 · OCR 监控")
        root.attributes("-topmost", True)
        root.geometry("460x170+40+40")
        root.configure(bg="#1e1e1e")
        st = tk.Label(root, text="待机", fg="#7ee787", bg="#1e1e1e",
                      font=("Consolas", 11), anchor="w")
        st.pack(fill="x", padx=10, pady=(8, 2))
        tx = tk.Label(root, text="", fg="#c9d1d9", bg="#1e1e1e", wraplength=440,
                      justify="left", anchor="nw", font=("Microsoft YaHei", 10))

        def open_settings():
            """桌面设置窗(用户反馈:设置不应依赖 demo 网页)——保存即持久化"""
            sw = tk.Toplevel(root)
            sw.title("AI 输入法设置")
            sw.attributes("-topmost", True)
            sw.geometry("360x330+60+230")
            sw.configure(bg="#1e1e1e")
            tk.Label(sw, text="上下文优先级", fg="#c9d1d9", bg="#1e1e1e").pack(anchor="w", padx=12, pady=(8, 0))
            prio = tk.StringVar(value=IME_CFG.get("ctx_priority", "auto"))
            tk.OptionMenu(sw, prio, "auto", "ocr_first", "ocr").pack(fill="x", padx=12)
            tk.Label(sw, text="候选排序(可自由组合)", fg="#c9d1d9", bg="#1e1e1e").pack(anchor="w", padx=12, pady=(6, 0))
            sav = tk.BooleanVar(value=bool(IME_CFG.get("sort_ai", 1)))
            tk.Checkbutton(sw, text="AI 上下文排序(LLM)", variable=sav,
                           fg="#c9d1d9", bg="#1e1e1e", selectcolor="#333").pack(anchor="w", padx=12)
            sfv = tk.BooleanVar(value=bool(IME_CFG.get("sort_freq", 1)))
            tk.Checkbutton(sw, text="词频排序", variable=sfv,
                           fg="#c9d1d9", bg="#1e1e1e", selectcolor="#333").pack(anchor="w", padx=12)
            auv = tk.BooleanVar(value=bool(IME_CFG.get("ocr_auto", 0)))
            tk.Checkbutton(sw, text="自动识别屏幕上下文(关闭=仅手动 Win+`)",
                           variable=auv, fg="#c9d1d9", bg="#1e1e1e",
                           selectcolor="#333").pack(anchor="w", padx=12)
            ovv = tk.BooleanVar(value=bool(IME_CFG.get("ocr_overlay", 1)))
            tk.Checkbutton(sw, text="OCR 截取区域画框预览", variable=ovv,
                           fg="#c9d1d9", bg="#1e1e1e", selectcolor="#333").pack(anchor="w", padx=12)
            frm = tk.Frame(sw, bg="#1e1e1e")
            frm.pack(fill="x", padx=12)
            tk.Label(frm, text="宽", fg="#c9d1d9", bg="#1e1e1e").pack(side="left")
            wv = tk.StringVar(value=str(IME_CFG.get("ocr_w", 800)))
            tk.Spinbox(frm, from_=200, to=2000, increment=50, textvariable=wv,
                       width=6).pack(side="left", padx=(2, 10))
            tk.Label(frm, text="高", fg="#c9d1d9", bg="#1e1e1e").pack(side="left")
            hv = tk.StringVar(value=str(IME_CFG.get("ocr_h", 300)))
            tk.Spinbox(frm, from_=100, to=1200, increment=50, textvariable=hv,
                       width=6).pack(side="left", padx=2)

            def save():
                IME_CFG["ctx_priority"] = prio.get()
                IME_CFG["sort_ai"] = 1 if sav.get() else 0
                IME_CFG["sort_freq"] = 1 if sfv.get() else 0
                IME_CFG["ocr_auto"] = 1 if auv.get() else 0
                IME_CFG["ocr_overlay"] = 1 if ovv.get() else 0
                IME_CFG["ocr_w"] = max(200, min(2000, int(wv.get() or 800)))
                IME_CFG["ocr_h"] = max(100, min(1200, int(hv.get() or 300)))
                _save_cfg()
                IME["ver"] += 1
                st.config(text="✓ 已保存并持久化", fg="#7ee787")
                sw.destroy()
            tk.Button(sw, text="保存(持久化)", command=save).pack(pady=10)

        # ⚙ 按钮先占底部,OCR 文本标签后扩展——此前按钮排在扩展控件之后,
        # 窗口小时被挤出可视区(用户反馈"设置按钮不见了")
        tk.Button(root, text="⚙ 设置", command=open_settings,
                  bg="#333", fg="#c9d1d9", relief="flat").pack(
            side="bottom", anchor="e", padx=10, pady=(0, 8))
        tx.pack(fill="both", expand=True, padx=10, pady=(0, 8))

        # OCR 截取区域红框预览(空心矩形,白色作透明色,点击穿透由 overrideredirect 保证)
        ov = tk.Toplevel(root)
        ov.overrideredirect(True)
        ov.attributes("-topmost", True)
        ov.attributes("-transparentcolor", "white")
        ovc = tk.Canvas(ov, bg="white", highlightthickness=0)
        ovc.pack(fill="both", expand=True)
        ovr = None

        def tick():
            nonlocal ovr
            s = OCR_HUD.get("state", "")
            t = OCR_HUD.get("text", "")
            st.config(text=s, fg=("#f0883e" if "中" in s else "#7ee787"))
            tx.config(text=t or "(暂无识别内容)")
            reg = OCR_HUD.get("region")
            if IME_CFG.get("ocr_overlay") and reg:
                x, y, w, h = reg
                try:
                    ov.geometry(f"{w}x{h}+{x}+{y}")
                    if ovr is None:
                        ovr = ovc.create_rectangle(1, 1, w - 2, h - 2,
                                                   outline="#ff3b30", width=3)
                    else:
                        ovc.coords(ovr, 1, 1, w - 2, h - 2)
                    ov.deiconify()
                    ovc.update_idletasks()
                except tk.TclError:
                    pass
            else:
                try:
                    ov.withdraw()
                except tk.TclError:
                    pass
            try:
                root.after(300, tick)
            except tk.TclError:
                pass
        tick()
        root.mainloop()
    except Exception as e:
        print("[hud] 浮窗退出:", e, flush=True)


class _KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [("vkCode", wintypes.DWORD), ("scanCode", wintypes.DWORD),
                ("flags", wintypes.DWORD), ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_void_p)]


_LLPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_int, wintypes.WPARAM,
                             ctypes.POINTER(_KBDLLHOOKSTRUCT))

_HK_STATE = {"win_bt": "初始化中", "ctrl_alt_o": "初始化中"}  # 热键状态(/api/ime/debug 可查)
_HK_PROC = None  # 钩子回调引用(防 GC 回收)
_hk_win_evt = threading.Event()
_hk_last_ts = 0.0
_hk_pending_ts = 0.0  # Win+` 触发时刻(2s 内的 Win 弹起做放行+干扰处理,防开始菜单)


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_void_p)]


class _INPUT(ctypes.Structure):
    class _U(ctypes.Union):
        _fields_ = [("ki", _KEYBDINPUT)]

    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _U)]


_user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]


def _inject_dummy_key():
    """注入一次无害的 Ctrl 按下/抬起:打断'单独按了 Win'的判定,Win 弹起后
    不会弹开始菜单;真实 Win 弹起随后正常放行(修复 Win 卡在 down)。"""
    inp = (_INPUT * 2)()
    inp[0].type = 1  # INPUT_KEYBOARD
    inp[0].ki.wVk = 0xA2  # VK_LCONTROL
    inp[1].type = 1
    inp[1].ki.wVk = 0xA2
    inp[1].ki.dwFlags = 2  # KEYEVENTF_KEYUP
    _user32.SendInput(2, inp, ctypes.sizeof(_INPUT))


def _ll_keyboard_proc(nCode, wParam, lParam):
    """WH_KEYBOARD_LL 回调:Win+`(VK_OEM_3 且 Win 按住)→ 置事件并吃掉 ` 按下;
    Win 弹起放行(键盘状态恢复,修复 Win 卡 down),放行前注入干扰键防开始菜单。
    钩子回调必须秒回,实际截屏由 _hotkey_win_worker 执行。"""
    try:
        if nCode == 0:
            kb = lParam.contents
            if kb.flags & 0x10:  # LLKHF_INJECTED:自己注入的事件直接放行
                return _user32.CallNextHookEx(None, nCode, wParam, lParam)
            if wParam in (0x0100, 0x0104) and kb.vkCode == 0xC0:  # KEYDOWN + `
                if (_user32.GetAsyncKeyState(0x5B) & 0x8000) or \
                        (_user32.GetAsyncKeyState(0x5C) & 0x8000):
                    global _hk_pending_ts
                    _hk_pending_ts = time.time()
                    _hk_win_evt.set()
                    return 1  # 吃掉:不让 Windows Terminal Quake 等后续钩子抢走
            if wParam == 0x0101 and kb.vkCode in (0x5B, 0x5C) and \
                    time.time() - _hk_pending_ts < 2:
                _hk_pending_ts = 0.0
                _inject_dummy_key()
                return 0  # 放行 Win 弹起(不卡键);干扰键已注入,不会弹开始菜单
    except Exception:
        pass
    return _user32.CallNextHookEx(None, nCode, wParam, lParam)


def _hotkey_refresh():
    """热键动作:只截当前前台进程窗口(整窗 PrintWindow → OCR → 行过滤)"""
    global CTX_VER
    hwnd = _user32.GetForegroundWindow()
    OCR_HUD["state"] = "热键截屏中…(前台窗口)"
    try:
        text = _ocr_window_top(hwnd, full=True)
        if text:
            CUR_CTRL["text"] = text[-CTX_TAIL:]
            CUR_CTRL["src"] = "OCR"
            CTX_VER += 1
            OCR_HUD["state"] = "热键刷新完成"
            OCR_HUD["text"] = text
        else:
            OCR_HUD["state"] = "热键刷新完成(无文字)"
    except Exception as e:
        OCR_HUD["state"] = f"热键刷新失败: {str(e)[:40]}"


def _hotkey_win_worker():
    """Win+` 执行线程:钩子回调只置事件,这里防抖(按住不放的自动重复)后截屏"""
    global _hk_last_ts
    while True:
        _hk_win_evt.wait()
        _hk_win_evt.clear()
        if time.time() - _hk_last_ts < 0.5:
            continue
        _hk_last_ts = time.time()
        _hotkey_refresh()


def _hotkey_worker():
    """全局热键线程。Win+` 改用低级键盘钩子:RegisterHotKey 会被先安装的
    LL 钩子抢先吃掉(如 Windows Terminal Quake 模式占用 Win+`),表现正是
    "注册成功却永不触发";LL 钩子后装先收,可拦截按键。钩子装不上才退回
    RegisterHotKey。Ctrl+Alt+O 无已知冲突,仍用 RegisterHotKey。
    热键动作:只截当前前台进程窗口(全屏截图任务栏/无关窗口太杂)。"""
    import ctypes as _c
    global _HK_PROC
    _HK_PROC = _LLPROC(_ll_keyboard_proc)
    hook = _user32.SetWindowsHookExW(13, _HK_PROC, None, 0)  # WH_KEYBOARD_LL
    if hook:
        _HK_STATE["win_bt"] = "键盘钩子生效"
    else:
        ok1 = _user32.RegisterHotKey(None, 1, 0x0004, 0xC0)  # MOD_WIN + VK_OEM_3
        _HK_STATE["win_bt"] = "RegisterHotKey" + ("生效" if ok1 else "注册失败(被占用)")
    ok2 = _user32.RegisterHotKey(None, 2, 0x0002 | 0x0001, 0x4F)  # Ctrl+Alt+O
    _HK_STATE["ctrl_alt_o"] = "注册成功" if ok2 else "注册失败(被占用)"
    print("[hotkey]", _HK_STATE, flush=True)
    msg = wintypes.MSG()
    # LL 钩子回调与热键消息都依赖本线程的消息泵
    while _user32.GetMessageW(_c.byref(msg), None, 0, 0) > 0:
        if msg.message == 0x0312:  # WM_HOTKEY
            if (msg.wParam == 1 and not hook) or msg.wParam == 2:
                _hotkey_refresh()
        _user32.TranslateMessage(_c.byref(msg))
        _user32.DispatchMessageW(_c.byref(msg))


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
    _load_cfg()
    threading.Thread(target=_uia_worker, daemon=True).start()
    threading.Thread(target=_ime_bridge_worker, daemon=True).start()
    threading.Thread(target=_warmup, daemon=True).start()
    threading.Thread(target=_hud_worker, daemon=True).start()
    threading.Thread(target=_hotkey_worker, daemon=True).start()
    threading.Thread(target=_hotkey_win_worker, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
