# -*- coding: utf-8 -*-
"""词格解码器:拼音音节序列 -> top-K 候选句。

M2:加入句内 bigram 词对统计(data/bigram.json,维基语料),解码状态从
"覆盖到第 i 个音节" 扩展为 "(第 i 个音节, 上一个词)",路径得分 = Σ unigram logP
+ λ · Σ PPMI(w_{i-1}, w_i)。PPMI 共现加分设计:词对未见贡献 0(纯 unigram 不受
扰动,可退化为 M1 行为),强共现给正加分,避免病态常数惩罚扭曲标定。
剪枝放宽为每位置全局 top-M + 每尾词 top-N。
"""
import json
import math
import os
from collections import defaultdict

from pypinyin import lazy_pinyin

LEX_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "lexicon.json")
BIGRAM_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "bigram.json")
MAX_SPAN = 4   # 词最长音节数
LAMBDA = 1.0   # bigram 共现加分权重
BEAM_NODE = 40   # 每个位置全局保留的状态数
BEAM_WORD = 5    # 每个位置每个尾词保留的状态数
PMI_CAP = 15.0   # 单词对加分上限(抑制低频偶然共现)
INITIAL_CAND_CAP = 30  # 简拼匹配路径每个区段返回的候选上限(按词频取)

# 标准拼音音节表(声母 x 韵母),用于词库拼音串的音节再切分
_VALID_SYLS = set()
for _ini in ['', 'b', 'p', 'm', 'f', 'd', 't', 'n', 'l', 'g', 'k', 'h', 'j', 'q', 'x',
             'zh', 'ch', 'sh', 'r', 'z', 'c', 's', 'y', 'w']:
    for _fin in ['a', 'o', 'e', 'i', 'u', 'v', 'ai', 'ei', 'ui', 'ao', 'ou', 'iu', 'ie', 've',
                 'er', 'an', 'en', 'in', 'un', 'vn', 'ang', 'eng', 'ing', 'ong',
                 'ia', 'iao', 'ian', 'iang', 'iong', 'ua', 'uo', 'uai', 'uan', 'uang',
                 'ue', 'un', 'ueng']:
        _VALID_SYLS.add(_ini + _fin)


def split_syllables(py: str):
    """把连续拼音串贪心切分回音节(最长匹配);切不出合法音节的字符单切。
    词库 py 是逐字拼音直接拼接,与逐字边界可能不一致(如 xian),由调用方校验音节数。"""
    out, i = [], 0
    while i < len(py):
        matched = None
        for ln in range(min(6, len(py) - i), 0, -1):
            piece = py[i:i + ln]
            if piece in _VALID_SYLS:
                matched = piece
                break
        if matched is None:
            matched = py[i]
        out.append(matched)
        i += len(matched)
    return out


class Decoder:
    def __init__(self):
        with open(LEX_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.total_freq = data["total_freq"]
        # py_key: 拼音序列 join + 长度 -> [(word, freq)]
        self.by_key = defaultdict(list)
        for e in data["entries"]:
            n = len(e["w"])
            if n <= MAX_SPAN:
                self.by_key[(e["py"], n)].append((e["w"], e["fr"]))
        self.logp_cache = {}

        # 简拼索引(M3.5):声母序列 + 音节数 -> [(word, freq, py)]
        # 查询段中单字母声母可与该声母任意韵母的音节匹配;全拼段要求精确匹配
        self.by_initial = defaultdict(list)
        for e in data["entries"]:
            n = len(e["w"])
            if n < 1 or n > MAX_SPAN:
                continue
            syls = split_syllables(e["py"])
            if len(syls) != n:  # 贪心切分与逐字边界不一致(如 xian),放弃声母索引
                continue
            self.by_initial[("".join(s[0] for s in syls), n)].append((e["w"], e["fr"], e["py"]))
        self.syl_cache = {}

        # 单字补充索引(词库逐字覆盖不足:词库里 jie 的单字只有接/街/皆/届/界/解,
        # 连"截"都没有,逐字上屏打不出"截屏"):用 pypinyin 给 GB2312 一级字
        # (3755 字,按拼音排序)生成 拼音→字 列表,词频按常数补底。仅供"单字
        # 逐选"候选使用,不进解码词格(避免大量低频字扰动 beam)
        self.singles = defaultdict(list)
        try:
            from pypinyin import pinyin, Style
            for code in range(0xB0A1, 0xD7F9 + 1):
                ch = bytes([code >> 8, code & 0xFF]).decode("gb2312", errors="ignore")
                if not ch:
                    continue
                # heteronym:多音字全读音注册(长=chang/zhang、行=hang/xing…
                # 词库只记默认读音,chang 打不出"长"就是这个原因)
                for r in pinyin(ch, heteronym=True, style=Style.NORMAL, errors="ignore"):
                    for py in r:
                        py = (py or "").strip()
                        if py and py.isascii() and (ch, 50) not in self.singles[py]:
                            self.singles[py].append((ch, 50))
        except Exception as e:
            print("[decoder] 单字补充索引失败:", e)

        # 句内 bigram(可选,bigram.json 不存在时退化为纯 unigram)
        self.bigram = {}
        self.uni_left = {}
        self.uni_right = {}
        self.bi_total = 0  # 词对 token 总数
        if os.path.exists(BIGRAM_PATH):
            with open(BIGRAM_PATH, "r", encoding="utf-8") as f:
                bg = json.load(f)
            self.bigram = {(a, b): c for a, b, c in bg["bigrams"]}
            self.uni_left = bg["uni_left"]
            self.uni_right = bg["uni_right"]
            self.bi_total = sum(self.uni_left.values())
            print(f"[decoder] bigram 词对 {len(self.bigram):,} 已加载")

    def word_logp(self, w: str, fr: int) -> float:
        key = (w, fr)
        if key not in self.logp_cache:
            self.logp_cache[key] = math.log(fr / self.total_freq)
        return self.logp_cache[key]

    def bigram_bonus(self, w1: str, w2: str) -> float:
        """PPMI(w1, w2) 加分:词对未见/左邻为句首时返回 0,不扰动 unigram 标定。"""
        c12 = self.bigram.get((w1, w2))
        if c12 is None:
            return 0.0
        c1 = self.uni_left.get(w1, 0)
        c2 = self.uni_right.get(w2, 0)
        if c1 == 0 or c2 == 0:
            return 0.0
        pmi = math.log(c12 * self.bi_total / (c1 * c2))
        return min(PMI_CAP, max(0.0, pmi))

    def candidates_at(self, syls, i, j):
        """i..j(不含) 音节段对应的所有词。
        段含单字母声母(简拼)时走声母索引:声母段匹配任意同声母音节,全拼段精确匹配。"""
        segs = syls[i:j]
        py = "".join(segs)
        n = j - i
        if all(len(s) > 1 for s in segs):
            return self.by_key.get((py, n), [])
        q_init = "".join(s[0] if len(s) > 1 else s for s in segs)
        out = []
        for w, fr, wpy in self.by_initial.get((q_init, n), []):
            wsyls = self.syl_cache.get(wpy)
            if wsyls is None:
                wsyls = self.syl_cache[wpy] = split_syllables(wpy)
            ok = True
            for seg, ws in zip(segs, wsyls):
                if len(seg) > 1 and seg != ws:
                    ok = False
                    break
            if ok:
                out.append((w, fr))
        out.sort(key=lambda x: -x[1])
        return out[:INITIAL_CAND_CAP]

    def initial_words(self, syls, limit=24):
        """简拼补充池:整段声母序列直接按词频取词(绕过 beam 的 unigram 偏置)。
        简拼歧义大,unigram 无法判别,交给上层 LLM 上下文重排(核心命题主场)。"""
        if not syls:
            return []
        q_init = "".join(s[0] if len(s) > 1 else s for s in syls)
        words = sorted(self.by_initial.get((q_init, len(syls)), []), key=lambda x: -x[1])
        return [w for w, _, _ in words[:limit]]

    def words_for_segments(self, segs, limit=20):
        """混合段查询:单字母段=声母(任意同声母音节);zh/ch/sh 段=声母组
        (前缀匹配:sh 可展开 she/shen/shang…);其余段=完整音节全等。
        用于 shme=["sh","me"]→什么(说明 shuo+ming 的第二音节 ming≠me 被剔除)。"""
        if not segs:
            return []
        q_init = "".join(s[0] if len(s) > 1 else s for s in segs)
        out = []
        for w, fr, wpy in self.by_initial.get((q_init, len(segs)), []):
            wsyls = self.syl_cache.get(wpy)
            if wsyls is None:
                wsyls = self.syl_cache[wpy] = split_syllables(wpy)
            if len(wsyls) != len(segs):
                continue
            ok = True
            for seg, ws in zip(segs, wsyls):
                if len(seg) == 1:
                    if ws[0] != seg:
                        ok = False
                        break
                elif seg in ("zh", "ch", "sh"):
                    if not ws.startswith(seg):
                        ok = False
                        break
                elif ws != seg:
                    ok = False
                    break
            if ok:
                out.append((w, fr))
        out.sort(key=lambda x: -x[1])
        return [w for w, _ in out[:limit]]

    def decode(self, text_or_syls, topk=10):
        """输入:中文目标句(自动转拼音)或音节列表;返回 topk 个候选句(得分降序,去重)"""
        if isinstance(text_or_syls, str):
            syls = lazy_pinyin(text_or_syls, errors="ignore")
        else:
            syls = list(text_or_syls)
        n = len(syls)
        if n == 0:
            return []
        # nodes[i]: {尾词: [(score, [words])]},覆盖前 i 个音节;
        # 长度为 j-i 的词扩展后落位到 nodes[j],展开前再对 nodes[i] 做全局剪枝
        nodes = [defaultdict(list) for _ in range(n + 1)]
        nodes[0] = {"": [(0.0, [])]}
        pruned = set()

        def ensure_pruned(i):
            if i in pruned:
                return
            flat = [(s, p) for lst in nodes[i].values() for s, p in lst]
            flat.sort(key=lambda x: -x[0])
            grouped = defaultdict(list)
            for s, p in flat[:BEAM_NODE]:
                grouped[p[-1] if p else ""].append((s, p))
            nodes[i] = grouped
            pruned.add(i)

        for i in range(n):
            ensure_pruned(i)
            if not nodes[i]:
                continue
            for last, states in nodes[i].items():
                states = sorted(states, key=lambda x: -x[0])[:BEAM_WORD]
                for j in range(i + 1, min(i + MAX_SPAN, n) + 1):
                    for w, fr in self.candidates_at(syls, i, j):
                        lp = self.word_logp(w, fr) + LAMBDA * self.bigram_bonus(last, w)
                        for score, path in states:
                            nodes[j][w].append((score + lp, path + [w]))
        # 最终:去重(同句保留最高分),排序
        ensure_pruned(n)
        finals = {}
        for s, p in (st for lst in nodes[n].values() for st in lst):
            s_str = "".join(p)
            if s_str not in finals or s > finals[s_str]:
                finals[s_str] = s
        ranked = sorted(finals.items(), key=lambda x: -x[1])
        return [s for s, _ in ranked[:topk]]

    def top1(self, text):
        c = self.decode(text, topk=1)
        return c[0] if c else ""
