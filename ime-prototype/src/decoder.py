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
        """i..j(不含) 音节段对应的所有词"""
        py = "".join(syls[i:j])
        return self.by_key.get((py, j - i), [])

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
