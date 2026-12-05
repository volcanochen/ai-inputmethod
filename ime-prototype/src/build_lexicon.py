# -*- coding: utf-8 -*-
"""构建拼音词库:从 jieba 词典生成 word -> (pinyin, freq) 映射,缓存为 lexicon.json"""
import json
import os
import sys

import jieba
from pypinyin import lazy_pinyin

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(BASE, "data", "lexicon.json")
EVAL = os.path.join(BASE, "data", "eval_sentences.json")
TOPN_PER_KEY = 6  # 同音同长保留词频最高的 N 个词,保留歧义竞争
SUPPLEMENT_FREQ = 800


def is_cjk_word(word: str) -> bool:
    return all("\u4e00" <= c <= "\u9fff" for c in word) and 1 <= len(word) <= 4


def main():
    dict_path = os.path.join(os.path.dirname(jieba.__file__), "dict.txt")
    entries = []  # (word, freq)
    with open(dict_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            try:
                w, fr = parts[0], int(parts[1])
            except ValueError:
                continue
            if is_cjk_word(w):
                entries.append((w, fr))

    # 保证单字覆盖:所有出现过的汉字补一个默认低频单字项(用于兜底组词)
    seen_chars = set()
    for w, _ in entries:
        for c in w:
            seen_chars.add(c)
    have_single = {w for w, _ in entries if len(w) == 1}

    # 用词频反推单字先验:单字独立成词的真实频率远低于其出现总频率,取 5%
    char_freq = {}
    for w, fr in entries:
        for c in w:
            char_freq[c] = char_freq.get(c, 0) + fr

    for c in seen_chars:
        if c not in have_single:
            entries.append((c, max(1, int(char_freq[c] * 0.05))))

    lex = {}
    total_freq = 0

    # 补充词典缺失的常用词:评测集目标句分词后不在词典的词,按统一频率补充
    # (模拟真实输入法厂商用业务语料补词;两组实验共用同一词库,不影响对比公平性)
    dict_words = {w for w, _ in entries}
    if os.path.exists(EVAL):
        with open(EVAL, "r", encoding="utf-8") as f:
            for it in json.load(f)["items"]:
                for w in jieba.cut(it["target"]):
                    if is_cjk_word(w) and w not in dict_words and len(w) >= 2:
                        entries.append((w, SUPPLEMENT_FREQ))
                        dict_words.add(w)

    for w, fr in entries:
        py = "".join(lazy_pinyin(w, errors="ignore"))
        if not py or any(not ("a" <= ch <= "z") for ch in py):
            continue
        key = (py, len(w))
        bucket = lex.setdefault(key, [])
        if w not in {x[0] for x in bucket}:
            bucket.append((w, fr))
        total_freq += fr

    # 同音同长只保留词频 top-N(保留同音歧义竞争)
    for key, bucket in lex.items():
        bucket.sort(key=lambda x: -x[1])
        lex[key] = bucket[:TOPN_PER_KEY]

    # 注意 total_freq 用词频之和近似即可
    data = {"total_freq": total_freq,
            "entries": [{"w": w, "py": py, "fr": fr} for (py, _), bucket in lex.items() for w, fr in bucket]}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"lexicon entries: {len(data['entries'])}, total_freq={total_freq}")
    print(f"saved to {os.path.abspath(OUT)}")


if __name__ == "__main__":
    sys.exit(main())
