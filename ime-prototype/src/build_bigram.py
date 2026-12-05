# -*- coding: utf-8 -*-
"""构建句内 bigram 词对统计:从中文维基百科流式抽取文本,jieba 分词后统计词对共现。

输出 data/bigram.json:
  {"bigrams": [[w1, w2, count], ...], "uni_left": {w: n}, "uni_right": {w: n}}
仅保留 count >= MIN_PAIR 的词对;左右邻计数用于解码端 PMI 共现加分。
"""
import collections
import json
import os
import re
import sys
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import jieba
from datasets import load_dataset

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(BASE, "data", "bigram.json")

TEXT_BUDGET = 150 * 1024 * 1024  # 收集中文文本总字数上限
MIN_PAIR = 4                     # 词对最少共现次数
MIN_SEG = 20                     # 连续汉字段最少长度
REPORT_EVERY = 2000              # 每处理 N 篇文章汇报一次进度


def main():
    print("流式加载 wikimedia/wikipedia 20231101.zh ...")
    ds = load_dataset("wikimedia/wikipedia", "20231101.zh", split="train", streaming=True)

    uni_left = collections.Counter()   # 左邻词计数
    uni_right = collections.Counter()  # 右邻词计数
    bi = collections.Counter()    # 词对计数
    hanzi_run = re.compile(r"[\u4e00-\u9fff]{%d,}" % MIN_SEG)
    is_cjk_word = lambda w: all("\u4e00" <= c <= "\u9fff" for c in w)

    total_chars = 0
    n_articles = 0
    t0 = time.time()
    for art in ds:
        text = art["text"]
        runs = hanzi_run.findall(text)
        if not runs:
            continue
        for seg in runs:
            words = [w for w in jieba.cut(seg) if w and is_cjk_word(w)]
            if not words:
                continue
            uni_left.update(words[:-1])
            uni_right.update(words[1:])
            bi.update(zip(words, words[1:]))
            total_chars += len(seg)
        n_articles += 1
        if n_articles % REPORT_EVERY == 0:
            rate = total_chars / max(1e-9, time.time() - t0) / 1000
            print(f"  已处理 {n_articles} 篇, {total_chars/1e6:.0f}M 字, "
                  f"词对类型 {len(bi)/1e6:.1f}M, 速率 {rate:.0f}k字/s", flush=True)
        if total_chars >= TEXT_BUDGET:
            print(f"达到文本预算 {TEXT_BUDGET/1e6:.0f}M 字,停止采集。")
            break

    print(f"共 {n_articles} 篇文章, {total_chars/1e6:.0f}M 字, 耗时 {time.time()-t0:.0f}s")

    kept = [(a, b, c) for (a, b), c in bi.items() if c >= MIN_PAIR]
    kept.sort(key=lambda x: -x[2])
    print(f"词对总数(>=1): {len(bi)}, 保留(>= {MIN_PAIR}): {len(kept)}")

    # 只保留与保留词对相关的词频,减小文件体积
    used_left = {a for a, _, _ in kept}
    used_right = {b for _, b, _ in kept}
    left_out = {w: c for w, c in uni_left.items() if w in used_left}
    right_out = {w: c for w, c in uni_right.items() if w in used_right}

    data = {"meta": {"source": "wikimedia/wikipedia 20231101.zh", "chars": total_chars,
                     "articles": n_articles, "min_pair": MIN_PAIR},
            "bigrams": kept,
            "uni_left": left_out,
            "uni_right": right_out}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    print(f"saved to {OUT} ({os.path.getsize(OUT)/1e6:.0f} MB)")


if __name__ == "__main__":
    sys.exit(main())
