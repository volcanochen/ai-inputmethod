# -*- coding: utf-8 -*-
"""快速评测:仅解码器(不加载 LLM),输出 top1/top5/top10 召回。用于 M2 解码器单独对比。"""
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

from decoder import Decoder

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "eval_sentences.json")
PUNCT = re.compile(r"[^\u4e00-\u9fff]")


def main():
    topk = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    with open(DATA, "r", encoding="utf-8") as f:
        items = json.load(f)["items"]
    dec = Decoder()
    print(f"解码器就绪,评测 {len(items)} 条, topk={topk}")
    t0 = time.time()
    hit1 = hit5 = hit10 = 0
    ms_all = []
    for idx, it in enumerate(items):
        t1 = time.time()
        cands = dec.decode(it["target"], topk=topk)
        ms_all.append((time.time() - t1) * 1000)
        tgt = PUNCT.sub("", it["target"])
        if cands[:1] and cands[0] == tgt:
            hit1 += 1
        if any(c == tgt for c in cands[:5]):
            hit5 += 1
        if any(c == tgt for c in cands[:10]):
            hit10 += 1
        if (idx + 1) % 40 == 0:
            print(f"  进度 {idx+1}/{len(items)}")
    n = len(items)
    dt = time.time() - t0
    print("\n===== 解码器单测结果 =====")
    print(f"top1 {hit1}/{n} = {hit1/n:.1%}")
    print(f"top5 {hit5}/{n} = {hit5/n:.1%}")
    print(f"top10 {hit10}/{n} = {hit10/n:.1%} (召回)")
    print(f"平均解码延迟 {sum(ms_all)/n:.1f}ms/条, 总耗时 {dt:.1f}s")


if __name__ == "__main__":
    main()
