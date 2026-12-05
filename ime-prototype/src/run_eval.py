# -*- coding: utf-8 -*-
"""M1 评测主程序:基线(无上下文词频解码) vs 上下文重排(LLM)"""
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

from decoder import Decoder
from rerank import LLMReranker

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "eval_sentences.json")
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "eval_results.json")

TOPK_DECODE = 10
PUNCT = re.compile(r"[^\u4e00-\u9fff]")


def exact_match(a: str, b: str) -> bool:
    return PUNCT.sub("", a) == PUNCT.sub("", b)


def hits(cands, target, k):
    t = PUNCT.sub("", target)
    return any(exact_match(c, t) for c in cands[:k])


def main():
    with open(DATA, "r", encoding="utf-8") as f:
        items = json.load(f)["items"]
    print(f"评测样本: {len(items)} 条")

    dec = Decoder()
    print("词库加载完成,开始基线解码...")
    decode_start = time.time()
    for it in items:
        t0 = time.time()
        it["baseline_cands"] = dec.decode(it["target"], topk=TOPK_DECODE)
        it["decode_ms"] = (time.time() - t0) * 1000
    print(f"基线解码完成,耗时 {time.time() - decode_start:.1f}s,平均 {sum(i['decode_ms'] for i in items)/len(items):.1f}ms/条")

    print("加载本地 LLM (Qwen2.5-0.5B)...")
    t0 = time.time()
    rr = LLMReranker()
    print(f"模型加载完成({rr.device}),耗时 {time.time() - t0:.1f}s")

    rerank_ms_all = []
    for idx, it in enumerate(items):
        cands = it["baseline_cands"]
        if not cands:
            it["rerank_cands"] = []
            continue
        t0 = time.time()
        scores = rr.score_batch(it["context"], cands)
        it["rerank_ms"] = (time.time() - t0) * 1000
        rerank_ms_all.append(it["rerank_ms"])
        it["rerank_cands"] = [c for _, c in sorted(zip(scores, cands), key=lambda x: -x[0])]
        it["llm_scores"] = scores
        if (idx + 1) % 20 == 0:
            print(f"  重排进度: {idx + 1}/{len(items)}")

    # 汇总指标
    def metrics(key):
        top1 = sum(hits(it[key], it["target"], 1) for it in items)
        top5 = sum(hits(it[key], it["target"], 5) for it in items)
        return top1, top5

    b1, b5 = metrics("baseline_cands")
    r1, r5 = metrics("rerank_cands")
    n = len(items)
    print("\n===== 评测结果 =====")
    print(f"样本数: {n} (TOPK_DECODE={TOPK_DECODE})")
    print(f"基线(无上下文): top1 {b1}/{n} = {b1/n:.1%}, top5 {b5}/{n} = {b5/n:.1%}")
    print(f"上下文重排(LLM): top1 {r1}/{n} = {r1/n:.1%}, top5 {r5}/{n} = {r5/n:.1%}")
    print(f"重排延迟: 平均 {sum(rerank_ms_all)/len(rerank_ms_all):.1f}ms / 批")

    domains = {}
    for it in items:
        domains.setdefault(it["domain"], []).append(it)
    print("\n分领域 top1 命中(基线 -> 重排):")
    for d, its in sorted(domains.items()):
        m = len(its)
        bt = sum(hits(it["baseline_cands"], it["target"], 1) for it in its)
        rt = sum(hits(it["rerank_cands"], it["target"], 1) for it in its)
        print(f"  {d}: {bt}/{m} ({bt/m:.0%}) -> {rt}/{m} ({rt/m:.0%})")

    results = {
        "n": n,
        "baseline": {"top1": b1, "top5": b5},
        "rerank": {"top1": r1, "top5": r5},
        "rerank_avg_ms": sum(rerank_ms_all) / len(rerank_ms_all),
        "items": [
            {
                "domain": it["domain"],
                "context": it["context"],
                "target": it["target"],
                "baseline_cands": it["baseline_cands"],
                "rerank_cands": it["rerank_cands"],
                "baseline_hit1": hits(it["baseline_cands"], it["target"], 1),
                "rerank_hit1": hits(it["rerank_cands"], it["target"], 1),
                "flipped": hits(it["baseline_cands"], it["target"], 1) != hits(it["rerank_cands"], it["target"], 1),
            }
            for it in items
        ],
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print(f"\n详细结果已保存: {os.path.abspath(OUT)}")

    # 展示几个被重排修正的案例
    print("\n===== 典型案例(重排修正 top1)=====")
    shown = 0
    for it in results["items"]:
        if it["flipped"] and it["rerank_hit1"] and shown < 8:
            print(f"[{it['domain']}] 前文: {it['context']}")
            print(f"  目标: {PUNCT.sub('', it['target'])}")
            print(f"  基线top1: {it['baseline_cands'][0] if it['baseline_cands'] else '(空)'}")
            print(f"  重排top1: {it['rerank_cands'][0] if it['rerank_cands'] else '(空)'}")
            shown += 1


if __name__ == "__main__":
    main()
