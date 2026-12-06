# -*- coding: utf-8 -*-
"""M2.5 评测:重排延迟与精度对比

三种配置跑同一份评测集(候选来自同一基线解码,保证可比):
  A. M2 对照  : fp16 全量重算(每个候选完整重算前文)  score_batch_full
  B. M2.5     : fp16 前缀KV复用 + CUDA Graph          score_batch
  C. M2.5+int8: weight-only int8 + 前缀KV复用 + Graph score_batch
验收:B/C 的 top1 相对 A 掉幅 < 0.5pp,B 延迟显著低于 A。
"""
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import torch
from decoder import Decoder
from rerank import LLMReranker

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "eval_sentences.json")
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "eval_results_m25.json")
TOPK_DECODE = 10
PUNCT = re.compile(r"[^\u4e00-\u9fff]")


def exact_match(a: str, b: str) -> bool:
    return PUNCT.sub("", a) == PUNCT.sub("", b)


def hits(cands, target, k):
    t = PUNCT.sub("", target)
    return any(exact_match(c, t) for c in cands[:k])


def bench(rr, fn, items, key):
    """先全量预热(顺带捕获所有图桶,不计延迟),再计时正式跑"""
    for it in items:
        if it["cands"]:
            fn(it["context"], it["cands"])
    torch.cuda.synchronize()
    lat = []
    for it in items:
        cands = it["cands"]
        if not cands:
            it[key] = []
            lat.append(0.0)
            continue
        t0 = time.perf_counter()
        scores = fn(it["context"], cands)
        torch.cuda.synchronize()
        lat.append((time.perf_counter() - t0) * 1000)
        it[key] = [c for _, c in sorted(zip(scores, cands), key=lambda x: -x[0])]
    n = len(items)
    top1 = sum(hits(it[key], it["target"], 1) for it in items)
    top5 = sum(hits(it[key], it["target"], 5) for it in items)
    return sum(lat) / len(lat), top1, top5


def main():
    with open(DATA, "r", encoding="utf-8") as f:
        items = json.load(f)["items"]
    print(f"评测样本: {len(items)} 条, 候选数 topk={TOPK_DECODE}", flush=True)

    dec = Decoder()
    for it in items:
        it["cands"] = dec.decode(it["target"], topk=TOPK_DECODE)
    print("基线解码完成(三种配置共用同一份候选)", flush=True)

    results = {"n": len(items), "topk": TOPK_DECODE, "configs": {}}
    n = len(items)

    rr = LLMReranker(quant="none")
    print(f"fp16 模型加载完成({rr.device}), 显存 {torch.cuda.memory_allocated()/1024**3:.2f} GB", flush=True)
    results["gpu_mem_gb_fp16"] = round(torch.cuda.memory_allocated() / 1024 ** 3, 2)

    # A. M2 对照:fp16 全量重算
    ms, t1, t5 = bench(rr, rr.score_batch_full, items, "rerank_A")
    results["configs"]["M2_fp16_全量重算"] = {"avg_ms": round(ms, 1), "top1": t1, "top5": t5}
    print(f"A. M2 对照 fp16 全量重算 : {ms:6.1f}ms/批  top1 {t1}/{n} ({t1/n:.1%})  top5 {t5/n:.1%}", flush=True)

    # B. M2.5:fp16 前缀KV复用 + CUDA Graph
    ms, t1, t5 = bench(rr, rr.score_batch, items, "rerank_B")
    results["configs"]["M25_fp16_KV复用+图"] = {"avg_ms": round(ms, 1), "top1": t1, "top5": t5}
    print(f"B. M2.5 fp16 KV复用+图   : {ms:6.1f}ms/批  top1 {t1}/{n} ({t1/n:.1%})  top5 {t5/n:.1%}", flush=True)

    # C. M2.5+int8:独立加载 weight-only int8 模型
    del rr
    torch.cuda.empty_cache()
    rr8 = LLMReranker(quant="int8")
    print(f"int8 模型加载完成, 显存 {torch.cuda.memory_allocated()/1024**3:.2f} GB", flush=True)
    results["gpu_mem_gb_int8"] = round(torch.cuda.memory_allocated() / 1024 ** 3, 2)
    ms, t1, t5 = bench(rr8, rr8.score_batch, items, "rerank_C")
    results["configs"]["M25_int8_KV复用+图"] = {"avg_ms": round(ms, 1), "top1": t1, "top5": t5}
    print(f"C. M2.5 int8 KV复用+图   : {ms:6.1f}ms/批  top1 {t1}/{n} ({t1/n:.1%})  top5 {t5/n:.1%}", flush=True)

    a = results["configs"]["M2_fp16_全量重算"]
    b = results["configs"]["M25_fp16_KV复用+图"]
    c = results["configs"]["M25_int8_KV复用+图"]
    results["summary"] = {
        "latency_speedup_fp16": round(a["avg_ms"] / b["avg_ms"], 2),
        "top1_drop_fp16_pp": round((a["top1"] - b["top1"]) / n * 100, 2),
        "top1_drop_int8_pp": round((a["top1"] - c["top1"]) / n * 100, 2),
        "mem_save": f"{results['gpu_mem_gb_fp16']} -> {results['gpu_mem_gb_int8']} GB",
    }
    print("\n===== M2.5 验收 =====")
    print(f"延迟: {a['avg_ms']}ms -> {b['avg_ms']}ms ({results['summary']['latency_speedup_fp16']}x)")
    print(f"top1 掉幅: fp16 {results['summary']['top1_drop_fp16_pp']}pp, int8 {results['summary']['top1_drop_int8_pp']}pp (验收线 <0.5pp)")
    print(f"显存: {results['summary']['mem_save']}")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print(f"\n结果已保存: {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
