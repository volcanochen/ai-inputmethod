# -*- coding: utf-8 -*-
"""交互演示:输入前文 + 拼音串,对比 基线候选 vs 上下文重排候选"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from decoder import Decoder
from rerank import LLMReranker


def segment_pinyin(s: str, valid_syls):
    """把连续拼音串按最长匹配切成音节列表;无法切分的字符原样保留"""
    out, i = [], 0
    while i < len(s):
        matched = None
        for ln in range(min(6, len(s) - i), 0, -1):
            piece = s[i:i + ln]
            if piece in valid_syls:
                matched = piece
                break
        if matched is None:
            matched = s[i]  # 跳过无法识别的字符
        out.append(matched)
        i += len(matched)
    return out


def main():
    dec = Decoder()
    # 标准音节表(声母 x 韵母)
    valid_syls = set()
    initials = ['', 'b', 'p', 'm', 'f', 'd', 't', 'n', 'l', 'g', 'k', 'h', 'j', 'q', 'x',
                'zh', 'ch', 'sh', 'r', 'z', 'c', 's', 'y', 'w']
    finals = ['a', 'o', 'e', 'i', 'u', 'v', 'ai', 'ei', 'ui', 'ao', 'ou', 'iu', 'ie', 've',
              'er', 'an', 'en', 'in', 'un', 'vn', 'ang', 'eng', 'ing', 'ong',
              'ia', 'iao', 'ian', 'iang', 'iong', 'ua', 'uo', 'uai', 'ui', 'uan', 'uang',
              'ue', 'uan', 'un', 'ueng', 'ong', 'uan', 'uang', 'u', 'ei']
    for ini in initials:
        for fin in finals:
            valid_syls.add(ini + fin)

    print("加载本地 LLM...")
    rr = LLMReranker()
    print("就绪。输入前文(可直接回车表示无前文),再输入拼音串(无声调,如 tabazijideyisheng)\n")

    while True:
        ctx = input("前文> ").strip()
        py = input("拼音> ").strip()
        if not py:
            break
        syls = segment_pinyin(py.replace(" ", ""), valid_syls)
        print(f"切分: {' '.join(syls)}")
        cands = dec.decode(syls, topk=10)
        if not cands:
            print("无候选\n")
            continue
        scores = rr.score_batch(ctx, cands)
        reranked = [c for _, c in sorted(zip(scores, cands), key=lambda x: -x[0])]
        print("\n基线 top5          | 上下文重排 top5")
        print("-" * 56)
        for i in range(5):
            b = reranked[i] if i < len(reranked) else ""
            a = cands[i] if i < len(cands) else ""
            mark = "  <-- 变化" if a != b else ""
            print(f"{i+1}. {a:<18} | {i+1}. {b}{mark}")
        print()


if __name__ == "__main__":
    main()
