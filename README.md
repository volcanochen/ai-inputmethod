# ai-inputmethod · 上下文感知拼音输入法

> **同一个拼音串,在不同的前文下,应当给出不同的候选。**
> M1→M2 端到端首选命中率:32.1% → **67.9%**(相对翻倍),全程本地推理,不上传按键。

## 仓库结构

| 目录 | 说明 |
|---|---|
| [demo/](demo/) | **独立演示网站**(任何引擎改动都必须在此 demo 中演示出来) |
| [ime-prototype/](ime-prototype/) | 引擎核心:评测集、词库/词对构建、beam 解码器、LLM 重排、全量评测(详见其 [README](ime-prototype/README.md)) |
| [ime-m1-report/](ime-m1-report/) | M1 阶段汇报幻灯片(HTML) |
| [docs/requirements.md](docs/requirements.md) | 需求文档(逐条记录) |

## 一分钟了解

传统输入法的候选排序只依赖全局静态词频。本项目两级模型各司其职:

1. **快**——beam 词格解码(约 2ms):unigram 词频 + 句内 bigram PPMI(157 万词对,来自中文维基百科),毫秒级产出候选池;
2. **准**——本地小模型重排(约 15ms,M2.5 前缀 KV 复用 + CUDA Graph):Qwen2.5-0.5B 按 P(候选 \| 前文) 只排不改,前文来自 TSF 读取的光标前文本 + 本次上屏回流。

## 快速体验

```powershell
# 环境与数据构建见 ime-prototype/README.md
ime-prototype\.venv\Scripts\python.exe demo\server.py   # → http://127.0.0.1:8765
```

## 主要结果(n=140,RTX 3080 Ti)

| 指标 | M1 | M2 | M2.5(延迟优化) |
|---|---|---|---|
| 解码 top-10 召回 | 32% | **68.6%** | 68.6% |
| 端到端 top1(重排后) | 32.1% | **67.9%** | 67.9% |
| 重排延迟(10 候选/批) | ~57ms | 43.6ms | **14.6ms** |

路线图与已知限制见 [ime-prototype/README.md](ime-prototype/README.md)。
