# 上下文感知拼音输入法 · M2 原型

> 核心命题:**同一个拼音串,在不同的前文下,应当给出不同的候选。**
> M1 已验证:基线(无上下文)Top-1 **24.3%** → 上下文重排后 **32.1%**;候选池内重排精度 100%。
> **M2 解码器升级后**:Top-1 **37.9%** → 重排后 **67.9%**(端到端翻倍);解码 top-10 召回 **32% → 68.6%**。

传统输入法的候选排序依赖全局静态词频——写技术文档和聊微信给出同一套候选。本项目把已上屏文本作为强约束引入解码:**先毫秒级解码出候选池,再用本地小模型按 P(候选 | 前文) 重排**。全程本地推理,不上传按键。

## 架构总览

```mermaid
flowchart TB
    APP["📄 应用编辑区<br/>(文档/聊天框中光标前的已有内容)"]
    USER["⌨️ 本次会话上屏"]
    E["✅ 候选上屏"]

    subgraph 主链路["主链路(目标 ≤50ms)"]
        A["⌨️ 按键输入<br/>(拼音键序)"] --> B["🔤 音节切分<br/><1ms"]
        B --> C["🕸️ 词格解码<br/>Viterbi + unigram 词频<br/>+ 句内 bigram PPMI<br/>~2ms · 输出 top-N"]
        C --> D["🎯 上下文重排<br/>LLM 只排不改<br/>≤25ms"]
    end

    subgraph 上下文引擎["上下文引擎"]
        W["🪟 前文滑窗<br/>光标前 128~256 字"]
        N["⚡ n-gram 语言模型<br/>32.6 万词条 + 157 万词对<br/>词格内打分"]
        L["🧠 神经重排模型<br/>Qwen2.5-0.5B · 本地 GPU"]
    end

    APP -- "TSF 读取光标前文本<br/>ITfContext::GetText" --> W
    E -- "上屏文本实时回流" --> W
    USER --> E
    W -- "前文约束" --> L
    N -- "词频打分" --> C
    L -- "log P(候选|前文)" --> D

    style D fill:#1a3a2a,stroke:#4caf50,color:#fff
    style L fill:#1a3a2a,stroke:#4caf50,color:#fff
    style W fill:#1a3a2a,stroke:#4caf50,color:#fff
```

**一眼看懂的关键点:**

1. **两级模型,各司其职**——n-gram 负责"快"(词格内毫秒级打分),LLM 负责"准"(只对 top-N 候选重排序,不逐字生成,所以延迟可控);2. **前文滑窗有两个来源**(绿色高亮)——不只是"你本次打的字":①应用编辑区中**光标前已有的内容**(打开的文档、聊天记录、代码文件),由输入法框架(TSF)直接从应用的文本存储读取;②**本次会话的上屏文本实时回流**。两者拼成滑窗,下一键立刻受益;
3. **重排只排不改**——候选池由传统解码器保证召回,LLM 只决定"选哪个",任何一环出错都不会打出乱码。

## 前文滑窗的内容从哪来?

滑窗 = **光标前已有的全部上下文**,不限于本次输入:

| 来源 | 说明 | 接入方式 |
|---|---|---|
| **应用中已有的文本** | 打开的文档、邮件正文、聊天记录、代码文件——凡是光标前面有的内容 | M3 起由 TSF 从应用文本存储读取(`ITfContext::GetText` 向光标前取 N 字);TSF 应用(Office、VS Code、微信等主流程序)天然支持 |
| **本次会话上屏内容** | 你刚用本输入法打出的句子 | 上屏即回流写入滑窗 |
| **非 TSF 应用 / 密码框** | 旧式应用或密码输入框拿不到上下文 | 优雅降级:滑窗为空,退化为普通词频输入法(和现在一样) |

> M1 原型中,滑窗由演示页的「前文」输入框**模拟**——你可以把一段现成的文档内容粘贴进去,等价于 TSF 从应用读到的光标前文本,验证逻辑完全一致。

## 本地模型部署在哪?

模型和运行时都**已经在本机**,不在项目目录里,这是 Hugging Face 的标准缓存布局:

| 组件 | 位置 | 大小 |
|---|---|---|
| **模型权重** | `C:\Users\volcano\.cache\huggingface\hub\models--Qwen--Qwen2.5-0.5B\snapshots\<hash>\model.safetensors` | **988 MB**(494M 参数,fp16) |
| 分词器/配置 | 同目录 `tokenizer.json` / `config.json` 等 7 个文件 | ~11 MB |
| **运行时:PyTorch** | `ime-prototype\.venv\Lib\site-packages\`(torch 2.14.1+cu126,CUDA 版) | ~2.8 GB |
| 推理引擎 | transformers 5.26.0 | ~50 MB |
| 词库 | `ime-prototype\data\lexicon.json` | 326,388 词条 |

运行方式:演示服务(`../demo/server.py`)启动时把权重从磁盘加载进 **GPU 显存**(fp16 约 1GB VRAM),常驻待命,每次重排只是一次前向计算。首次加载约 5 秒,之后每次重排 ~44ms(10 候选)。

> **产品化后的部署方式**(M3/M4):模型转 ONNX int8(约 250MB),随安装包分发到 `%ProgramFiles%`,运行时改用 ONNX Runtime(免 Python、免 PyTorch 2.8GB),由 IME 进程常驻加载。

## 核心流程(逐步输入输出)

以输入 `zhezhigupiaolianxusantianchixushengzhi`、前文「股票市场今天波动很大。」为例:

| 步骤 | 输入 | 处理 | 输出 | 实测耗时 |
|---|---|---|---|---|
| ① 音节切分 | `zhezhigupiao...` | 标准音节表最长匹配 | `zhe zhi gu piao lian xu san tian chi xu sheng zhi`(12 音节) | 0.03ms |
| ② 词格解码 | 音节序列 | Viterbi beam(全局 top-40 + 每尾词 top-5),unigram logP + 句内 bigram PPMI 加分(无上下文) | top-20:`这只股票连续三天持续省直`(错)…`这只股票连续三天持续升值`(第 4 位) | ~2ms |
| ③ LLM 重排 | 前文 + 10 候选 | Qwen2.5-0.5B 批量算 log P(候选\|前文) | 重排后 top1:`这只股票连续三天持续升值` ↑3 | ~44ms |
| ④ 上屏回流 | 用户选中的句子 | 文本写入前文滑窗 | 下一键的解码即获得新上下文 | 0ms |

## 目录结构

```
ime-prototype/
├── data/
│   ├── eval_sentences.json   # 评测集:140 组「前文 + 目标句」,五领域,目标句含同音歧义
│   ├── lexicon.json          # 拼音词库:326,388 词条(jieba 词典 + 单字先验 + 常用词补充)
│   ├── bigram.json           # 句内词对统计:157 万词对(中文维基百科 98M 字,jieba 分词)
│   └── eval_results.json     # 全量评测输出
├── src/
│   ├── build_lexicon.py      # 词库构建:jieba 词典拼音化,同音同长保留 top-6 歧义词
│   ├── build_bigram.py       # 词对统计构建:维基语料流式抽取 + jieba 分词 + 共现计数
│   ├── decoder.py            # 词格解码器:beam(位置×尾词) + unigram 词频 + bigram PPMI 加分
│   ├── rerank.py             # LLM 重排器:log P(候选|前文),批量左填充,手工拼接 token
│   ├── run_eval.py           # 全量评测:基线 vs 重排,分领域指标
│   ├── quick_eval.py         # 解码器单测:不加载 LLM,快速看 top1/top5/top10 召回
│   └── demo.py               # 命令行交互演示
└── (演示网站已独立到仓库根目录 ../demo/,任何引擎改动都必须能在该 demo 中演示)
```

## 快速开始

```powershell
# 0) 环境:Python 3.10+,RTX GPU 可选(CPU 也能跑,重排 ~1s/批)
python -m venv .venv
.venv\Scripts\pip install pypinyin jieba fastapi uvicorn pydantic transformers datasets
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu126 --no-cache-dir

# 1) 构建词库(首次)
.venv\Scripts\python src\build_lexicon.py

# 2) 构建句内 bigram 词对统计(首次;流式拉取中文维基百科约 98M 字,~15 分钟)
.venv\Scripts\python src\build_bigram.py

# 3) 全量评测(首次会从 hf-mirror 下载 Qwen2.5-0.5B,约 1GB)
.venv\Scripts\python src\run_eval.py

# 4) 交互演示页(已独立到仓库根目录 demo/,从 ime-prototype 退回上一级执行)
cd ..
.venv\Scripts\python demo\server.py
```

> 网络提示:模型下载需 `HF_ENDPOINT=https://hf-mirror.com`;模型已缓存后服务会自动以 `HF_HUB_OFFLINE=1` 离线加载。

## 评测结果(M1 → M2)

RTX 3080 Ti · Qwen2.5-0.5B(fp16)· n=140:

| 指标 | M1(旧解码器) | M2(新解码器) | 变化 |
|---|---|---|---|
| 解码 top-10 召回 | 32% | **68.6%** | +36.6pp |
| 基线 top1(无上下文) | 24.3% | **37.9%** | +13.6pp |
| **重排后 top1(端到端)** | 32.1% | **67.9%** | **相对 +112%** |
| 解码延迟 | ~1ms | ~2ms | 可忽略 |
| 重排延迟(10 候选/批) | ~57ms | **43.6ms** | -24% |

M2 解码器的两处升级:

1. **beam 状态扩展**:从"位置"扩展为"(位置 × 尾词)",每位置保留全局 top-40 + 每尾词 top-5(M1 每位置只有全局 top-10,剪枝过狠导致召回瓶颈);仅这一项就把召回从 32% 提到 56.4%;
2. **句内 bigram PPMI 加分**:从中文维基百科(98M 字)统计 157 万词对共现,解码时对相邻词对按 PMI(点间互信息)加分——`升级 硬件`、`建立 索引` 这类搭配在词格内就被扶正。词对未见贡献 0,无数据时严格退化为纯词频;召回再从 56.4% 提到 68.6%。

分领域 top1(基线 → 重排),5/5 全部正向:

| 领域 | 科技 | 工作办公 | 新闻资讯 | 日常聊天 | 文学写作 |
|---|---|---|---|---|---|
| 基线 | 46% | 43% | 55% | 23% | 24% |
| 重排后 | **80%** | **70%** | **75%** | **57%** | **56%** |

**重排器依然关键**:召回进池的目标句,重排后 95/140 拿下 top1——LLM 上下文重排的收益空间随召回提升同步放大。

## 路线图

| 阶段 | 内容 | 状态 |
|---|---|---|
| M1 离线验证 | 评测集 + 基线解码器 + LLM 重排,量化收益 | ✅ 完成 |
| M2 解码器升级 | 句内 bigram PPMI + beam 扩展,召回 32%→68.6%,端到端 top1 67.9% | ✅ 完成 |
| M2.5 延迟优化 | int8 量化 + 候选批合并,重排压入 50ms 预算 | ⏳ 下一步 |
| M3 接入输入法壳 | 首选 Rime/Weasel 自定义 Translator;备选自研 TSF | 待启动 |
| M4 产品化 | 用户词库实时回流、增量微调、安装签名分发 | 规划中 |

## 已知限制

- bigram 语料为中文维基百科(书面语),口语/聊天域的搭配覆盖偏弱(聊天域 top1 57%,仍全领域最低);
- 音节切分用最长匹配,不处理 `xian` = `xi'an` 类输入侧切分歧义(词格侧已完整覆盖);
- 重排当前为 fp16 逐批推理(~44ms),M2.5 计划 int8 量化 + 候选批合并,压入 50ms 预算。
