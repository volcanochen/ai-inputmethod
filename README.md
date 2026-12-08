# ai-inputmethod · 上下文感知拼音输入法

> **同一个拼音串,在不同的前文下,应当给出不同的候选。**
> M1→M2 端到端首选命中率:32.1% → **67.9%**(相对翻倍),全程本地推理,不上传按键。

## 仓库结构

| 目录 | 说明 |
|---|---|
| [demo/](demo/) | **独立演示网站**(任何引擎改动都必须在此 demo 中演示出来) |
| [ime-prototype/](ime-prototype/) | 引擎核心:评测集、词库/词对构建、beam 解码器、LLM 重排、全量评测(详见其 [README](ime-prototype/README.md)) |
| [ime-m1-report/](ime-m1-report/) | M1 阶段汇报幻灯片(HTML) |
| [rime/](rime/) | **M3 输入法壳**:小狼毫(Weasel)schema + Lua Translator,经 HTTP 对接引擎服务 |
| [docs/requirements.md](docs/requirements.md) | 需求文档(逐条记录) |

## 一分钟了解

传统输入法的候选排序只依赖全局静态词频。本项目两级模型各司其职:

1. **快**——beam 词格解码(约 2ms):unigram 词频 + 句内 bigram PPMI(157 万词对,来自中文维基百科),毫秒级产出候选池;
2. **准**——本地小模型重排(约 15ms,M2.5 前缀 KV 复用 + CUDA Graph):Qwen2.5-0.5B 按 P(候选 \| 前文) 只排不改,前文来自**双上下文**:短(焦点控件光标前文本)+ 长(OCR 截屏兜底)。

## 快速体验

```powershell
# 环境与数据构建见 ime-prototype/README.md
ime-prototype\.venv\Scripts\python.exe demo\server.py   # → http://127.0.0.1:8765
```

## M3:接入真实输入法壳(Rime/Weasel)

引擎以本地服务常驻(`127.0.0.1:8765`),小狼毫输入法内的 Lua Translator 通过**本地文件桥**与同一引擎交换数据(初版经 io.popen/curl 同步 HTTP,实测在输入服务进程内有死锁风险导致系统级卡死,已弃用):

```
┌─ 小狼毫 (Weasel) ────────────────┐   %APPDATA%\Rime\ai_bridge\   ┌─ 引擎服务 ────────────────┐
│ ai_pinyin.schema.yaml            │                               │ 看门狗线程 15ms 轮询       │
│ └─ lua_translator@*ai_translator │ ── request.txt(拼音串) ──→   │   音节切分→词格解码→LLM重排│
│     有界本地文件轮询(≤100ms)     │ ←─ response.txt(原子替换) ── │   无进程 spawn/无网络阻塞  │
│         ↑ commit_notifier        │ ── commit.txt(上屏追加) ──→  │   读增量回流前文滑窗       │
└──────────────────────────────────┘                               └───────────────────────────┘
```

安装与部署(本机已验证):

```powershell
# 1. 安装小狼毫(官方安装包)后,把 rime/ 目录内容复制到 Rime 用户文件夹
Copy-Item rime\ai_pinyin.schema.yaml "$env:APPDATA\Rime\"
Copy-Item rime\lua\ai_translator.lua   "$env:APPDATA\Rime\lua\"
# 2. default.custom.yaml 的 schema_list 中加入 {schema: ai_pinyin}(已在仓库外完成)
# 3. 重新部署
& "C:\Program Files\Rime\weasel-0.17.4\WeaselDeployer.exe" /deploy
```

使用:切换到「小狼毫」输入法,`Ctrl+\`` 打开方案选单选「**AI 拼音**」。打字时每一键经 Lua → 文件桥 → 词格解码 → LLM 重排返回候选,首选注释带 ⚡耗时;每个候选后标注来源(`频N↑x` = 从词频序第 N 位被 AI 提前 x 位,`频N↓x` = 推后,单字标「单字」)。

已知边界:**上下文 = 双来源**——短上下文(焦点控件中光标前文本,UIA TextPattern 实时读取,按控件隔离,末 20 字;无光标选区时退化为词频候选)+ 长上下文(OCR 截屏,UIA/WM 读不到时的兜底,手动热键随时可用)。上屏回流不作为上下文,避免错误输入污染。候选 = 全部词在前 + 单字区附尾(逐字上屏)。不支持 TextPattern 的应用自动回落 WM_GETTEXT,再不行依赖 OCR。按键延迟构成:Lua 有界文件轮询(≤120ms)+ 解码/重排(双上下文合并控制在 CUDA Graph 96 token 内,桶命中 ~15-40ms)。

**M3.5 实测改进**:① 字母内联光标处不跳动(`style/inline_preedit: true`);② 两阶段候选——词格解码基线毫秒级先出(S=base),LLM 重排完成后原子替换(S=final),单字/新桶首查不再空窗;③ **简拼支持**(tc / tcai / tianc → 天才):decoder 声母索引 + 混合切分匹配,由 LLM 上下文判别;④ **单字逐选**——GB2312 一级字按**全读音**(多音字 chang/zhang 双注册,修复 chang 打不出"长")补充进单字区,选中只覆盖首音节,剩余拼音继续组字(截→ping→屏);⑤ **候选注释逐个标注来源**——`频N↑x/↓x` 显示每个候选从词频序哪里来、被 AI 调整了几位,不再整段显示前文;⑥ **排序开关**——AI 排序与词频排序可任意组合(HUD ⚙ 设置窗 / demo 页面,config.json 持久化);⑦ **双上下文**——短(光标前文本末 20 字,UIA/WM 自动)+ 长(OCR 截屏末 64 字),长在前提供主题背景、短贴近输入点放末尾;⑧ **OCR 兜底**——Windows OCR 截取焦点窗口光标/鼠标附近区域,行过滤剔除菜单栏等 UI 噪声,HUD 浮窗显示状态与识别文本,红框 overlay 标示截取区域,宽高/自动开关/红框可配置(`Win+\`` 或 `Ctrl+Alt+O` 随时手动截屏,LL 键盘钩子实现,不受其他软件热键占用影响)。

## 主要结果(n=140,RTX 3080 Ti)

| 指标 | M1 | M2 | M2.5(延迟优化) |
|---|---|---|---|
| 解码 top-10 召回 | 32% | **68.6%** | 68.6% |
| 端到端 top1(重排后) | 32.1% | **67.9%** | 67.9% |
| 重排延迟(10 候选/批) | ~57ms | 43.6ms | **14.6ms** |

路线图与已知限制见 [ime-prototype/README.md](ime-prototype/README.md)。
