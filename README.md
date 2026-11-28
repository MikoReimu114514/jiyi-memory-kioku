# jiyi-memory-kioku

给 AI 长期记忆评测 **2.2**（`Ornn8/chat-memory-benchmark`）写的参赛系统。

评测里它注册的名字是 `dsh`（`REGISTRY['dsh']`）。它要做的事只有一件：**从上百天、几千轮的聊天里，在提问的那一刻，把该记的那几条挑出来，交给答题模型。**

不是知识库，不是 RAG。判分看的不是「检索到没有」，是「答得对不对、该不该提」。

## 分数（开发集，2026-11-27 ~ 11-28 实测）

| 板 | 指标 | 分数 | 基线 |
|---|---|---|---|
| 短对话 M01（100 题） | 综合 | **56.73** | Qwen RAG 42.5 |
| 长对话 M02（100 题） | 综合 | **27.49** | Qwen RAG 47.4 |
| 自然用记忆（95 题） | A_nat | **65.37** | — |

自然板的拆解：R 侧（该提的提出来）50.33，P 侧（不该提的忍住）93.20，编造率 5.33%。

长短对话用的是开发集抽样 100 题；自然板用的是 95 道 dev 题全量。数字都是真跑出来的，负结果也一并记在 `docs/results.md`，没有藏。

**已知短板**：M02 长对话只有 27.49，低于 Qwen 基线——这套引擎从没在「文本量是短对话四倍、指代模糊、还有第三方说法冲突」的场景里练过。这是当前最要紧的一块。

## 怎么接进评测

系统是一个模块，靠评测 harness 的基类工作：

```
benchmark-2.2/harness/bench22/systems_mine.py   ← system/systems_mine.py 原样放这里
```

放进去之后 harness 会自动注册成 `dsh`：

```python
REGISTRY['dsh'] = lambda gw: _load_mine()(gw)
```

跑一次开发集：

```bash
python -m bench22.runner --release ../dataset --system dsh --split dev \
    --run myrun --sample 100 --seed 20261109
```

## 环境变量

| 变量 | 作用 | 默认 |
|---|---|---|
| `OPENAI_BASE_URL` | 网关地址（评测网关或供应商直连） | `http://127.0.0.1:18877/v1` |
| `BENCH22_API_KEY` | 直连供应商时的 key | 空 |
| `BENCH22_CACHE` | 提炼结果缓存目录 | 空（不缓存） |
| `BENCH22_EMBED_BACKEND` | `ollama` / `gateway` / `off` | `ollama` |
| `BENCH22_OLLAMA` | ollama 地址 | `http://127.0.0.1:11434` |
| `BENCH22_OLLAMA_MODEL` | 向量模型 | `bge-m3:latest` |
| `BENCH22_TOP_K` | 每次注入几条记忆 | `40` |
| `BENCH22_DUE` | 到期块开关（`0` 关） | 开 |
| `BENCH22_RICH` | 注入时带人物/行为标签（`1` 开） | 关 |
| `BENCH22_PROMPT` | `old` 用初版提炼提示 | 新版 |
| `BENCH22_DUE_HEADER` | 到期块换成指令式标题（**实测无效**） | 关 |
| `BENCH22_UNDERSTAND` | 查询理解层（**实测净收益≈0**） | 关 |
| `BENCH22_REFINE` | 两阶段细化（**实测不划算**） | 关 |
| `BENCH22_CAP_ENTITY` / `_EVENT` / `_CONCEPT` | 每桶条数上限 | 300 / 600 / 400 |

**没有 ollama 也能跑**：设 `BENCH22_EMBED_BACKEND=gateway`（用评测网关的向量接口），或者 `off`（纯字面检索，会掉几分）。

## 缓存

`BENCH22_CACHE` 指向的目录存的是「哪天、提炼到第几轮、提炼出哪些条目」。它的意义是：同一份历史只提炼一次，之后所有题目复用——否则每题都要重炼，钱和时间都扛不住。

缓存里有从数据集提炼的原文衍生内容，所以**不进仓库**，`.gitignore` 已排除 `condense-cache*/`、`*.jsonl`、`runs/`。

## 目录

```
system/systems_mine.py   引擎本体（单体，约 650 行）
docs/architecture.md     架构：提炼 / 检索 / 注入 三段，以及每个参数的来历
docs/results.md          所有实测数字与负结果清单
```

## 许可

MIT。用到的评测 harness 与数据集版权归 `Ornn8/chat-memory-benchmark` 作者，遵循其各自的许可。
