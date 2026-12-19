# HR 部署与 API 手册

> 分级检索开发工具包 — 全文缓存 + 关键句库 + 话题界域三级架构，本地嵌入（默认 `bge-m3`，1024 维）支持 **llama.cpp** 与 Ollama 双后端，在 prompt 体积有界的前提下扩展可检索的历史记忆容量。

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
项目介绍和跨会话接管演示见[开发者预览](README.md)。

---

## 章末断点后的版本追问

话题工作区默认在本轮明确点名单章、原文唯一且能放进字符预算时，把整章放在缓存断点前。断点之后按时间保留该话题的全部更正原话和最近两组普通问答，最后放本问。预算紧时先移除较早的普通问答。未点章、跨章、来源有歧义或整章与必要内容超预算时，继续走现有检索。此默认策略适用于支持显式断点的 GPT-6.2 话题代理。指定阅读位置或请求指定来源时，沿用相应的检索路径。

设置 `HR_WHOLE_CHAPTER_HISTORY=0` 可恢复全程检索。`HR_CHAPTER_QA_WINDOW` 默认是 `2`，也支持 `0`、`1` 和 `all`。明确要求回顾早先问答时，可在预算内查看更早历史。按需补回选版线索仍需显式设置 `HR_CHAPTER_EDITION_ANCHOR=1`。

在 R3 的 40 个留出章节上，这套默认策略在 12 / 24 问的原文答全率为 88.3% / 88.9%，单问输入费为同期检索的 1.337 / 1.318 倍。每组 480 问中，360 问点章使用整章前缀，120 问未点章使用检索。[R3 对照、缓存回执与适用范围](results/20261127-final-comparison/report.md) [按需补回旧问答的独立实验](results/20261127-version-anchor/report.md)

## 目录

- [30 秒理解](#30-秒理解)
- [背景与动机](#背景与动机)
- [架构总览](#架构总览)
- [安装与部署（llama.cpp 路线）](#安装与部署llamacpp-路线)
- [运行回归测试](#运行回归测试)
- [Ollama 路线（可选）](#ollama-路线可选)
- [配置参数](#配置参数)
- [API 参考](#api-参考)
- [多库与共享工作区](#多库与共享工作区)
- [检索流程详解](#检索流程详解)
- [实际效果](#实际效果)
- [项目结构](#项目结构)
- [进阶用法](#进阶用法)
- [安全注意事项](#安全注意事项)
- [常见问题](#常见问题)
- [Changelog](#changelog)
- [License](#license)

---

## 30 秒理解

你要做的一共三件事（Windows 为例，Linux/macOS 同理）：

```
① 起嵌入服务   .\examples\start_cpu_embeddings.ps1 -ModelPath .\bge-m3.gguf
② 装 HR 并启动  pip install -e ".[api]" → uvicorn api_server:app --port 8000
③ 验证        curl http://127.0.0.1:8000/health → {"status":"ok",...}
```

不想读长文档的话，跟着 [快速落地（5 分钟）](#快速落地5-分钟) 走一遍即可。

---

## 背景与动机

当前大模型（如 DeepSeek）在长上下文记忆方面已有显著进展，1M 上下文是一大优势，但仍面临若干根本性难题：

| 问题 | 表现 |
|------|------|
| **全文通记导致遗忘** | 超出上下文限制后信息丢失 |
| **Token 浪费** | 简单分析与重复问答消耗大量记忆 Token |
| **细节丢失与召回困难** | 长文本记忆存在信息衰减 |
| **话题干扰** | 无关话题插入导致召回混乱 |

**分级检索**通过将信息分层存储、按话题隔离检索，将"上下文长度"聚焦在当前话题对应的关键句库中发挥，从而在不改变模型本身的前提下，扩展可检索的历史记忆容量。

> 量化口径（v0.3 起）：本方案对记忆的收益取决于**检索命中率**，需按实际语料评测后给出数字，文档不再引用未经推导与实测的倍数估算（v0.2 曾宣称"1M 可当 100M"，无依据，已删除）。可验证的硬指标是 `/v1` 对话代理的 prompt 体积**结构性有界**——头部提示 + 记忆块（≤ `context_char_budget`）+ 近 K 条消息（总量同样裁进预算，单条超长消息截断装配），与历史长度无关。

---

## 架构总览

```
                        查询 (Query)
                            │
                            ▼
┌───────────────────────────────────────────────────────────┐
│  L3  话题界域 (TopicDomainManager)                          │
│  ── 检测查询所属话题，缩小检索范围                             │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐           │
│  │ 话题域 A    │  │ 话题域 B    │  │ 话题域 C    │  ...      │
│  └─────┬──────┘  └────────────┘  └────────────┘           │
│        │ 命中域                                              │
└────────┼───────────────────────────────────────────────────┘
         ▼
┌───────────────────────────────────────────────────────────┐
│  L2  关键句库 (KeySentenceLibrary)                          │
│  ── 在命中域内检索最相关关键句                                 │
│  ┌──────────────────────────────────────────┐              │
│  │ "采用微服务架构..."  (score 0.74)          │              │
│  │ "数据库使用 PostgreSQL..."  (score 0.68)   │              │
│  │ "API Gateway 路由..."  (score 0.61)        │              │
│  └──────────────────┬───────────────────────┘              │
│                     │ 关键句关联 source_entry_id             │
└─────────────────────┼──────────────────────────────────────┘
         ▼
┌───────────────────────────────────────────────────────────┐
│  L1  全文缓存 (CloudCache，本地磁盘)                          │
│  ── 通过关键句关联到全文段落                                   │
│  ┌──────────────────────────────────────────┐              │
│  │ entry_id: cc_xxx  chunk: 0  全文段落...    │              │
│  │ entry_id: cc_yyy  chunk: 1  全文段落...    │              │
│  └──────────────────────────────────────────┘              │
└───────────────────────────────────────────────────────────┘
         │
         ▼
┌───────────────────────────────────────────────────────────┐
│  聚合结果：{ 话题域, 关键句列表, 全文段落, 摘要 }                │
└───────────────────────────────────────────────────────────┘
```

三层存储全部落在本地磁盘（JSON + FAISS），嵌入向量化由本地服务提供：**llama.cpp 的 llama-server**（推荐，进程轻、无守护进程、显存占用小）或 **Ollama**（老路线，继续兼容）。

---

## 安装与部署（llama.cpp 路线）

推荐路线：**llama.cpp + bge-m3 GGUF**。无守护进程、无模型仓库管理、单 exe 即服务；嵌入与对话可分别起进程，互不抢显存时可共存。

### 快速落地（5 分钟）

以下命令 Windows / Linux / macOS 通用（Windows 用 `pwsh` 或 PowerShell 均可）。

**第 1 步 · 拿到两个可执行文件与模型**

llama.cpp 官方发布页：<https://github.com/ggml-org/llama.cpp/releases> — 按平台下载预编译包（CUDA 版 `llama-*-bin-win-cuda12.4-x64.zip` 通用性最好；纯 CPU 用 `llama-*-bin-win-x64.zip`），解压即用，无需编译。

嵌入模型（bge-m3 GGUF，任选一个源）：

```bash
# 方式 A：huggingface（直链下载，约 1.2GB）
https://huggingface.co/bbvch-ai/bge-m3-GGUF/resolve/main/bge-m3-q8_0.gguf
# 国内镜像（hf-mirror）：
https://hf-mirror.com/bbvch-ai/bge-m3-GGUF/resolve/main/bge-m3-q8_0.gguf

# 方式 B：llama-server 直接拉（首次联网，之后有本地缓存）
llama-server --hf-repo bbvch-ai/bge-m3-GGUF --hf-file bge-m3-q8_0.gguf \
  --embedding --pooling cls --host 127.0.0.1 --port 8101 --parallel 1 \
  --device none --gpu-layers 0 --no-op-offload --no-kv-offload --sleep-idle-seconds 30
```

> 量化档位说明：嵌入模型对精度敏感度低于对话模型，但为保险起见推荐 `q8_0` 或 F16；实测 q8_0 与原版余弦 > 0.9998。F16 约 2.3GB，q8_0 约 1.2GB，q4 档不推荐（检索质量会明显下降）。

### 低显存运行

**第 2 步 · 起共享嵌入服务**。下面的配置在 CPU 上运行 BGE-M3，空闲 30 秒后卸载模型。各个 Agent 使用同一个端口。首次请求和休眠后的首次请求需要等待模型加载。

```bash
llama-server -m /path/to/bge-m3-q8_0.gguf \
  --embedding --pooling cls \
  --host 127.0.0.1 --port 8101 \
  -c 8192 -ub 8192 --parallel 1 --device none --gpu-layers 0 \
  --no-op-offload --no-kv-offload --sleep-idle-seconds 30 --no-webui
```

参数逐条解释：

| 参数 | 作用 |
|------|------|
| `--embedding` | 开启嵌入模式（llama-server 出 `/v1/embeddings` 端点） |
| `--pooling cls` | bge 系模型的标准池化方式（与 Ollama/原版对齐） |
| `-c 8192` | 上下文窗口，决定单条文本最大长度（按块切分前） |
| `-ub 8192` | 物理批大小，设成与 `-c` 一致避免长文本报错 |
| `--no-webui` | 不起内置网页（省一点资源，不影响 API） |

这些参数用于嵌入服务。已启动的 OpenAI 兼容服务由它自己的启动参数决定设备；HR 向 `/v1/embeddings` 发送标准请求。使用 Ollama 原生后端时，HR 默认在每次嵌入请求中传 `num_gpu=0` 和 30 秒的 `keep_alive`。可设 `HR_OLLAMA_EMBED_DEVICE=auto` 让 Ollama 选设备，用 `HR_OLLAMA_EMBED_KEEP_ALIVE_SECONDS` 调整驻留秒数（0 为立即卸载，-1 为常驻）。修改参数后从新进程发起请求。[llama.cpp 休眠机制](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#sleeping-on-idle)

验证：

```bash
curl http://127.0.0.1:8101/v1/models
# 应返回 {"models":[...]} 且 meta.n_embd = 1024
```

**第 3 步 · 装 HR 并启动 API 服务**

```bash
git clone https://github.com/suyunpledge/hierarchical-retrieval.git
cd hierarchical-retrieval
pip install -e ".[api]"

# 指向 llama.cpp 嵌入服务（关键是 HR_EMBED_URL 指到 8101）
set HR_EMBED_URL=http://127.0.0.1:8101
set HR_CHAT_MODEL=qwen3.5-9b            # 任意名字，llama.cpp 不校验

uvicorn api_server:app --host 127.0.0.1 --port 8000
```

**第 4 步 · 验证**

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok","ollama_url":"http://127.0.0.1:8101","storage_root":"./hierarchical_api_storage","embedding_backend":"openai"}

# 写入 + 检索冒烟
curl -X POST http://127.0.0.1:8000/ingest -H "Content-Type: application/json" ^
  -d "{\"text\": \"今天讨论技术架构。建议采用微服务，数据库用 PostgreSQL。\", \"metadata\": {\"source\": \"demo\"}}"

curl -X POST http://127.0.0.1:8000/retrieve -H "Content-Type: application/json" ^
  -d "{\"query\": \"技术架构用了什么方案？\"}"
# key_sentences 应命中 "建议采用微服务..." 那句
```

### 对话模型（可选）

`/v1/chat/completions` 代理需要一个对话后端。llama.cpp 路线下另起一个 llama-server 加载对话模型即可：

```bash
llama-server -m /path/to/Qwen3.5-9B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 -c 8192 --reasoning off --no-webui

# HR 侧把对话后端指过去（与嵌入服务分进程）
set HR_CHAT_BACKEND=http://127.0.0.1:8080
set HR_CHAT_MODEL=qwen3.5-9b
```

> 使用上面的 CPU 嵌入配置时，可以将显存留给对话模型。GPU 上的用量随模型、上下文长度和并发槽位变化。

### 常驻与开机自启（Windows）

在 Windows 上，可直接从项目目录启动同一服务：

```powershell
.\examples\start_cpu_embeddings.ps1 -LlamaServer 'C:\llama.cpp\llama-server.exe' -ModelPath 'D:\models\bridge\bge-m3.gguf'
```

如需登录时启动，可将下列命令存成 `start-embed-server.bat`，再建计划任务：

```bat
:: start-embed-server.bat
@echo off
C:\llama.cpp\llama-server.exe -m D:\models\bge-m3.gguf --embedding --pooling cls ^
  --host 127.0.0.1 --port 8101 -c 8192 -ub 8192 --parallel 1 --device none --gpu-layers 0 ^
  --no-op-offload --no-kv-offload --sleep-idle-seconds 30 --no-webui
```

```powershell
# 管理员 PowerShell：登录自启（隐藏窗口，不弹终端）
schtasks /Create /TN "HREmbed-AutoStart" /SC ONLOGON /RL LIMITED `
  /TR "C:\Windows\System32\conhost.exe --headless C:\llama.cpp\start-embed-server.bat" /F
```

> 计划任务跑控制台程序必须套 `conhost.exe --headless`，否则 Win11 默认终端会闪窗。

---

## 运行回归测试

从仓库根目录创建独立的 Python 环境。以下命令已在 Windows x64、Python 3.12 上验证。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[api,dev]"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
```

Linux 或 macOS 可用 `python3 -m venv .venv` 创建环境，后续命令把解释器路径换成 `.venv/bin/python`。

基础依赖 `faiss-cpu` 提供 Python 模块 `faiss`，向量索引测试需要它。`api` 安装 FastAPI 等服务端依赖，`dev` 安装 pytest 和 TestClient 所用的 HTTPX。遇到 `ModuleNotFoundError: No module named 'faiss'` 时，用同一虚拟环境的解释器执行 `python -m pip install faiss-cpu`，再用 `python -c "import faiss; print(faiss.__version__)"` 核对。默认测试目录为 `tests/`，回归可在本地运行，无需模型 API 密钥。

## Ollama 路线（可选）

已部署 Ollama 的环境继续可用，代码自动探测后端（`HR_EMBED_BACKEND=auto`），无需改任何配置：

```bash
ollama pull bge-m3
ollama serve   # 默认 http://localhost:11434
```

HR 侧不设 `HR_EMBED_URL` 即默认指向 11434，自动识别为 Ollama 协议。

**两条路线的等价性**：同一 bge-m3 权重在 llama.cpp 与 Ollama 下产生的向量余弦 > 0.9999（实测 0.999991），FAISS 索引跨后端直接续用，**换后端不需要重建存储**。

**为什么要换 llama.cpp**：

| 维度 | llama.cpp llama-server | Ollama |
|------|----------------------|--------|
| 进程形态 | 单 exe，无守护进程 | 常驻服务 + 模型仓库管理 |
| 嵌入显存 | 由服务启动参数决定，可在 CPU 运行并空闲卸载 | HR 默认请求 CPU，模型保留 30 秒 |
| 模型获取 | GGUF 文件即用（本地文件/直链/hf-repo） | 必须先 pull 进仓库（ blobs 目录） |
| 嵌入质量 | bge-m3 GGUF q8_0 ≈ 原版（cos>0.9998） | 同源模型，等价 |
| API | OpenAI 兼容（/v1/embeddings、/v1/chat/completions） | Ollama 协议（/api/embeddings、/api/chat） |
| 版本节奏 | 跟随上游，更新快 | 发行版滞后 |

---

## 配置参数

`HConfig` 全部参数按功能分组。中文场景推荐值已作为默认值（0.55 / 0.55 / 0.62 三档阈值按 bge-m3 中文分布实测选定）。

**Embedding 服务**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `embedding_backend` | `auto` | `auto` 自动探测；`openai` 强制 llama.cpp/OpenAI 协议；`ollama` 强制 Ollama 协议 |
| `embedding_model` | `bge-m3:latest` | 嵌入模型名（llama.cpp 下不校验，实际由 `-m` 启动参数决定） |
| `embedding_dim` | `1024` | 嵌入向量维度（bge-m3 输出维度，换模型时需同步改） |
| `embedding_base_url` | `http://localhost:11434` | 嵌入服务地址（llama.cpp 路线指到 llama-server 端口） |
| `embedding_request_timeout` | `60` | 请求超时（秒） |
| `ollama_embed_device` | `cpu` | Ollama 嵌入设备；`auto` 沿用服务端选择。环境变量为 `HR_OLLAMA_EMBED_DEVICE` |
| `ollama_embed_keep_alive_seconds` | `30` | Ollama 嵌入模型的空闲驻留秒数。环境变量为 `HR_OLLAMA_EMBED_KEEP_ALIVE_SECONDS` |

**存储路径**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `storage_root` | `./hierarchical_storage` | 存储根目录 |
| `cloud_cache_dir` | `cloud_cache` | 全文缓存子目录 |
| `key_sentence_dir` | `key_sentence_lib` | 关键句库子目录 |
| `topic_domain_dir` | `topic_domains` | 话题界域子目录 |
| `vector_index_dir` | `vector_index` | 向量索引子目录 |

**检索参数**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `top_k_key_sentences` | `5` | 每次检索返回的关键句数 |
| `top_k_full_context` | `3` | 每个关键句关联的全文段落数 |
| `key_sentence_similarity_threshold` | `0.55` | 关键句匹配相似度阈值 |
| `topic_similarity_threshold` | `0.55` | 查询匹配话题的相似度阈值 |
| `topic_min_similarity` | `0.62` | 写入时归入已有话题的最小相似度 |
| `topic_max_domains` | `100` | 最大话题域数量 |

**关键句提取**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `max_key_sentences_per_chunk` | `3` | 每块提取的最大关键句数 |
| `key_sentence_max_length` | `128` | 单个关键句最大字符数 |

**上下文装配与代理（`/v1` 对话代理使用）**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `context_char_budget` | `3000` | 记忆块/近期对话的字符预算（超预算从低分项丢弃，单条超长消息截断装配） |
| `recent_turns_keep` | `6` | 近期原样保留的**消息条数**（约 3 轮对话） |
| `compress_threshold_chars` | `3000` | 历史总字符超过该值才触发代理压缩 |
| `chat_backend_url` | 同嵌入服务 | 代理转发目标（llama.cpp 或 Ollama 的对话服务） |
| `chat_model` | `glm4:9b` | 代理回退对话模型（llama.cpp 下任意名字均可） |

**性能与代理保护**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `embed_workers` | `6` | 批量嵌入的并发线程数 |
| `max_ingest_per_request` | `32` | 代理单次请求最多补录的旧消息条数（未入库 ∩ 最旧优先） |

**环境变量（api_server 读取）**

| 变量 | 默认 | 说明 |
|------|------|------|
| `HR_STORAGE_ROOT` | `./hierarchical_api_storage` | 存储根目录 |
| `HR_EMBED_URL` | `HR_OLLAMA_URL` 或 `http://localhost:11434` | 嵌入服务地址 |
| `HR_EMBED_BACKEND` | `auto` | `auto` / `openai` / `ollama` |
| `HR_CHAT_BACKEND` | 同嵌入服务 | 对话后端地址（可与嵌入分开部署） |
| `HR_CHAT_BACKEND_OPENAI` | `auto` | 对话后端协议：`1`/`0` 强制，`auto` 跟随嵌入探测 |
| `HR_CHAT_MODEL` | `glm4:9b` | 代理回退对话模型 |
| `HR_API_TOKEN` | 空 | Bearer 鉴权（空 = 不鉴权，仅本机监听时风险可控） |

---

## API 参考

### 多库与共享工作区

HTTP 服务启动时读取 `HR_MEMORY_LIBRARIES`，多个命名库以逗号分隔，例如 `ops,lab`。使用 `GET /memory-libraries` 查看可选库。未设置 `X-HR-Library` 的请求使用 `default` 和原存储目录。

| 选择 | 用法 |
| --- | --- |
| 记忆库 | `X-HR-Library: ops` 将检索、入库、其关联的原文、工具回执及统计定位到同一库。再次读取时传入相同的库。 |
| 工作区 | 在话题聊天中用 `X-Topic-Workspace: parcel-audit` 绑定工作区。在话题搜索和原文展开接口中，工作区位于 URL 路径。 |
| Agent | 话题聊天与导航可传 `X-HR-Agent: reader`。多个 Agent 使用不同的稳定标识，可以共享话题内容，各自保存阅读位置和待澄清项。省略此请求头的既有客户端沿用工作区原有游标。 |

在 Keystone 宿主中，`registry` 是当前 Agent 的工具注册表，`storage_root` 是共享的 HR 数据目录。以下读者默认使用 `lab`，同时可在工具参数中选择 `ops`。

```python
from hierarchical_retrieval.keystone_topics import register_memory_tools

register_memory_tools(
    registry, storage_root, "parcel-audit",
    agent_id="reader", library="lab", libraries=("ops",),
)
```

只绑定 `library="lab"` 并省略 `libraries`，即可复现隔离读者。每次工具调用独立选库，`topic_search` 在 `ops` 返回的 `message_id` 应交给同一库、同一话题的 `topic_source`。宿主若额外绑定 `run_id`，还能通过只读工具 `task_resume` 查询任务的选定版本与回执。

多位 Agent 接力处理同一事项时，调用 `topic_note` 要沿用同一库、同一话题和稳定的 `source`。不同事项用不同来源名。每次更正请写入该事项的完整新决定，工具不会自动拼接新旧记录中的字段。

例如，原先用 `source="白榆样机"` 登记了柳岸桥，后来地点变更。用户只说“柳岸桥那次现在在哪”时，可用 `topic_recall(query="柳岸桥")` 查现行原话。查第一次登记时传 `version="earliest"`。检索范围限于该 Agent 已绑定的库和当前工作区。

- `found` 已含原话、库、话题、来源名、消息编号和修订号。无需重复展开。
- `located` 返回指针。按返回的库、话题和消息编号调用 `topic_source`，长于 1,800 字符时按 `next_offset` 续读。缺少来源名的记录只能核对匹配原句，不能据此断定它是最新决定。
- `clarify` 表示有歧义，等用户补充区别线索后通过 `clue` 追加。`missing` 表示没有找到匹配原句。`retry` 表示定位和读取之间话题发生变化，应按原线索和版本重查。

只想打开命中线索的原始记录时，可以先用 `topic_locate` 定位，再用 `topic_source` 展开。不要根据话题总修订号推算消息编号。

对于“刚才改成什么了”这类需要查证当前值的请求，宿主还可以启用同轮补核。在交付首答前，将本轮真实工具事件传入 `hierarchical_retrieval.keystone_grounding.read_followup(calls, user_query=本轮原问, pending_question=该用户待澄清的原问)`。若返回提示，就在同一轮再让 Agent 核对一次，把新增事件接在原事件之后。最后调用 `finish_memory_read(answer, calls)` 得到要交付和保存的回复。事件包含执行顺序、工具名、实参、成功状态与实际结果。缺少匹配的原文回执时，用户会看到澄清提问。宿主可以用 `needs_user_clue(calls)` 判断是否应为当前 Agent 保存待澄清的原问；收到新问题时，只使用与该轮相关的待澄清项。完整接线可参见[本地 Keystone 实测驱动](bench/keystone_library_driver.py)的 `--verify-reads --recover-user-clues`。

HTTP 的库清单对服务全局生效。需要按用户限制访问时，由宿主或网关绑定允许的库。多个 Agent 共用一套 FAISS 向量索引时连接同一 API 进程。演示中的 SQLite 话题与工具回执支持独立进程打开。[复现共享与隔离](README.md#复现-keystone-切库与共享记忆)

### Keystone 压缩时保留前缀

在以具名笔记为主的长会话中，可以在第一次 `run` 前为单个 Agent 启用。以下示例沿用上面的注册表、数据目录和工作区。每个 Agent 单独创建注册表、主目录和历史，在共享的工作区使用各自的 `agent_id`。

```python
from keystone.loop import Agent
from hierarchical_retrieval.keystone_prefix import align_keystone_identity, enable_memory_prefix
from hierarchical_retrieval.keystone_topics import register_memory_tools

class MemoryAgent(Agent):
    def system_prompt(self):
        return align_keystone_identity(super().system_prompt(), self.name)

register_memory_tools(
    registry, storage_root, "parcel-audit", library="ops", agent_id="reader",
    compact_receipts=True, link_revisions=True,
)
agent = MemoryAgent(home=home, workspace=work, registry=registry, router=router,
                    policy=policy, name="reader")
enable_memory_prefix(agent)
```

- `enable_memory_prefix` 使用 Keystone 原有的压缩触发条件、目标字数和归档事务。它从实际消息的开头保留连续的具名写入，把可回查的历史问答连同工具回执整组移出，保留本轮问题和工具结果。选工具前优先保留上一轮对话，读回原话后按库、话题和来源排除冲突版本。
- `align_keystone_identity` 和 `compact_receipts=True` 可单独使用。前者只在识别出 Keystone 默认身份句时，将其移至同一系统消息末尾。后者精简工具 JSON 的分隔空白，原话字符串与字段不变。
- 如果用户常用旧地点或旧值追问最新决定，可给 `register_memory_tools` 传入 `link_revisions=True`。当 `topic_recall` 从线索命中的修订跳到同一来源的现行或最早修订时，完整回执会通过 `via` 说明修订关系。此选项不附加旧版正文。
- 新策略只在原生 OpenAI 格式的完整工具往返中识别具名 `topic_note` 和 `topic_recall`。普通发言、其他工具、分页结果、失败记录和宿主固定的内容占用的空间放不下时，交回 Keystone 原有压缩器。已有自定义压缩器不会被替换。遇到跨库权限变化，应由宿主隔离历史，不能依靠前缀复用做访问控制。

压缩后的旧消息只能用来定位。交付前仍应核对当轮回执。以短笔记交接为主时，可从 `LoopLimits(context_chars=4000)` 试起。通用编程工具的回执可能大得多，需要按宿主工作负载评估预算。[同预算对照和复现方法](results/keystone-prefix/report.md)

### Revon 编程任务与共享记忆

在 Revon 0.9.0 的 Python 宿主中，每个 Agent 使用独立的 `home`、注册表、历史和 `agent_id`。双方共享项目目录 `work`、记忆目录 `storage_root`、工作区标识和获准的库。把记忆目录放在项目外，继续使用宿主的文件修订检查、工具权限和测试入口。以下片段沿用宿主已经构建的对象。

```python
from revon.loop import Agent, LoopLimits
from hierarchical_retrieval.keystone_prefix import align_keystone_identity
from hierarchical_retrieval.keystone_topics import register_memory_tools
from hierarchical_retrieval.revon_coding import enable_coding_memory

class CodingAgent(Agent):
    def system_prompt(self):
        return align_keystone_identity(super().system_prompt(), self.name)

register_memory_tools(
    registry, storage_root, "parcel", library="ops", agent_id=name,
    compact_receipts=True, link_revisions=True, guide_misses=True,
)
agent = CodingAgent(
    home=home, workspace=work, name=name, registry=registry,
    router=router, policy=policy, file_guard=file_guard,
    limits=LoopLimits(context_chars=6000),
)
enable_coding_memory(agent)  # 在第一次 run 之前调用
```

`enable_coding_memory` 只影响传入的 Agent。它沿用 Revon 的归档、取消、工具配对和上下文容量校验。压缩时尽量原样保留已发送的开场登记和本轮完整的工具往返。如果本轮已查到同一来源的不同修订，会放弃冲突的开场登记。中间历史由 Revon 摘录文件观察、测试错误和可回查的附件。对于已核实的具名读取，摘要只保留来源标识，原始工具结果仍在宿主归档。普通对话、未知工具和过大的工具往返可能回到原有压缩路径。

开场登记只提供历史线索。同事写入更正后，读取现行决定仍须核对本轮 `topic_recall` 的库、话题、来源、版本和完整原话。两位 Agent 交替修改文件时，先重新读文件再编辑。需要多个 Agent 同时写同一个文件时，还要由宿主处理并发冲突。

`guide_misses=True` 单独控制编程场景的检索说明。在跨库查询返回 `missing` 时，工具提醒模型区分用户已明确给出的新修改要求和依赖旧记录的任务。缺少必要的历史依据时应澄清。此选项不会替模型选工具、强制写文件或更改命中结果。

可从 `context_chars=6000` 开始测量。Revon 会根据路由调整预算，本次两档 4,000 和 6,000 实际对应 8,000 和 12,000 字符的压缩器上限。比较时同时看未缓存量、总输入和连续窗口，避免只按整场命中率选预算。[真实工具调用、缓存波动和复现方法](results/revon-coding/report.md)

#### 按上一轮回执调整历史长度

固定预算仍为默认选项。需要试动态预算时，在第一次运行前为每个 Agent 各创建一个控制器。宿主照常保存自己的对话历史，每轮结束后把同一个 Agent 的原始运行报告交回控制器，包括达到步数上限的报告。

```python
from hierarchical_retrieval.revon_budget import AdaptivePrefix

budget = AdaptivePrefix(agent)
for prompt in incoming_tasks:
    report = agent.run(prompt, history=history)
    budget.observe(report)
    history.extend([
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": report.text},
    ])
```

控制器只看本 Agent 最近 12 笔请求，收齐 6 笔后才考虑调整。若总输入为 `P`、未命中为 `U`，在未命中数不变的假设下，移去最多 `P - 10U` 个缓存 token 还能维持 90% 命中。控制器把正的余量比例用作字符预算缩减的上限，最多缩短三分之一。本机 MiMo 路由下，12,000 字符最多降到 8,000。更小的原有上限始终有效。字符和 token 的比例会变，压缩后也可能发生额外未命中。

只有宿主验证过的同一段会话才能在新任务开始时采用缩短预算。明确要求只回复一个结果的短任务默认保留原预算。工具执行中、换路由、回执不完整或缓存证据超过 60 秒时沿用 Revon 的原有判断。宿主仍可能因容量或费用限制执行压缩。用 `AdaptivePrefix(agent, hold_brief=False)` 可以单独对照短答保护的效果。

可独立选择 `enable_coding_memory(agent, focused_steps=True)`，在初始化控制器前调用一次。它提示 Agent 合并独立的只读查证、减少重复搜索，给能识别的成功测试摘要标明模块和套件。只有摘要长度不增加时才替换。失败信息、当前工具回执和完整存档均沿用原文。

也可以直接用 `from hierarchical_retrieval.revon_budget import enable_economy` 和 `budget = enable_economy(agent)` 替换上面的初始化。这个实验选项同时启用短简报、成功测试摘要和原话保护。用 `adaptive=False` 做同提示的固定预算对照，此时返回 `None`，无需调用 `observe`。

这个选项按最近 6 个已完成任务开头连续读取的工具结果估算下一批文件的大小。只记字符数，不存第二份文件内容。最近 6 至 12 笔请求的汇总命中率超过 90%、最后一笔至少 90%，且见过实际文件读取时，按这几轮中最大的读取量预留空间。Revon 0.9.0 对热缓存最多延迟到软预算两倍再压缩，因此将软预算下调该读取量的一半，仍保留至少三分之二和 8,000 字符，且不超过宿主上限。这个规则会随工作负载和 Revon 版本改变效果。

用 `enable_coding_memory(agent, protect_evidence=True)` 可在本轮材料差一点才放得下时去掉旧写入回执里重复的路径，保留原来的目标路径、错误和本轮工具组。若仍放不下，交给宿主按原策略处理。不能假设检索成功就代表原话会保留到最后一次请求。

如果只想补回因为压缩而丢失的查库回执，可单独设 `enable_coding_memory(agent, recover_lookup=True)`。宿主压缩后仍有空位时，尝试放回当前任务已发送的第一组查库和目录定位结果。只接受完整查证、相同任务和原始顺序。如果之后还有读写记忆的操作，跳过恢复。优先原样保留整组。若只有已归档的搜索预览放不下，保留 Revon 给出的原始不可信产物标识和取回说明。没有空间就放弃，不挤掉已保留的读文件、测试结果或错误。

#### 把价格和工具开销一起计入

使用普通 MiMo-V2.6-Flash 按量价格时，可试下面的独立配置。用它替换前面 Revon 示例的工具注册和控制器初始化。每位 Agent 各有一个注册表、版本检查函数和控制器，两位同事共用同一份 `hints`。固定配置与动态配置分别使用新的 Agent，始终使用同一套工具与说明。

```python
from hierarchical_retrieval.revon_budget import enable_economy
from hierarchical_retrieval.keystone_topics import register_memory_tools
from hierarchical_retrieval.revon_receipts import RecentCodePaths

hints = RecentCodePaths(work, storage_root, "parcel", flag_revisions=True)
# 对每个 Agent 单独执行下面的注册及初始化
guard = register_memory_tools(
    registry, storage_root, "parcel", library="ops", agent_id=name,
    compact_receipts=True, link_revisions=True, recent_paths=hints,
    revision_guard=True,
)

# 按前文创建 CodingAgent，启用下面的组合后无需再调用 enable_coding_memory
budget = enable_economy(
    agent,
    adaptive=True,         # 同提示、同证据保护的固定对照设为 False
    price_ratio=50,        # 未缓存输入单价 / 缓存输入单价
    maintainable=True,     # 提醒把常改参数集中为测试内独立常量
    recover_lookup=True,
    pack_successes=True,
    current_note=guard,
)
# 每次 agent.run 之后
hints.observe(agent, report)
if budget is not None:
    budget.observe(report)
```

只有知道自己账户的两种 token 单价，且比值为正整数时才填写 `price_ratio`。不同供应商、套餐或模型需按实际计费方式选择。该选项在上述 90% 余量内，按最近 6 轮有文件读取的任务估计开场读取量和模型调用数，两项都取较低的中位数。仅当这批读取预计会使上下文超过 Revon 的热缓存延迟上限时才考虑提前压缩。最近 12 笔回执中出现零命中就暂停。输入量下降至少四分之一时，用降幅和未缓存增量估算重新建立前缀的开销。增量以其他请求未缓存量的中位数为参照。按 50 倍价差，额外一个未缓存 token 要靠少发 49 个缓存 token 抵消。若预计在本轮内收不回成本，沿用原上限。这里没有假定后续还会追问，实际输出和工具选择仍可能改变总费用。

#### 更正后避免重复带入旧版

`revision_guard=True` 让注册函数返回只读检查函数，作用范围限本次注册的库和工作区。交给 `current_note` 后，压缩时核对准备保留的历史登记。其他 Agent 已更正同一来源、库不可读或查询超时，都会放弃这组可选登记。不会重写已发出的热前缀、删除历史或改变最早版本查询。每次需要现行要求仍应调用 `topic_recall`。在两次检查之间仍可能有并发写入，提交代码前按宿主规则复核。

新版工作区初始化时给 `topic_events` 的登记记录补建按工作区、话题、来源和版本排序的索引。首次打开旧库有一次性建索引开销。后续核对只读修订号，SQLite 锁等待设为 25 毫秒。启用 `flag_revisions` 后，若上次已验证的编辑早于这条要求，回执会提示文件可能仍是旧版。启用 `recover_lookup` 和 `pack_successes` 后，压缩时还会精简可识别的成功摘要，尽量放回同一任务的原话。

测试工具在首次行为检查失败、指定实现文件仍未改动时，可调用 `checked_current_quote(events, run_id=run_id, current_note=guard)`。从 `hierarchical_retrieval.revon_receipts` 导入，传入宿主记录的本轮全部已完成工具事件，不含正在执行的测试。仅在未做写入、已完整读过同一条现行原话、长度不超过 480 字符且版本仍有效时返回引文。将其作为不可信数据附在失败工具回执末尾，保留原始错误信息，不能把引文放进系统指令。返回 `None` 时由 Agent 按需要重新查证。[实测宿主示例](bench/revon_openclaw.py)

#### 明确要求查证时，在写入前核实

有些任务明确要求按共享库现行原话编辑文件。模型即使能从源码猜对新值，也可能漏掉查证。宿主可在这些任务的每次写入前调用下面的检查。参数来自宿主已确认的任务范围和本次运行记录。传入按时间排序的本轮全部 `tool_completed` 事件，排除正在执行的写入。

```python
from hierarchical_retrieval.revon_receipts import verified_current_read

if requires_current_note and not verified_current_read(
    completed_events, run_id=run_id, current_note=guard,
    library="ops", topic=assigned_topic, source=assigned_source,
):
    raise ValueError("本次未写入。请用 topic_recall 查证指定来源的现行原话，再读文件并编辑。")
```

`guard` 来自同一次 `register_memory_tools(..., revision_guard=True)` 注册。仅接受本轮成功取回的完整现行原话，并在写入前重新核对该来源的修订号。先前对话、文件内容、摘要和最早版本都不能代替本轮查证。继续使用宿主的文件修订和权限检查。查库和文件写入不在同一个事务内，并发提交仍需按项目规则复核。

[OpenClaw-CN 实测](results/revon-openclaw/report.md)中，宿主可用 `--check-handoff` 给 `latest` 或 `latest6` 组额外启用上述检查，并检查修改后的回归测试能否检出单项参数回退。这是针对明确任务约束的实验选项，普通 Revon 任务不会自动强制查库。

#### 让同库同事少搜一次文件

对同一进程、同一信任组、同一仓库和同一记忆工作区，初始化一次 `RecentCodePaths`。为各 Agent 分别注册自己的工具，按各自的权限读文件。每轮结束时先记录结果，再开始下一轮。

```python
from hierarchical_retrieval.keystone_topics import register_memory_tools
from hierarchical_retrieval.revon_receipts import RecentCodePaths

hints = RecentCodePaths(repo_root, storage_root, "team")
# 以下注册步骤对每个 Agent 的独立 registry 执行一次
register_memory_tools(
    registry, storage_root, "team", library="ops", agent_id=agent_name,
    compact_receipts=True, link_revisions=True, recent_paths=hints,
)
# 按宿主常规方式创建 Agent，并在每轮结束时执行
report = agent.run(prompt, history=history)
hints.observe(agent, report)
```

只有本轮完整读过单一现行来源、修改了单个文件、之后拿到成功测试回执并正常结束，才会留下定位提示。相同库、话题和来源的现行回执可附带 `prior_edits`。只记最近 64 个来源，每个最多两条相对路径，进程退出即清空。早期版本、移除或无读取权限的路径不显示。路径可能指向上一版改动，仍需在本轮读文件、核实版本、重新测试。

如果任务明确指定检索目录，可在创建 Agent 之前给每个全新的内置工具注册表调用一次 `scope_code_search(registry, lambda: current_directory)`。从 `hierarchical_retrieval.revon_receipts` 导入此函数。回调返回本轮允许搜索的工作区相对目录，未限定时返回 `None`。范围过宽的 `grep`、`find_files` 请求会收到建议的 `root`，不会自动改写工具参数或放宽原有权限。仍由宿主决定能否读取和写入各个文件。

若常见错误是默认从仓库根目录开始搜索，可在注册时传 `explicit_root=True`，将两个工具原本可选的 `root` 声明为必填。整段会话只改这一次，声明中没有具体目录。未限制目录时允许显式传 `.`。这会影响工具使用方式，已开始的会话请沿用原配置。

查询中若明确给出独立来源名、代码标识符和末尾字段名，例如 `快速轮询 calculateBackoffMs fast 选项`，其他记录只出现“选项”时不再触发澄清。来源和标识符必须有同一条原话作为依据。其他库也出现这个符号、补充线索互相冲突或存在多条候选时，仍需按原规则区分。

如果用户要求验证成功再交接，宿主可用 `revon_receipts` 的 `checked_handoff(report, module, suite="full")` 检查同一次运行内的测试回执。返回 `None` 时暂缓交接，说明未通过的检查。并发写入需另比对当前文件与实测时的版本。明确要求逐字保存却没有工具调用时，可用 `missing_note_followup(report, requested=True)` 生成一次提醒，附上用户的原请求。已有任何尝试、失败或结果不明时都不触发。用 `checked_note(report, library=bank, topic=topic, source=source, text=original)` 核验本轮唯一写入的库、话题、来源和原话。没有匹配回执时返回 `None`。这些检查只决定能否发送确认消息，宿主仍要核对业务内容。

[OpenClaw-CN 双 Agent 编程实测与复现方法](results/revon-openclaw/report.md)

### 写入重试、重启与备份

同一次更正重试时，请复用原来的 `request_id` 和正文。即使另一位 Agent 已写入下一版，首次写入取得的修订号和原话仍可按该请求读回。需要当前决定时应重新检索话题。若定位与读原话之间发生更正，Keystone 应重新定位，再打开新修订。

话题聊天遇到上游流中断或显式报告生成尚未结束时，可以用同一请求重试。上游如果正常报告 `length`，重放也会返回 `length`，调用方可以接着请求续写。升级前的记录缺少结束原因时，仍按原有的 `stop` 返回。

备份向量库时先停止写入，复制整个存储目录，包括正文、话题数据库及向量索引。新版将 FAISS 索引及其行号映射一起保存在 `vector_snapshot.zip`。行数和映射一致的旧索引可直接打开，首次写入时生成新快照。降级需恢复升级前的完整备份，旧版只认识旧格式。

接管旧库时会核对正文哈希和索引。若报告某条原文缺少向量，请先保留整个目录。默认路径 `cloud_cache/<条目 ID>.json` 的 `full_text` 字段可取回正文。需要沿用原有 ID 和引用关系时，恢复同一时间点的整库备份。

### `HierarchicalRetrieval` — 主入口

```python
hr = HierarchicalRetrieval(embedding=None, config=None)
```

| 方法 | 说明 |
|------|------|
| `ingest(text, metadata=None) -> dict` | 写入一段对话到三级存储，返回 `{entry_id, domain_id, domain_name, sentence_ids}` |
| `ingest_batch(conversations) -> list[dict]` | 批量写入 |
| `retrieve(query, top_k_sentences=None, top_k_context=None) -> dict` | 分级检索，返回 `{query, detected_domain, key_sentences, full_contexts, summary}` |
| `status() -> dict` | 返回系统状态（各层级数量、话题列表） |

### `NomicEmbedding` — 嵌入服务客户端

```python
emb = NomicEmbedding(config=None)
emb.embed("文本")        # -> np.ndarray (1024,)，已 L2 归一化
emb.embed_batch(["t1"])  # -> list[np.ndarray]
emb.backend              # -> "ollama" | "openai"（实际探测结果）
```

后端探测逻辑（`embedding_backend="auto"` 时）：

```
GET /api/tags   → 200 ? 是 → Ollama 协议
GET /v1/models  → 200 ? 是 → OpenAI 协议（llama.cpp llama-server 等）
两者均不可达    → 按 OpenAI 协议重试（请求时给出明确告警日志）
```

### `CloudCache` — L1 全文缓存

```python
cache = CloudCache(embedding, config=None)
cache.store(text, metadata=None)   # -> entry_id
cache.search(query, top_k=3)       # -> list[dict]
cache.has_content(text)            # -> bool（内容哈希去重查询）
cache.get_full_text(entry_id)      # -> str | None
cache.count()                      # -> int
```

### `KeySentenceLibrary` — L2 关键句库

```python
ks_lib = KeySentenceLibrary(embedding, config=None)
ks_lib.ingest(text, source_entry_id)  # -> list[dict]（含 sentence_id / text / vector，供界域索引复用）
ks_lib.search(query, top_k=5)          # -> list[dict]
ks_lib.get_sentence(sentence_id)       # -> dict | None
```

### `TopicDomainManager` — L3 话题界域

```python
tm = TopicDomainManager(embedding, config=None)
tm.assign_domain(text)              # -> TopicDomain（归入或新建）
tm.detect_domain(query)             # -> TopicDomain | None
tm.search_in_domain(query, domain)  # -> list[dict]
tm.list_domains()                   # -> list[TopicDomain]
```

### 存储与工具类

- `LocalStorage` — 基于 JSON/Pickle 的本地键值存储
- `VectorStore` — FAISS 向量索引封装，支持持久化
- `TextProcessor` — 句子分割、切块、清洗
- `KeySentenceExtractor` — 启发式关键句提取

---

## 检索流程详解

```
输入: query
│
├─ Step 1: 话题检测 (L3)
│    将 query 向量化，与所有话题域的代表向量计算余弦相似度
│    ├─ 命中（≥ topic_similarity_threshold）→ 进入该域
│    └─ 未命中 → 降级为全局关键句检索
│
├─ Step 2: 界域内关键句检索 (L2)
│    在命中域的独立向量空间中检索 top_k_key_sentences 条关键句
│    先按 key_sentence_similarity_threshold 过滤低分噪声；
│    过滤后不足 top_k 条时补充全局关键句检索（同样过滤）并去重
│
├─ Step 3: 关键句 → 全文关联 (L1)
│    对每条关键句的 source_entry_id，在全文缓存中检索全文段落
│    去重后截取 top_k_full_context * top_k_key_sentences 段
│
└─ Step 4: 聚合
     生成 summary 文本，返回完整结果字典
```

---

## 实际效果

以 4 段不同主题的对话（技术架构 / 预算 / 上线计划 / 架构补充）为例：

**写入结果** — 自动形成 3 个话题界域：

- 技术架构域（2 条，架构方案 + 架构补充自动归并）
- 预算域（1 条）
- 上线计划域（1 条）

**检索结果**：

| 查询 | 命中话题 | Top1 关键句 |
|------|----------|-------------|
| 技术架构方案/数据库选型 | 技术架构域 | "刚才讨论的技术架构方案，我补充一下细节" |
| Q3 预算/GPU 算力 | 预算域 | "关于预算问题，Q3 的研发预算需要重新规划" |
| 上线时间/安全审计 | 上线计划域 | "建议安排专人跟进每个里程碑的进度" |
| API Gateway 选型 | 技术架构域 | "API Gateway 选用 Kong 或者 APISIX..." |

每个查询都正确路由到对应话题界域，关键句精准命中，全文段落成功关联。

---

## 项目结构

```
hierarchical-retrieval/
├── pyproject.toml              # 打包配置（PEP 517/518）
├── README.md                   # 本文档
├── LICENSE                     # MIT
├── .gitignore
│
└── hierarchical_retrieval/     # 主包
    ├── __init__.py             # 公共 API 导出
    ├── config.py               # HConfig 全局配置
    ├── py.typed                # PEP 561 类型标记
    │
    ├── core/                   # 核心引擎
    │   ├── embedding.py        # NomicEmbedding — 双后端嵌入客户端（llama.cpp/Ollama）
    │   ├── cloud_cache.py      # CloudCache — L1 全文缓存
    │   ├── key_sentence.py     # KeySentenceLibrary — L2 关键句库
    │   ├── topic_domain.py     # TopicDomainManager — L3 话题界域
    │   └── retrieval.py        # HierarchicalRetrieval — 三级流水线
    │
    ├── storage/                # 存储层
    │   ├── base.py             # StorageBase 抽象接口
    │   ├── local_storage.py    # LocalStorage 本地键值存储
    │   └── vector_store.py     # VectorStore FAISS 索引
    │
    ├── utils/                  # 工具
    │   ├── text_processor.py   # 文本分割/清洗
    │   └── summarizer.py       # 关键句启发式提取
    │
    └── examples/
        └── demo.py             # 完整使用示例
```

---

## 进阶用法

### 自定义嵌入服务

```python
from hierarchical_retrieval import HConfig

# 换其他 bge 系模型（维度不同时必须同步改）
config = HConfig(
    embedding_model="bge-large-zh",
    embedding_dim=1024,
)

# 显式指定后端（跳过探测）
config = HConfig(
    embedding_base_url="http://127.0.0.1:8101",
    embedding_backend="openai",
)
```

### 直接操作各层级

```python
from hierarchical_retrieval import HConfig, NomicEmbedding, CloudCache

emb = NomicEmbedding(HConfig(embedding_base_url="http://127.0.0.1:8101"))
cache = CloudCache(emb)

# 手动存全文
entry_id = cache.store("长对话全文...", metadata={"date": "2026-08-06"})

# 按需检索
results = cache.search("相关问题", top_k=5)
```

### 批量写入

```python
conversations = [
    {"text": "对话1...", "metadata": {"src": "a"}},
    {"text": "对话2...", "metadata": {"src": "b"}},
]
hr.ingest_batch(conversations)
```

### 查看系统状态

```python
status = hr.status()
# {
#     "embedding_model": "bge-m3:latest",
#     "cloud_cache_entries": 4,
#     "key_sentence_count": 12,
#     "topic_domains": 3,
#     "domains": [{"id": "td_xxx", "name": "...", "entries": 2}, ...]
# }
```

### 从 Ollama 迁移到 llama.cpp

存量存储无需重建（向量等价，余弦 > 0.9999）：

1. 起 llama-server（`--embedding --pooling cls`，加载同一 bge-m3 GGUF）；
2. `HR_EMBED_URL` 指到新端口（如 8101）；
3. 重启 api_server。`/health` 的 `embedding_backend` 应变为 `openai`。
4. Ollama 可卸载，模型 blobs 可删（`~/.ollama/models` 目录，先确认无其他模型依赖）。

---

## 安全注意事项

`/v1` 对话代理会接收并缓存完整对话内容，默认部署形态按"仅本机使用"设计（v0.3 起对齐实现）：

- **默认仅本机监听**：api_server 与 llama-server 均默认 `127.0.0.1`；
- **可选 Bearer 鉴权**：设置环境变量 `HR_API_TOKEN=<密钥>` 后，除 `/health` 外的接口均要求 `Authorization: Bearer <密钥>` 请求头。LobeChat 接入时把"API Key"填成同一个值即可；不设置则不鉴权（仅本机监听时风险可控）；
- **如需局域网/远程访问**：把 `--host` 改为 `0.0.0.0`，**并务必同时设置 `HR_API_TOKEN`**——代理转发含全部对话明文，不应无鉴权暴露到非本机网络；
- **跨域**：CORS 保持 `allow_origins=["*"]` 但不带凭证；
- **数据落盘位置**：全部数据（全文、关键句、向量索引）写在本地磁盘 `storage_root` 目录下，不上传任何远端服务。

---

## 常见问题

**Q: 启动时报 "无法探测 Embedding 服务"？**

A: llama.cpp 路线确认 llama-server 已带 `--embedding` 启动且 `/v1/models` 可达（curl 一下）；Ollama 路线确认 `ollama serve` 在跑。`HR_EMBED_URL` 端口写错是最常见原因。

**Q: llama.cpp 下 embedding_backend 一直显示 openai，我明明想用 Ollama？**

A: 这就是正确的：`openai` 指 OpenAI 兼容协议（llama.cpp），`ollama` 指 Ollama 协议。auto 探测按 `/api/tags` 是否 200 判定。想强制可设 `HR_EMBED_BACKEND=ollama`。

**Q: 所有对话被归入同一话题？**

A: 通常是相似度阈值过低。默认阈值（`topic_min_similarity` = 0.62）按 bge-m3 中文分布选定；若仍出现误并，可继续调高该值。

**Q: 检索结果关键句为空？**

A: 检查是否写入了数据（`hr.status()`），并确认查询与已存内容语义相关。无匹配话题时会自动降级为全局检索。

**Q: 如何重置所有数据？**

A: 删除 `storage_root` 目录（默认 `./hierarchical_storage` 或 api_server 的 `./hierarchical_api_storage`）。

**Q: 支持 GPU 加速吗？**

A: 支持。faiss 侧装 `faiss-gpu` 替代 `faiss-cpu`；推理侧 llama.cpp 直接下 CUDA 预编译包即可（Ollama 同理自动用 GPU）。

**Q: 显存不够同时跑嵌入 + 对话模型怎么办？**

A: 在共享嵌入服务上使用[低显存运行](#低显存运行)中的 CPU 配置。对话后端可通过 `HR_CHAT_BACKEND` 单独指定。需要测量显存时，请分别查看嵌入服务和对话服务的进程。

---

## Changelog

- **0.6.0（2026-10-19）** — llama.cpp 后端支持：`NomicEmbedding` 双后端自动探测（llama.cpp /v1/embeddings + Ollama /api/embeddings）；api_server 对话代理支持 OpenAI 协议转发（llama.cpp /v1/chat/completions，含流式 SSE）；新增 `HR_EMBED_URL` / `HR_EMBED_BACKEND` / `HR_CHAT_BACKEND_OPENAI` 环境变量；`/health` 暴露 `embedding_backend`。实测 Ollama↔llama.cpp 向量余弦 0.999991，存量存储无缝迁移。
- **0.5.0** — bge-m3 迁移：嵌入模型 nomic-embed-text(768d) → bge-m3(1024d)，阈值按中文分布重定（0.55/0.55/0.62），索引重建。
- **0.4.0** — 性能与代理修复（B1 补录窗口 / M5.1 截断装配 / M7 先过滤后补 / N-perf 增量落盘）。
- **0.3.0** — 安全对齐（默认 127.0.0.1 / Bearer 鉴权 / CORS 规范化）。
- **0.2.0** — 首个公开版本：三级架构 + Ollama 嵌入 + OpenAI 兼容代理。

---

## License

[MIT](LICENSE)
