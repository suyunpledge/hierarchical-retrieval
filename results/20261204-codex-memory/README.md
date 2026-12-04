# Codex 跨会话记忆与本机 Agent 接入验收

2026-12-04，Windows。使用已经登录的 Codex CLI 运行真实问答，模型为 `gpt-6-astra`。当前账号调用 `gpt-6.2-sol` 时返回不支持该模型。短记忆由本地 SQLite 提供，原文索引使用本机 llama.cpp 上的 BGE-M3（1024 维）。测试材料是专门编写的一份交接决定及一段风塔手册。

## Codex 的实际回答

| 场景 | 修复前 | 修复后 |
| --- | --- | --- |
| 在 A 项目记下交接，原会话改口。关闭后用旧地名问现行安排 | 两次读取均返回第 1 版，答柳岸桥、R4M-27 | 一次读取返回第 2 版，答云帆仓、V9K-63 |
| 同一旧地名，明确问当时原始安排 | 已给出地名仍要求补充物件 | 一次读取第 1 版，答柳岸桥、R4M-27，并给出旧原话 |
| 空会话问“刚才那一项到底改成什么了”，再补充物件及事项 | 首轮澄清。补线索后第一次查无结果，模型用了三次工具才答对 | 首轮澄清。补线索后一次工具调用即取回第 2 版，两项均正确 |
| 在 A 项目登记风塔手册，换新会话，把“间歇性啸叫”改述为“偶尔尖鸣” | 首次文档调用未在 180 秒内完成 | 文档写入有回执。新会话一次查询找全“灰环的偏摆幅度、檀木簿、蓝色方签”，并引用原文段落 |
| 在 B 项目查 A 的样机去向 | — | 两次短记忆查找和一次文档检索均无记录，模型明确回答无法确认 |

决定的修复发生在读取阶段。旧地名可以定位到旧句，随后按同一库、话题和事项名读当前更正。历史查询沿用匹配到的原句。另一次漏查来自“那一项”拆出的“那一”和“一项”，导致检索要求后续证据还要印证这个空指代。文档卡顿发生在 Windows 原生 FAISS 模块的首次加载。现在先加载原生库，再开始读取 MCP 标准输入。

真实问答从 `codex exec --json` 的工具完成事件和最终回答提取。更正和澄清使用 `exec resume`，跨会话问题使用全新的进程和聊天。逐问记录包含使用的查询、回执、最终回答和 Codex 自报的 token 用量。这几组问答不足以估算长周期准确率或缓存命中收益。[逐问记录](codex-qa.json)

## Windows 本机客户端

按客户端、发行版或运行时计 39 个；按独立配置计 43 份。StepClaw 的五个工作区算一个客户端。Docker Agent 通过独立的 `hierarchical-memory.yaml` 配置使用本机 Ollama 的 `qwen3:8b`。Revon 和 Pledge Keystone 使用同一个本地能力目录。Codex 随项目工作目录切库，其他客户端默认各用自己的库。

| 验收方式 | 本次所见 |
| --- | --- |
| 模型实际使用工具回答问题 | Codex，见上表 |
| 客户端命令或界面核对 | Claude Code、OpenCode、Factory Droid 报告已连接。Hermes、OpenClaw、Docker Agent 列出记忆工具。Cherry Studio 显示已连接及四项工具，另从其本地数据库核对启动参数。StepCode 可读回注册项。|
| Skill 调用 | AutoClaw 在“我的 Skills”中显示 `hierarchical-memory` 已启用；Revon 将此能力列为受信任。两者及 StepClaw 五个工作区均通过技能中的 MCPorter 命令查询并得到真实回执。 |
| 其余持久化配置 | Cursor、Kiro、VS Code、Visual Studio、VSCodium、Antigravity、Kimi Code、Qoder 两个发行版、CodeBuddy、WorkBuddy 两个发行版、TRAE 三个发行版、ZCode、Kilo、Pi、Devin/Cascade、OpenHands、Codely/Tuanjie Cowork、Cline、MiniMax Code、GitHub Copilot CLI、天枢、DeepSeek Harness、Claude Desktop。 |

逐份读回启动命令，以 MCP 客户端初始化服务、列出四个工具，并用一个未入库的查询验证 `recall` 返回 `missing`。这一步验证各个入口能启动和执行查询；各宿主模型是否会主动选用记忆工具，目前有真实对话记录的是 Codex。Visual Studio 采用用户级 `.mcp.json` 中的 `servers` 配置。[逐项结果](host-probes.json) · [Visual Studio MCP 配置](https://learn.microsoft.com/en-us/visualstudio/ide/mcp-servers?view=visualstudio)

Kimi 普通桌面版和 Gemini 的登录界面按要求跳过。智谱清言的客户端有技能商店和技能管理，本次未确认本机 stdio 接口。豆包的安装目录存在，但启动后未取得可操作的插件窗口，且其本地数据目录指向的磁盘位置已失效。对 Anvil、SWE-agent、本机只有单个聊天节点的 LangGraph 对话助手、AI 圆桌、Project Hub、独立 ChatGPT 和 Microsoft Copilot，也未确认可直接登记本机 stdio 的入口。PyCharm 的桌面快捷方式目标已失效。桌面聊天橱窗、智能体工作台等复用已检查的宿主。

## 复验

在安装了 `.[codex,dev,api]` 及项目指定 Keystone 测试依赖的环境中运行 `python -m pytest -q`。本轮完整回归为 407 通过，4 条警告。新增测试覆盖同事项的新旧版本、澄清补充、同话题其他事项、跨项目隔离，以及在 stdio 连接保持打开时首次索引和检索。真实模型问答的步骤见[项目首页](../../README.md#接入-codex-或其他本地-mcp-客户端)。
