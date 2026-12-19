# HR · Agent 的跨会话记忆层

**开发者预览** · Python · [MIT 许可证](LICENSE)

用户把订单从琥珀色批次改成青色批次。工具刚做好青色包裹，会话就关了。新 Agent 收到的指令是“接手上次任务，查回决定和回执，把准备好的包裹发出去”。指令里没有批次、版本或包裹编号。它从 HR 查出第二次决定，用对应回执里的包裹编号生成发运清单。

HR（Hierarchical Retrieval，分级检索）让 Agent 在本地保存两类材料。聊天和文档按话题、关键句与原文组织，回答时可以回查出处。工具任务则保存用户选择、版本和执行回执，供同一任务的下一个 Agent 接手。

多个 Agent 也可以接入同一个话题。写入 Agent 在 `ops` 库更正了收货柜台，另一个 Agent 就能切到 `ops` 回查更正原话。只绑定 `lab` 库的 Agent 在同名工作区和话题下查不到这条记录。

## 接入 Codex 或其他本地 MCP 客户端

在项目根目录用 Python 3.10 或更高版本建立长期保留的虚拟环境。下面是在 Windows PowerShell 中接入 Codex 的命令。文档检索默认使用本地 Ollama 的 `bge-m3:latest`，简短决定和更正直接写入 SQLite。

```powershell
py -3.12 -m venv .venv
$memoryPython = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $memoryPython -m pip install ".[codex]"
ollama pull bge-m3
codex mcp add hierarchical_memory -- $memoryPython -I -m hierarchical_retrieval.codex_mcp
codex mcp get hierarchical_memory
```

打开同一项目的新 Codex 会话，说“记住晨间交接在柳岸桥”，再说“更正，晨间交接改到云帆仓”。关闭会话，从同一项目新开一次，问“之前约在柳岸桥的那次，现在去哪里？” 可以从工具调用里核对 `recall` 返回的更正原话和版本。要查旧稿，可以问“当时在柳岸桥的原始安排是什么？” 长资料由 `index_document` 写入，`search_documents` 返回段落和出处。

其他 stdio 客户端将 `command` 设为同一个 Python 的绝对路径，`args` 设为 `["-I", "-m", "hierarchical_retrieval.codex_mcp"]`。默认按服务启动时的工作目录分库。桌面宿主可以追加 `--project` 和固定的绝对路径；需要共享记忆的客户端使用同一路径。已有 OpenAI 兼容的本地嵌入服务可通过 `--embedding-url` 指定地址，用 `HR_EMBED_BACKEND=openai` 选择协议。向量维度默认 1024。

Windows 宿主默认让 OpenBLAS 使用一个线程，已有的显式线程配置优先。Ollama 默认用 CPU 生成嵌入，最后一次请求后保留模型 30 秒。需要 GPU 吞吐时可设 `HR_OLLAMA_EMBED_DEVICE=auto`；`HR_OLLAMA_EMBED_KEEP_ALIVE_SECONDS` 可调整驻留时长。使用 llama.cpp 时，在共享嵌入服务上设置设备和空闲卸载。[低显存启动命令](GUIDE.md#低显存运行)

[本机 Codex 跨会话实测与桌面客户端验收](results/20261204-codex-memory/README.md)

[Windows 多会话内存与嵌入显存对照](results/20261205-memory-footprint/README.md)

同一 MCP 会话连续查文档时，会在项目锁内按需核对全文、关键句和当前话题的向量索引。能从版本记录直接回答时，跳过嵌入后端探测、关键句索引和话题注册表。普通检索按内容摘要和向量维度复用注册表，另一个 Agent 更新后按需重读。旧版双文件索引核对两个文件的内容。每个 MCP 服务实例的注册表和索引共用 16 个缓存位，合计按磁盘大小计 32 MiB，空闲 30 秒后释放引用。实际进程内存还包含 FAISS、Python 对象和本轮检索材料。[双 Agent 共库的加载、耗时与内存实测](results/20261206-mcp-index-reuse/report.md)

查文档里的数值版本时，可问“星槎射电望远镜本次观测的同步脉冲周期现在是多少？”或“最早是多少？”，追问的工具参数也应带上事项和字段。如果召回片段能确认同一标题、字段和单位的原始值及明确更正，`search_documents` 会把所问版本的原句放在第一位，并附上 `document_version`。同一事项的更正沿用原记录标题，追加“更正”或“再次更正”即可。
[两次更正后的版本排序对照](results/20261208-document-version-order/report.md)

普通文档也支持负责人、文件或路径、方案与任务状态。先写入“青山项目：验收负责人为林明。”，再写入“青山项目更正：验收负责人改为沈青。”。问“青山项目验收负责人现在是谁？”可以读回更正。追问“最早是谁？”时，将已确认的完整问题传给 `anchor_query`。后台整理短记录，读取时会补查刚提交的更正。

使用话题接口时可设 `HR_TOPIC_HOT_PREFIX=1`。Agent 客户端调用 `turn.agent_memory_parts()`，把稳定资料放在本轮问题之前，将增量证据和更正随工具结果返回。使用 MiMo 时，工具返回后可在末尾重申本轮问题和输出格式。[双话题 MiMo 对照与逐问结果](results/tim-agent-memory/report.md)

无状态客户端每次自行发送本轮问题时，可调用 `head, tail = turn.agent_memory_parts(stateless_question=question)`。将 `head` 按原角色放在提问前，工具返回本次检索引文和 `tail`。连续的开场附件可共用缓存断点，已完成的问答按原顺序回放。只有与所传问题完全相同的末条用户消息才会从工具材料中省去。已有会话历史的客户端使用默认调用。[MiMo 多附件与本机检索对照](results/agent-cache-reuse/report.md)

Keystone 的 `register_memory_tools` 提供只读工具 `topic_recall`。给同一事项的多次更正沿用稳定的 `source`，Agent 就能用旧地点查现行决定，或按要求核对最早版本。两位 Agent 在新话题上交替工作 56 轮，MiMo 输入缓存命中率为 92.19%，36 次查询均答对且有对应原话。压缩频繁时命中率曾降至 78.40%。[自主选工具实测、压力测试和复现步骤](results/keystone-mimo-autonomous/report.md)

频繁压缩的 Keystone 会话可以[按 Agent 启用前缀保留](GUIDE.md#keystone-压缩时保留前缀)。在另一组 56 轮同题对照中，软预算为 4,000 字符时，缓存命中率从 85.73% 升至 88.27%，未缓存输入减少 18.0%，36 次查询最终都答对并核验了原话。2,000 字符下仍有明显波动。[压缩前后逐轮对照与限制](results/keystone-prefix/report.md)

在本机 Revon 的 48 轮 Python 编程实验中，两位 MiMo Agent 共用一个项目和记忆库，自主选择工具创建文件、修改代码、跑测试并核对更正。采用 6,000 字符配置的两次实测命中率为 93.90% 和 94.20%，连续 8 轮最低为 91.04% 和 91.59%。最后一次 48 轮均通过任务检查，首轮命中率只有 77.47%。增加预算可能推高总输入，完整复用前缀仍可能出现零命中。[按 Agent 接入](GUIDE.md#revon-编程任务与共享记忆) · [预算对照、逐轮回执与限制](results/revon-coding/report.md)

在 OpenClaw-CN 的 6,564 个文件上，两位 Agent 交替实现和验证四项需求。最后一组 48 轮固定与动态预算对照中，命中率从 91.51% 升到 92.58%。总输入增加 3.09%，未缓存输入减少 9.94%，按 MiMo 实收用量折算的总费下降 4.64%。两边 12 次版本交接均正确。动态组另有一次改测试前漏查共享库，严格通过 47/48。动态预算按 Agent 选择启用。[接入方法](GUIDE.md#把价格和工具开销一起计入) · [18 组实测、错例和复现步骤](results/revon-openclaw/report.md)

## 准备本地演示环境

需要 Python 3.12、Git 和正在运行的本地 Ollama。在项目根目录运行 `python -m venv .venv`。PowerShell 中用 `.\.venv\Scripts\Activate.ps1` 激活，macOS 或 Linux 用 `source .venv/bin/activate`。然后安装两个演示共用的固定版本 Keystone 并下载模型。

```sh
python -m pip install -e ".[api]"
python -m pip install "git+https://github.com/suyunpledge/pledge-revon.git@f2abc6e218c46ef87bbab28fb3ccf1297539af63"
ollama pull qwen3:8b
```

## 复现 Keystone 切库与共享记忆

```sh
python examples/keystone_shared_memory.py --output shared-memory-run.json
```

脚本使用新的临时库与三个独立 Keystone 进程。每次生成两个不同的六位编号。两个读者都从空聊天历史开始，收到的提问中没有编号。打开本次生成的 `shared-memory-run.json`，可以按顺序核对实际传给工具的参数和读回的原话。

| 进程 | 在记录中核对什么 |
| --- | --- |
| `writer` | 在 `ops` 的“分拣交接”话题两次调用 `topic_note`，先记录柜台编号，再写入作废旧编号的更正。 |
| `shared` | 默认库是 `lab`。按提示切库，`topic_search` 和随后展开原文的 `topic_source` 两次都传入 `library="ops"`。查看展开结果的 `revision` 和 `content`，应是第 2 版原话，最终回答应只含新编号。 |
| `isolated` | 只绑定 `lab`。在相同工作区检索同一话题，工具返回 `library="lab"` 和 `matches=[]`，最终回答 `NO_RECORD`。 |

如果共享读者只凭搜索摘要作答，演示宿主会在当轮提示它补读一次，只给出本次实际命中的 `message_id`、库和话题。`source_followup` 保留首次回答和补读指令。补读后仍未打开更正原话，即使编号答对，这项验收也会失败。

JSON 中的 `traces` 保存三个进程的提问、工具往返和回答。六项检查全部通过时，`passed` 为 `true`。默认 Ollama 地址为 `http://127.0.0.1:11434`，自定义服务可用 `--ollama-url` 指定。[切库演示源码](examples/keystone_shared_memory.py) · [本次预览实跑记录](examples/keystone_shared_memory_result.json)

## 复现关闭会话后的任务接管

```sh
python examples/keystone_handoff.py
```

脚本会打印本次运行目录。第一个 Keystone 进程处理两次用户指令，在本地准备包裹并将决定、版本和回执写入 SQLite，然后退出。第二个进程使用独立的主目录、工作目录和空聊天历史。它能调用两个工具，分别用于读取交接记录和写入本地发运清单。包裹和回执编号每次随机生成。

打开运行目录即可核对三个文件。

| 文件 | 核对什么 |
| --- | --- |
| `first.json` | 用户两次指令以及准备工具分别返回的包裹和回执编号 |
| `second.json` | 第二个进程的首条指令、零条历史消息、实际读取的决定以及下一次工具调用 |
| `second/workspace/dispatch.json` | 最终写出的批次、包裹和回执编号，三项都应与第二次准备结果一致 |

`result.json` 中的 `passed` 汇总独立校验。校验失败时脚本以非零状态结束。演示只在本机写文件，复跑会创建新目录。代入其他模型后也能用相同口径验收。[演示源码](examples/keystone_handoff.py) · [一次实跑的工具记录](examples/keystone_handoff_result.json)

## 接入自己的 Agent

- **选择库和工作区。** 宿主为每个 Agent 绑定可用的库。共享资料的 Agent 使用相同库和工作区，各用一个稳定的 `agent_id`，就能读到共同的原句和更正，同时保留各自的当前话题与待澄清问题。[HTTP 请求头与 Keystone 注册示例](GUIDE.md#多库与共享工作区)
- **保存执行结果。** 宿主为任务绑定稳定的 `run_id`，在工具返回时把资源、字段、版本、执行状态和原始回执编号写入 `POST /tool-receipts`。用户改口时再写入一条有新版本号的选择记录。
- **接管后继续。** 新 Agent 以同一任务的选择范围调用 `POST /task-context/resolve`。结果包含用户选定的目标与对应回执。遇到多个候选、记录冲突或结果未明时，宿主可以据返回状态要求澄清或核对上游。[接口验收用例](tests/test_task_context.py)
- **从对话找原文。** 将对话或文档送入 `/ingest`，用 `/retrieve` 按话题寻找关键句，再读取关联原文。向量检索支持 llama.cpp 和 Ollama。切库演示使用 SQLite 话题记忆，任务接管演示使用结构化回执，两者都无需下载嵌入模型。[部署、检索与 API 手册](GUIDE.md)

## 预览版验证到了哪里

多库对照中，24 次检索全部只返回所选库的证据。两个 Agent 在同一工作区切回各自话题时正确续接 24/24 次。同一话题被另一个 Agent 更正后，12/12 次过时提交都被拒绝。报告另列出切库工具记录、检索结果缓存与模型输入前缀复用的分项计数。[多库检索与共享记忆实验报告](results/20261202-agent-memory/report.md)

本地 Keystone 与 `qwen3:8b` 在两个全新目录各跑一次，两次接管均通过全部五项检查。第二次运行中，新 Agent 读回第 2 版决定 `choice-2`，发运清单上的回执编号与青色包裹一致。[实跑结果](examples/keystone_handoff_result.json)

这个演示覆盖有明确任务和执行回执的本地交接。跨天模糊指代与远端业务写入需要单独验证。对长文本检索感兴趣，可以查看另一组 40 个留出章节的实验，报告同时列出了答全率、输入成本和缓存条件。[章节检索对照](results/20261127-final-comparison/report.md)
