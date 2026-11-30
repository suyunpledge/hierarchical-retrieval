# HR · Agent 的跨会话记忆层

**开发者预览** · Python · [MIT 许可证](LICENSE)

用户把订单从琥珀色批次改成青色批次。工具刚做好青色包裹，会话就关了。新 Agent 收到的指令是“接手上次任务，查回决定和回执，把准备好的包裹发出去”。指令里没有批次、版本或包裹编号。它从 HR 查出第二次决定，用对应回执里的包裹编号生成发运清单。

HR（Hierarchical Retrieval，分级检索）让 Agent 在本地保存两类材料。聊天和文档按话题、关键句与原文组织，回答时可以回查出处。工具任务则保存用户选择、版本和执行回执，供同一任务的下一个 Agent 接手。

## 自己跑一次接管

需要 Python 3.12、Git 和正在运行的本地 Ollama。先在项目根目录创建并激活 Python 虚拟环境，然后运行以下命令。Keystone 固定到本次演示使用的提交。

```sh
python -m pip install -e ".[api]"
python -m pip install "git+https://github.com/suyunpledge/pledge-revon.git@f2abc6e218c46ef87bbab28fb3ccf1297539af63"
ollama pull qwen3:8b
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

- **保存执行结果。** 宿主为任务绑定稳定的 `run_id`，在工具返回时把资源、字段、版本、执行状态和原始回执编号写入 `POST /tool-receipts`。用户改口时再写入一条有新版本号的选择记录。
- **接管后继续。** 新 Agent 以同一任务的选择范围调用 `POST /task-context/resolve`。结果包含用户选定的目标与对应回执。遇到多个候选、记录冲突或结果未明时，宿主可以据返回状态要求澄清或核对上游。[接口验收用例](tests/test_task_context.py)
- **从对话找原文。** 将对话或文档送入 `/ingest`，用 `/retrieve` 按话题寻找关键句，再读取关联原文。向量检索支持 llama.cpp 和 Ollama。上面的接管演示只使用结构化回执，无需下载嵌入模型。[部署、检索与 API 手册](GUIDE.md)

## 预览版验证到了哪里

本地 Keystone 与 `qwen3:8b` 在两个全新目录各跑一次，两次接管均通过全部五项检查。第二次运行中，新 Agent 读回第 2 版决定 `choice-2`，发运清单上的回执编号与青色包裹一致。[实跑结果](examples/keystone_handoff_result.json)

这个演示覆盖有明确任务和执行回执的本地交接。跨天模糊指代与远端业务写入需要单独验证。对长文本检索感兴趣，可以查看另一组 40 个留出章节的实验，报告同时列出了答全率、输入成本和缓存条件。[章节检索对照](results/20261127-final-comparison/report.md)
