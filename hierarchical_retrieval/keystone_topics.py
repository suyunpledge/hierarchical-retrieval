"""Register branch navigation tools with a host-owned Keystone registry and store."""

import hashlib
import json
import os
from pathlib import Path

from .libraries import library_root

def keystone_workspace_id(home, workspace, session_path=None):
    """Stable across CLI starts in the same profile/project, isolated for explicit session logs."""
    paths = (home, workspace) if session_path is None else (home, workspace, session_path)
    canonical = [os.path.normcase(str(Path(path).expanduser().resolve())) for path in paths]
    digest = hashlib.sha256(json.dumps(canonical, ensure_ascii=False).encode("utf-8")).hexdigest()
    return f"keystone-{digest}"


def register_topic_tools(registry, store, workspace_id):
    """Bind the workspace server-side. Importing this module does not require Keystone."""
    _register_tools(registry, {None: store}, workspace_id, None)


def register_memory_tools(registry, storage_root, workspace_id, *, library=None, agent_id=None,
                          libraries=(), run_id=None):
    """Expose only the host-selected libraries; keep the agent's cursor independent in each."""
    from .core.topic_workspace import TopicWorkspaceStore

    default = "default" if library is None else library
    if isinstance(libraries, str):
        raise ValueError("libraries must be a sequence of library names")
    names = tuple(dict.fromkeys((default, *libraries)))
    if None in names:
        raise ValueError("Use 'default' to select the original library")
    stores = {
        name: TopicWorkspaceStore(library_root(storage_root, name), agent_id=agent_id)
        for name in names
    }
    _register_tools(registry, stores, workspace_id, default, run_id=run_id)


def _register_tools(registry, stores, workspace_id, default, run_id=None):
    from keystone.policy import ToolEffect
    from keystone.tools import ToolResult, ToolSpec

    def listing(store):
        return {**store.list_topics(workspace_id), "workspace_id": workspace_id}

    def open_existing(store, topic):
        if topic not in {b["topic"] for b in listing(store)["topics"]}:
            raise ValueError("未找到该话题，请先查看目录。")
        return store.open_topic(workspace_id, topic)

    def note(store, topic, text, source=None, request_id=None):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("请提供要保存的原文。")
        if source is not None and (not isinstance(source, str) or not source.strip()):
            raise ValueError("source 须为非空字符串。")
        if request_id is not None and (not isinstance(request_id, str) or not 1 <= len(request_id) <= 200):
            raise ValueError("request_id 须为 1 至 200 字符。")
        return store.add_note(
            workspace_id, topic, text, source=source, include_messages=False,
            request_id=f"keystone-note:{request_id}" if request_id else None,
            fingerprint=json.dumps([topic, source], ensure_ascii=False),
        )

    def back(store):
        return store.back(workspace_id)

    def search(store, topic, query, limit=5):
        matches = store.search(workspace_id, topic, query, limit)
        if len(stores) > 1:
            # A fuzzy match on the object alone is misleading if the action in
            # the same query is attested only elsewhere. The scoped search
            # never reveals that other location or any of its source material.
            from .utils.text_processor import TextProcessor

            terms = TextProcessor.query_terms(query)
            sufficient = any(terms <= TextProcessor.query_terms(row["quote"]) for row in matches)
            if matches and not sufficient and 0 < len(query.strip()) <= 1000 and len(terms) <= 256:
                located = locate_topics(stores, workspace_id, query)
                if located["status"] == "located" and (
                    stores[located["library"]] is not store or located["topic"] != topic
                ):
                    matches = []
            if not matches:
                return {"topic": topic, "matches": [], "next_tool": "topic_locate",
                        "reason": "本范围没有足以印证该事件的原句。请以用户的动作或物件重新定位。"}
        return {"topic": topic, "matches": matches}

    def source(store, topic, message_id, offset=0, limit=1800):
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 5000:
            raise ValueError("offset 须为非负整数，limit 须在 1 至 5000 之间")
        item = store.source_message(workspace_id, topic, message_id)
        content = item["content"]
        if offset > len(content):
            raise ValueError("offset 超出原文长度")
        end = min(len(content), offset + limit)
        return {
            **item,
            "topic": topic,
            "content": content[offset:end],
            "offset": offset,
            "chars": len(content),
            "next_offset": end if end < len(content) else None,
        }

    def wrap(fn, *, all_libraries=False):
        def invoke(args, ctx):
            try:
                params = dict(args)
                if all_libraries:
                    result = fn(stores, workspace_id, **params)
                else:
                    name = params.pop("library", default) if default is not None else None
                    if name not in stores:
                        raise ValueError("此 Agent 未绑定该记忆库。")
                    result = fn(stores[name], **params)
                    if name is not None:
                        result = {**result, "library": name}
            except (ValueError, KeyError, TypeError) as exc:
                return ToolResult(False, error=str(exc))
            return ToolResult(True, json.dumps(result, ensure_ascii=False))

        return invoke

    text = {"type": "string"}
    number = {"type": "integer"}
    if default is not None:
        from .core.library_routing import locate_topics

        registry.register(
            ToolSpec(
                "topic_locate",
                "未指定库或话题时先按用户的物件、动作、地点等线索定位。located 返回单条来源指针，"
                "须用 topic_source 按返回的库、话题和消息编号核对原文；clarify 时问动作等区别，保留原查询用 clue 补充。",
                wrap(locate_topics, all_libraries=True),
                read_only=True,
                schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "原问中的事件线索"},
                        "clue": {"type": "string", "description": "可选，用户澄清时追加的线索"},
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            ),
            trusted=True,
            effect=ToolEffect.READ,
        )
    tools = [
        ("topic_list", "列出当前聊天工作区的话题、停留位置及活动分支。", listing, {}, ToolEffect.READ),
        (
            "topic_open",
            "打开目录中已经存在的话题，恢复其停留位置。",
            open_existing,
            {"topic": text},
            ToolEffect.WRITE,
        ),
        (
            "topic_note",
            "在指定话题保存一条可回查的进度或更正；可新建话题，保持当前焦点。",
            note,
            {"topic": text, "text": text, "source": text, "request_id": text},
            ToolEffect.WRITE,
        ),
        ("topic_back", "返回前一个话题。", back, {}, ToolEffect.WRITE),
        (
            "topic_search",
            "只在指定话题的关键句中检索，返回匹配原文的消息编号。",
            search,
            {
                "topic": text,
                "query": text,
                "limit": {"type": "integer", "description": "可省略，默认5，范围1至50"},
            },
            ToolEffect.READ,
        ),
        (
            "topic_source",
            "用话题和消息编号展开原始发言。长原文可按返回的下一偏移量继续读。",
            source,
            {
                "topic": text,
                "message_id": number,
                "offset": {"type": "integer", "description": "可省略，默认0"},
                "limit": {"type": "integer", "description": "可省略，默认1800，最大5000"},
            },
            ToolEffect.READ,
        ),
    ]
    if run_id is not None:
        from .core.tool_receipts import ReceiptScope, ToolReceiptStore

        receipts = {store.path: ToolReceiptStore(store.path.parent) for store in stores.values()}

        def resume(store, resource, field):
            scope = ReceiptScope(run_id=run_id, resource=resource, field=field)
            return receipts[store.path].resolve_task_context(scope)

        tools.append(("task_resume", "从当前任务恢复已确认的选择及其工具回执。", resume,
                      {"resource": text, "field": text}, ToolEffect.READ))

    for name, desc, fn, schema, effect in tools:
        required = [key for key in schema if key in {"topic", "query", "message_id", "text", "resource", "field"}]
        if len(stores) > 1:
            if name in {"topic_list", "topic_search", "topic_source"}:
                desc += " 用户没有点明库或话题时（含补充线索的追问），先用 topic_locate 查证来源。"
            schema["library"] = {"type": "string", "enum": list(stores), "description": f"默认库 {default}"}
        registry.register(
            ToolSpec(name, desc, wrap(fn), read_only=effect == ToolEffect.READ, schema={
                "type": "object", "properties": schema,
                "required": required,
                "additionalProperties": False,
            }),
            trusted=True,
            effect=effect,
        )
