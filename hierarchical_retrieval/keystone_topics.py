"""Register branch navigation tools with a host-owned Keystone registry and store."""

import hashlib
import json
import os
from functools import partial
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
                          libraries=(), run_id=None, compact_receipts=False, link_revisions=False,
                          guide_misses=False, recent_paths=None, revision_guard=False):
    """Expose only host-selected libraries, with an independent cursor per Agent.

    With revision_guard=True, return a read-only predicate bound to this workspace
    and library set. No tool, permission or message is added by this option.
    """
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
    attach = recent_paths.bind(registry, storage_root, workspace_id) if recent_paths is not None else None
    _register_tools(registry, stores, workspace_id, default, run_id=run_id,
                    compact_receipts=compact_receipts, link_revisions=link_revisions,
                    guide_misses=guide_misses, attach_paths=attach)
    if recent_paths is not None:
        recent_paths.link(registry)
    if revision_guard:
        def current(subject, revision):
            bank, topic, source = subject
            store = stores.get(bank)
            return store is not None and store.is_current_note(workspace_id, topic, source, revision)
        return current


def _guide_miss(result):
    """Advise on an unproductive lookup without changing its status or evidence."""
    if result.get("status") != "missing":
        return result
    return {
        **result,
        "next_step": (
            "停止对同一需求换词检索。若用户已给出完整代码修改要求，"
            "所需依据就是本轮用户原话和当前文件，接下来按要求改代码并测试。"
            "若必须查证旧决定，先向用户澄清，获得新线索再查。"
        ),
    }


def _recall_note(link_revisions, stores, workspace_id, query, version="current", clue=None):
    """Resolve an old clue to one named note and read the requested revision."""
    from .core.library_routing import locate_topics

    if version not in ("current", "earliest"):
        raise ValueError("version 须为 current 或 earliest。")
    found = locate_topics(stores, workspace_id, query, clue)
    if found["status"] != "located":
        return found
    library, topic = found["library"], found["topic"]
    item = stores[library].source_message(
        workspace_id, topic, found["message_id"],
        latest_note=version == "current", earliest_note=version == "earliest",
    )
    if found["topic_revision"] != item["topic_revision"]:
        return {"status": "retry", "reason": "定位期间记录已更新，请重新查询。"}
    if item["kind"] != "note" or not item["source"]:
        # No stable subject connects this source to other revisions.
        return {**found, "reason": "仅匹配到原始线索，缺少关联版本的来源名。"}
    if len(item["content"]) > 1800:
        return {**found, "message_id": item["message_id"], "revision": item["revision"], "version": version}
    receipt = {"status": "found", "version": version, "library": library, "topic": topic}
    if link_revisions and found["revision"] != item["revision"]:
        # The matched pointer and the selected edit share a named source.
        # Explain this jump without repeating any superseded value or query text.
        selected = "现行" if version == "current" else "最早"
        receipt["via"] = f"线索命中同一来源的修订{found['revision']}，以下为{selected}原话。"
    return {**receipt, **item, "chars": len(item["content"])}


def _register_tools(registry, stores, workspace_id, default, run_id=None, compact_receipts=False,
                    link_revisions=False, guide_misses=False, attach_paths=None):
    # Revon and a legacy Keystone can coexist in one host. ToolEffect must
    # belong to the same runtime as the supplied registry, including subclasses.
    if any(base.__module__ == "revon.tools" for base in type(registry).__mro__):
        from revon.policy import ToolEffect
        from revon.tools import ToolResult, ToolSpec
    else:
        try:
            from keystone.policy import ToolEffect
            from keystone.tools import ToolResult, ToolSpec
        except ModuleNotFoundError as exc:
            if exc.name not in {"keystone", "keystone.policy", "keystone.tools"}:
                raise
            from revon.policy import ToolEffect
            from revon.tools import ToolResult, ToolSpec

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
        if default is not None:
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

    def wrap(fn, *, all_libraries=False, recall=False):
        def invoke(args, ctx):
            try:
                params = dict(args)
                if all_libraries:
                    result = fn(stores, workspace_id, **params)
                    if guide_misses:
                        result = _guide_miss(result)
                    if recall and attach_paths is not None:
                        result = attach_paths(result, params, ctx)
                else:
                    name = params.pop("library", default) if default is not None else None
                    if name not in stores:
                        raise ValueError("此 Agent 未绑定该记忆库。")
                    result = fn(stores[name], **params)
                    if name is not None:
                        result = {**result, "library": name}
            except (ValueError, KeyError, TypeError) as exc:
                return ToolResult(False, error=str(exc))
            separators = (",", ":") if compact_receipts else None
            return ToolResult(True, json.dumps(result, ensure_ascii=False, separators=separators))

        return invoke

    text = {"type": "string"}
    number = {"type": "integer"}
    if default is not None:
        from .core.library_routing import locate_topics

        clues = {
            "query": {"type": "string", "description": "用户给出的事件线索，旧地点或旧值也可"},
            "clue": {"type": "string", "description": "可选，用户澄清时追加的线索"},
        }
        recall_description = (
            "查询决定或更正首选。跨话题按来源读指定版本。found 已含完整原话，直接回答。"
            "仅 located 需用 topic_source 展开。clarify 时询问用户。"
        )
        if guide_misses:
            recall_description = (
                "仅在任务依赖已登记的决定时，按来源读取指定版本。本轮用户给出的新需求无需查库验证。"
                "开场登记只作历史线索。found 已含完整原话，继续原任务。仅 located 需 topic_source 展开。"
                "clarify 时询问用户。缺少新线索不要重复查空的请求。"
            )
        if attach_paths is not None:
            recall_description += " prior_edits 是该来源上次修改的相对路径，仅供定位。直接读相关文件核实。"
        registry.register(
            ToolSpec(
                "topic_recall",
                recall_description,
                wrap(partial(_recall_note, link_revisions), all_libraries=True, recall=True),
                read_only=True,
                schema={
                    "type": "object",
                    "properties": {**clues, "version": {
                        "type": "string", "enum": ["current", "earliest"],
                        "description": "现行或以旧线索问现在用 current（默认），最早登记用 earliest",
                    }},
                    "required": ["query"],
                    "additionalProperties": False,
                },
            ),
            trusted=True,
            effect=ToolEffect.READ,
        )
        registry.register(
            ToolSpec(
                "topic_locate",
                "按物件、动作等线索定位原始出处。查更正和最早版本用 topic_recall。located 返回单条来源指针，"
                "须用 topic_source 按返回的库、话题和消息编号核对原文；clarify 时问动作等区别，保留原查询用 clue 补充。",
                wrap(locate_topics, all_libraries=True),
                read_only=True,
                schema={
                    "type": "object",
                    "properties": clues,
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
            "保存原话，可新建话题。source 用事项的稳定名称，后续更正沿用同名，不同事项分别命名。",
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
            "展开 located 或搜索返回的 message_id，长原文按偏移续读。",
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
        if default is not None and name == "topic_search":
            desc += " 话题不明或查询某版决定时先用 topic_recall。"
        if default is not None and name == "topic_source":
            desc += " topic_recall 返回 found 时已读完。"
        if len(stores) > 1:
            if name in {"topic_list", "topic_source"}:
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
