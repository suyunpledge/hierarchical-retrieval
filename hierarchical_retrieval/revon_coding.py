"""Opt-in, per-Agent HR integration for mixed programming sessions in Revon."""

import json
import re

from .keystone_prefix import _exchanges, _receipt, enable_memory_prefix

# Append once in Revon's existing task envelope. No tool is forced or hidden.
RULES = (
    "按需查共享库。历史决定和更正以当轮核实的原话为准，旧摘要只用于定位。"
    "本轮已明确的新需求直接按用户指示处理，不必在历史中寻找相同指令。"
    "无新线索不要反复检索。涉及历史歧义时先澄清。"
    "只在明确要求记录时写入记忆。指定原样回复时不要加标点。"
)

_PROJECT_TOOLS = frozenset(
    {
        "read_file",
        "read_range",
        "edit_file",
        "write_file",
        "apply_patch",
        "list_dir",
        "grep",
        "find_files",
        "file_outline",
        "run_tests",
        "run_check",
    }
)
_MEMORY_TOOLS = frozenset(
    {
        "topic_note",
        "topic_recall",
        "topic_list",
        "topic_open",
        "topic_back",
        "topic_search",
        "topic_source",
        "topic_locate",
    }
)

# Revon can insert a one-shot reminder inside an otherwise complete tool turn.
# It is not a new task. Only recognise the host's precise read-streak format.
_STREAK = re.compile(
    r"<system-reminder>\n工具 topic_(?:recall|locate|search) 在最近 [678] 次调用里占了 [678] 次："
    r"检查已有结果是否足以作答，或是否还有新的输入需要处理。\n</system-reminder>"
)


def enable_coding_memory(agent):
    """Use before the first run. Preserve the host's own prompt and permissions."""
    from revon.loop import Agent

    if not isinstance(agent, Agent):
        raise TypeError("Expected a Revon Agent")
    enable_memory_prefix(agent)
    if RULES not in agent.extra_system.split("\n\n"):
        agent.extra_system = "\n\n".join(filter(None, (agent.extra_system, RULES)))
    agent.compactor.coding = True


def _inspect(turn):
    """Inspect receipts in mixed batches. Only transform copies used for the excerpt."""
    by_id = {}
    history = []
    revisions = {}
    coding = False
    for msg in turn:
        if msg["role"] == "assistant":
            for call in msg.get("tool_calls") or ():
                fn = call.get("function")
                if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                    return None
                name = fn.get("name", "")
                if name not in _PROJECT_TOOLS and name not in _MEMORY_TOOLS:
                    return None
                coding |= name in _PROJECT_TOOLS
                by_id[call["id"]] = call
        elif msg["role"] == "tool":
            call = by_id.pop(msg.get("tool_call_id"), None)
            proof = _receipt(call, msg)
            if proof:
                kind, key, rev = proof
                # A batch can fetch current and earliest in either order.
                revisions[key] = max(revisions.get(key, 0), rev)
                if kind != "write":
                    # Do not copy a once-current answer into a later user role.
                    # Keep the full source in the archive and in the live exchange.
                    ref = json.dumps(
                        {"archived_source": list(key)}, ensure_ascii=False, separators=(",", ":")
                    )
                    msg = {**msg, "content": ref}
        history.append(msg)
    return history, revisions, coding


def project_coding(native, messages, prefix, pins, target, sent, validate, *, layout_fits=None):
    """Keep complete sent opening registrations and the whole active programming turn.

    Only use Revon's own bounded excerpt for the middle, with its file provenance,
    artifact handles, test failures and invalidation by intervening edits.
    """
    from revon.compaction_notes import excerpt_messages

    if not sent or not prefix or messages[: len(prefix)] != list(prefix) or not validate(messages):
        return None
    turns = []
    for m in messages[len(prefix) :]:
        if m.get("role") not in ("user", "assistant", "tool") or not isinstance(m.get("content"), str):
            return None
        if m["role"] == "user" and not (
            turns
            and turns[-1][-1]["role"] == "tool"
            and m["content"] not in pins
            and _STREAK.fullmatch(m["content"])
        ):
            turns.append([])
        if not turns or (m["role"] != "user" and m["content"] and m["content"] in pins):
            return None
        turns[-1].append(m)
    if len(turns) < 3 or turns[-1][0]["content"] not in pins:
        return None
    active = turns.pop()
    inspected = [_inspect(t) for t in [*turns, active]]
    if any(item is None for item in inspected):
        return None
    if not any(coding for _, _, coding in inspected) or not any(refs for _, refs, _ in inspected):
        return None
    if any(
        not (
            t[-1]["role"] == "assistant"
            and not t[-1].get("tool_calls")
            and any(m["role"] == "tool" for m in t)
        )
        and not (len(t) == 1 and t[0]["content"].startswith("[compacted history;"))
        for t in turns
    ):
        return None

    # Only retain a real contiguous opening. Never anchor file contents or an
    # earlier 'current' answer, or spend the current tool group's room on it.
    first = _exchanges(turns[0])
    live = inspected[-1][1]
    anchored = (
        first
        and len(prefix) + len(turns[0]) <= sent
        and all(kind == "write" and live.get(key, rev) == rev for kind, key, rev in first)
        and native.size(turns[0]) <= (target - native.size(prefix)) // 3
    )
    readers = native.artifact_readers() if native.artifact_readers else ()
    # Prefer the immediate prior exchange for follow-ups before selecting a tool.
    for recent in [1, 0] if len(active) == 1 else [0]:
        tail = (turns[-1] if recent else []) + active
        for start in [1, 0] if anchored else [0]:
            stop = len(turns) - recent
            if start >= stop:
                continue
            middle = [m for notes, _, _ in inspected[start:stop] for m in notes]
            pinned = [t[0] for t in turns[start:stop] if t[0]["content"] in pins]
            summary = excerpt_messages(middle, readers, following=tail)
            result = [
                *prefix,
                *(turns[0] if start else ()),
                *pinned,
                {"role": "user", "content": summary},
                *tail,
            ]
            # A route may reject a candidate that passes the character budget.
            # Try dropping the optional anchor before reverting to a lossy path.
            if (
                native.size(result) <= target
                and validate(result)
                and (layout_fits is None or layout_fits(result))
            ):
                return result
    return None
