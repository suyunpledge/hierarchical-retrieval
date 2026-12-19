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

# Optional, static guidance. Do not inject cost estimates into the live chat.
FOCUSED_STEPS = (
    "互不依赖的只读查证尽量一批发起。路径已知就直接读相关文件，定位后不重复搜索。"
    "改动优先用能唯一定位的短片段。测试用简单的确定输入，按实现的转换顺序核对边界和默认行为。"
    "失败时先定位原因，不放宽断言。"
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


def enable_coding_memory(
    agent, *, focused_steps=False, protect_evidence=False, recover_lookup=False, current_note=None
):
    """Use before the first run. Preserve the host's own prompt and permissions."""
    from revon.loop import Agent

    if not isinstance(agent, Agent):
        raise TypeError("Expected a Revon Agent")
    if current_note is not None and not callable(current_note):
        raise TypeError("Expected a bound HR revision guard")
    enable_memory_prefix(agent)
    for rule in (RULES, FOCUSED_STEPS) if focused_steps else (RULES,):
        if rule not in agent.extra_system.split("\n\n"):
            agent.extra_system = "\n\n".join(filter(None, (agent.extra_system, rule)))
    agent.compactor.coding = True
    if current_note is not None:
        agent.compactor.current_note = current_note
    if focused_steps:
        agent.compactor.scoped_checks = True
    if protect_evidence:
        agent.compactor.protect_evidence = True
    if recover_lookup:
        agent.compactor.recover_lookup = True


def _retained_task(original, result, pins, sent, validate):
    """Only trust a host-preserved current task with an intact OpenAI wire."""
    if type(sent) is not int or not 0 < sent <= len(original):
        return None
    # Do not transform rich content, undeclared calls or other wire formats.
    for msg in [*original, *result]:
        if not isinstance(msg, dict):
            return None
        if msg.get("role") not in ("user", "assistant", "tool", "system", "developer") or not isinstance(
            msg.get("content"), str
        ):
            return None
        if msg["role"] == "tool" and not isinstance(msg.get("tool_call_id"), str):
            return None
        calls = msg.get("tool_calls") or ()
        if calls and (msg["role"] != "assistant" or not isinstance(calls, list)):
            return None
        for call in calls:
            fn = call.get("function") if isinstance(call, dict) else None
            if (
                not isinstance(fn, dict)
                or not isinstance(fn.get("name"), str)
                or not isinstance(fn.get("arguments"), str)
            ):
                return None
    if not validate(original) or not validate(result):
        return None
    start = next((i for i in reversed(range(len(original))) if original[i]["role"] == "user"), None)
    if start is None or start + 1 >= len(original):
        return None
    prompt = original[start]
    if not isinstance(prompt.get("content"), str) or not prompt["content"] or prompt["content"] not in pins:
        return None
    indices = [i for i, m in enumerate(result) if m is prompt]
    return (start, indices[0]) if len(indices) == 1 else None


def recover_first_lookup(
    native, original, result, pins, sent, target, validate, fits=None, *, pack_successes=False
):
    """Restore an already sent read-only batch without evicting newer evidence."""
    task = _retained_task(original, result, pins, sent, validate)
    if not task:
        return result
    start, retained = task
    first = original[start + 1]
    calls = first.get("tool_calls")
    if first["role"] != "assistant" or not calls or not isinstance(calls, list):
        return result
    end = start + 2 + len(calls)
    if end > sent or end >= len(original):
        return result
    receipts = original[start + 2 : end]
    found = False
    for call, msg in zip(calls, receipts):
        name = (call.get("function") or {}).get("name")
        if msg["role"] != "tool" or msg.get("tool_call_id") != call.get("id"):
            return result
        if name == "topic_recall":
            if not _receipt(call, msg):
                return result
            found = True
        elif name not in ("grep", "find_files", "list_dir", "file_outline") or msg["content"].startswith(
            "[error]"
        ):
            return result
    # Avoid reviving superseded answers after any further memory operation.
    if not found or any(
        (call.get("function") or {}).get("name") not in _PROJECT_TOOLS
        for m in original[end:]
        for call in (m.get("tool_calls") or ())
    ):
        return result
    ids = {call["id"] for call in calls}
    if any(m.get("tool_call_id") in ids for m in result):
        return result
    at = retained + 1
    candidate = [*result[:at], *original[start + 1 : end], *result[at:]]
    if native.size(candidate) > target:
        # The entire batch would be lost. For a search *already* retained by
        # Revon, keep its original untrusted handle and recovery instructions
        # in place of the optional preview. Never trim recall text or file reads.
        from revon.artifacts import summary

        readers = native.artifact_readers() if native.artifact_readers else ()
        for i, (call, msg) in enumerate(zip(calls, receipts), at + 1):
            if call["function"]["name"] == "topic_recall":
                continue
            text = msg["content"]
            match = re.match(
                r"\[Tool output retained as untrusted artifact (a_[0-9a-f]{64}); ([1-9][0-9]{0,12}) characters\. ",
                text,
            )
            if match:
                header = summary({"id": match[1], "characters": int(match[2])}, "", readers=readers)
                if text.startswith(header) and 0 < len(text) - len(header) < int(match[2]):
                    candidate[i] = {**msg, "content": header.rstrip("\n")}
    if pack_successes and native.size(candidate) > target and retained:
        # Replace only a newly generated, successful, unpinned host excerpt.
        # No history, failure, artifact, pin or live tool result is edited.
        note = candidate[retained - 1]
        if (
            note["role"] == "user"
            and note["content"] not in pins
            and not any(note == source for source in original)
        ):
            short = _pack_successes(note["content"])
            if short and len(short) < len(note["content"]):
                candidate[retained - 1] = {**note, "content": short}
    if native.size(candidate) > target or not validate(candidate) or (fits and not fits(candidate)):
        return result
    return candidate


def _short_write(row):
    """Recognize a completed write and shorten its echo when paths match exactly."""
    if (
        not isinstance(row, dict)
        or set(row) != {"tool", "target", "output"}
        or not all(isinstance(v, str) for v in row.values())
    ):
        return None
    path, output = row["target"], row["output"]
    if not path or "…" in path or len(path) > 512 or "\n" in path or "\r" in path:
        return None
    if row["tool"] == "write_file":
        match = re.fullmatch(r"wrote ([0-9]+) characters to " + re.escape(path), output)
        return f"wrote {match[1]} chars" if match else None
    if row["tool"] != "edit_file" or "…" in output:
        return None
    match = re.fullmatch(r"edited ([^\r\n]+) \(([1-9][0-9]*) replacement\(s\)\)", output)
    if not match:
        return None
    if match[1] == path:
        return f"edited ({match[2]} replacements)"
    # Revon may echo an absolute path for a relative target. Only show the
    # original requested target as a navigation hint, not a verified revision.
    echoed = match[1].replace("\\", "/")
    target = path.replace("\\", "/")
    if echoed == target or (
        re.match(r"^(?:[A-Za-z]:)?/", echoed)
        and echoed.endswith("/" + target)
        and ".." not in echoed.split("/")
    ):
        return output
    return None


def _deduplicate_paths(summary, *, compact_writes=False):
    """Shorten only exact Revon write observations. Keep unverified provenance."""
    from revon.compaction_notes import LABEL

    def encode(data):
        return json.dumps(data, ensure_ascii=False, separators=(",", ":"))

    lines = summary.split("\n")
    for i, line in enumerate(lines):
        if not line.startswith(LABEL):
            continue
        try:
            observations = json.loads(line[len(LABEL) :])
            if not isinstance(observations, list) or line != LABEL + encode(observations):
                return summary
        except (ValueError, RecursionError):
            return summary
        writes = []
        for index, row in enumerate(observations):
            short = _short_write(row)
            if short is None:
                continue
            row["output"] = short
            # Only pack a contiguous leading run. Never reorder an error or
            # test, drop a target or touch the host's retained-output handles.
            if compact_writes and index == len(writes):
                writes.append([row["tool"], row["target"]])
        if not writes:
            lines[i] = LABEL + encode(observations)
        else:
            lines[i] = "Past write targets (unverified): " + encode(writes)
            if len(writes) < len(observations):
                lines.insert(i + 1, LABEL + encode(observations[len(writes) :]))
        break
    return "\n".join(lines)


def _success_counts(content):
    if not isinstance(content, str) or len(content) > 230:
        return None
    try:
        value = json.loads(content)
    except (ValueError, RecursionError):
        return None
    if (
        not isinstance(value, dict)
        or set(value) != {"ok", "count", "error", "checks"}
        or value.get("ok") is not True
        or value["error"] != []
        or type(value.get("count")) is not int
        or value["count"] < 1
    ):
        return None
    checks = value["checks"]
    if (
        not isinstance(checks, dict)
        or set(checks) != {"ok", "count", "failures"}
        or checks["ok"] is not True
        or type(checks["failures"]) is not int
        or checks["failures"] != 0
        or type(checks["count"]) is not int
        or checks["count"] < 1
    ):
        return None
    # A repeated JSON key could conceal an earlier failure.
    if content not in (json.dumps(value), json.dumps(value, separators=(",", ":"))):
        return None
    return value["count"], checks["count"]


def _pack_successes(text):
    """Pack only known successes. Preserve any validated artifact line verbatim."""
    from revon.compaction_notes import LABEL

    header = "[compacted history; unverified excerpts]\n"
    if not text.startswith(header + LABEL):
        return None
    raw, sep, tail = text[len(header + LABEL) :].partition("\n")
    if sep:
        from revon.result_view import previous_handles

        if len(tail.splitlines()) != 1 or "\n" in tail or "\r" in tail or not previous_handles(text):
            return None
    try:
        rows = json.loads(raw)
        if (
            not rows
            or not isinstance(rows, list)
            or json.dumps(rows, ensure_ascii=False, separators=(",", ":")) != raw
        ):
            return None
    except (ValueError, RecursionError):
        return None
    compact = []
    for row in rows:
        # Earlier compaction may already have shortened the success message.
        if (
            isinstance(row, dict)
            and isinstance(row.get("target"), str)
            and isinstance(row.get("output"), str)
        ):
            count = (
                re.fullmatch(r"wrote ([0-9]+) chars", row["output"])
                if row.get("tool") == "write_file"
                else None
            )
            if count:
                row = {**row, "output": f"wrote {count[1]} characters to {row['target']}"}
        if _short_write(row):
            compact.append([row["tool"], row["target"]])
        elif (
            isinstance(row, dict)
            and set(row) == {"tool", "output"}
            and row["tool"] in ("run_tests", "run_check")
            and (counts := _success_counts(row["output"]))
        ):
            compact.append([row["tool"], f"passed tests={counts[0]} checks={counts[1]}"])
        else:
            return None
    return (
        header
        + "Prior successes (may be stale): "
        + json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
        + sep
        + tail
    )


def _scoped_check(call, msg):
    """Label short, otherwise anonymous test counts in a copy for Revon's excerpt."""
    function = (call or {}).get("function") or {}
    if function.get("name") not in ("run_tests", "run_check"):
        return msg
    if not isinstance(function.get("arguments"), str) or len(function["arguments"]) > 256:
        return msg
    counts = _success_counts(msg.get("content"))
    if not counts:
        return msg
    try:
        args = json.loads(function["arguments"])
    except (ValueError, RecursionError):
        return msg
    if (
        not isinstance(args, dict)
        or set(args) != {"module", "suite"}
        or not all(
            isinstance(v, str) and re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.-]{0,63}", v) for v in args.values()
        )
    ):
        return msg
    labelled = f"{args['module']} ({args['suite']}) passed tests={counts[0]} checks={counts[1]}"
    # The host evicts earlier paths by encoded length. Never take extra space.
    return {**msg, "content": labelled} if len(labelled) <= len(msg["content"]) else msg


def _inspect(turn, *, scoped_checks=False):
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
            if scoped_checks:
                msg = _scoped_check(call, msg)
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


def project_coding(
    native,
    messages,
    prefix,
    pins,
    target,
    sent,
    validate,
    *,
    layout_fits=None,
    scoped_checks=False,
    protect_evidence=False,
    compact_writes=False,
    current_note=None,
):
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
    inspected = [_inspect(t, scoped_checks=scoped_checks) for t in [*turns, active]]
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
        and (current_note is None or all(current_note(key, rev) for _, key, rev in first))
    )
    readers = native.artifact_readers() if native.artifact_readers else ()
    # Prefer the immediate prior exchange for follow-ups before selecting a tool.
    recent_ok = len(active) == 1
    if recent_ok and current_note is not None:
        last = _exchanges(turns[-1])
        if last and all(kind == "write" for kind, _, _ in last):
            recent_ok = all(current_note(key, rev) for _, key, rev in last)
    for recent in [1, 0] if recent_ok else [0]:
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
            if protect_evidence and live and not start and not recent:
                for packed in (False, True) if compact_writes else (False,):
                    smaller = _deduplicate_paths(summary, compact_writes=packed)
                    if len(smaller) >= len(summary):
                        continue
                    result[-len(tail) - 1] = {"role": "user", "content": smaller}
                    if (
                        native.size(result) <= target
                        and validate(result)
                        and (layout_fits is None or layout_fits(result))
                    ):
                        return result
    return None
