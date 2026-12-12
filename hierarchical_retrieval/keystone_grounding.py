"""Delivery checks for a host handling a request to look up a current memory.

Pass the actual, ordered HR tool events from this user turn. A host can call
read_followup once, append any new events, and use finish_memory_read before
committing the answer to the conversation. Neither function needs the answer key.
"""

import json


def _page_coverage(result, args, covered):
    """Advance only through a contiguous prefix of the source actually returned."""
    text = result.get("content")
    if not isinstance(text, str) or not text:
        return None
    start = result.get("offset", 0)
    length = result.get("chars", len(text))
    if type(start) is not int or type(length) is not int or start != args.get("offset", 0):
        return None
    end = start + len(text)
    if not (0 <= start < end <= length):
        return None
    if result.get("next_offset") != (end if end < length else None):
        return None
    return (max(covered, end) if start <= covered else covered), length


def complete_recall(result, args):
    """A source can be treated as a whole record only when the receipt proves it."""
    if not isinstance(result, dict) or not isinstance(args, dict) or result.get("status") != "found":
        return False
    mid, rev, scope = (result.get(k) for k in ("message_id", "revision", "topic_revision"))
    page = _page_coverage(result, args, 0)
    return (
        all(isinstance(result.get(k), str) and result[k].strip() for k in ("library", "topic", "source"))
        and result.get("kind") == "note"
        and result.get("role") == "user"
        and type(mid) is int
        and mid > 0
        and type(rev) is int
        and type(scope) is int
        and 0 < rev <= scope
        and result.get("version") in ("current", "earliest")
        and result["version"] == args.get("version", "current")
        and page is not None
        and page[0] == page[1] == result.get("chars")
    )


def _read_state(calls):
    refs = set()
    state = "unchecked"
    pointer = None
    scope_revision = None
    covered = 0
    for event in calls:
        if not event.get("ok"):
            continue
        result = event.get("result")
        args = event.get("args") or {}
        if not isinstance(result, dict):
            continue
        name = event.get("name", event.get("tool"))
        bank, topic = result.get("library"), result.get("topic")
        if name in ("topic_locate", "topic_recall"):
            if state == "clarify":
                # A new Agent tool call cannot stand in for a new user-supplied clue.
                continue
            refs.clear()
            pointer = None
            covered = 0
            scope_revision = result.get("topic_revision")
            status = result.get("status")
            state = status if status in ("located", "clarify", "missing") else "unchecked"
            if status == "retry" and name == "topic_recall":
                state = "stale"
            elif name == "topic_recall" and complete_recall(result, args):
                state = "verified"
                pointer = (bank, topic, result["message_id"], result["revision"])
                refs = {pointer}
            elif state == "located":
                if (
                    name == "topic_recall"
                    and "version" in result
                    and (result["version"] != args.get("version", "current"))
                ):
                    state = "unchecked"
                    continue
                mid, rev = result.get("message_id"), result.get("revision")
                if bank and topic and type(mid) is int and type(rev) is int:
                    pointer = (bank, topic, mid, rev)
                    refs = {pointer}
        elif name in ("topic_search", "topic_source"):
            if state in ("clarify", "missing"):
                continue
            if not bank or not topic or args.get("library", bank) != bank or args.get("topic") != topic:
                continue
            if name == "topic_search":
                if pointer is None:
                    # Scoped search ranks stronger matches first, newest first on a tie.
                    hit = next((h for h in result.get("matches", []) if h.get("role") == "user"), None)
                    refs = {(bank, topic, hit["message_id"], hit["revision"])} if hit else set()
                    scope_revision = hit.get("topic_revision") if hit else None
                    covered = 0
                    state = "search"
            else:
                mid = args.get("message_id")
                ref = (bank, topic, mid, result.get("revision"))
                if (
                    type(mid) is int
                    and mid == result.get("message_id")
                    and ref in refs
                    and result.get("role") == "user"
                ):
                    if scope_revision is not None and result.get("topic_revision") != scope_revision:
                        # Another agent committed after discovery. A historical ID
                        # still resolves, but a fresh lookup must choose the current one.
                        refs.clear()
                        state, pointer, covered = "stale", None, 0
                        continue
                    page = _page_coverage(result, args, covered)
                    if page is None:
                        state, covered = "unchecked", 0
                        continue
                    covered, length = page
                    state = "verified" if covered == length else "partial"
                    if state == "partial":
                        pointer = ref
                else:
                    state, covered = "unchecked", 0
    return state, pointer, covered


def needs_user_clue(calls):
    """A host may keep this turn's user question if it delivers a clarification."""
    return _read_state(calls)[0] not in ("verified", "partial", "stale")


def read_followup(calls, *, user_query=None, pending_question=None):
    """Ask the Agent for one evidence read if its proposed answer lacks a source."""
    if not calls:
        return (
            "本轮还没有查证共享记忆。其他人可能已更正，请自行选择只读工具核实用户原问的版本，"
            "根据本轮查到的原话回答。线索不唯一时请用户澄清。"
        )
    state, pointer, covered = _read_state(calls)
    if state in ("verified", "clarify"):
        return None
    lookup = next(
        (
            e
            for e in reversed(calls)
            if e.get("ok") and e.get("name", e.get("tool")) in ("topic_locate", "topic_recall")
        ),
        {},
    )
    recall = lookup.get("name", lookup.get("tool")) == "topic_recall"
    original = lookup.get("args") or {}
    if state == "stale" and recall:
        return "核对时记录有改动。请沿用刚才 topic_recall 的线索和版本重新查询，按新回执回答。"
    if state == "missing":
        clue = original.get("clue")
        # A model can mistakenly copy a workspace label into the optional clue.
        # Retry only with what the user actually said. Keep the pending subject.
        if not isinstance(user_query, str) or not user_query.strip() or not isinstance(clue, str) or not clue:
            return None
        if clue in user_query or (pending_question and clue in pending_question):
            return None
        params = (
            {"query": pending_question, "clue": user_query} if pending_question else {"query": user_query}
        )
        if recall:
            params["version"] = original.get("version", "current")
            args = json.dumps(params, ensure_ascii=False)
            return f"请仅用用户原话和原请求的版本调用 topic_recall {args}。按新回执回答。"
        args = json.dumps(params, ensure_ascii=False)
        return (
            f"上次工具收到的附加线索没有出现在用户的原话里。请用这组用户原话调用 topic_locate：{args}。"
            "其它参数省略。定位唯一后用 topic_source 打开返回的消息，再回答用户。"
        )
    if pointer:
        bank, topic, mid, _ = pointer
        params = {"library": bank, "topic": topic, "message_id": mid}
        if state == "partial" and covered:
            params["offset"] = covered
        args = json.dumps(params, ensure_ascii=False)
        return f"本轮已定位来源。请用 topic_source 展开工具实际返回的这条记录 {args}，按原话回答用户原问。"
    return (
        "请重新核对用户原问。用 topic_locate 查用户给出的事件线索；如已澄清，带上补充线索。"
        "有唯一来源就调用 topic_source 打开对应的库、话题和消息原文再回答；多条可能时请用户补充动作或物件。"
    )


def finish_memory_read(answer, calls):
    """Return a verified draft or an actionable clarification; never invent a current value."""
    state, _, _ = _read_state(calls)
    if state == "verified":
        return answer
    if state == "stale":
        return "核对期间话题又有更正，暂时无法确认当前值。"
    if state == "partial":
        return "我只读到部分原话，暂时无法确认完整记录中的最终更正。"
    if state == "missing":
        return "我还没查到与这些线索相符的原话。能再给一个动作、物件或地点线索吗？"
    if state == "clarify":
        return "我还不能确定你指的是哪条记录。能补充当时的动作、物件或地点吗？"
    return "我还没核实对应版本的原话。你指的是哪项动作或哪件物品？"
