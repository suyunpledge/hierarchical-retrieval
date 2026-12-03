"""Delivery checks for a host handling a request to look up a current memory.

Pass the actual, ordered HR tool events from this user turn. A host can call
read_followup once, append any new events, and use finish_memory_read before
committing the answer to the conversation. Neither function needs the answer key.
"""

import json


def _read_state(calls):
    refs = set()
    state = "unchecked"
    pointer = None
    for event in calls:
        if not event.get("ok"):
            continue
        result = event.get("result")
        args = event.get("args") or {}
        if not isinstance(result, dict):
            continue
        name = event.get("name", event.get("tool"))
        bank, topic = result.get("library"), result.get("topic")
        if name == "topic_locate":
            if state == "clarify":
                # A new Agent tool call cannot stand in for a new user-supplied clue.
                continue
            refs.clear()
            pointer = None
            state = result.get("status", "unchecked")
            if state == "located":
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
                    state = "search"
            else:
                mid = args.get("message_id")
                ref = (bank, topic, mid, result.get("revision"))
                if (
                    type(mid) is int
                    and mid == result.get("message_id")
                    and ref in refs
                    and result.get("role") == "user"
                    and result.get("content")
                ):
                    state = "verified"
                else:
                    state = "unchecked"
    return state, pointer


def needs_user_clue(calls):
    """A host may keep this turn's user question if it delivers a clarification."""
    return _read_state(calls)[0] != "verified"


def read_followup(calls, *, user_query=None, pending_question=None):
    """Ask the Agent for one evidence read if its proposed answer lacks a source."""
    state, pointer = _read_state(calls)
    if state in ("verified", "clarify"):
        return None
    if state == "missing":
        lookup = next(
            (e for e in reversed(calls) if e.get("ok") and e.get("name", e.get("tool")) == "topic_locate"),
            None,
        )
        clue = (lookup.get("args") or {}).get("clue") if lookup else None
        # A model can mistakenly copy a workspace label into the optional clue.
        # Retry only with what the user actually said. Keep the pending subject.
        if not isinstance(user_query, str) or not user_query.strip() or not isinstance(clue, str) or not clue:
            return None
        if clue in user_query or (pending_question and clue in pending_question):
            return None
        params = (
            {"query": pending_question, "clue": user_query} if pending_question else {"query": user_query}
        )
        args = json.dumps(params, ensure_ascii=False)
        return (
            f"上次工具收到的附加线索没有出现在用户的原话里。请用这组用户原话调用 topic_locate：{args}。"
            "其它参数省略。定位唯一后用 topic_source 打开返回的消息，再回答用户。"
        )
    if pointer:
        bank, topic, mid, _ = pointer
        args = json.dumps({"library": bank, "topic": topic, "message_id": mid}, ensure_ascii=False)
        return f"本轮已定位来源。请用 topic_source 展开工具实际返回的这条记录 {args}，按原话回答用户原问。"
    return (
        "请重新核对用户原问。用 topic_locate 查用户给出的事件线索；如已澄清，带上补充线索。"
        "有唯一来源就调用 topic_source 打开对应的库、话题和消息原文再回答；多条可能时请用户补充动作或物件。"
    )


def finish_memory_read(answer, calls):
    """Return a verified draft or an actionable clarification; never invent a current value."""
    state, _ = _read_state(calls)
    if state == "verified":
        return answer
    if state == "missing":
        return "我还没查到与这些线索相符的原话。能再给一个动作、物件或地点线索吗？"
    if state == "clarify":
        return "我还不能确定你指的是哪条记录。能补充当时的动作、物件或地点吗？"
    return "我还没核实对应版本的原话。你指的是哪项动作或哪件物品？"
