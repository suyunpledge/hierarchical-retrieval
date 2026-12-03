"""Find source-backed topic candidates across a host's explicitly bound stores."""

import re

from ..utils.text_processor import TextProcessor


# Navigation and requested output describe the lookup, not the remembered event.
_LOOKUP_WORDS = re.compile(
    r"更正后|更正前|更正|最新版|最新稿|最新|最后|最终|当前|现在|原文|原话|原先|"
    r"上一次|上次|那一次|那次|那件事|这件事|刚才|之前|当时|后来|到底|"
    r"接着|继续|切回|回到|你还记得|还记得|我指的是|我说的是|我记得|改成|改为|更新|"
    r"哪一条|哪一位|哪一份|哪一个|是哪位|是什么|是谁|给谁|由谁|多少|"
    r"请核对|请查一下|请查|查一下|请告诉我|告诉我|记录|那条|那张|那个|那份|那件|那批|这条"
)


def _clue_text(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 1000:
        raise ValueError("定位线索须为 1 至 1000 字符。")
    return _LOOKUP_WORDS.sub(" ", value)


def locate_topics(stores, workspace, query, clue=None):
    """Require a single evidence-supported scope; never break a tie by recency or default."""
    first = _clue_text(query)
    extra = _clue_text(clue) if clue is not None else ""
    parts = [terms for text in (first, extra) if (terms := TextProcessor.query_terms(text))]
    if not parts:
        return {"status": "clarify", "candidates": [], "reason": "请补充物件、人物、地点或动作线索。"}

    # A follow-up clue and the original subject must lead to the same message.
    # Two unrelated events on one branch cannot jointly corroborate a candidate.
    supplied = set.union(*parts)
    if len(supplied) > 256:
        raise ValueError("请提供更精简的事件线索。")
    branches = {}
    for library, store in stores.items():
        for item in store.list_topics(workspace)["topics"]:
            topic = item["topic"]
            rows = [
                (support, (message_id, revision))
                for message_id, revision, support in store.matching_messages(workspace, topic, supplied)
                if all(support & terms for terms in parts)
            ]
            if rows:
                branches[library, topic] = rows

    if not branches:
        return {"status": "missing", "candidates": [], "reason": "没有找到能同时印证所给线索的原句。"}

    # A longer match in another event can supersede a weak partial match. When
    # two records support different clues, neither score nor branch age decides.
    patterns = {support for rows in branches.values() for support, _ in rows}
    maximal = {support for support in patterns if not any(support < other for other in patterns)}
    choices = [key for key, rows in branches.items() if any(support in maximal for support, _ in rows)]
    scopes = [{"library": library, "topic": topic} for library, topic in choices]
    if len(scopes) != 1 or len(maximal) != 1:
        return {"status": "clarify", "candidates": scopes,
                "reason": "请用户补充当时的动作、物件或地点，以区分事件；保留原查询，用 clue 追加线索。"}

    best = max(maximal, key=len)
    if len(best) == 1 and len(supplied) > 2:
        return {"status": "clarify", "candidates": scopes, "reason": "仅匹配一个词，请补充区别线索。"}

    # Return only the newest matching pointer. A fresh topic_source read is
    # required for the contents; discovery cannot put older answers in context.
    message_id, revision = max(ref for support, ref in branches[choices[0]] if support == best)
    scope = scopes[0]
    return {"status": "located", **scope, "message_id": message_id, "revision": revision,
            "next_tool": "topic_source"}
