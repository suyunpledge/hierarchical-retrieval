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


def _excerpt(content, terms):
    if len(content) <= 420:
        return content
    # Surface an actual source span, even for evidence deep in an attachment.
    spans = (content[i:i + 420] for i in range(0, len(content), 360))
    return max(spans, key=lambda span: len(terms & TextProcessor.query_terms(span)))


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
                (support, message_id)
                for message_id, support in store.matching_messages(workspace, topic, supplied)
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
    if len(scopes) != 1:
        return {"status": "clarify", "candidates": scopes, "reason": "多个来源符合线索，请补充区别。"}

    best = max(maximal, key=len)
    if len(best) == 1 and len(supplied) > 2:
        return {"status": "clarify", "candidates": scopes, "reason": "仅匹配一个词，请补充区别线索。"}

    # Keep tied revisions of the matching event newest first. Never substitute
    # the last message on a topic for the latest source matching the subject.
    selection = sorted(
        ((mid, support) for support, mid in branches[choices[0]] if support in maximal),
        reverse=True,
    )
    library, topic = choices[0]
    matches = []
    for message_id, support in selection[:5]:
        row = stores[library].source_message(workspace, topic, message_id)
        row["quote"] = _excerpt(row.pop("content"), support)
        matches.append(row)
    scope = scopes[0]
    return {"status": "located", **scope, "candidates": [{**scope, "matches": matches}]}
