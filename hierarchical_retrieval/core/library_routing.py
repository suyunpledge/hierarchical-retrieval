"""Find source-backed topic candidates across a host's explicitly bound stores."""

import re

from ..utils.text_processor import TextProcessor

# A document reference can identify a catalogue topic even if the text of a
# note does not repeat the document type. Keep the entire qualified title.
_DOCUMENT_TITLE = re.compile(r"(.{2,}?)(?:清单|表格|登记簿|台账|单|表|簿|册)\Z")

# Navigation and requested output describe the lookup, not the remembered event.
_LOOKUP_WORDS = re.compile(
    r"原始安排|现行安排|去哪里|更正后|更正前|更正|最新版|最新稿|最新|最后|最终|当前|现在|原文|原话|原先|"
    r"上一次|上次|那一次|那次|那件事|这件事|[那这](?:一)?项|刚才|之前|当时|后来|到底|"
    r"接着|继续|切回|回到|你还记得|还记得|我指的是|我说的是|我记得|改成|改为|更新|"
    r"哪一条|哪一位|哪一份|哪一个|是哪位|是什么|是谁|给谁|由谁|多少|"
    r"请核对|请查一下|请查|查一下|请告诉我|告诉我|记录|那条|那张|那个|那份|那件|那批|这条"
)


def _clue_text(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 1000:
        raise ValueError("定位线索须为 1 至 1000 字符。")
    return _LOOKUP_WORDS.sub(" ", value)


def _literal_qualifier(text):
    return bool(re.fullmatch(r"[\w-]+", text.strip()) and not re.search(r"[的和与]", text))


def _separate_code_label(branches, query, terms, extra):
    """A generic field label alone must not tie a named, corroborated symbol.

    Only consider the explicit form 'source symbol [flags] label'. Keep the
    original ambiguity rules if any rival shares a substantive query term or
    adds independent evidence from a clarification.
    """
    words = query.split()
    if len(words) < 3 or words[-1] not in {"选项", "参数", "函数", "方法", "接口", "模块"}:
        return branches
    source, label = words[0], words[-1]
    symbols = words[1:-1]
    if (
        label in extra or label not in terms or label == source
        or not TextProcessor.query_terms(source)
        or source.casefold() in {name.casefold() for name in symbols}
        or not all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]+", name) for name in symbols)
        or not any(re.search(r"[a-z][A-Z]|[a-zA-Z]_[a-zA-Z]", name) for name in symbols)
    ):
        return branches
    needed = terms - {label}
    anchors = [(key, support) for key, rows in branches.items()
               for support, _, origin in rows if source == origin and needed <= support]
    if len({key for key, _ in anchors}) != 1:
        return branches
    key = anchors[0][0]
    for scope, rows in branches.items():
        for support, _, origin in rows:
            if scope == key and origin == source:
                continue
            if (origin in words or scope[1] == label or support & terms != {label}
                    or not any(support - {label} <= evidence for _, evidence in anchors)):
                return branches
    return {key: [row for row in branches[key] if row[2] == source]}


def locate_topics(stores, workspace, query, clue=None):
    """Require a single evidence-supported scope; never break a tie by recency or default."""
    first = _clue_text(query)
    extra = _clue_text(clue) if clue is not None else ""
    first_terms = TextProcessor.query_terms(first)
    extra_terms = TextProcessor.query_terms(extra)
    parts = [terms for terms in (first_terms, extra_terms) if terms]
    if not parts:
        return {"status": "clarify", "candidates": [], "reason": "请补充物件、人物、地点或动作线索。"}

    # A follow-up clue and the original subject must lead to the same message.
    # Two unrelated events on one branch cannot jointly corroborate a candidate.
    supplied = set.union(*parts)
    if len(supplied) > 256:
        raise ValueError("请提供更精简的事件线索。")
    branches = {}
    topic_revisions = {}
    title = _DOCUMENT_TITLE.fullmatch(extra.strip())
    literal_query = extra_terms and _literal_qualifier(first)
    literal_clue = _literal_qualifier(extra)
    for library, store in stores.items():
        for item in store.list_topics(workspace)["topics"]:
            topic = item["topic"]
            title_matches = bool(first_terms and title and title[1] in topic)
            rows = []
            for message_id, revision, support, source in store.matching_messages(
                workspace, topic, supplied, include_sources=True
            ):
                if first_terms and not support & first_terms:
                    continue
                if literal_query and not first_terms <= support:
                    continue
                named = bool(first_terms and clue and source and clue.strip() == source)
                metadata_match = named or title_matches
                if extra_terms and not metadata_match:
                    if literal_clue and not extra_terms <= support:
                        continue
                    if not support & extra_terms:
                        continue
                rows.append(
                    (support | extra_terms if metadata_match else support, (message_id, revision), source)
                )
            if rows:
                branches[library, topic] = rows
                topic_revisions[library, topic] = item["revision"]

    if not branches:
        return {"status": "missing", "candidates": [], "reason": "没有找到能同时印证所给线索的原句。"}

    branches = _separate_code_label(branches, first, first_terms, extra_terms)
    # A longer match in another event can supersede a weak partial match. When
    # two records support different clues, neither score nor branch age decides.
    patterns = {support for rows in branches.values() for support, _, _ in rows}
    maximal = {support for support in patterns if not any(support < other for other in patterns)}
    choices = [key for key, rows in branches.items() if any(support in maximal for support, _, _ in rows)]
    scopes = [{"library": library, "topic": topic} for library, topic in choices]
    if len(scopes) != 1 or len(maximal) != 1:
        return {
            "status": "clarify",
            "candidates": scopes,
            "reason": "请用户补充当时的动作、物件或地点，以区分事件；保留原查询，用 clue 追加线索。",
        }

    best = max(maximal, key=len)
    if len(best) == 1 and len(supplied) > 2:
        return {"status": "clarify", "candidates": scopes, "reason": "仅匹配一个词，请补充区别线索。"}

    # Return only the newest matching pointer. A fresh topic_source read is
    # required for the contents; discovery cannot put older answers in context.
    tied = [(ref, origin) for support, ref, origin in branches[choices[0]] if support == best]
    if len({origin for _, origin in tied}) > 1:
        return {
            "status": "clarify",
            "candidates": scopes,
            "reason": "同一话题下有多个来源，请补充来源或事件线索。",
        }
    message_id, revision = max(ref for ref, _ in tied)
    scope = scopes[0]
    return {
        "status": "located",
        **scope,
        "message_id": message_id,
        "revision": revision,
        "topic_revision": topic_revisions[choices[0]],
        "next_tool": "topic_source",
    }
