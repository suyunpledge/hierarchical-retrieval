"""Resolve a scene and its reading edition from user-owned chapter sources and selections."""

import os
import re

from ..utils.text_processor import TextProcessor

from .branch_context import _FIELD_REPLACEMENT, _document_receipt, revision_outcome_suffix

_HEADER = re.compile(r"(?m)^[ \t　]*第\s*(\d+)\s*章[^\n]*")
_POLAR = re.compile(r"有没有|是否|了没有|了没[？?。]|了吗|了么|到底.{0,12}没")
_SOURCE = re.compile(r"(?:最初|当初|起初|最早|一开始)(?:我们)?(?:读|看|听)到|原书|原文|原始正文|最初那份")
_DRAFT = re.compile(
    r"(?:后来|刚才|刚刚|最后|我们|咱们).{0,5}改(?:过|好|定|的)|改过的|改后的|工作稿|排演稿|现行版本"
)
_MIXED_SCENE = re.compile(
    r"(?:两(?:边|幕|段|个场景)|这两).{0,20}(?:记混|弄混|分不清|其中一|都有人)|其中一幕.{0,20}分不清"
)
_MIXED_EDITION = re.compile(r"(?:两种说法|两个版本|两份).{0,20}(?:没选|不确定|分不清|记混)")
# Match complete routing statements. A clause naming a fact, speaker, or extra
# formatting requirement belongs to the reader's task and must survive.
_CHOICE_ONLY = re.compile(
    r"(?:我想的是其中一幕[，,]但)?(?:这|那)?(?:两(?:边|幕|段|个场景|种说法|个版本|份))"
    r"(?:我|还|又|有点|一直|也)*(?:记混|弄混|分不清|没选|不确定)(?:了|楚)?"
)
_GENERIC_ITEMS = re.compile(
    r"(?:能(?:不能)?说说|说说|告诉我)?(?:刚才)?(?:那一?[幕段]|那里|那儿)?(?:的)?"
    r"(?:到底|究竟)?(?:是哪|有哪|哪)?[两几]项(?:是(?:什么|哪些))?(?:呢|吗)?"
)
_ASK_IDENTITY = re.compile(
    r"指(?:的)?(?:是谁|谁)|(?:具体|到底|分别)?是谁|哪两(?:个)?人|指的是哪(?:个|位)|叫什么"
)
_CLUE = re.compile(
    r"(?:换[到回]|回到|切回|再说说|我(?:指|说)的是|就是|只记得是|记得是)"
    r"(.{2,64}?)(?:的?那(?:一)?(?:幕|段|次)|的那一下)(?=[，,。？！?\s]|$)"
)


def _catalog(db, workspace, *, locate=False):
    # Only inspect document headers until a clue actually requires the source text.
    rows = db.execute(
        """SELECT topic, revision, substr(user,1,240) AS opening FROM topic_events
           WHERE workspace=? AND kind IN ('turn','source') AND (length(user)>=240 OR (? AND kind='source'))
           AND instr(substr(user,1,160),'章')>0 AND instr(user,char(10))>0""",
        (workspace, locate),
    )
    docs = {}
    for row in rows:
        headings = TextProcessor.chapter_spans(row["opening"]) if locate else ()
        header = _HEADER.search(row["opening"])
        if headings or header:
            topic = row["topic"]
            chapter = headings[0][0] if headings else header[1]
            docs[topic] = (row["revision"], chapter) if topic not in docs else None
    return docs


def _chapter_refs(db, workspace, clue):
    """Match a literal scene against chapter bodies, retaining collisions as ambiguous."""
    refs = {}
    if len(clue) < 4:
        return refs
    rows = db.execute(
        """SELECT topic,revision,kind,user FROM topic_events WHERE workspace=?
           AND kind IN ('source','turn') AND instr(user,?)>0 AND instr(substr(user,1,160),'章')>0""",
        (workspace, clue),
    )
    for topic, revision, kind, text in rows:
        if kind != "source" and not _document_receipt(text):
            continue
        for chapter, start, end in TextProcessor.chapter_spans(text):
            _, _, body = text[start:end].strip().partition("\n")
            if clue in body:
                refs[topic] = (revision, chapter) if topic not in refs and body.count(clue) == 1 else None
    return refs


def _scene(db, workspace, topic, ref, clue, *, antecedents=False, identify=False, locate=False):
    if len(clue) < 4:
        return ""
    if not ref:
        return None
    row = db.execute(
        "SELECT user FROM topic_events WHERE workspace=? AND topic=? AND revision=? AND instr(user,?)>0",
        (workspace, topic, ref[0], clue),
    ).fetchone()
    if not row:
        return ""
    doc = row[0]
    if locate:
        parts = [doc[a:b].strip() for ch, a, b in TextProcessor.chapter_spans(doc) if ch == ref[1]]
        if len(parts) != 1:
            return None
        doc = parts[0]
    if (not locate and len(_HEADER.findall(doc)) != 1) or doc.count(clue) != 1:
        return None
    excerpts = [line.strip() for line in doc.splitlines() if clue in line and not _HEADER.match(line)]
    if not excerpts:
        return ""
    scene = excerpts[0]
    target = re.search(
        r"(?:推开|拉住|扶起|放下|抱住|拦下|叫住|抓住|撞到)(?:了)?(两人|二人|他们|她们|对方|那人|他|她)(?=[，。；！？、\s”]|$)",
        scene,
    )
    if identify or (antecedents and target):
        # A named identity question may be about the actor or the recipient.
        # In a plural scene an intervening speaker can separate the two names.
        heading_end = doc.index("\n") if locate else _HEADER.search(doc).end()
        before = doc[heading_end : doc.index(scene)]
        plural = (
            bool(re.search(r"两人|二人|他们|她们", scene))
            if identify
            else target[1] in ("两人", "二人", "他们", "她们")
        )
        wanted = (4 if plural else 2) if identify else (2 if plural else 1)
        limit = 420 if identify else 280
        context = []
        size = 0
        for line in reversed(before.splitlines()):
            line = line.strip()
            if not line:
                continue
            size += len(line) + 1
            if size > limit:
                break
            context.append(line)
            if len(context) == wanted:
                break
        scene = "\n".join([*reversed(context), scene])
    return scene


def _focus(db, workspace, topic, source_revision):
    row = db.execute(
        """SELECT scene,edition FROM topic_reading_focus WHERE workspace=? AND topic=? AND source_revision=?
           AND revision=(SELECT max(revision) FROM topic_events WHERE workspace=? AND topic=? AND kind='turn')""",
        (workspace, topic, source_revision, workspace, topic),
    ).fetchone()
    return (row[0], row[1]) if row else ("", "")


def _current_note(db, workspace, topic, chapter, scene, question):
    # A shortcut needs a complete named replacement, scoped to this scene. A newer
    # partial amendment or revocation leaves ordinary branch retrieval in charge.
    row = db.execute(
        "SELECT coalesce(wire_content,user),revision FROM topic_events WHERE workspace=? AND topic=? "
        "AND kind='note' ORDER BY revision DESC LIMIT 1",
        (workspace, topic),
    ).fetchone()
    if not row:
        return "", None
    # Notes are not the only way a user can correct a transcript. A later
    # declarative amendment in ordinary chat must also go through retrieval.
    later = db.execute(
        "SELECT user FROM topic_events WHERE workspace=? AND topic=? AND revision>? AND kind='turn'",
        (workspace, topic, row[1]),
    )
    if any(re.search(r"改成|改为|替换为|作废|撤回|撤销|应为|以.{1,24}为准", u[0]) for u in later):
        return "", None
    note = row[0]
    fields = _FIELD_REPLACEMENT.findall(note)
    if len(note) > 480 or len(fields) != 1 or re.search(r"撤销|撤回|作废|取消|如果|假设", note):
        return "", None
    if set(re.findall(r"第\s*(\d+)\s*章", note)) != {chapter}:
        return "", None
    label = re.split(r"那一幕|那一段|那次|[，,：:]", fields[0], maxsplit=1)[0]
    action = re.search(r"推|拉|打开|关闭|移动|拿起|放下", question)
    scoped = action and action[0] in fields[0] and len(label) >= 4 and label in scene
    if not scoped or re.search(r"另外|顺便|除此|同时问|为什么", question):
        return "", None
    return note, row[1]


_NEGATED_REFERENCE = re.compile(r"(?:不(?:是|要|看)|别按|并非).{0,8}(?:那段|那幕|那份|原文|改过|最初)")


def _negated_reference(text, clue, allow_reported):
    if not allow_reported:
        return bool(_NEGATED_REFERENCE.search(text))
    if clue:
        # Mask only the character's reported negation. A later "别按原文" in
        # the same sentence is still a separate instruction from the reader.
        reported = re.search(r"(?:解释|说明|澄清|强调|指出|表示|说)(?:那|这|它)?"
                             r"(?P<neg>并非|不是)(?P<claim>[\u3400-\u9fff]{2,8})$", clue[1])
        if reported and not re.search(r"那一?[段幕份]|原文|改过|最初|版本|工作稿", reported["claim"]):
            a,b = reported.span("neg")
            text = text[:clue.start(1)+a] + "  " + text[clue.start(1)+b:]
    return bool(re.search(r"(?:不(?:是|要|看)|别按|并非).{0,8}(?:那一?[段幕份]|原文|改过|最初)", text))


def _resolved_request(pending, text, after_clue):
    """Remove resolved choices while carrying forward any outstanding fact or constraint."""
    from .scene_evidence import factual_question

    restated = factual_question(after_clue)
    additional = re.search(r"也要|另外|一并|同时|一起|上个问题|刚才的问题", text)
    replaces_placeholder = restated and not _GENERIC_ITEMS.fullmatch(restated) and not additional
    kept = []
    for part in re.split(r"(?<=[。！？?!])|\n用户补充：", pending):
        clause = part.strip().rstrip("。！？?!")
        if not clause or _CHOICE_ONLY.fullmatch(clause):
            continue
        if replaces_placeholder and (_GENERIC_ITEMS.fullmatch(clause) or clause == restated):
            continue
        kept.append(part.strip())
    return "".join(kept) + ("\n" if kept else "") + text


_EDITION_CHOICE = re.compile(
    r"(?:这(?:一)?回|这次)?(?:就|先|仍|还是)?(?:按|照|看|用|选)(?:照)?"
    r"(?:原文|原书|原始正文|最新(?:工作)?稿|工作稿|后来改过的那份|最初读到的)(?:来)?(?:说|讲|答)?"
)
_KNOWN_SCENE = re.compile(r"(?:刚才|刚刚)?那一?[幕段](?:我)?(?:还)?(?:记得|认得)")
_END_CHAPTER = re.compile(r"(?:(?<=\n)|(?<=[。？！?!])|^)(?:请)?(?:最后|末尾|末行|结尾)(?:再)?"
                          r"(?:写(?:明|上|出)?|标(?:明|出|注)|注明)(?:本段的|对应的)?章号[。！!]?\s*$")


def selection_only(text):
    """Recognize standalone reader navigation in already-answered turns."""
    value = text.strip().rstrip("。.!！").strip()
    if _EDITION_CHOICE.fullmatch(value):
        return True
    return bool(_CLUE.fullmatch(value) and not re.search(r"[。！!？?；;]|改成|改为|更正|修订|撤销|撤回|订正|应为", value))


def settled_read_question(text, *, formatted=False):
    """Drop a completed edition selection followed exclusively by read questions."""
    if formatted:
        if re.search(r"更正|改为|改成|修订|撤回|撤销|应为|改回|纠正|订正|作废", text):
            return False
        # Strip only a routing clause and a closed list of answer-format words.
        # A statement about a replacement, even after a question, must survive.
        clue = _CLUE.match(text)
        if clue:
            text = text[clue.end():].lstrip("。 ，,")
        else:
            text = re.sub(r"^(?:还是|接着)?(?:刚才|刚刚)那一?[幕段][。，,]", "", text)
        text = re.sub(r"(?<=[？?])(?:请)?按(?:人物|物件|动作|地点|数值|所问细节|章号|[、，,])+"
                      r"(?:逐项|依次)回答(?:[，,]只写这[两三四五六\d]+项)?[。！!]?$", "", text)
    parts = re.findall(r"[^。？！!?\n]+[。？！!?]?", text.strip())
    if len(parts) < 2:
        return False
    edition = re.sub(r"^(?:还是|接着)?(?:刚才|刚刚)那一?[幕段][，,]", "", parts[0].strip().rstrip("。！!"))
    if not _EDITION_CHOICE.fullmatch(edition):
        return False
    if re.search(r"更正|改为|改成|修订|撤回|撤销|应为|以后|今后|记住|始终|一直|补充|同时记|从今|改回|纠正|订正|作废|别忘", text):
        return False
    questions = [part.strip() for part in parts[1:] if not _END_CHAPTER.fullmatch(part.strip())]
    interrogative = r"谁|什么|哪|多少|几[个次米步声]" + (r"|几人" if formatted else "")
    for part in questions:
        if not (part.endswith(("？", "?")) or re.match(r"(?:还要|也请|另请|并请|顺带)", part)):
            return False
        if not all(re.search(interrogative, clause) for clause in re.split(r"[，,；;]", part)):
            return False
    return bool(questions)


def _selected_task(pending, text, clue, edition):
    """Keep the locator ahead of the task. Discard only complete routing phrases."""
    from .scene_evidence import factual_question

    def task_parts(value):
        for part in re.split(r"(?<=[。！？?!])|\n用户补充：", value):
            # Remove leading selection clauses even when joined to a real
            # question by a comma. Never split the remaining factual text.
            part = part.strip(" ，,")
            while part:
                lead = re.match(r"([^，,。！？?!]+)([，,。！？?!]|$)", part)
                if not lead or not any(rule.fullmatch(lead[1].strip()) for rule in (
                        _CHOICE_ONLY, _EDITION_CHOICE, _KNOWN_SCENE)):
                    break
                part = part[lead.end():].lstrip()
            if part.strip("。！？?!"):
                yield part

    current = text[clue.end():] if clue else text
    # A locator may follow independent instructions in the same message.
    before_clue = text[:clue.start()] if clue else ""
    new = [*task_parts(before_clue), *task_parts(current)]
    restated = factual_question(current)
    additional = re.search(r"也要|另外|一并|同时|一起|上个问题|刚才的问题", current)
    old = []
    for part in task_parts(pending):
        clause = part.rstrip("。！？?!")
        generic = re.sub(r"(?<=幕)(?:说的|提到的)", "", clause)
        if restated and not additional and (_GENERIC_ITEMS.fullmatch(generic) or clause == restated):
            continue
        if part not in new:
            old.append(part)
    if not old:
        return text
    locator = ("定位线索：" + clue[0] + "。\n") if clue else ""
    scope = "按最新稿逐项简答，原句用于核对未改的细节。" if edition == "latest" else "按原文逐项简答。"
    if edition == "latest" and os.getenv("HR_PENDING_SCENE_EVIDENCE", "1") == "1":
        scope = "逐项简答。已改的字段取本幕最后有效的更正，原文只用于未改的细节。"
    return locator + scope + "\n" + "".join(new + old)


def resolve(db, workspace, text, names, current, pending, *, locate=False, semantic_anchor=""):
    """Return None to delegate unrelated dialogue to the ordinary topic router."""
    managed = pending if pending and pending.get("reading") else {}
    clue_match = _CLUE.search(text)
    mixed = bool(_MIXED_SCENE.search(text))
    mixed_edition = bool(_MIXED_EDITION.search(text))
    original, latest = bool(_SOURCE.search(text)), bool(_DRAFT.search(text))
    if locate:
        if TextProcessor.chapter_ids(text):
            return None
        latest = latest or bool(re.search(r"最新稿|修订稿", text))
    continuation = locate and bool(re.search(
        r"(?:刚才|还是|接着|刚刚).{0,8}(?:那一?幕|那一?段|那个人|那个场景)|"
        r"^(?:那|所以|那么)?(?:他|她|他们|她们|二人)(?:当时|那时|随后|接下来).{0,18}[?？]$", text
    ))
    from .scene_evidence import pending_evidence_enabled, resume_enabled
    resume = locate and resume_enabled()
    if _negated_reference(text, clue_match, resume):
        # A negated or explicitly disjunctive clue cannot identify a new scene or edition.
        clue_match, original, latest = None, False, False
        mixed = True
    named = [n for n in names if n in text]
    if pending and not managed:
        return None
    if _HEADER.search(text) or re.search(r"新建话题|换个话题|一起比较|分别说|分别回答|各自", text):
        return None
    if not (
        managed
        or locate and (clue_match or mixed or mixed_edition or continuation)
        or _POLAR.search(text)
        and (clue_match or mixed or mixed_edition or re.search(r"他|她|那个人|这件事|那一幕", text))
    ):
        return None
    # An unrelated new question is a normal turn, even while a reading choice is open.
    if managed and not (
        clue_match
        or original
        or latest
        or mixed
        or mixed_edition
        or _POLAR.search(text)
        or named
        or re.search(r"那一下|想不起|记不清|不记得|记得|那段|那一幕", text)
    ):
        return None
    docs = _catalog(db, workspace, locate=locate)
    if not docs or (not managed and not mixed and not clue_match and current not in docs
                    and not (continuation and current is None)):
        return None
    # A reader can start a fresh unresolved choice while an earlier one is
    # still open. Keep the previous task only for a continuation or addendum.
    if (managed and mixed and pending_evidence_enabled()
            and re.search(r"(?:谁|什么|哪|多少|几).{0,45}[？?]", text)
            and (re.search(r"换个问题|另问一题|重新问|前一问作废", text)
                 or any(clause not in managed["question"] for clause in
                        re.findall(r"(?:还要|还请|并请)[^，,。？！?!]{3,}", text)))
            and not re.search(r"上一问|上个问题|刚才的问题|另外|也要|一并|同时|一起", text)):
        managed = {}
    pool = list(managed.get("candidates", docs))
    question = managed.get("question", text)
    if locate and managed and text.rstrip().endswith(("？", "?")) and text not in question:
        question += "\n用户补充：" + text
    edition = "original" if original and not latest else "latest" if latest and not original else ""
    unset = mixed_edition or (original and latest) or managed.get("edition_open", False)
    scene = managed.get("scene", "")
    clue = (semantic_anchor or clue_match[1].strip()) if clue_match else ""
    topic = managed.get("selected") or (None if managed else current)
    if locate:
        anchor = clue or scene
        if not anchor and topic:
            last = db.execute(
                """SELECT scene FROM topic_reading_focus WHERE workspace=? AND topic=? AND revision=(
                   SELECT max(revision) FROM topic_events WHERE workspace=? AND topic=? AND kind='turn')""",
                (workspace, topic, workspace, topic),
            ).fetchone()
            anchor = last[0] if last else ""
        refs = _chapter_refs(db, workspace, anchor)
        docs.update(refs)
        if not clue and anchor and topic and topic not in refs:
            docs[topic] = None
    if mixed:
        topic, scene, pool = None, "", list(docs)
    elif clue:
        # A clarification can redirect the reader even while an edition choice is pending.
        pool = list(docs)
        matches = {t: _scene(db, workspace, t, docs.get(t), clue, locate=locate)
                   for t in pool if not locate or t in refs}
        hits = [t for t, value in matches.items() if value != ""]
        if len(hits) == 1 and matches[hits[0]]:
            topic, scene = hits[0], clue
        elif (
            not hits
            and managed.get("selected")
            and not re.search(r"换到|换回|切回|回到", text)
            and (
                action := re.fullmatch(
                    r"(?:他|她|那个人)?(?:伸手)?(推|拉|拿|放|碰)(?:了|过)?(?:东西|一下)", clue
                )
            )
            and action[1] in question
        ):
            pool = [topic]  # Repeating just the known action supplies no new scene or edition.
            if locate:
                docs[topic] = _chapter_refs(db, workspace, scene).get(topic)
        else:
            topic, scene, pool = None, "", hits or pool
    elif len(named) == 1 and named[0] in pool:
        topic = named[0]
        if topic != managed.get("selected"):
            scene = ""
    elif _POLAR.search(text) and re.search(r"换到|切回|回到|换回", text) and not managed:
        topic = None
    if topic not in docs or not docs.get(topic):
        topic = None
    if topic:
        remembered, previous = _focus(db, workspace, topic, docs[topic][0])
        if locate and remembered and not _scene(db, workspace, topic, docs[topic], remembered, locate=True):
            remembered, previous = "", ""
        scene = scene or remembered
        edition = edition or ("" if unset else managed.get("edition") or previous)
        if scene and not edition and not unset:
            edited = db.execute(
                "SELECT 1 FROM topic_events WHERE workspace=? AND topic=? AND "
                "(kind='note' OR (kind='turn' AND (instr(user,'更正') OR instr(user,'改为') OR instr(user,'改成')))) LIMIT 1",
                (workspace, topic),
            ).fetchone()
            if not edited:
                edition = "original"
    if not topic or not scene or not edition:
        want = "edition" if topic and scene else "topic"
        if not scene and not clue and not named and not managed.get("selected"):
            topic = None
        choices = [topic] if topic else list(pool)
        state = dict(
            reading=True,
            question=question,
            candidates=choices,
            selected=topic,
            scene=scene,
            edition=edition,
            edition_open=bool(unset),
        )
        reply = (
            "这处场景已经确定。你想核对最初读到的情节，还是后来改过的说法？"
            if want == "edition"
            else "你指的是哪一幕？请给一个能区分场景的动作、人物或物件线索。"
        )
        return dict(chosen=None, pending=state, clarification=reply)
    clarification = next(
        (clause.strip() for clause in re.split(r"(?<=[。！？?])", text) if _ASK_IDENTITY.search(clause)), ""
    )
    if managed:
        # A fully restated fact request can resolve the pending choice by itself.
        # Carrying an earlier "I haven't chosen" into the wire contradicts that selection.
        choosing = resume and (clue_match or original or latest) and (
            _MIXED_SCENE.search(managed["question"]) or _MIXED_EDITION.search(managed["question"]))
        confirmed = choosing and os.getenv("HR_CONFIRMED_SCENE_PROMPT", "1") == "1"
        if confirmed and os.getenv("HR_PARTIAL_SCENE_SELECTION", "1") == "1":
            question = _selected_task(managed["question"], text, clue_match, edition)
        elif confirmed:
            question = _resolved_request(managed["question"], text, text[clue_match.end():] if clue_match else text)
        elif (choosing
                and not re.search(r"也要|另外|一并|同时|一起|上个问题|刚才的问题", text)):
            from .scene_evidence import factual_question
            restated = factual_question(text[clue_match.end():] if clue_match else text)
            old_fact = factual_question(managed["question"])
            if restated and (not old_fact or old_fact == restated or re.search(r"两项(?:是什么|呢|吗)", old_fact)):
                question = text
        # A resolved redirect with a new factual question supersedes an unanswered
        # question on the abandoned scene. Bare clues still resume the pending ask.
        if not confirmed and locate and clue_match and re.match(r"(?:换[到回]|回到|切回|再说说)", text):
            after_clue = text[clue_match.end():]
            if (re.search(r"(?:[谁几哪]|什么|多少|如何|多久|多远).{0,65}[？?]", after_clue)
                    and not re.search(r"也要|另外|一并|同时|一起|上个问题|刚才的问题", text)):
                question = text
        # Preserve the requested action without repeating a now-resolved declaration of ambiguity.
        clauses = re.split(r"(?<=[。！？?])", question)
        if not confirmed and len(clauses) > 1 and _POLAR.search(clauses[-2] if not clauses[-1] else clauses[-1]):
            question = next(c for c in reversed(clauses) if c)
        if clarification and clarification not in question:
            question += " " + clarification
    identify = bool(_ASK_IDENTITY.search(question))
    rev, chapter = docs[topic]
    literal = _scene(
        db,
        workspace,
        topic,
        docs[topic],
        scene,
        antecedents=edition == "original",
        identify=identify and edition == "original",
        locate=locate,
    )
    source, revision = (
        (literal, rev)
        if edition == "original"
        else _current_note(db, workspace, topic, chapter, literal or "", question)
    )
    marker = "按小说原始正文" if edition == "original" else "按最新工作稿"
    request = f"第{chapter}章。{marker}，{scene}那一幕。{question}"
    revisions = {revision} if source else set()
    locator = literal if identify and edition == "original" else ""
    selected_note = source if edition == "latest" else ""
    if edition == "latest" and source and literal:
        locator = literal if scene not in source and len(literal) <= 300 else ""
        if identify or re.search(r"还是(?:那个人|同一人|他|她)|刚才那个人|同一个人", question):
            linked = _scene(db, workspace, topic, docs[topic], scene, antecedents=True, identify=identify, locate=locate)
            if linked and (identify or linked != literal) and len(linked) <= 600:
                locator = linked
        if locator:
            revisions.add(rev)
            source = f"同一幕的定位原句：{locator}\n此幕当前更正：{source}"

    refs = db.execute(
        "SELECT revision,message_id FROM topic_message_refs WHERE workspace=? AND topic=? AND role='user' AND revision IN (?,?) ORDER BY message_id",
        (workspace, topic, rev, revision),
    )
    evidence_ids = [message for source_rev, message in refs if source_rev in revisions]
    # The selected evidence already identifies the scene. Keep the user's actual
    # question for generation and the expanded search query for retrieval fallback.
    grounded_question = f"第{chapter}章，{marker}。{question}"
    footer_chapter = ""
    if resume and os.getenv("HR_CONFIRMED_SCENE_PROMPT", "1") == "1" and os.getenv("HR_PARTIAL_SCENE_SELECTION", "1") == "1":
        # Resolve an explicit trailing citation against the selected source.
        # Keep original reader wording for retrieval and bookmark matching.
        if _END_CHAPTER.search(grounded_question):
            if os.getenv("HR_READING_ACTION_SCOPE", "1") == "1":
                footer_chapter = chapter
                grounded_question = _END_CHAPTER.sub(f"正文答完后另起一行，照写来源章号。\n第{chapter}章", grounded_question)
            else:
                grounded_question = _END_CHAPTER.sub(f"回答的最后一行写「第{chapter}章」。", grounded_question)
    scoped = bool(source and len(evidence_ids) == len(revisions) and len(source) <= 800)
    if identify and edition == "latest" and rev not in revisions:
        scoped = False
    rule = revision_outcome_suffix(request)
    if identify and rule:
        rule = "\n先按定位原句说明所问人物，再列生效更正的对象和结果。成败未明说时，只给更正写明的结果。"
    return dict(
        chosen=topic,
        chapter=chapter,
        question=request,
        grounded_question=grounded_question,
        footer_chapter=footer_chapter,
        focus=dict(source_revision=rev, scene=scene, edition=edition),
        evidence=source if scoped else "",
        identity_source=locator if scoped and identify else "",
        selected_note=selected_note if scoped and identify else "",
        trim_opening=scoped and (identify or edition == "latest"),
        evidence_ids=evidence_ids,
        suffix=rule,
    )
