"""Retrieve a source paragraph for a paraphrase and assemble a bounded chapter excerpt."""
import os
import re
from functools import lru_cache
from urllib.parse import urlsplit

import numpy as np
import requests

from ..utils.text_processor import TextProcessor
from .branch_context import _document_receipt, _render_opening, _sent_opening, opening_block_size
from .chapter_history import is_ordinary_question

_MODES = {"sentence", "chapter", "adaptive", "adaptive-reuse"}


def mode():
    value = os.getenv("HR_LOCATED_EVIDENCE_MODE", "")
    return value if value in _MODES else ""


def expired_policy():
    value = os.getenv("HR_EXPIRED_CHAPTER_POLICY", "")
    return value if value in ("compact", "rewrite", "selective") else ""


def source_documents(db, workspace):
    rows = db.execute(
        """SELECT kind,user FROM topic_events WHERE workspace=? AND kind IN ('source','turn')
           AND instr(substr(user,1,160),'章')>0 AND instr(user,char(10))>0""", (workspace,)
    )
    return tuple(text for kind, text in rows if kind == "source" or _document_receipt(text))


def paragraphs(document):
    for chapter, start, end in TextProcessor.chapter_spans(document):
        body = document[start:end].strip().partition("\n")[2]
        yield chapter, tuple(s.strip() for s in body.splitlines() if s.strip())


def _vectors(texts, url, model):
    matrix = None
    for start in range(0, len(texts), 12):
        batch = texts[start:start+12]
        response = requests.post(url + "/v1/embeddings", json={"model": model, "input": list(batch)}, timeout=(2, 20))
        response.raise_for_status()
        data = sorted(response.json()["data"], key=lambda item: item["index"])
        if [item["index"] for item in data] != list(range(len(batch))):
            raise ValueError("Incomplete paragraph embeddings")
        batch_vectors = np.asarray([item["embedding"] for item in data], dtype=np.float32)
        if batch_vectors.ndim != 2 or not batch_vectors.shape[1]:
            raise ValueError("Invalid paragraph embedding")
        if matrix is None:
            matrix = np.empty((len(texts), batch_vectors.shape[1]), dtype=np.float32)
        if batch_vectors.shape[1] != matrix.shape[1]:
            raise ValueError("Inconsistent paragraph embedding dimensions")
        norms = np.linalg.norm(batch_vectors, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("Invalid paragraph embedding")
        np.divide(batch_vectors, norms, out=matrix[start:start + len(batch)])
    return matrix if matrix is not None else np.empty((0, 0), dtype=np.float32)


@lru_cache(maxsize=64)
def _document_vectors(text, url, model):
    rows, passages = [], []
    for chapter, lines in paragraphs(text):
        for i, line in enumerate(lines):
            if 4 <= len(line) <= 1000:
                rows.append((chapter, i, line))
                passages.append(" ".join(lines[max(0,i-1):i+2])[:1000])
    if not rows:
        return rows, None
    matrix = _vectors([line for _, _, line in rows], url, model)
    neighbors = _vectors(passages, url, model)
    matrix *= 0.6
    neighbors *= 0.4
    matrix += neighbors
    return rows, matrix


@lru_cache(maxsize=256)
def _query_vector(clue, url, model):
    return _vectors([clue], url, model)[0]


def factual_question(text):
    """Use the actual fact request, excluding chapter-switch and edition instructions."""
    for clause in reversed(re.split(r"[。！？?!\n]", text)):
        if len(clause.strip()) >= 8 and re.search(r"什么|多少|哪|几|谁|怎么|如何|多远|多久", clause):
            return clause.strip(" ，,")
    return ""


def _best_in_chapters(rows, scores, doc_index):
    best = {}
    for (chapter, index, line), score in zip(rows, scores):
        if chapter not in best or score > best[chapter][0]:
            best[chapter] = (float(score), (doc_index, chapter), index, line)
    return best.values()


def _chapter_leaders(parts, query):
    leaders = []
    for doc_index, (rows, matrix) in enumerate(parts):
        if matrix is None:
            continue
        leaders.extend(_best_in_chapters(rows, matrix @ query, doc_index))
    return sorted(leaders, reverse=True)


def resume_enabled():
    return os.getenv("HR_SCENE_CANDIDATES") == "5" and os.getenv("HR_SCENE_RESUME", "1") == "1"


def pending_evidence_enabled():
    return (resume_enabled() and os.getenv("HR_CONFIRMED_SCENE_PROMPT", "1") == "1"
            and os.getenv("HR_PARTIAL_SCENE_SELECTION", "1") == "1"
            and os.getenv("HR_PENDING_SCENE_EVIDENCE", "1") == "1")


def question_bookmark(db, workspace, question, *, agent_id=None):
    """Find the last confirmed scene of a branch on which this exact fact was asked."""
    if not question:
        return None
    rows = db.execute(
        """SELECT s.user, f.scene, e.user FROM topic_active_reading_focus f
           JOIN topic_events e ON (e.workspace,e.topic,e.revision)=(f.workspace,f.topic,f.revision)
           JOIN topic_events s ON (s.workspace,s.topic,s.revision)=(f.workspace,f.topic,f.source_revision)
           WHERE f.workspace=? AND f.agent=? AND NOT EXISTS (
               SELECT 1 FROM topic_events n WHERE n.workspace=f.workspace AND n.topic=f.topic
               AND n.kind='source' AND n.revision>f.source_revision)""", (workspace, agent_id or "")
    )
    matches = [(doc, scene) for doc, scene, user in rows if factual_question(user) == question]
    return matches[0] if len(matches) == 1 else None


def _supported_bookmark(parts, documents, chapter, bookmark, clue_query, fact_query, clue_peak, fact_peak):
    doc, ch = chapter
    if not bookmark or documents[doc] != bookmark[0]:
        return ""
    rows, matrix = parts[doc]
    centers = [index for label,index,line in rows if label == ch and line == bookmark[1]]
    if len(centers) != 1:
        return ""
    nearby = [j for j,(label,index,_) in enumerate(rows) if label == ch and abs(index-centers[0]) <= 2]
    window = matrix[nearby]
    # Both cues must support the same nearby passage as well as the same chapter.
    supported = ((window @ clue_query >= max(0.55, clue_peak-0.075))
                 & (window @ fact_query >= max(0.55, fact_peak-0.075)))
    return bookmark[1] if np.any(supported) else ""


def _corroborated_line(parts, query, peak, clue, pending):
    """Prefer one passage that independently matches two parts of a clarification."""
    cues = [c for c in re.split(r"[，,。？！?!]", clue) if len(c.strip()) >= 4]
    tasks = [c for c in re.split(r"[，,。？！?!\n]", pending)
             if len(c) <= 160 and re.search(r"谁|什么|哪里|几|多少|如何|怎么|多久|多远", c)]
    if len(tasks) > 8:
        return ""
    if not cues or len(cues) + len(tasks) < 2:
        return ""
    def phrases(cue):
        return {cue[i:i+n] for n in (2,3,4) for i in range(len(cue)-n+1)}
    patterns = [phrases(c) for c in cues + tasks]
    ignored = {"东西", "什么", "一个", "那一", "那一幕", "手里", "的是", "还要", "那个", "对方"}
    def independent(line, first, second):
        # One substantial literal match, plus either another phrase or two
        # disjoint bigrams from a separate cue. A repeated word counts once.
        for word in first:
            if len(word) < 3 or word not in line:
                continue
            rest = line.replace(word, " ")
            matched = {w for w in second if w in rest}
            if any(len(w) >= 3 for w in matched):
                return True
            if any(other in rest.replace(w, " ") for w in matched for other in matched if w != other):
                return True
        return False

    patterns = [pattern - ignored for pattern in patterns]
    pairs = [(patterns[i], patterns[j]) for i in range(len(cues)) for j in range(i+1,len(patterns))]
    winner = ""
    for rows, matrix in parts:
        if matrix is None:
            continue
        scores = matrix @ query
        for idx in np.argsort(scores)[-16:]:
            if scores[idx] < max(0.50, peak - 0.10):
                continue
            line = rows[idx][2]
            if any(independent(line,a,b) or independent(line,b,a) for a,b in pairs):
                if winner:
                    return ""
                winner = line
    return winner


def _within_chapter_line(parts, leader, clue_vector, clue, pending, url, model):
    """Break a close paragraph tie inside a chapter that has already won routing."""
    peak, (doc_index, chapter), _, incumbent = leader
    fact = factual_question(pending)
    if not fact or fact in clue or len(clue) + len(fact) > 400:
        return incumbent
    rows, matrix = parts[doc_index]
    scores = matrix @ clue_vector
    ordered = sorted((i for i, row in enumerate(rows) if row[0] == chapter),
                     key=lambda i: scores[i], reverse=True)
    nearby = [i for i in ordered[:5] if scores[i] >= peak - 0.055]
    if len(nearby) < 2:
        return incumbent

    # A challenger must add two independent literal cues that the incumbent
    # lacks. A single repeated verb, character name or generic question cannot
    # by itself change the chosen paragraph.
    common = _grams(incumbent) | {"什么", "哪里", "还要", "那个", "东西", "手里", "对方", "的是"}
    clue_terms, fact_terms = _grams(clue) - common, _grams(fact) - common
    supported = set()
    for i in nearby:
        line = rows[i][2]
        for term in clue_terms & _grams(line):
            if fact_terms & _grams(line.replace(term, " ")):
                supported.add(i)
                break
    if not supported:
        return incumbent
    try:
        joint = _query_vector(clue + "。" + fact, url, model)
    except (requests.RequestException, KeyError, TypeError, ValueError):
        return incumbent
    combined = matrix[nearby] @ joint
    best, second = np.argsort(-combined, kind="stable")[:2]
    index = nearby[best]
    if index in supported and combined[best] - combined[second] >= 0.005:
        return rows[index][2]
    return incumbent


def paraphrase_anchor(clue, documents, question="", *, bookmark=None, pending_question=""):
    """Return a literal anchor only if one chapter beats its competitors by a margin."""
    if len(clue) < (8 if question else 10) or any(clue in doc for doc in documents):
        return ""
    url = os.getenv("HR_EMBED_URL", "").rstrip("/")
    if urlsplit(url).hostname not in {"localhost", "127.0.0.1", "::1"}:
        return ""
    model = os.getenv("HR_EMBED_MODEL") or "bge-m3"
    try:
        parts = [_document_vectors(doc, url, model) for doc in documents]
        clue_query = _query_vector(clue, url, model)
        best = _chapter_leaders(parts, clue_query)
        if not best or best[0][0] < 0.55:
            return ""
        if pending_question:
            supported = _corroborated_line(parts, clue_query, best[0][0], clue, pending_question)
            if supported:
                return supported
        if len(best) == 1 or best[0][0] - best[1][0] >= 0.055:
            if pending_question and os.getenv("HR_WITHIN_CHAPTER_RERANK", "1") == "1":
                return _within_chapter_line(parts, best[0], clue_query, clue, pending_question, url, model)
            return best[0][3]
        # Two independently worded cues must both prefer the same chapter and
        # point within two source paragraphs of each other. A tie remains open.
        if not question or question in clue or clue in question or best[0][0] - best[1][0] < 0.0275:
            return ""
        fact_query = _query_vector(question, url, model)
        corroboration = _chapter_leaders(parts, fact_query)
        score, chapter, index, line = corroboration[0]
        if (score >= 0.55 and score - corroboration[1][0] >= 0.0275
                and chapter == best[0][1] and abs(index - best[0][2]) <= 2):
            return line
        if bookmark and chapter == best[0][1] and score - corroboration[1][0] >= 0.055:
            return _supported_bookmark(parts, documents, chapter, bookmark, clue_query, fact_query, best[0][0], score)
    except (requests.RequestException, KeyError, TypeError, ValueError):
        return ""
    return ""


def _grams(text):
    return {word[i:i+2] for word in re.findall(r"[\w]+", text) for i in range(len(word)-1)}


@lru_cache(maxsize=128)
def _nearby_vectors(lines, url, model):
    return _vectors(list(lines), url, model)


def _fact_parts(facts):
    return [s.strip() for s in re.split(r"[，,；;]", facts)
             if re.search(r"谁|哪|什么|多少|几|怎么|如何|多久|多远", s)]


def _extend_for_facts(lines, start, end, facts, spare_chars):
    """Bridge a few contiguous paragraphs if one part of the question has better evidence nearby."""
    parts = _fact_parts(facts)
    url = os.getenv("HR_EMBED_URL", "").rstrip("/")
    if (len(parts) < 2 or spare_chars <= 0
            or urlsplit(url).hostname not in {"localhost", "127.0.0.1", "::1"}):
        return start, end
    low, high = max(0, start-2), min(len(lines), end+2)
    nearby = tuple(lines[low:high])
    if (low == start and high == end) or any(len(line) > 1000 for line in nearby):
        return start, end
    model = os.getenv("HR_EMBED_MODEL") or "bge-m3"
    candidates = []
    try:
        vectors = _nearby_vectors(nearby, url, model)
        for part in parts:
            scores = vectors @ _query_vector(part, url, model)
            best = int(scores.argmax())
            gain = float(scores[best] - max(scores[start-low:end-low]))
            if scores[best] >= 0.50 and gain >= 0.02:
                candidates.append((gain, low + best))
    except (requests.RequestException, KeyError, TypeError, ValueError):
        return start, end
    left, right = start, end
    for _, index in sorted(candidates, reverse=True):
        a, b = min(left, index), max(right, index+1)
        extra = (*lines[a:start], *lines[end:b])
        if len(extra) <= 3 and sum(len(line)+1 for line in extra) <= min(spare_chars, 180):
            left, right = a, b
    return left, right


def _scene_source(chapter, scene, events, *, history_filter="0"):
    matches = []
    changes = []
    for event in events:
        user = event["user"]
        if event["kind"] == "source" or (event["kind"] == "turn" and _document_receipt(user)):
            for ch, lines in paragraphs(user):
                if ch == chapter:
                    matches.append((user, lines))
        elif event["kind"] == "note" or (event["kind"] == "turn" and not is_ordinary_question(user)):
            if history_filter != "0" and event["kind"] == "turn" and event.get("assistant") is not None:
                from .implicit_followup import selection_only, settled_read_question

                if selection_only(user) or (history_filter == "1" and settled_read_question(user)):
                    continue
            # A declarative user turn may be a correction even without an edit marker.
            chapters = set(TextProcessor.chapter_ids(user))
            if not chapters or chapter in chapters:
                changes.append(user)
        elif event["kind"] != "turn" or event.get("assistant") is None:
            return None
    if len(matches) != 1:
        return None
    document, lines = matches[0]
    indices = [i for i,line in enumerate(lines) if scene in line]
    if len(indices) != 1:
        return None
    return document, lines, indices[0], changes


def _nearby_terms(lines, i, start, end, terms):
    covered = _grams("\n".join(lines[start:end]))
    for j in range(max(0, i-3), min(len(lines), i+4)):
        if not start <= j < end and len((terms - covered) & _grams(lines[j])) >= 2:
            start, end = min(start, j), max(end, j+1)
            covered = _grams("\n".join(lines[start:end]))
    return start, end


def _distant_match(lines, start, end, terms, excerpt):
    support = len(terms & _grams(excerpt))
    distant = max((len(terms & _grams(line)) for j,line in enumerate(lines) if not start <= j < end), default=0)
    return distant >= max(3, support+2)


def _rank_fact_positions(document, chapter, parts, count, url, model):
    rows, matrix = _document_vectors(document, url, model)
    if matrix is None:
        return []
    indices = [i for i, row in enumerate(rows) if row[0] == chapter]
    if not indices:
        return []
    # Single-chapter sources share the locator's cached matrix without copying it.
    vectors = matrix if len(indices) == len(rows) else matrix[indices]
    rankings = []
    for part in parts:
        scores = vectors @ _query_vector(part, url, model)
        order = np.argsort(-scores, kind="stable")[:count]
        rankings.append([(rows[indices[j]][1], float(scores[j])) for j in order])
    return rankings


def _candidate_span(document, chapter, lines, start, end, facts, count, distant, limit):
    parts = _fact_parts(facts)
    url = os.getenv("HR_EMBED_URL", "").rstrip("/")
    if (len(parts) != 2 or len(document) > 24000 or limit <= 0
            or urlsplit(url).hostname not in {"localhost", "127.0.0.1", "::1"}):
        return None
    try:
        # Always compute a runner-up so the distance check also applies at K=1.
        rankings = _rank_fact_positions(document, chapter, parts, max(2, count), url,
                                        os.getenv("HR_EMBED_MODEL") or "bge-m3")
    except (requests.RequestException, KeyError, TypeError, ValueError):
        return None
    if not rankings:
        return None
    if distant:
        # Replacing the scene needs a distinct action and independent support
        # for the other fact within the same exchange.
        lead = max(range(2), key=lambda k: rankings[k][0][1])
        index, peak = rankings[lead][0]
        runner_up = rankings[lead][1][1] if len(rankings[lead]) > 1 else 0.0
        if (peak < 0.60 or peak - runner_up < 0.055
                or len(_grams(parts[lead]) & _grams(lines[index])) < 2):
            return None
        partner = next((j for j, score in rankings[1-lead][:count]
                        if abs(j-index) <= 3 and score >= 0.45), None)
        if partner is None:
            return None
        # An action or question can be followed by a short reply.
        left, right = max(0, min(index, partner)-1), min(len(lines), max(index, partner)+2)
    else:
        left, right = start, end
        for ranking in rankings:
            peak = ranking[0][1]
            near = next((j for j, score in ranking[:count] if start-2 <= j < end+2
                         and score >= 0.45 and peak-score <= 0.05), None)
            if near is not None:
                left, right = min(left, near), max(right, near+1)
        if (left, right) == (start, end):
            return None
    if right-left > 8 or len("\n".join(lines[left:right])) > min(limit, 360):
        return None
    return left, right


def _action_witness(question, excerpt):
    """Point a carried follow-up at a literal clause already present in the excerpt."""
    extra = re.search(r"(?:还要|也请|另外请|并请|顺带)([^。？！?!\n]{3,100})", question)
    if not extra:
        return ""
    focus = re.split(r"[，,；;]", extra[1])[-1]
    if not re.search(r"哪|谁|什么|何处", focus):
        return ""
    focus = re.sub(r"^(?:写明|交代|说清|指出|说明|注明)|(?:哪里|哪个|哪件|哪种|什么|的是|手里|东西|的人)", " ", focus)
    words = focus.split()
    clauses = {part.strip() for part in re.split(r"[，,。；;！？?!\n]", excerpt)}
    clauses = [clause for clause in clauses if 3 <= len(clause) <= 90]
    for size in range(9, 1, -1):
        fragments = {word[i:i+size] for word in words for i in range(len(word)-size+1)}
        matches = [clause for clause in clauses if any(part in clause for part in fragments)]
        if matches:
            return matches[0] if len(matches) == 1 else ""
    return ""


_DIRECTION = re.compile(
    r"朝(?:着|向)?|冲(?:着|向)|向着|对(?:着|准)|"
    r"(?:举|挪|移|伸|放|塞|倒|丢|扔|送|递|交|拉|推|摆|贴|搭|靠|拍|砸|走)(?:了|着)?(?:给|到|在|向|往|进|入)"
)
_HANDOFF = re.compile(r"(?:送|递|交|转交|传|扔|丢)(?:了)?给")


def _competing_action_targets(scene_line, excerpt):
    # Successive movements in the same scene or a chain of handoffs in the
    # excerpt can change the referent while keeping the actor or object.
    return len(_DIRECTION.findall(scene_line)) > 1 or len(_HANDOFF.findall(excerpt)) > 1


def scene_excerpt(chapter, events, system, reading, budget, strategy, *, bind_actions=False):
    scene = reading["focus"]["scene"]
    latest = reading["focus"]["edition"] == "latest"
    action_scope = pending_evidence_enabled() and os.getenv("HR_READING_ACTION_SCOPE", "1") == "1"
    policy = os.getenv("HR_COMPACT_EDITION_RETURN", "0")
    compact = action_scope and policy in ("1", "selection-only")
    source = _scene_source(chapter, scene, events, history_filter=policy if compact and latest else "0")
    if source is None:
        return None
    document, lines, i, changes = source
    question = reading["grounded_question"]
    start, end = max(0, i-1), min(len(lines), i+2)
    facts = factual_question(question) if strategy == "adaptive-reuse" else ""
    terms = _grams(facts) if facts else _grams(question) - _grams(f"第{chapter}章按小说原始正文按最新工作稿" + scene)
    if facts and not latest:
        # Admit a nearby paragraph only if it adds vocabulary from the actual
        # question. Topic-switch wording should not send an otherwise local lookup to the whole chapter.
        start, end = _nearby_terms(lines, i, start, end, terms)
        if os.getenv("HR_LOCAL_EVIDENCE_EXPANSION") == "1":
            base_chars = (sum(len(m["content"]) for m in system) + len(question)
                          + len(f"第{chapter}章原文摘录\n") + len("\n".join(lines[start:end])))
            start, end = _extend_for_facts(lines, start, end, facts, budget - base_chars)
    excerpt = "\n".join(lines[start:end])
    distant = _distant_match(lines, start, end, terms, excerpt)
    quantity_missing = (strategy == "adaptive-reuse" and re.search(r"几楼|几层|多少|多远|多久", question)
                        and not re.search(r"[零〇一二两三四五六七八九十百千\d]+\s*(?:楼|层|[厘公千]?米|步|秒|分|小时|个)", excerpt))
    count = os.getenv("HR_SCENE_CANDIDATES", "")
    if count in {"1", "3", "5"} and facts and not latest and not quantity_missing:
        limit = budget - sum(len(m["content"]) for m in system) - len(question) - len(f"第{chapter}章原文摘录\n")
        span = _candidate_span(document, chapter, lines, start, end, facts, int(count), distant, limit)
        if span is not None:
            start, end = span
            excerpt = "\n".join(lines[start:end])
            distant = False
        # Keep a character's spoken response with the quoted question at the
        # edge of the excerpt when the reader asks what the character said.
        if (resume_enabled() and not distant and end < len(lines) and end-start < 8
                and re.search(r"说|解释|答|回话", facts)
                and re.search(r"[?？][”」』\"]$", lines[end-1])
                and lines[end].startswith(("“","「","『",'"'))
                and len(excerpt)+1+len(lines[end]) <= min(limit,360)):
            end += 1
            excerpt = "\n".join(lines[start:end])
    if strategy in ("adaptive", "adaptive-reuse") and ((not latest and (distant or quantity_missing))
                                   or (latest and not changes)):
        return None
    messages = [*system, {"role":"user","content":f"第{chapter}章原文摘录\n{excerpt}"}]
    if latest:
        messages.extend({"role":"user","content":t} for t in changes)
    if action_scope and (not compact or _competing_action_targets(lines[i], excerpt)):
        witness = _action_witness(question, excerpt)
        if witness:
            # Place evidence after the cached prefix and before the task. It
            # remains original evidence, including when a later edit changes it.
            pointer = f"补问对应的原文短句：『{witness}』。\n"
            if latest:
                pointer += "只替换更正点名的字段。补问单列，只答所问的动作细节。\n"
            if sum(len(m["content"]) for m in messages) + len(pointer) + len(question) <= budget:
                question = pointer + question
    messages.append({"role":"user","content":question})
    size = sum(len(m["content"]) for m in messages)
    if size > budget:
        return None
    # A resumed speaker/listener question can have two opposite exchanges in
    # the same excerpt. Keep the cached evidence stable and point at the
    # already located line in the question after the breakpoint.
    if (facts and not latest and "谁" in facts and re.search(r"问|答|说", facts)
            and re.search(r"[？?]", scene)
            and any(re.search(r"[？?]", lines[j]) for j in range(start, end) if j != i)):
        from .implicit_followup import _CLUE

        pointer = f"本轮所问的原句：{scene}\n"
        if not _CLUE.search(question) and scene not in question and size + len(pointer) <= budget:
            question = pointer + question
            messages[-1] = {"role":"user","content":question}
            size += len(pointer)
    if bind_actions and latest and any(re.search(r"(?:人物|动手者|行动者|物件|物品).{0,12}(?:改为|改成|替换为)", change)
                                      for change in changes):
        # Keep notes and literals intact. Bind the action wording to the selected
        # edition on the outbound turn only, including when the agent resumes.
        binding = "\n同一版内，动作说明承接本轮更正后的人物和物件。已列的主语、物件可省略，直接写所问动作及未改细节。"
        if size + len(binding) <= budget:
            messages[-1] = {**messages[-1], "content": question + binding}
            size += len(binding)
    return dict(messages=messages, chars=size, wire_user=question, checkpoint="", recalled=[],
                cache_breakpoints=[len(system)], cache_evidence_prefix_only=True,
                scene_material=(reading["focus"].get("source_revision", chapter), lines[start:end], lines[i]))


def reuse_intake(built, chapter, snapshot, system, topic, budget, *, whole, chapter_prefix=False, scene=""):
    """Replay the already-sent opening boundaries of a single matching chapter receipt."""
    history = snapshot["messages"]
    if not history or history[0]["role"] != "user":
        return None
    raw = history[0]["content"]
    if not _document_receipt(raw) or history[0].get("wire_content", raw) != raw:
        return None
    spans = list(TextProcessor.chapter_spans(raw))
    if len(spans) != 1 or spans[0][0] != chapter:
        return None
    label = {"role": "user", "content": "当前话题：" + topic}
    head = [*system, label]
    block = opening_block_size(budget - sum(len(m["content"]) for m in head), raw, chapter_prefix)
    chunks = _render_opening({"content": raw}, block)
    retained = min(2, snapshot["provider_cache"]["prefix_blocks"])
    marks, _, _ = _sent_opening(head + chunks[:retained], len(head), raw, block)
    if not marks:
        return None
    if whole:
        body = built["messages"][len(system)]["content"]
        if raw[spans[0][1]:spans[0][2]].strip() != body:
            return None
        messages = head + chunks + built["messages"][len(system)+1:]
    else:
        opening = (head + chunks)[:marks[-1]+1]
        tail = built["messages"][len(system):]
        if scene:
            first = tail[0]["content"].partition("\n")[2]
            sent = "".join(m["content"] for m in opening[len(head):])
            sent_lines = "\n" + "\n".join(s.strip() for s in sent.splitlines() if s.strip()) + "\n"
            if scene in first and "\n" + first + "\n" in sent_lines:
                tail = [{"role": "user", "content": "本轮场景：" + scene}, *tail[1:]]
        messages = opening + tail
    size = sum(len(m["content"]) for m in messages)
    if size > budget:
        return None
    return {**built, "messages": messages, "cache_breakpoints": marks, "chars": size}


def cached_chapter_excerpt(built, chapter, scene, events, system, budget):
    """Use a confirmed warm chapter when its discounted read can displace a costlier excerpt."""
    originals = set()
    for event in events:
        raw = event["user"]
        if event["kind"] == "source" or (event["kind"] == "turn" and _document_receipt(raw)):
            originals.update(raw[a:b].strip() for ch,a,b in TextProcessor.chapter_spans(raw) if ch == chapter)
    if len(originals) != 1:
        return None
    original = originals.pop()
    first = len(system)
    pointer = {"role": "user", "content": "本轮场景：" + scene}
    displaced = len(built["messages"][first]["content"]) - len(pointer["content"])
    # The observed read-to-ordinary price ratio is 1:20. Use characters
    # only as a within-language estimate, and leave room for tokenizer variation.
    if len(original) > 16 * displaced:
        return None
    messages = [*system, {"role": "user", "content": original}, pointer, *built["messages"][first+1:]]
    size = sum(len(m["content"]) for m in messages)
    if size > budget:
        return None
    return {**built, "messages": messages, "chars": size, "cache_breakpoints": [first]}
