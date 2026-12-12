"""Promote recurring source paragraphs without caching an edition or an assistant answer."""

import hashlib
import json

from .chapter_history import _EDIT

_MAX_PROFILES = 8
_LIFETIME_SECONDS = 30 * 60


def _hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def stable_material(built, events, system_count):
    if "scene_material" in built:
        return built["scene_material"]
    # Other topic workspaces can also attach immutable references. Only learn
    # exact paragraphs the ordinary retrieval path has actually sent.
    visible = "\n".join(m["content"] for m in built["messages"][system_count:])
    candidates = []
    revision = 0
    message_id = 0
    recalled = set(built.get("recalled", ()))
    remembered = []
    last_edit = 0
    for index, event in enumerate(events, 1):
        message_id += 1
        user_id = message_id
        if event["kind"] == "turn":
            message_id += 1
        if event["kind"] == "note" or (event["kind"] == "turn" and _EDIT.search(event["user"])):
            remembered.clear()
            last_edit = index
        elif event["kind"] == "turn" and user_id in recalled:
            remembered.extend(
                line
                for line in event["user"].splitlines()
                if 12 <= len(line) <= 320 and line in visible and not any(ch in line for ch in "?？")
            )
        if event["kind"] != "source":
            continue
        revision = index
        for line in event["user"].splitlines():
            if len(candidates) >= 12:
                break
            line = line.strip()
            if 12 <= len(line) <= 320 and line in visible and line not in candidates:
                candidates.append(line)
    if revision and candidates:
        return revision, candidates, ""
    return (("dialogue", last_edit), remembered[:12], "") if remembered else None


def prepare(built, events, system_count, previous, profile, topic, budget, now, *, source_wire=None):
    if built.get("one_time_document"):
        return built, None
    # Reuse the complete opening already selected by the branch builder.
    # Verify it against the immutable attachment before promoting it.
    marks = built.get("cache_breakpoints")
    if marks and events and events[0]["kind"] == "source" and "scene_material" not in built:
        opening = built["messages"][system_count:marks[-1] + 1]
        if opening and opening[0]["content"] == "当前话题：" + topic:
            opening = opening[1:]
        literal = "".join(message["content"] for message in opening)
        source_text = source_wire or events[0]["user"]
        if literal and source_text.startswith(literal) and marks[-1] < len(built["messages"]) - 1:
            key = _hash(json.dumps([profile, "opening", _hash(source_text)], ensure_ascii=False))
            return dict(built, topic_prefix_key=key, topic_prefix_blocks=len(marks),
                        chat_prefix_blocks=len(marks), cache_evidence_prefix_only=True), None
    material = stable_material(built, events, system_count)
    if not material:
        return built, None
    source, lines, witness = material
    scope = _hash(json.dumps([profile, source], ensure_ascii=False))
    # One SQLite row per topic. Keep each owner's compatible profile warm
    # independently, including when agents take turns. Older rows have only
    # the most recent profile. Keep the stored alternatives flat and bounded.
    others = []
    active = None
    if previous:
        latest = previous.copy()
        profiles = [latest, *latest.pop("alternates", [])]
        for item in profiles:
            if 0 <= now - item["time"] < _LIFETIME_SECONDS:
                if item["scope"] == scope:
                    active = item
                elif len(others) < _MAX_PROFILES - 1:
                    others.append(item)
    previous = active or {"recent": [], "pinned": [], "misses": 0, "pause": 0}
    current = {_hash(line): line for line in lines if 12 <= len(line) <= 320 and line != witness}
    recent = previous["recent"]
    seen = {key for past in recent for key in past}
    state = dict(
        scope=scope,
        time=now,
        recent=(recent + [list(current)[:12]])[-6:],
        pinned=list(previous["pinned"]),
        misses=previous["misses"],
        pause=max(0, previous["pause"] - 1),
    )
    if others:
        state["alternates"] = others
    level = min(3, (len(recent) + 1) // 2)
    pinned = state["pinned"]
    if isinstance(source, tuple) and source[0] == "dialogue":
        # User statements can be superseded without an explicit edit marker.
        # Retain only the leading run that this turn's retrieval corroborates.
        for index, line in enumerate(pinned):
            if _hash(line) not in current:
                del pinned[index:]
                break
    if not previous["pause"]:
        for key, line in current.items():
            if len(pinned) >= level:
                break
            if (
                key in seen
                and line not in pinned
                and sum(map(len, pinned)) + len(line) <= min(768, budget // 5)
            ):
                pinned.append(line)
    # A router can identify a scene by the line before the actual answer.
    # Preserve the entire retrieved window and its correction order in the tail.
    tail = built["messages"][system_count:]
    head = built["messages"][:system_count]
    blocks = []
    size = built["chars"]
    for line in [] if previous["pause"] else pinned:
        label = f"「{topic}」反复引用的原始资料\n" if not blocks else ""
        block = {"role": "user", "content": label + line}
        if size + len(block["content"]) > budget:
            break
        blocks.append(block)
        size += len(block["content"])
    # In a single chat request the unchanged evidence message is already a
    # longer reusable prefix than its extracted lines. In an Agent roundtrip
    # it arrives only *after* tool selection, so keep the lines for that phase.
    leading = tail[0]
    leading_digest = _hash(json.dumps([leading["role"], leading["content"]], ensure_ascii=False))
    state["leading_evidence"] = leading_digest
    chat_blocks = blocks
    if blocks and ("scene_material" in built or previous.get("leading_evidence") == leading_digest):
        leading_lines = set(leading["content"].splitlines())
        if all(line in leading_lines for line in pinned[:len(blocks)]):
            chat_blocks = []
    result = {
        **built,
        "messages": [*head, *chat_blocks, *tail],
        "chars": size if chat_blocks else built["chars"],
        "cache_breakpoints": list(range(system_count, system_count + len(chat_blocks))),
        "cache_evidence_prefix_only": True,
        "topic_prefix_blocks": len(blocks),
        "chat_prefix_blocks": len(chat_blocks),
        "agent_only_prefix": blocks if blocks and not chat_blocks else None,
        "topic_prefix_key": scope,
    }
    return result, state


def cached_input_tokens(usage):
    """Return confirmed reads from either supported chat usage format."""
    if not isinstance(usage, dict):
        return None
    detail = usage.get("prompt_tokens_details")
    nested = detail.get("cached_tokens") if isinstance(detail, dict) else None
    flat = usage.get("prompt_cache_hit_tokens")
    if nested is not None and flat is not None and (type(flat) is not int or flat != nested):
        return None
    reads = nested if nested is not None else flat
    if type(reads) is not int or reads < 0:
        return None
    total = usage.get("prompt_tokens")
    if total is not None and (type(total) is not int or total <= 0 or reads > total):
        return None
    return reads


def observed(state, blocks, usage):
    if not state or not blocks or not isinstance(usage, dict):
        return state
    reads = cached_input_tokens(usage)
    if reads is not None:
        state = dict(state, misses=0 if reads else state["misses"] + 1)
        if state["misses"] >= 3:
            state.update(pause=6, misses=0)
    return state
