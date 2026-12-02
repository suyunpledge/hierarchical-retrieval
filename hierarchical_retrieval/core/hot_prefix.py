"""Promote recurring source paragraphs without caching an edition or an assistant answer."""

import hashlib
import json

from .chapter_history import _EDIT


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


def prepare(built, events, system_count, previous, profile, topic, budget, now):
    material = stable_material(built, events, system_count)
    if not material or built.get("one_time_document"):
        return built, None
    source, lines, witness = material
    scope = _hash(json.dumps([profile, source], ensure_ascii=False))
    if not previous or previous["scope"] != scope or not 0 <= now - previous["time"] < 1800:
        previous = {"recent": [], "pinned": [], "misses": 0, "pause": 0}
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
    result = {
        **built,
        "messages": [*head, *blocks, *tail],
        "chars": size,
        "cache_breakpoints": list(range(system_count, system_count + len(blocks))),
        "cache_evidence_prefix_only": True,
        "topic_prefix_blocks": len(blocks),
        "topic_prefix_key": scope,
    }
    return result, state


def observed(state, blocks, usage):
    if not state or not blocks or not isinstance(usage, dict):
        return state
    detail = usage.get("prompt_tokens_details") or {}
    reads = detail.get("cached_tokens") if isinstance(detail, dict) else None
    if type(reads) is int and reads >= 0:
        state = dict(state, misses=0 if reads else state["misses"] + 1)
        if state["misses"] >= 3:
            state.update(pause=6, misses=0)
    return state
