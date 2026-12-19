"""Opt-in compaction for Keystone agents sharing named HR notes.

Keystone still owns the archive, limits, cancellation and commit checks. Work
only on the supplied snapshot, never on another Agent's current conversation.
"""

import json

from .keystone_grounding import complete_recall

# Constant across compactions. Never put historical tool output in a user role.
_GAP = "旧记录已归档。查询须核对本轮指定版本，found 已含完整原话，无需重查。"


def align_keystone_identity(prompt, name):
    """Share the default rules before the agent-specific name, in the same system role."""
    line, separator, rules = prompt.partition("\n\n")
    if (
        not separator
        or not name
        or not name.isprintable()
        or line != f"You are {name}, a local agent. Use the workspace specified in the run environment."
        or not rules.startswith("Operating rules:\n")
    ):
        return prompt
    return rules + separator + line


def _receipt(call, message):
    """Only a completed named HR transaction can be re-read from the store."""
    if not isinstance(call, dict) or message.get("tool_call_id") != call.get("id"):
        return None
    fn = call.get("function")
    if not isinstance(fn, dict) or fn.get("name") not in ("topic_note", "topic_recall"):
        return None
    try:
        result = json.loads(message["content"])
        args = json.loads(fn["arguments"])
    except (KeyError, TypeError, ValueError, RecursionError):
        return None
    if not isinstance(result, dict) or not isinstance(args, dict) or "_retained" in result:
        return None
    subject = tuple(result.get(k) for k in ("library", "topic", "source"))
    revision = result.get("revision")
    if (
        not all(isinstance(s, str) and s.strip() for s in subject)
        or type(revision) is not int
        or revision < 1
    ):
        return None
    if fn["name"] == "topic_note":
        if (
            (args.get("library", subject[0]), args.get("topic"), args.get("source")) != subject
            or not isinstance(args.get("text"), str)
            or not args["text"].strip()
            or "status" in result
            or "error" in result
        ):
            return None
        return "write", subject, revision
    if not complete_recall(result, args):
        return None
    return result["version"], subject, revision


def _exchanges(turn):
    """Recognize whole OpenAI tool groups, including multiple calls in a turn."""
    i = 1
    receipts = []
    while i < len(turn):
        reply = turn[i]
        if reply["role"] != "assistant":
            return ()
        calls = reply.get("tool_calls")
        if not calls:
            return receipts if i == len(turn) - 1 else ()
        i += 1
        for call in calls:
            if i >= len(turn) or turn[i]["role"] != "tool":
                return ()
            receipt = _receipt(call, turn[i])
            if not receipt:
                return ()
            receipts.append(receipt)
            i += 1
    return receipts


def _project(messages, prefix, pins, target, size, valid_tool_pairs, current_note=None):
    if not prefix or messages[: len(prefix)] != list(prefix) or not valid_tool_pairs(messages):
        return None
    turns = []
    for message in messages[len(prefix) :]:
        role = message.get("role")
        if role not in ("assistant", "tool", "user") or not isinstance(message.get("content"), str):
            return None
        if role == "user":
            turns.append([])
        if not turns:
            return None
        turns[-1].append(message)
    if len(turns) < 3 or turns[-1][0]["content"] not in pins:
        return None
    # The active question and its complete native tool transcript are indivisible.
    active = turns.pop()
    current = {}
    for _, key, rev in _exchanges(active):
        current[key] = max(current.get(key, 0), rev)
    gap = {"role": "user", "content": _GAP}
    head = list(prefix)
    room = target - size(head) - size(active) - size([gap])
    if room <= 0:
        return None

    # Never evict plain dialogue, other tools, failures, pending clarification,
    # or a host-pinned task to buy a longer prefix.
    optional = {}
    kept = {}
    superseded = set()
    latest = {}
    previous_gap = len(turns)
    for index in reversed(range(len(turns))):
        turn = turns[index]
        if turn == [gap] and _GAP not in pins:
            previous_gap = min(previous_gap, index)
            continue
        evidence = _exchanges(turn)
        conflict = any(
            (key in current and current[key] != rev) or (kind == "current" and latest.get(key, 0) > rev)
            for kind, key, rev in evidence
        )
        for kind, key, rev in evidence:
            if kind != "earliest":
                latest[key] = max(latest.get(key, 0), rev)
        if (
            not evidence
            or turn[-1]["role"] != "assistant"
            or turn[-1].get("tool_calls")
            or (turn[0]["content"] in pins and turn[0]["content"] != active[0]["content"])
            or any(m["content"] in pins for m in turn[1:] if m["content"])
        ):
            kept[index] = turn
            room -= size(turn)
        elif conflict:
            # Keystone pins matching text, including earlier repetitions of the
            # same user question. Retain the pin, never its now-obsolete reply.
            superseded.add(index)
            if turn[0]["content"] in pins:
                kept[index] = turn[:1]
                room -= size(turn[:1])
        elif turn[0]["content"] in pins:
            kept[index] = turn
            room -= size(turn)
        else:
            optional[index] = evidence
    if room < 0:
        return None

    # Never leave an answer from a completed read detached from its receipts.
    # It becomes indistinguishable from ordinary dialogue in the next snapshot.
    last = len(turns) - 1
    # Query the store only for exchanges that would actually fit. The summary
    # must not scan every earlier write in a long conversation.
    eligible = {}

    def available(index):
        if index not in eligible:
            eligible[index] = current_note is None or all(
                kind != "write" or current_note(key, rev) for kind, key, rev in optional[index]
            )
        return eligible[index]

    if not current and last in optional and available(last):
        turn = turns[last]
        if size(turn) > room:
            return None
        kept[last] = turn
        room -= size(turn)

    # Only opening writes have a stable historical meaning. A 'current' read
    # may be obsolete before the very next turn. Do not move later writes up.
    boundary = 0
    opening_room = min(room, (target - size(head)) // 2)
    while boundary < min(previous_gap, last):
        receipts = optional.get(boundary)
        if not receipts or any(kind != "write" for kind, _, _ in receipts):
            break
        length = size(turns[boundary])
        if length > opening_room or not available(boundary):
            break
        head.extend(turns[boundary])
        room -= length
        opening_room -= length
        boundary += 1

    # Prefer recent complete exchanges over summary excerpts. Never retain a
    # bare tool result, split a batch or repeat an older version of a live read.
    removed = False
    for index in range(last, boundary - 1, -1):
        if index not in optional:
            removed |= index in superseded
            continue
        extra = size(turns[index]) - size(kept.get(index, []))
        if removed or extra > room or index < last - 1 or not available(index):
            removed = True
            continue
        kept[index] = turns[index]
        room -= extra
    if not removed:
        return None
    # Initial instructions and other tools may precede the first HR turn.
    # Inserting the marker before an untouched exchange would break its cache.
    candidate = head
    gap_pending = True
    for index in range(boundary, len(turns)):
        if gap_pending and (index not in kept or index in superseded):
            candidate.append(gap)
            gap_pending = False
        candidate.extend(kept.get(index, ()))
    candidate.extend(active)
    if size(candidate) <= target and valid_tool_pairs(candidate):
        return candidate
    return None


class _MemoryBudget:
    def __init__(self, native, validator):
        self.native = native
        self.valid_tool_pairs = validator
        self.coding = False
        self.scoped_checks = False
        self.protect_evidence = False
        self.recover_lookup = False
        self.pack_successes = False
        self.current_note = None
        self.compact_writes = False
        self.boundary = None
        self._boundary_limit = None

    @property
    def max_chars(self):
        if self._boundary_limit is None:
            return self.native.max_chars
        return min(self.native.max_chars, self._boundary_limit)

    @max_chars.setter
    def max_chars(self, value):
        self.native.max_chars = value

    @property
    def keep_tail(self):
        return self.native.keep_tail

    @keep_tail.setter
    def keep_tail(self, value):
        self.native.keep_tail = value

    def size(self, messages):
        return self.native.size(messages)

    def should_compact(self, messages):
        if self.boundary is not None:
            self._boundary_limit = self.boundary(messages)
            if self._boundary_limit is not None and self.size(messages) > self.max_chars:
                return True
        return self.native.should_compact(messages)

    def compact(
        self, messages, summariser=None, *, max_chars=None, pinned_contents=(), prefix_messages=(), **options
    ):
        if max_chars is None and self._boundary_limit is not None:
            max_chars = self.max_chars
        target = self.native.max_chars if max_chars is None else max_chars
        if summariser is None and prefix_messages and self.size(messages) > target:
            fits = options.get("layout_fits")
            if self.coding:
                from .revon_coding import project_coding

                mixed = project_coding(
                    self.native,
                    messages,
                    prefix_messages,
                    set(pinned_contents),
                    target,
                    options.get("sent_messages", 0),
                    self.valid_tool_pairs,
                    layout_fits=fits,
                    scoped_checks=self.scoped_checks,
                    protect_evidence=self.protect_evidence,
                    compact_writes=self.compact_writes,
                    current_note=self.current_note,
                )
                if mixed is not None:
                    return mixed
            result = _project(
                messages,
                prefix_messages,
                set(pinned_contents),
                target,
                self.size,
                self.valid_tool_pairs,
                self.current_note,
            )
            if result is not None and (fits is None or fits(result)):
                return result
        fallback = self.native.compact(
            messages,
            summariser,
            max_chars=max_chars,
            pinned_contents=pinned_contents,
            prefix_messages=prefix_messages,
            **options,
        )
        if self.recover_lookup and prefix_messages and summariser is None and self.size(fallback) < target:
            from .revon_coding import recover_first_lookup

            return recover_first_lookup(
                self.native,
                messages,
                fallback,
                pinned_contents,
                options.get("sent_messages", 0),
                target,
                self.valid_tool_pairs,
                options.get("layout_fits"),
                pack_successes=self.pack_successes,
            )
        return fallback


def enable_memory_prefix(agent):
    """Install before the first run, on this Agent only. Never replace custom policies."""
    if isinstance(agent.compactor, _MemoryBudget):
        return
    if type(agent.compactor).__module__ == "revon.compaction":
        from revon.compaction import ContextBudget
        from revon.context_transaction import valid_tool_pairs
    elif type(agent.compactor).__module__ == "keystone.compaction":
        from keystone.compaction import ContextBudget
        from keystone.context_transaction import valid_tool_pairs
    else:
        raise TypeError("Expected the default Keystone or Revon ContextBudget")
    if type(agent.compactor) is not ContextBudget:
        raise TypeError("Expected Keystone's default ContextBudget")
    agent.compactor = _MemoryBudget(agent.compactor, valid_tool_pairs)
