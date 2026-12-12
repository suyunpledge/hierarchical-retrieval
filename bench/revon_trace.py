"""Measure real MiMo Agent requests. Never persist headers, keys or payloads."""

import hashlib
import io
import json
import time
from contextlib import contextmanager

import requests

from hierarchical_retrieval.core.hot_prefix import cached_input_tokens

PLAN = "https://token-plan-cn.xiaomimimo.com/v1"
DIRECT = "https://api.xiaomimimo.com/v1"
MODEL = "mimo-v2.6-flash"


def encode(value):
    # Revon 0.9.0 serialises requests with these exact settings.
    return json.dumps(value, ensure_ascii=False).encode("utf8")


def fingerprint(value):
    return hashlib.sha256(value).hexdigest()[:16]


def signature(data):
    body = json.loads(data)
    if data != encode(body):
        raise ValueError("Revon wire encoder changed, cannot verify byte prefixes")
    if body.get("tool_choice", "auto") != "auto" or body.get("model") != MODEL:
        raise ValueError("Expected MiMo with autonomous tool choice")
    messages = body["messages"]
    tools = body.get("tools", [])
    if not messages or not tools:
        raise ValueError("Expected an Agent run")
    # Compare the exact bytes of each message, including key order. Compare
    # everything else separately because tools may follow the messages.
    return {
        "messages": tuple(encode(m) for m in messages),
        "tools": encode(tools),
        "options": encode({k: v for k, v in body.items() if k not in ("messages", "tools")}),
        "order": tuple(body),
        "names": [t["function"]["name"] for t in tools],
        "last": messages[-1]["role"],
    }


def compare(old, new):
    previous = old["messages"] if old else ()
    messages = new["messages"]
    shared = 0
    for left, right in zip(previous, messages):
        if left != right:
            break
        shared += 1
    matched = bool(previous) and shared == len(previous)
    tools_changed = bool(old and old["tools"] != new["tools"])
    options_changed = bool(old and (old["options"] != new["options"] or old["order"] != new["order"]))
    return {
        "previous": len(previous),
        "messages": len(messages),
        "sent": fingerprint(b", ".join(messages)),
        "common_id": fingerprint(b", ".join(messages[:shared])),
        "common": shared,
        "common_bytes": sum(map(len, messages[:shared])) + 2 * max(shared - 1, 0),
        "tools": len(new["names"]),
        "surface": fingerprint(new["tools"]),
        "tools_changed": tools_changed,
        "options_changed": options_changed,
        "full": matched and not tools_changed and not options_changed,
        "tail": new["last"],
    }


class Wire:
    """One transport per Agent or a shared pool. Sequential requests only."""

    def __init__(self, client, endpoint):
        if endpoint not in (PLAN, DIRECT):
            raise ValueError("Unexpected endpoint")
        self.client = client
        self.endpoint = endpoint
        self.previous = None
        self.connection = None
        self.last_end = None
        self.tools = {}
        self.requests = []
        self.events = []
        self.timeline = []
        self.pending = []
        self.failures = []

    def observe(self, event):
        if event.get("type") == "tool_completed":
            self.events.append(event)
        if event.get("type") in (
            "cache_prefix_reused",
            "prefix_context_changed",
            "run_envelope_reused",
            "compaction_deferred",
            "step_budget_warning",
            "cache_prefix_checkpointed",
        ):
            self.timeline.append((len(self.requests), event["type"]))
        if event.get("type") == "compaction":
            keys = ("before", "after", "target_chars", "committed", "reason", "preserved_prefix_messages")
            self.pending.append({k: event[k] for k in keys if k in event})

    @contextmanager
    def send(self, request, timeout):
        if request.full_url != self.endpoint + "/chat/completions":
            raise ValueError("Unexpected host")
        current = signature(request.data)
        row = compare(self.previous, current)
        self.tools[row["surface"]] = current["names"]
        started = time.monotonic()
        for attempt in range(3):
            try:
                with self.client.post(
                    request.full_url,
                    data=request.data,
                    headers=dict(request.header_items()),
                    timeout=timeout,
                    allow_redirects=False,
                    stream=True,
                ) as response:
                    conn = getattr(response.raw, "connection", None)
                    sock = getattr(conn, "sock", None)
                    if response.status_code == 200:
                        data = response.content
                        break
                    code = response.status_code
                    self.failures.append(code)
                    if code not in (429, 500, 502, 503, 504):
                        raise RuntimeError(f"MiMo HTTP {code}")
            except (requests.ConnectionError, requests.Timeout) as exc:
                self.failures.append(type(exc).__name__)
            if attempt < 2:
                time.sleep(2**attempt)
        else:
            raise RuntimeError(f"Transport failed {self.failures}")
        end = time.monotonic()
        result = json.loads(data)
        usage = result["usage"]
        cached = cached_input_tokens(usage)
        if cached is None:
            raise ValueError("Missing or invalid cache receipt")
        row.update(
            input=usage["prompt_tokens"],
            cached=cached,
            output=usage["completion_tokens"],
            cache_fields=[
                name for name in ("prompt_tokens_details", "prompt_cache_hit_tokens") if name in usage
            ],
            finish=result["choices"][0]["finish_reason"],
            model=result["model"],
            elapsed_ms=round((end - started) * 1000),
            gap_ms=round((started - self.last_end) * 1000) if self.last_end else None,
            same_socket=sock is self.connection if self.connection is not None and sock is not None else None,
            compactions=self.pending,
            errors=self.failures,
        )
        self.requests.append(row)
        self.pending, self.failures = [], []
        self.previous, self.last_end, self.connection = current, end, sock
        yield io.BytesIO(data)
