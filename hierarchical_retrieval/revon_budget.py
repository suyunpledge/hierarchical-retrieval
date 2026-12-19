"""An optional, receipt-driven history budget for one Revon coding Agent."""

from collections import deque
import re
from statistics import median_low
import time
from weakref import ref

from .revon_coding import enable_coding_memory


_BRIEF = re.compile(
    r"(?:只|仅)(?:需|须)?(?:答|回复|回答|输出|返回)|简短回答|一句话(?:说明|回答)|"
    r"\b(?:only (?:answer|reply|return|output)|(?:answer|reply|return|output) only|"
    r"just (?:answer|reply|return)|one[- ](?:word|line|sentence))\b",
    re.I,
)
_FILE_READS = {"read_file", "read_range", "grep", "file_outline", "find_files", "list_dir"}
_ECONOMY = (
    "保存须有本轮写入回执。独立查证合批做。旧事项优先看 prior_edits，有路径直接读，无路径再搜。"
    "只读必要文件，改参数用唯一短片段。测试用独立常量和短断言覆盖每个边界两侧及兼容行为。"
    "失败先查原因，不原样重跑。普通简报仅一句，报改动和实测结果，不复述需求。用户格式优先。"
)
_MAINTAINABLE = (
    "保存和验证都要拿到本轮成功回执。一句话简报，用户格式优先。"
    "查库和已知路径的读取一起做。未知路径优先用 prior_edits，否则只在指定目录用带 root 的 grep 定位。"
    "定位后直接读目标，已读懂行为就停止搜索。只改必要片段。"
    "写回归时把易变参数集中为测试内的具名常量，独立于被测代码。用表达式构造边界两侧的输入和预期值，"
    "避免手算、散落的重复数字和无关改动。核对单位、取整顺序与默认行为。失败先查原因，保留断言强度。"
)


def _opening_reads(report):
    """Count the first read block up to the first non-read, without retaining text."""
    size = 0
    seen_file = False
    for step in getattr(report, "steps", ()) or ():
        tool = getattr(step, "tool", "")
        if tool not in _FILE_READS and tool != "topic_recall":
            break
        value = getattr(step, "result", None)
        if getattr(step, "decision", "") != "ok" or not isinstance(value, str):
            return 0
        size += len(value)
        seen_file |= tool in _FILE_READS
    return size if seen_file else 0


def enable_economy(
    agent,
    *,
    adaptive=True,
    price_ratio=None,
    maintainable=False,
    recover_lookup=False,
    pack_successes=True,
    current_note=None,
):
    """Install before first use. Return a controller to observe after every task."""
    if current_note is not None and not callable(current_note):
        raise TypeError("Expected a bound HR revision guard")
    budget = AdaptivePrefix(agent, reserve_reads=True, price_ratio=price_ratio) if adaptive else None
    enable_coding_memory(
        agent, protect_evidence=True, recover_lookup=recover_lookup, current_note=current_note
    )
    agent.compactor.scoped_checks = True
    agent.compactor.compact_writes = True
    if recover_lookup and pack_successes:
        agent.compactor.pack_successes = True
    instructions = _MAINTAINABLE if maintainable else _ECONOMY
    if instructions not in agent.extra_system.split("\n\n"):
        agent.extra_system += "\n\n" + instructions
    return budget


def _room_for_reads(window, reads, depths, ratio):
    """Forecast a read block, charging for observed drops in recent prompt size.

    Saving S prompt tokens at the cached rate can only pay for S / (ratio-1)
    additional misses. A large drop is a signal, not proof of compaction.
    Do not plan on more steps than the lower median of recent file tasks.
    """
    samples = [(size, n) for size, n in zip(reads, depths) if size]
    if not samples or any(c == 0 for p, c in window):
        return 0
    typical = median_low(size for size, n in samples)
    calls = median_low(n for size, n in samples)
    drops, normal = [], []
    for (prior, _), (p, c) in zip(window, list(window)[1:]):
        if p * 4 <= prior * 3:
            drops.append((prior - p, p - c))
        else:
            normal.append(p - c)
    if drops:
        if not normal:
            return 0
        baseline = median_low(normal)
        if any((u - baseline) * (ratio - 1) > saved * calls for saved, u in drops):
            return 0
    return typical


def _target(ceiling, window):
    """Bound the reduction by recent room above a 90% token-weighted hit rate.

    With U misses and P input tokens, removing P - 10U *cached* tokens
    leaves 90% hits if the misses stay constant. The character limit is a
    proxy, not a prediction of the next provider receipt. Keep headroom for
    rebuilding by never cutting more than a third or going below 8k.
    """
    if len(window) < 6:
        return ceiling
    total = sum(p for p, _ in window)
    misses = sum(p - c for p, c in window)
    reducible = max(0, total - 10 * misses)
    floor = min(ceiling, max(8000, (2 * ceiling + 2) // 3))
    return max(floor, ceiling - (ceiling * reducible // total))


def _receipts(report):
    """Reject missing, mixed, ambiguous or malformed observations as a batch."""
    usage = getattr(report, "usage", None)
    if getattr(report, "stopped", None) != "final" or not isinstance(usage, dict):
        return None
    rows = usage.get("requests")
    if not isinstance(rows, (tuple, list)) or not rows:
        return None
    batch = []
    seen = set()
    route = None
    for row in rows:
        if not isinstance(row, dict) or row.get("stage") in ("integrate", "candidate", "review"):
            return None
        source = row.get("provider"), row.get("model")
        if not all(isinstance(s, str) and s for s in source) or (route and source != route):
            return None
        route = source
        identity = row.get("request_id"), row.get("attempt_id")
        if all(isinstance(s, str) and s for s in identity):
            if identity in seen:
                return None
            seen.add(identity)
        meter = row.get("usage")
        if not isinstance(meter, dict) or meter.get("cache_observed") is not True:
            return None
        p, c = meter.get("prompt_tokens"), meter.get("cached_tokens")
        if type(p) is not int or type(c) is not int or p <= 0 or not 0 <= c <= p:
            return None
        batch.append((p, c))
    for i, key in enumerate(("prompt_tokens", "cached_tokens")):
        if key in usage and (type(usage[key]) is not int or usage[key] != sum(row[i] for row in batch)):
            return None
    return route, batch


class AdaptivePrefix:
    """Enable once before the first run, then observe each completed RunReport.

    Only a continuation validated by Revon may use a smaller *soft* limit.
    No input messages, tool schemas, router choices or billing fields are edited.
    State is per Agent and holds counts and host scope identifiers only.
    """

    def __init__(self, agent, *, hold_brief=True, reserve_reads=False, price_ratio=None):
        if price_ratio is not None and (type(price_ratio) is not int or price_ratio < 1 or not reserve_reads):
            raise ValueError("Set reserve_reads and a positive integer uncached/cached price ratio")
        enable_coding_memory(agent)
        if agent.compactor.boundary is not None:
            raise ValueError("This Agent already has a boundary policy")
        self._agent = ref(agent)
        self._budget = agent.compactor
        self._window = deque(maxlen=12)
        self._reads = deque(maxlen=6)
        self._depths = deque(maxlen=6)
        self.price_ratio = price_ratio
        self.reserve_reads = reserve_reads
        self._scope = None
        self._stamp = None
        self.hold_brief = hold_brief
        self.held = False
        self.applied = None
        self._budget.boundary = self._boundary

    @property
    def limit(self):
        ceiling = self._budget.native.max_chars
        limit = _target(ceiling, self._window)
        if not self.reserve_reads or limit == ceiling:
            return limit
        # Hot Revon defers until 2 * max_chars. Reserve one observed opening
        # read block before that point, avoiding both gratuitous early rebuilds
        # and compaction in the middle of a lookup plus large file reads.
        peak = max(self._reads, default=0)
        p, c = self._window[-1]
        if not peak or 10 * c < 9 * p:
            return ceiling
        if self.price_ratio:
            room = _room_for_reads(self._window, self._reads, self._depths, self.price_ratio)
            return max(limit, ceiling - room // 2)
        return max(min(ceiling, 8000), (2 * ceiling + 2) // 3, ceiling - (peak + 1) // 2)

    def _evidence(self):
        agent = self._agent()
        evidence = getattr(agent, "_cache_evidence", None)
        namespace = getattr(agent, "_cache_namespace", None)
        if not isinstance(evidence, dict) or not callable(namespace):
            return None
        observed = evidence.get("observed_at")
        if type(observed) not in (int, float) or not 0 <= time.monotonic() - observed <= 60:
            return None
        key = evidence.get("namespace")
        return (key, observed) if key and key == namespace() else None

    def _boundary(self, messages):
        if (
            not self._window
            or len(messages) < 2
            or messages[-1].get("role") != "user"
            or messages[-2].get("role") != "assistant"
            or messages[-2].get("tool_calls")
            or self._evidence() != self._stamp
        ):
            return None
        # Short confirmations have few requests over which to amortize rebuilding.
        # Retain Revon's normal budget; its own route/pressure checks still apply.
        text = messages[-1].get("content")
        if (
            self.hold_brief
            and self.limit < self._budget.native.max_chars
            and isinstance(text, str)
            and _BRIEF.search(text[:512])
        ):
            self.held = True
            return None
        limit = self.limit
        if (
            self.price_ratio
            and limit < self._budget.native.max_chars
            and self._budget.size(messages) <= 2 * limit
        ):
            # No forecast overflow of the host's hot-cache deferral budget.
            # Do not impose a smaller target when Revon itself elects to rebuild.
            return None
        self.applied = limit
        return self.applied

    def observe(self, report):
        """Finish a task. Do not infer receipts from a text response or a prefix match."""
        self._budget._boundary_limit = None
        self.applied = None
        self.held = False
        run_id = getattr(self._agent(), "_run_id", None)
        receipts = None if run_id and run_id != getattr(report, "run_id", None) else _receipts(report)
        stamp = self._evidence()
        if not receipts or not stamp:
            self._window.clear()
            self._reads.clear()
            self._depths.clear()
            self._scope = self._stamp = None
            return
        route, batch = receipts
        scope = (stamp[0], route)
        if scope == self._scope and stamp == self._stamp:
            return
        if scope != self._scope or self._stamp is None or not 0 < stamp[1] - self._stamp[1] <= 60:
            self._window.clear()
            self._reads.clear()
            self._depths.clear()
        self._window.extend(batch)
        if self.reserve_reads:
            self._reads.append(_opening_reads(report))
            self._depths.append(len(batch))
        self._scope, self._stamp = scope, stamp
