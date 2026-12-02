"""Per-topic continuation decisions for an Agent that retrieves its current task through a tool."""

from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock


@dataclass(frozen=True)
class AgentHistory:
    session_id: str
    source_key: str
    prefix: tuple
    last_input_tokens: int

    def remaining_prefix(self, source_key, prefix, *, limit=4096):
        """Return the unsent suffix or None when the caller should open a fresh session."""
        if (
            not source_key
            or source_key != self.source_key
            or self.last_input_tokens >= limit
            or tuple(prefix[: len(self.prefix)]) != self.prefix
        ):
            return None
        return prefix[len(self.prefix) :]


class AgentCacheSlots:
    """Keep a bounded affinity to llama.cpp KV slots for recent Agent sessions."""

    def __init__(self, count):
        if count < 1:
            raise ValueError("slot count must be positive")
        self.count = count
        self._owners = OrderedDict()
        self._lock = Lock()

    def select(self, owner):
        with self._lock:
            slot = self._owners.pop(owner, None)
            if slot is None:
                if len(self._owners) < self.count:
                    slot = len(self._owners)
                else:
                    _, slot = self._owners.popitem(last=False)
            self._owners[owner] = slot
            return slot
