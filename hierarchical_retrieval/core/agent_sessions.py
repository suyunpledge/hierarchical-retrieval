"""Per-topic continuation decisions for an Agent that retrieves its current task through a tool."""

from dataclasses import dataclass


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
