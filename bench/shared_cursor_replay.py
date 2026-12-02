"""Replay two interleaved Agent cursors against the same persistent topic workspace.

Run from a checkout with the project's dependencies installed:
    python -m bench.shared_cursor_replay --output results/20261202-agent-memory/cursors.json
"""

import argparse
import json
import tempfile
from pathlib import Path

from hierarchical_retrieval.core.topic_workspace import TopicConflict, TopicWorkspaceStore


def run(root, named, pairs):
    a, b = [TopicWorkspaceStore(root, agent_id=name if named else None) for name in ("reader", "reviewer")]
    topics = [(a, "校对"), (b, "发布")]
    counts = dict(
        correct_continuations=0,
        disjoint_topic_conflicts=0,
        shared_attachment_single_revision=0,
        stale_answer_conflicts=0,
        correction_visible_after_reopen=0,
    )
    for sample in range(pairs):
        workspace = f"team-{sample}"
        for store, topic in topics:
            store.open_topic(workspace, topic)
        # Both preparations occur before either completion, as during concurrent inference.
        routes = [store.route(workspace, "继续当前任务", allow_reading=False) for store, _ in topics]
        for (store, topic), route in zip(topics, routes):
            counts["correct_continuations"] += route["topic"] == topic
            # Pin the intended topic to independently evaluate the cursor revision check.
            try:
                store.append_turn(
                    workspace,
                    topic,
                    "核对进度",
                    "已核对。",
                    expected_revision=0,
                    expected_workspace_revision=route["workspace_revision"],
                )
            except TopicConflict:
                counts["disjoint_topic_conflicts"] += 1

        for store in (a, b):
            store.attach_source(
                workspace,
                "归档",
                "示例原文。",
                source="cc_123456789abc",
                request_id="source:topic-and-entry",
            )
        snapshot = a.snapshot(workspace, "归档")
        counts["shared_attachment_single_revision"] += snapshot["revision"] == 1
        b.add_note(workspace, "归档", "更正：截止日改为周六。")
        try:
            a.append_turn(
                workspace, "归档", "截止日是哪天？", "周五。", expected_revision=snapshot["revision"]
            )
        except TopicConflict:
            counts["stale_answer_conflicts"] += 1
        reopened = TopicWorkspaceStore(root, agent_id="reader" if named else None)
        last = reopened.snapshot(workspace, "归档")["messages"][-1]["content"]
        counts["correction_visible_after_reopen"] += last == "更正：截止日改为周六。"
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    pairs = 12
    with tempfile.TemporaryDirectory(prefix="hr-shared-cursor-") as folder:
        root = Path(folder)
        result = {
            "design": "Local deterministic SQLite replay. Each arm uses twelve empty workspaces. Two store "
            "instances open different topics, then prepare before either commits. Disjoint writes "
            "pin the intended topic to measure navigation conflicts separately from routing. A shared "
            "immutable attachment is retried with the same source identity before a correction and "
            "stale answer race. A reopened store reads the committed correction.",
            "provider_calls": 0,
            "pairs_per_arm": pairs,
            "denominators": {
                "correct_continuations": 2 * pairs,
                "disjoint_topic_conflicts": 2 * pairs,
                "shared_attachment_single_revision": pairs,
                "stale_answer_conflicts": pairs,
                "correction_visible_after_reopen": pairs,
            },
            "shared_default_cursor": run(root / "default", False, pairs),
            "independent_named_cursors": run(root / "named", True, pairs),
        }
    encoded = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
