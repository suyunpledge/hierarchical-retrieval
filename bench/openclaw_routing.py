"""Replay only recorded memory operations, without reading the final database."""

import argparse
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from statistics import median
from time import perf_counter

from hierarchical_retrieval.core.topic_workspace import TopicWorkspaceStore
from hierarchical_retrieval.keystone_topics import _recall_note

from .openclaw_workload import CHANGES, dataset_name
from .revon_report import read


def _outcome(doc, change, phase, dataset, version):
    if doc["status"] != "found":
        return doc["status"]
    target = change.note(0 if version == "earliest" else phase, dataset)
    if (doc["library"], doc["topic"], doc["source"], doc["version"], doc["content"]) != (
        "ops",
        change.topic,
        change.source,
        version,
        target,
    ):
        return "wrong"
    return "correct"


def replay(folder):
    """Do not invent missing writes or use a future version in a past lookup."""
    with tempfile.TemporaryDirectory() as name:
        store = TopicWorkspaceStore(Path(name))
        n = 0
        changed = []
        first = 0
        second = 0
        for task in read(folder / "turns.jsonl"):
            for index, call in enumerate(task["calls"], 1):
                if not call["ok"] or call["tool"] not in ("topic_recall", "topic_note"):
                    continue
                args, doc = call["args"], call["receipt"]
                if call["tool"] == "topic_note":
                    stored = store.add_note(
                        "parcel",
                        args["topic"],
                        args["text"],
                        source=args.get("source"),
                        include_messages=False,
                        request_id=args.get("request_id"),
                    )
                    if doc["library"] != "ops" or stored["revision"] != doc["revision"]:
                        raise ValueError("Write history changed")
                    continue
                check = _recall_note(True, {"ops": store}, "parcel", **args)
                version = args.get("version", "current")
                scope = (CHANGES[task["module"]], task["phase"], dataset_name(task), version)
                before, after = _outcome(doc, *scope), _outcome(check, *scope)
                n += 1
                first += int(before == "correct")
                second += int(after == "correct")
                if before != after:
                    changed.append(
                        dict(turn=task["i"], call=index, version=version, before=before, after=after)
                    )
        return dict(lookups=n, recorded=first, replay=second, changed=changed)


def profile_guard():
    """Time fresh read-only connections against a disposable, single-topic store."""
    with tempfile.TemporaryDirectory() as name:
        store = TopicWorkspaceStore(name)
        records = 100_000

        def latency(revision):
            samples = []
            for _ in range(18):
                start = perf_counter()
                if not store.is_current_note("w", "bench", str(revision), revision):
                    raise ValueError("Missing synthetic registration")
                samples.append(1000 * (perf_counter() - start))
            return round(median(samples), 3)

        with closing(sqlite3.connect(store.path)) as db, db:
            db.execute("DROP INDEX topic_named_note_revisions")
            db.executemany(
                "INSERT INTO topic_events(workspace,topic,revision,kind,user,source) "
                "VALUES('w','bench',?,'note','metadata',?)",
                ((i, str(i)) for i in range(1, records + 1)),
            )
        before = [latency(1), latency(records)]
        start = perf_counter()
        store = TopicWorkspaceStore(name)
        elapsed = 1000 * (perf_counter() - start)
        return dict(
            records=records,
            repetitions=18,
            revision=[1, records],
            before_median_ms=before,
            open_and_index_ms=round(elapsed, 3),
            indexed_median_ms=[latency(1), latency(records)],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-profile", action="store_true", help="Time a disposable 100k-note database")
    parser.add_argument("arm", type=Path, nargs="*")
    args = parser.parse_args()
    if not args.index_profile and not args.arm:
        parser.error("provide at least one private archive or --index-profile")
    if args.index_profile:
        print(json.dumps(profile_guard()))
    for folder in args.arm:
        print(folder.name, json.dumps(replay(folder)))


if __name__ == "__main__":
    main()
