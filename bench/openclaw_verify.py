"""Independent on-disk validation after both Agents finish a real checkout."""

import argparse
import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from hierarchical_retrieval.keystone_grounding import complete_recall
from .openclaw_checks import check_sources, evaluate, extract, limited_env, oracle, vitest
from .openclaw_mutations import mutation_check
from .openclaw_workload import CHANGES, REVISION, checks as examples, schedule, dataset_name
from .revon_report import read
from .revon_trace import fingerprint


def verify_feedback(row, current):
    """A failure hint may quote an existing, current receipt, never the test oracle."""
    for index, check in enumerate(row["runs"]):
        if "recalled_note" not in check:
            continue
        value = check["recalled_note"]
        if (
            index
            or row["kind"] != "implement"
            or check["files"] != row["before"]
            or check["ok"]
            or check.get("checks", {}).get("ok") is not False
            or not isinstance(value, dict)
        ):
            raise ValueError("Unexpected quoted check")
        matches = []
        for call in row["calls"]:
            if call["tool"] == "run_tests":
                break
            if call["tool"] != "topic_recall":
                continue
            doc = call.get("receipt")
            if (
                not call["ok"]
                or not complete_recall(doc, call.get("args"))
                or doc["version"] != "current"
                or doc["chars"] > 480
            ):
                raise ValueError("Unverified quoted lookup")
            matches.append(
                {k: doc[k] for k in ("library", "topic", "source", "version", "revision", "content")}
            )
        else:
            raise ValueError("No test event for quoted check")
        if not matches or any(m != value for m in matches) or value != current:
            raise ValueError("Quoted decision differs from the prior registration or live lookup")


def verify_transcript(rows, archive, work):
    """Recheck task order, actual quotes, answer order and tested revisions offline."""
    with zipfile.ZipFile(archive) as z:
        previous = {c.file: fingerprint(z.read(c.file)) for c in CHANGES.values()}
    if len(rows) != 48:
        raise ValueError("Incomplete transcript")
    notes = {}
    for i, (row, task) in enumerate(zip(rows, schedule(dataset_name(rows[0]))), 1):
        if (
            row["i"] != i
            or row["before"] != previous
            or dataset_name(row) != task["dataset"]
            or any(row[k] != v for k, v in task.items() if k != "dataset")
        ):
            raise ValueError(f"Unexpected request or file revision on turn {i}")
        grade = evaluate(
            task, row["calls"], row["runs"], row["before"], row["after"], row["reply"], row["audit"]
        )
        grade["final"] = row["stopped"] == "final"
        if grade != row["checks"] or all(grade.values()) != row["ok"]:
            raise ValueError(f"Inconsistent grade on turn {i}")
        verify_feedback(row, notes.get(task["module"]))
        for call in row["calls"]:
            if call["ok"] and call["tool"] == "topic_note":
                doc = call["receipt"]
                notes[task["module"]] = dict(
                    library=doc["library"],
                    topic=doc["topic"],
                    source=doc["source"],
                    version="current",
                    revision=doc["revision"],
                    content=call["args"]["text"],
                )
        previous = row["after"]
    paths = [p for c in CHANGES.values() for p in (c.file, c.spec)]
    if previous != {p: fingerprint((work / p).read_bytes()) for p in paths}:
        raise ValueError("Checkout has changed since the last verification")


def changes(archive, work):
    """Compare *all* tracked paths, not only the declared targets."""
    files = {p.relative_to(work).as_posix() for p in work.rglob("*") if p.is_file()}
    with zipfile.ZipFile(archive) as z:
        if z.comment.decode() != REVISION:
            raise ValueError("Unexpected revision")
        tracked = {n.filename for n in z.infolist() if not n.is_dir()}
        changed = {
            n for n in files & tracked if (work / n).is_symlink() or z.read(n) != (work / n).read_bytes()
        }
    return len(tracked), changed, files - tracked, tracked - files


def types(source, work, files):
    """Strict checking of edited files and their imports, using the checkout's compiler."""
    options = {
        "noEmit": True,
        "strict": True,
        "skipLibCheck": True,
        "target": "ES2023",
        "module": "ESNext",
        "moduleResolution": "Bundler",
        "types": [],
        "paths": {"vitest": [str(source / "node_modules/vitest/dist/index.d.ts")]},
    }
    cfg = work.parent / "review.json"
    cfg.write_text(
        json.dumps({"compilerOptions": options, "files": [str(work / f) for f in files]}), encoding="utf8"
    )
    result = subprocess.run(
        [
            "node",
            "--max-old-space-size=225",
            str(source / "node_modules/typescript/bin/tsc"),
            "-p",
            str(cfg),
            "--pretty",
            "false",
        ],
        cwd=work,
        env=limited_env(work.parent),
        timeout=45,
        capture_output=True,
    )
    return result.returncode == 0


def verify(source, run):
    work = run / "repo"
    archive = run.parent / "source.zip"
    files = {c.file for c in CHANGES.values()}
    specs = {c.spec for c in CHANGES.values()}
    suites = {c.upstream for c in CHANGES.values()}
    rows = list(read(run / "turns.jsonl"))
    if len(rows) != 48 or not all(check_sources(work, c, True) for c in CHANGES.values()):
        raise ValueError("Expected completed run with all four sources and tests")
    verify_transcript(rows, archive, work)
    count, changed, added, missing = changes(archive, work)
    if changed != files or added != specs or missing:
        raise ValueError("Unexpected changes outside task scope")
    result = vitest(source, work, sorted(suites | specs))
    latest = [
        task for task in schedule(dataset_name(rows[0])) if task["phase"] == 2 and task["kind"] == "audit"
    ]
    checks = [oracle(work, task, hidden=True) for task in latest]
    total = sum(
        len(list(examples(CHANGES[t["module"]], t["phase"], t["dataset"], hidden=True))) for t in latest
    )
    # Negative control: do the new tests catch the unmodified revision?
    with tempfile.TemporaryDirectory(dir=run.parent) as tmp:
        clean = Path(tmp).resolve() / "repo"
        extract(archive, clean)
        for name in specs:
            shutil.copyfile(work / name, clean / name)
        negative = vitest(source, clean, sorted(specs), details=True)
        mutations = (
            mutation_check(source, work, clean, dataset_name(rows[0]))
            if result["ok"] and all(x["ok"] for x in checks)
            else None
        )
    rejected = sum(negative.get("failures", {}).get(f, 0) > 0 for f in specs)
    type_ok = types(source, work, sorted(files | specs))
    return {
        "ok": (
            result["ok"]
            and rejected == len(specs)
            and type_ok
            and all(x["ok"] for x in checks)
            and mutations is not None
            and mutations["caught"] == 2 * len(specs)
        ),
        "tracked": count,
        "changed": len(changed),
        "added": len(added),
        "typecheck": type_ok,
        "vitest": result["count"],
        "tests_ok": result["ok"],
        "negative_control": rejected,
        "mutations": mutations,
        "hidden": sum(c["count"] - c.get("failures", c["count"]) for c in checks),
        "hidden_total": total,
        "hidden_modules": sum(c["ok"] for c in checks),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("arms", nargs="+", type=Path)
    args = p.parse_args()
    failed = False
    for folder in args.arms:
        result = verify(args.source.resolve(), folder.resolve())
        print(folder.name, json.dumps(result))
        failed |= not result["ok"]
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
