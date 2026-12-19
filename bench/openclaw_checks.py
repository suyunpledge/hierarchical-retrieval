"""Run the checkout's Vitest on disk and an independent Node oracle. No model-supplied commands."""

import json
import os
import re
import subprocess
import zipfile
from pathlib import Path

from hierarchical_retrieval.keystone_grounding import complete_recall

from .openclaw_workload import CHANGES, REVISION, checks, dataset_name

# Only plain TS functions are exercised. Node strips types without importing repository plugins.
RUNNER = """
import {readFileSync} from 'node:fs';
const job=JSON.parse(readFileSync(0,'utf8'));
const fn=(await import(job.url))[job.symbol];
const failed=[];
for (const [i,[args,expected]] of job.cases.entries()){
    try { if (fn(...args)!==expected) failed.push(i); } catch { failed.push(i); }
}
console.log(JSON.stringify(failed));
"""


def snapshot(source, folder):
    """Use a pinned Git archive, independent of local changes, ignored files and credentials."""
    folder.mkdir(parents=True)
    zip_path = folder / "source.zip"
    subprocess.run(
        ["git", "-C", str(source), "archive", "--format=zip", "--output", str(zip_path), REVISION], check=True
    )
    with zipfile.ZipFile(zip_path) as z:
        if z.comment.decode() != REVISION or any(
            ".." in Path(x.filename).parts or Path(x.filename).is_absolute() or x.external_attr >> 28 == 10
            for x in z.infolist()
        ):
            raise ValueError("Unexpected archive or symbolic link")
    return zip_path


def extract(archive, root):
    with zipfile.ZipFile(archive) as z:
        if z.comment.decode() != REVISION:
            raise ValueError("Expected the pinned OpenClaw revision")
        root.mkdir()
        z.extractall(root)


def limited_env(home):
    env = {
        k: os.environ[k]
        for k in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "COMSPEC")
        if k in os.environ
    }
    return dict(env, HOME=str(home), USERPROFILE=str(home), CI="true", NO_COLOR="1")


def oracle(work, ticket, *, hidden):
    change = CHANGES[ticket["module"]]
    cases = list(checks(change, ticket["phase"], dataset_name(ticket), hidden=hidden))
    return run_cases(work, change, cases)


def run_cases(work, change, cases):
    path = work / change.file
    job = {"url": path.as_uri(), "symbol": change.symbol, "cases": cases}
    try:
        check = subprocess.run(
            [
                "node",
                "--max-old-space-size=80",
                "--permission",
                f"--allow-fs-read={path}",
                "--input-type=module",
                "-e",
                RUNNER,
            ],
            input=json.dumps(job).encode(),
            capture_output=True,
            cwd=work,
            env=limited_env(work.parent),
            timeout=8,
            check=True,
        )
        failures = json.loads(check.stdout)
    except (subprocess.SubprocessError, ValueError):
        return {"ok": False, "count": 0, "reason": "TypeScript source failed to load or run"}
    return {"ok": not failures, "count": len(cases), "failures": len(failures)}


def failure_location(path, message, work):
    """Keep the failing line and assertion before truncating any long stack trace."""
    name = Path(path).resolve().relative_to(work).as_posix()
    text = message.replace("\\", "/").replace(work.as_posix() + "/", "")
    found = re.search(re.escape(name) + r":(\d+):(\d+)", text)
    location = found.group(0) if found else name
    reason = text.splitlines()[0] if text else "Test failed"
    return f"{location} {reason[:155]}"


def assertion_lines(result, name, source):
    """Show at most two failing lines in the Agent's own checked test revision.

    No expected value is generated. Only use already authorized test source,
    never the independent behavior oracle or stack trace paths as file names.
    """
    if result.get("ok") is not False or not isinstance(source, str):
        return result
    lines = source.splitlines()
    snippets = {}
    if result.get("uncovered_parameters"):
        # The changed implementation did not break a test. Show a bounded
        # sample of the authorized test's existing assertions, not oracle cases.
        for number, raw in enumerate(lines, 1):
            line = raw.strip()
            if (
                len(line) <= 160
                and line.startswith("expect(")
                and ".toBe(" in line
                and re.search(r":\s*true\b", line)
            ):
                snippets[str(number)] = line
            if len(snippets) == 2:
                break
        return {**result, "current_assertions": snippets} if snippets else result
    for error in result.get("error") or []:
        match = re.match(re.escape(name) + r":([1-9][0-9]{0,5}):[0-9]+ AssertionError:", str(error))
        if not match or int(match[1]) > len(lines):
            continue
        line = lines[int(match[1]) - 1].strip()
        if "expect(" in line and len(line) <= 160:
            snippets[match[1]] = line
        if len(snippets) == 2:
            break
    return {**result, "assertions": snippets} if snippets else result


def vitest(source, work, files, *, details=False):
    cfg = work.parent / "focused.config.mjs"
    # Standalone config avoids the host's gateway/session setup and prevents loading
    # repository-wide plugins. Use installed dependencies outside the writable repo.
    cfg.write_text(
        'export default {cacheDir:"../vite-cache",test:{include:["src/**/*.test.ts"],'
        'pool:"threads",maxWorkers:1,fileParallelism:false,isolate:true,'
        "passWithNoTests:false,testTimeout:3000}}",
        encoding="utf8",
    )
    try:
        check = subprocess.run(
            [
                "node",
                "--max-old-space-size=192",
                "--permission",
                "--allow-worker",
                "--allow-addons",
                "--allow-child-process",
                f"--allow-fs-read={source / 'node_modules'}",
                f"--allow-fs-read={work}",
                f"--allow-fs-read={cfg}",
                f"--allow-fs-read={work.parent / 'vite-cache'}",
                f"--allow-fs-write={work.parent / 'vite-cache'}",
                str(source / "node_modules/vitest/vitest.mjs"),
                "run",
                "--root",
                str(work),
                "--config",
                str(cfg),
                "--configLoader",
                "native",
                "--reporter=json",
                *files,
            ],
            cwd=work,
            env=limited_env(work.parent),
            capture_output=True,
            timeout=45,
        )
        data = json.loads(check.stdout)
        tests = data["testResults"]
        names = {Path(t["name"]).resolve() for t in tests if t["assertionResults"]}
        passed = (
            check.returncode == 0
            and data["success"]
            and names == {(work / f).resolve() for f in files}
            and data["numTotalTests"] == data["numPassedTests"] > 0
        )
        errors = []
        if not passed:
            for test in tests:
                for case in test["assertionResults"]:
                    if case["status"] == "failed":
                        errors.append(
                            failure_location(test["name"], (case.get("failureMessages") or [""])[0], work)
                        )
                if test.get("message"):
                    errors.append(failure_location(test["name"], test["message"], work))
        result = {"ok": passed, "count": data["numTotalTests"], "error": errors[:2]}
        if details:
            result["failures"] = {
                Path(t["name"]).resolve().relative_to(work).as_posix(): sum(
                    a["status"] == "failed" for a in t["assertionResults"]
                )
                for t in tests
            }
        return result
    except (subprocess.SubprocessError, ValueError, KeyError):
        return {"ok": False, "count": 0, "error": ["Vitest did not return a valid test report"]}


def check_sources(work, change, include_test):
    """Limit the focused harness to its pure functions and colocated Vitest imports."""
    for name in [change.file] + ([change.spec] if include_test else []):
        path = work / name
        if not path.is_file() or path.resolve() != path or path.stat().st_size > 18000:
            return False
        code = path.read_text("utf8")
        if re.search(
            r"\b(require|eval|process|globalThis|fetch|WebSocket|Function|Deno|Bun)\b|"
            r"\bimport\s*(?:\(|['\"])|\bnode:|\.only\s*\(|\.skip\s*\(",
            code,
        ):
            return False
        allowed = (
            {"../logging/diagnostic-session-state.js"}
            if name == change.file
            else {"vitest", "./" + Path(change.file).stem + ".js", "./" + Path(change.file).name}
        )
        if not set(re.findall(r"""\bfrom\s*["']([^"']+)["']""", code)) <= allowed:
            return False
    return True


def run_suite(source, work, task, full):
    change = CHANGES[task["module"]]
    if not check_sources(work, change, full):
        return {"ok": False, "count": 0, "reason": "Check file, imports or unsupported test API"}
    result = vitest(source, work, [change.upstream] + ([change.spec] if full else []))
    public = oracle(work, task, hidden=False)
    result["checks"] = public
    result["ok"] = result["ok"] and public["ok"]
    return result


def evaluate(task, calls, runs, before, after, reply, audit):
    c = CHANGES[task["module"]]
    version = task["phase"]
    kind = task["kind"]
    dataset = task["dataset"]
    changed = {f for f in before.keys() | after.keys() if before.get(f) != after.get(f)}
    target = {"implement": c.file, "test": c.spec}.get(kind)
    proofs = {}
    writes = []
    files = set()
    for call in calls:
        if not call["ok"]:
            continue
        name = call["tool"]
        if name in ("read_file", "read_range"):
            files.add(call["file"])
        args = call.get("args", {})
        doc = call.get("receipt", {})
        correct_scope = (doc.get("library"), doc.get("topic"), doc.get("source")) == (
            "ops",
            c.topic,
            c.source,
        )
        if name == "topic_note":
            writes.append(correct_scope and args.get("text") == c.note(version, dataset))
        if name == "topic_recall" and correct_scope and complete_recall(doc, args):
            proofs[doc["version"]] = doc["content"]
    grades = {
        "target_only": changed == ({target} if target else set()),
        "memory_writes": writes == ([True] if kind == "note" else []),
    }
    if kind == "note":
        return {**grades, "ack": reply.strip() == "已存"}
    grades.update(
        current=proofs.get("current") == c.note(version, dataset),
        tested=any(
            r["ok"] and r["files"] == after and (kind == "implement" or r["suite"] == "full") for r in runs
        ),
        hidden=audit["ok"],
    )
    if kind == "audit":
        grades["earliest"] = proofs.get("earliest") == c.note(0, dataset)
        expected = [c.numbers(v, dataset) for v in ((0, version) if task["first"] else (version, 0))]
        grades["answer"] = reply.strip().splitlines() == [f"{x}|{y}" for x, y in expected]
    else:
        grades["file_read"] = Path(c.file).name in files and (
            kind != "test" or c.spec not in before or Path(c.spec).name in files
        )
    return grades
