"""Post-run checks for latest-vs-previous coverage of each independent parameter."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from .openclaw_checks import limited_env, run_cases, vitest
from .openclaw_workload import CHANGES, checks


# Use the installed TypeScript parser; do not touch strings, regexes or comments.
REVERT = """
const job=JSON.parse(require("node:fs").readFileSync(0,"utf8"));
const ts=require(job.typescript);
const output=[];
for (const {symbol,code,replace} of job.files) {
  const file=ts.createSourceFile("source.ts",code,ts.ScriptTarget.Latest);
  const edits=[];
  function visit(node) {
    if (ts.isFunctionDeclaration(node) && node.name?.text!==symbol) return;
    if (ts.isNumericLiteral(node) && Object.hasOwn(replace,node.text))
      edits.push([node.getStart(file),node.end,replace[node.text]]);
    ts.forEachChild(node,visit);
  }
  visit(file);
  let text=code;
  for (const [start,end,value] of edits.reverse())
    text=text.slice(0,start)+value+text.slice(end);
  output.push(text);
}
process.stdout.write(JSON.stringify(output));
"""


def _rollback(change, dataset, index, phase=2):
    if phase not in (1, 2):
        raise ValueError("A rollback requires a preceding revision")
    now = change.numbers(phase, dataset)
    pair = list(now)
    pair[index] = change.numbers(phase - 1, dataset)[index]
    replace = {now[index]: pair[index]}
    if change.symbol == "normalizeHyphenSlug":
        # Some implementations precompute this derived limit.
        replace[sum(now) + 1] = sum(pair) + 1
    return pair, replace


def mutation_check(source, work, scratch, dataset, *, module=None, phase=2):
    """Run in a disposable copy with the Agent-authored tests already installed."""
    if work.resolve() == scratch.resolve():
        raise ValueError("A separate scratch directory is required")
    ts = (source / "node_modules/typescript/lib/typescript.js").resolve(strict=True)
    tested = 0
    missed = []
    unsupported = []
    changes = [CHANGES[module]] if module is not None else list(CHANGES.values())
    for index in (0, 1):
        jobs = []
        for c in changes:
            _, replacement = _rollback(c, dataset, index, phase)
            jobs.append(
                {"symbol": c.symbol, "code": (work / c.file).read_text("utf8"), "replace": replacement}
            )
        generated = subprocess.run(
            [
                "node",
                "--max-old-space-size=144",
                "--permission",
                f"--allow-fs-read={ts.parent}",
                "-e",
                REVERT,
            ],
            input=json.dumps({"typescript": str(ts), "files": jobs}).encode(),
            cwd=scratch,
            env=limited_env(scratch.parent),
            capture_output=True,
            check=True,
            timeout=20,
        )
        candidates = json.loads(generated.stdout)
        eligible = []
        for c, text, job in zip(changes, candidates, jobs):
            pair, _ = _rollback(c, dataset, index, phase)
            (scratch / c.file).write_text(text, encoding="utf8")
            cases = [
                test
                for hidden in (False, True)
                for test in checks(c, phase, dataset, hidden=hidden, parameters=pair)
            ]
            # An invalid mutant, or a test runner load failure, never counts as caught.
            if text == job["code"] or not run_cases(scratch, c, cases)["ok"]:
                unsupported.append([c.symbol, index + 1])
                continue
            eligible.append(c)
        if not eligible:
            continue
        report = vitest(source, scratch, [c.spec for c in eligible], details=True)
        for c in eligible:
            failures = report.get("failures", {}).get(c.spec)
            if failures is None:
                unsupported.append([c.symbol, index + 1])
            else:
                tested += 1
                if failures == 0:
                    missed.append([c.symbol, index + 1])
    return {"eligible": tested, "caught": tested - len(missed), "missed": missed, "unsupported": unsupported}


def verify_test_strength(source, work, task, passed):
    """Probe changed parameters only after ordinary tests pass. Never edit the live checkout."""
    if not passed.get("ok") or task["kind"] != "test" or not task["phase"]:
        return passed
    change = CHANGES[task["module"]]
    with tempfile.TemporaryDirectory(dir=work.parent) as tmp:
        scratch = Path(tmp) / "repo"
        (scratch / change.file).parent.mkdir(parents=True)
        for name in ("package.json", "tsconfig.json", "pnpm-workspace.yaml", change.spec):
            shutil.copyfile(work / name, scratch / name)
        outcome = mutation_check(
            source, work, scratch, task["dataset"], module=change.symbol, phase=task["phase"]
        )
    if outcome["missed"]:
        which = "、".join(str(index) for _, index in outcome["missed"])
        return {
            **passed,
            "ok": False,
            "uncovered_parameters": [index for _, index in outcome["missed"]],
            "error": [
                f"第 {which} 项参数单独退回上一版，当前测试仍然通过。"
                "优先补强该参数临界点已有的断言，只改必要的输入，让两版输出不同。"
                "若验证省略行为，临界值需带非零余量才能观察到省略。保留其他断言，再跑 full。"
            ],
        }
    if outcome["unsupported"]:
        return {**passed, "ok": False, "error": ["普通测试通过，但未能独立复现参数回退。请报告未验证项。"]}
    return passed
