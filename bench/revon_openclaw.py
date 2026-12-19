"""Autonomous paired programming benchmark on a pinned local OpenClaw-CN checkout."""

import argparse
import json
import os
from contextlib import ExitStack, contextmanager
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import requests
from revon.file_revisions import FileRevisionGuard
from revon.policy import ToolEffect
from revon.tools import ToolResult, ToolSpec, build_builtin_registry

from hierarchical_retrieval.revon_receipts import (
    RecentCodePaths,
    checked_handoff,
    checked_note,
    missing_note_followup,
    scope_code_search,
    verified_current_read,
)

from .openclaw_checks import assertion_lines, check_sources, evaluate, extract, oracle, run_suite, snapshot
from .openclaw_workload import CHANGES, DATASETS, schedule
from .revon_coding import FILES, Worker, _scope, clean_call
from .revon_trace import DIRECT, fingerprint

RULES = (
    "两名工程师交替维护 OpenClaw 的共享 TypeScript 仓库和交接库。自行选择工具。"
    "使用严格类型、最小改动，不使用 any、跳过测试或新增依赖。遵守用户指定的文件范围。"
    "在题目所指目录内定位实现。grep 指定 root 和 export function 函数名，避免全库同名误匹配。"
    "长文件用 read_range 补齐相关片段。测试失败时按回执文件和行号核对，修好本轮范围内的问题再验证。"
    "同事可能改过文件，编辑前在本轮读最新文件。单测用 Vitest，测试文件和实现同目录。"
    "每次需要历史决定都以本轮共享库原话为准，沿用相同来源名。只按本轮要求报告，简报限两句。"
)

RECEIPTS = (
    "保存决定须有本轮真实写入回执。查到 prior_edits 只作路径提示，仍需读当前文件。"
    "给每个阈值分别写短断言，紧贴边界的两侧都要检查。"
    "文件未变时不要反复跑相同失败测试，核对现行原话与源码后再修。"
)
SCOPED_RULES = (
    "按源码顺序核对换算、取整和阈值表达式，回归用紧贴边界两侧的明确样本。"
    "只读交接遇到验证失败时直接报告失败，不尝试写入或原样重跑。"
)
CURRENT_RULES = (
    "以本轮现行原话核对旧实现，旧测试也可能待更新。按源码顺序换算和取整，"
    "用整倍数或按长度生成样本验证边界。只读交接若验证失败，直接报告失败，不编辑或原样重跑。"
)
LATEST = ("latest", "latest6")
STABLE = ("stable", "stable6", *LATEST)
PRICED = ("priced", "priced6", *STABLE)
ECONOMY = ("economy", "economy6", *PRICED)
PATHS = ("paths", "paths6")


class TicketGuard(FileRevisionGuard):
    def __init__(self, project):
        super().__init__(project.workspace, require_read=True, workspace_only=True)
        self.project = project
        self.required_read = None

    @contextmanager
    def protect(self, name, args, ctx):
        if name in {"write_file", "edit_file"}:
            target = self.project.target()
            if not target or self.path(args.get("path", "")) != self.root / target:
                raise PermissionError("Only the file assigned in this turn is writable")
            if self.required_read is not None and not self.required_read():
                raise ValueError(
                    "本轮明确要求查证共享库现行原话。尚未核实或版本已变，本次未写入。"
                    "请先用 topic_recall 查证本轮指定来源，读目标文件后再编辑。"
                )
        with super().protect(name, args, ctx) as verified:
            yield verified


class OpenClaw:
    def __init__(self, source, archive, root):
        self.source = source
        self.workspace = root / "repo"
        self.task = None
        self.runs = []
        self.recent_paths = None
        self.scoped_search = False
        self.explain_missing = False
        self.revision_guard = False
        self.check_handoff = False
        self.starting_files = {}
        extract(archive, self.workspace)

    def search_directory(self):
        if self.task and self.task["kind"] in ("implement", "test"):
            # Only use a folder already supplied in the current user prompt.
            parent = Path(CHANGES[self.task["module"]].file).parent.as_posix()
            if parent in self.task["prompt"]:
                return parent
        return None

    def target(self):
        if not self.task:
            return None
        change = CHANGES[self.task["module"]]
        return {"implement": change.file, "test": change.spec}.get(self.task["kind"])

    def state(self):
        return {
            name: fingerprint((self.workspace / name).read_bytes())
            for c in CHANGES.values()
            for name in [c.file, c.spec]
            if (self.workspace / name).is_file()
        }

    def test(self, args, ctx, *, reader=None):
        module = args.get("module")
        suite = args.get("suite", "full")
        if (
            not self.task
            or module != self.task["module"]
            or suite not in ("core", "full")
            or self.task["kind"] == "note"
            or set(args) - {"module", "suite"}
        ):
            return ToolResult(False, error="Use the requested function name and core or full.")
        before = self.state()
        result = run_suite(self.source, self.workspace, self.task, suite == "full")
        if getattr(self, "check_handoff", False) and suite == "full" and result["ok"]:
            from .openclaw_mutations import verify_test_strength

            result = verify_test_strength(self.source, self.workspace, self.task, result)
        if self.recent_paths is not None and not result["ok"]:
            if any(r["files"] == before and r["suite"] == suite and not r["ok"] for r in self.runs):
                result["next"] = "同一版本的相同测试已经失败。请先查原因，不要原样重跑。"
            elif result.get("checks", {}).get("ok") is False:
                result["next"] = "行为核对未通过。对照当前实现与本轮现行原话，若原话已被压缩则重查共享库。"
        if (
            getattr(self, "revision_guard", False)
            and self.task["kind"] == "implement"
            and self.target() in before
            and before.get(self.target()) == self.starting_files.get(self.target())
            and not result["ok"]
            and result.get("checks", {}).get("ok") is False
        ):
            result["next"] = (
                "本轮指定实现文件还没有改动，行为核对未通过。请核对本轮现行原话和已读源码，修改后再验证。"
            )
            quote = getattr(self, "quote", None)
            if callable(quote) and not self.runs and self.state() == before:
                current = quote()
                if current is not None:
                    result["recalled_note"] = current
        if (
            getattr(self, "explain_missing", False)
            and not result["ok"]
            and suite == "full"
            and self.task["kind"] == "test"
            and self.target() in self.task["prompt"]
            and self.target() not in before
        ):
            result["reason"] = "Missing requested test file: " + self.target()
            result["next"] = "本轮要求创建缺失的测试文件。先写入，确认成功后再跑 full。"
        if (
            reader is not None
            and suite == "full"
            and self.task["kind"] == "test"
            and not result["ok"]
            and result.get("error")
            and self.target() in self.task["prompt"]
            and self.target() in before
        ):
            # Use Revon's own permission and redaction checks. Never resolve
            # a path from a stack trace or print a hidden behavior example.
            read = reader.invoke("read_file", {"path": self.target()}, ctx)
            if read.ok and self.state() == before:
                result = assertion_lines(result, self.target(), read.content)
        if getattr(self, "scoped_search", False) and self.task["kind"] == "audit" and not result["ok"]:
            result["next"] = (
                "本轮只读交接，验证未通过。请直接报告失败，不改文件，不重复跑测试，不按成功格式确认。"
            )
        self.runs.append({"suite": suite, "files": before, **result})
        text = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
        return ToolResult(True, content=text) if result["ok"] else ToolResult(False, error=text)

    def registry(self):
        reg = build_builtin_registry(expose=(*FILES, "topic_*", "run_tests"))
        feedback_reader = (
            reg if getattr(self, "explain_missing", False) and "read_file" in reg.names() else None
        )
        if getattr(self, "scoped_search", False):
            scope_code_search(
                reg, self.search_directory, explicit_root=getattr(self, "explicit_roots", False)
            )
        reg.register(
            ToolSpec(
                "run_tests",
                "Run actual Vitest and behavior checks for the requested function. "
                "core runs upstream tests. full also runs the adjacent .contract.test.ts file.",
                lambda args, ctx: self.test(args, ctx, reader=feedback_reader),
                schema={
                    "module": {"type": "string", "description": "Exported TypeScript function name"},
                    "suite": {"type": "string", "enum": ["core", "full"]},
                },
                required=("module", "suite"),
            ),
            trusted=True,
            effect=ToolEffect.READ,
        )
        return reg


class Engineer(Worker):
    def __init__(self, root, project, name, client, key, options):
        super().__init__(
            root,
            project,
            name,
            client,
            key,
            options,
            rules=RULES
            + (RECEIPTS if options.tag in PATHS else "")
            + (
                (CURRENT_RULES if options.tag in LATEST else SCOPED_RULES)
                if getattr(project, "scoped_search", False)
                else ""
            ),
            file_guard=TicketGuard(project),
            project_rules=True,
        )
        self.controller = None
        if options.tag in ECONOMY:
            from hierarchical_retrieval.revon_budget import enable_economy

            priced = options.tag in PRICED
            self.controller = enable_economy(
                self.agent,
                adaptive=options.adaptive,
                price_ratio=50 if priced else None,
                maintainable=priced,
                recover_lookup=priced,
                pack_successes=options.tag in STABLE,
                current_note=self.current_note,
            )
            return
        if options.tag in ("focused", "focused6", *PATHS):
            from hierarchical_retrieval.revon_coding import enable_coding_memory

            enable_coding_memory(self.agent, focused_steps=True, protect_evidence=options.tag in PATHS)
        if options.adaptive:
            from hierarchical_retrieval.revon_budget import AdaptivePrefix

            self.controller = AdaptivePrefix(self.agent, hold_brief=options.tag != "dynamic")

    def require_lookup(self, task):
        change = CHANGES[task["module"]]
        if (
            change.source not in task["prompt"]
            or "共享库" not in task["prompt"]
            or "现行原话" not in task["prompt"]
        ):
            raise ValueError("Only bind a read explicitly required by the ticket")
        self.agent.file_guard.required_read = lambda: verified_current_read(
            self.trace.events,
            run_id=self.agent._run_id,
            current_note=self.current_note,
            library="ops",
            topic=change.topic,
            source=change.source,
        )

    def run(self, task, project):
        _scope(self.home)
        project.task = task
        if getattr(project, "check_handoff", False):
            self.agent.file_guard.required_read = None
            if task["kind"] in ("implement", "test"):
                self.require_lookup(task)
        before = project.state()
        project.starting_files = before
        if getattr(project, "revision_guard", False):
            from hierarchical_retrieval.revon_receipts import checked_current_quote

            project.quote = lambda: checked_current_quote(
                self.trace.events, run_id=self.agent._run_id, current_note=self.current_note
            )
        project.runs = []
        self.trace.events = []
        self.trace.timeline = []
        self.trace.requests = []
        limit = self.controller.limit if self.controller else self.agent.compactor.max_chars
        report = self.agent.run(task["prompt"], history=self.history)
        if not self.trace.requests or report.stopped == "error":
            raise RuntimeError(f"Model error at {len(self.trace.requests)} calls, {self.trace.failures}")
        self.history.extend(
            [{"role": "user", "content": task["prompt"]}, {"role": "assistant", "content": report.text}]
        )
        applied = self.controller.applied if self.controller else limit
        held = self.controller.held if self.controller else False
        retry = missing_note_followup(
            report, requested=project.recent_paths is not None and task["kind"] == "note"
        )
        if retry and len(self.trace.requests) == 1 and not self.trace.events:
            # No tool dispatch, even a denied or failed one, is eligible. Keep
            # the original turn's traces and charge both responses to this task.
            if self.controller:
                self.controller.observe(None)
            query = retry + "\n" + task["prompt"]
            steps = self.agent.limits.max_steps
            try:
                self.agent.limits.max_steps = steps - 1
                report = self.agent.run(query, history=self.history)
            finally:
                self.agent.limits.max_steps = steps
            if report.stopped == "error" or len(self.trace.requests) < 2:
                raise RuntimeError("Missing follow-up model receipt")
            self.history.extend(
                [{"role": "user", "content": query}, {"role": "assistant", "content": report.text}]
            )
        else:
            retry = None
        calls = [clean_call(e) for e in self.trace.events]
        after = project.state()
        audit = None
        if task["kind"] != "note":
            if check_sources(project.workspace, CHANGES[task["module"]], False):
                audit = oracle(project.workspace, task, hidden=True)
            else:
                audit = {"ok": False, "count": 0}
        grades = evaluate(task, calls, project.runs, before, after, report.text, audit)
        grades["final"] = report.stopped == "final"
        handoff = None
        if task["kind"] == "audit":
            handoff = checked_handoff(report, task["module"]) if grades["tested"] else None
        if task["kind"] == "note" and grades["ack"] and before == after:
            change = CHANGES[task["module"]]
            handoff = checked_note(
                report,
                library="ops",
                topic=change.topic,
                source=change.source,
                text=task["prompt"].split("\n", 1)[1],
            )
        if self.controller:
            self.controller.observe(report)
        if project.recent_paths is not None:
            project.recent_paths.observe(self.agent, report)
        return {
            **task,
            "checks": grades,
            "ok": all(grades.values()),
            "reply": report.text,
            "handoff": handoff,
            "note_recheck": bool(retry),
            "calls": calls,
            "audit": audit,
            "runs": project.runs,
            "before": before,
            "after": after,
            "limit": limit,
            "requests": self.trace.requests,
            "events": self.trace.timeline,
            "applied": applied,
            "held": held,
            "next_limit": self.controller.limit if self.controller else limit,
            "stopped": report.stopped,
        }


def _open_arm(stack, args, archive, strategy, key):
    root = args.root / strategy
    root.mkdir()
    project = OpenClaw(args.source, archive, root)
    project.scoped_search = args.scoped_search
    project.explain_missing = strategy in PRICED
    project.explicit_roots = strategy in PRICED
    project.revision_guard = strategy in LATEST
    project.check_handoff = getattr(args, "check_handoff", False)
    if strategy in (*PATHS, *ECONOMY):
        project.recent_paths = RecentCodePaths(
            project.workspace, root / "hr", "parcel", flag_revisions=project.revision_guard
        )
    options = SimpleNamespace(
        tag=strategy,
        strategy="coding",
        guide_misses=True,
        context_chars=4000 if strategy == "fixed4" else 6000,
        adaptive=strategy
        in ("dynamic", "guarded", "focused", "paths", "economy", "priced", "stable", "latest"),
        endpoint=DIRECT,
    )
    agents = {
        name: Engineer(root, project, name, stack.enter_context(requests.Session()), key, options)
        for name in "AB"
    }
    out = stack.enter_context((root / "turns.jsonl").open("x", encoding="utf8"))

    def advance(i, task):
        row = {"i": i, "scoped_search": project.scoped_search, **agents[task["actor"]].run(task, project)}
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.flush()
        qs = row["requests"]
        return (
            strategy,
            i,
            task["actor"],
            task["kind"],
            [k for k, v in row["checks"].items() if not v] or "OK",
            len(qs),
            sum(q["input"] for q in qs),
            sum(q["input"] - q["cached"] for q in qs),
            row["limit"],
            row["next_limit"],
        )

    return advance


def _participant(pipe, args, archive, strategy):
    # Revon tracks protected values across Agents in one process. Keep two
    # cooperating Agents together, but never mix independent experiments.
    with pipe, ExitStack() as stack:
        advance = _open_arm(stack, args, archive, strategy, pipe.recv())
        pipe.send("ready")
        while True:
            job = pipe.recv()
            if job is None:
                break
            pipe.send(advance(*job))


@contextmanager
def _independent_arm(args, archive, strategy, key):
    from multiprocessing import get_context

    ctx = get_context("spawn")
    local, remote = ctx.Pipe()
    child = ctx.Process(target=_participant, args=(remote, args, archive, strategy))
    child.start()
    remote.close()

    def advance(i, task):
        local.send((i, task))
        return local.recv()

    try:
        local.send(key)
        if local.recv() != "ready":
            raise RuntimeError("Arm was not initialized")
        yield advance
        local.send(None)
    finally:
        local.close()
        child.join()
        if child.exitcode:
            raise RuntimeError(f"Isolated {strategy} worker exited with code {child.exitcode}")


def run(args, key):
    if not key:
        raise ValueError("Set MIMO_API_KEY for the ordinary API")
    if not (args.source / "node_modules/vitest/vitest.mjs").is_file():
        raise ValueError("Install the upstream project's Vitest dependencies first")
    independent = len(args.arms) > 1 and not args.same_process
    if independent:
        # Windows spawn tries to re-open the literal <stdin> filename.
        # Refuse before creating the archive, starting a child or sending the key.
        import __main__

        if getattr(__main__, "__file__", None) == "<stdin>":
            raise ValueError("Run paired trials with python -m bench.revon_openclaw, not piped stdin")
    archive = snapshot(args.source, args.root)
    with ExitStack() as stack:
        for env in ("REVON_HOME", "KEYSTONE_HOME"):
            if env in os.environ:
                stack.callback(os.environ.__setitem__, env, os.environ[env])
            else:
                stack.callback(os.environ.pop, env, None)
        arms = [
            stack.enter_context(_independent_arm(args, archive, strategy, key))
            if independent
            else _open_arm(stack, args, archive, strategy, key)
            for strategy in args.arms
        ]
        pool = None
        if args.together:
            # Separate spawned Revon processes. Avoid adding the other arm's
            # whole generation time to each Agent's cache-evidence age.
            from concurrent.futures import ThreadPoolExecutor

            pool = stack.enter_context(ThreadPoolExecutor(max_workers=2))
        for i, task in enumerate(islice(schedule(args.dataset), args.turns)):
            # Reverse the order over four tasks, balancing both writers.
            order = arms if (i + i // 2) % 2 == 0 else reversed(arms)
            if pool:
                waiting = [pool.submit(advance, i + 1, task) for advance in order]
                for f in waiting:
                    print(*f.result(), flush=True)
            else:
                for advance in order:
                    print(*advance(i + 1, task), flush=True)


def main(key=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="New directory, outside the checkout")
    parser.add_argument(
        "--source", type=Path, required=True, help="Local OpenClaw-CN checkout with dependencies"
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=("fixed4", "fixed6", "dynamic", "guarded", "focused", "focused6", *PATHS, *ECONOMY),
        default=["fixed6", "guarded"],
    )
    parser.add_argument("--turns", type=int, choices=range(1, 49), default=48)
    parser.add_argument("--dataset", choices=DATASETS, default="main")
    parser.add_argument(
        "--check-handoff",
        action="store_true",
        help="Require the requested current lookup before edits and verify revised tests with rollbacks",
    )
    parser.add_argument(
        "--scoped-search",
        action="store_true",
        help="Enforce the search directory explicitly supplied in a coding task",
    )
    parser.add_argument(
        "--same-process", action="store_true", help="Reproduce process-global interference across strategies"
    )
    parser.add_argument(
        "--together",
        action="store_true",
        help="Start each ticket together in two isolated arms. Requires concurrent API access.",
    )
    args = parser.parse_args()
    args.root = args.root.resolve()
    args.source = args.source.resolve()
    if args.check_handoff and any(name not in LATEST for name in args.arms):
        parser.error("--check-handoff requires latest or latest6")
    if args.root.is_relative_to(args.source) or len(args.arms) != len(set(args.arms)):
        parser.error("Choose a fresh independent output directory and distinct strategies")
    if args.together and (args.same_process or len(args.arms) != 2):
        parser.error("--together requires two separate processes")
    run(args, key or os.environ.pop("MIMO_API_KEY", None))


if __name__ == "__main__":
    main()
