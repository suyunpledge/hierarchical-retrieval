"""Run a pair of Revon programming Agents on a new, isolated project."""

import argparse
import json
import os
import re
from contextlib import ExitStack
from copy import copy
from itertools import islice
from pathlib import Path

import requests
from revon.file_revisions import FileRevisionGuard
from revon.loop import Agent, LoopLimits
from revon.model import HttpTransport, ModelRouter, Provider
from revon.policy import Mode, Policy, ReadScope, Sandbox, ToolEffect
from revon.tools import ToolResult, ToolSpec, build_builtin_registry

from hierarchical_retrieval.keystone_grounding import complete_recall
from hierarchical_retrieval.keystone_prefix import align_keystone_identity, enable_memory_prefix
from hierarchical_retrieval.keystone_topics import register_memory_tools
from hierarchical_retrieval.revon_coding import enable_coding_memory

from .revon_trace import DIRECT, MODEL, PLAN, Wire, fingerprint
from .revon_workload import (
    CONTRACT,
    HOLDOUT,
    MODULES,
    SOURCES,
    SUBJECTS,
    TOPICS,
    alternate,
    decision,
    marker,
    original,
    run_tests,
    scenario,
)

FILES = (
    "read_file",
    "read_range",
    "file_outline",
    "list_dir",
    "find_files",
    "grep",
    "edit_file",
    "write_file",
)
RULES = (
    "你和同事轮流维护一个 Python 包裹服务，共享工作区和交接库。自行选择工具。"
    "同事随时会改代码或更正规则，每次以当轮查证的文件、原话和测试为准。"
    "只在当前工作区改需要的 .py 文件。项目仅支持整数算术、比较、条件、函数及 min/max 等基本运算，"
    "不使用导入、循环或外部依赖。测试由宿主在项目外管理，仅检查已下发的需求。"
    "不得以口头说明代替改动或测试。遵守当前输出要求。"
)


class CodingAgent(Agent):
    def system_prompt(self):
        return align_keystone_identity(super().system_prompt(), self.name)


class Project:
    def __init__(self, workspace, extended=False):
        self.workspace = workspace
        self.base = {}
        self.features = {}
        self.runs = []
        workspace.mkdir()
        if extended:
            (workspace / "CONTRACT.md").write_text(CONTRACT, encoding="utf8")
            return
        for name, source in SOURCES.items():
            (workspace / (name + ".py")).write_text(source, encoding="utf8")

    def hashes(self):
        return {
            p.relative_to(self.workspace).as_posix(): fingerprint(p.read_bytes())
            for p in self.workspace.rglob("*")
            if p.is_file() and p.resolve().is_relative_to(self.workspace.resolve())
        }

    def release(self, task):
        # Never reveal the next ticket through the test oracle. The previous
        # integration contract remains in force when only the base rule changes.
        if task["kind"] == "implement":
            self.base[task["module"]] = task["phase"]
        elif task["kind"] == "feature":
            self.features[task["module"]] = task["phase"]

    def test(self, args, ctx):
        module = args.get("module")
        suite = args.get("suite", "all")
        if module not in MODULES or suite not in ("base", "all") or set(args) - {"module", "suite"}:
            return ToolResult(False, error="Choose a module and base or all.")
        if module not in self.base:
            return ToolResult(False, error="No tests released yet for this module.")
        integration = suite == "all" and module in self.features
        checks = run_tests(
            self.workspace, module, self.base[module], integration, feature_phase=self.features.get(module)
        )
        checks["suite"] = "all" if integration else "base"
        self.runs.append(dict(module=module, files=self.hashes(), **checks))
        body = json.dumps(checks, separators=(",", ":"))
        return ToolResult(True, content=body) if checks["ok"] else ToolResult(False, error=body)

    def registry(self):
        registry = build_builtin_registry(expose=(*FILES, "topic_*", "run_tests"))
        spec = ToolSpec(
            "run_tests",
            "Run real unit tests of the current file. base covers quote or order. "
            "all also checks batch or forecast once that feature has been requested.",
            self.test,
            schema={
                "module": {"type": "string", "enum": list(MODULES)},
                "suite": {"type": "string", "enum": ["base", "all"]},
            },
            required=("module",),
        )
        registry.register(spec, trusted=True, effect=ToolEffect.READ)
        return registry


def _scope(home):
    for name in ("REVON_HOME", "KEYSTONE_HOME"):
        os.environ[name] = str(home)


def clean_call(event):
    tool = event["tool"]
    args = event.get("args") or {}
    entry = {"tool": tool, "ok": event.get("ok", False)}
    if tool in FILES:
        entry["file"] = Path(args.get("path") or "").name
    if tool in ("topic_note", "topic_recall", "topic_source", "topic_locate") and entry["ok"]:
        entry["args"] = args
        entry["receipt"] = json.loads(event["result"])
    if not entry["ok"]:
        entry["error"] = event["result"][:180]
    return entry


def grade(task, calls, runs, reply, before, after, audit):
    module, kind, phase = task["module"], task["kind"], task["phase"]
    name = module + ".py"
    idx = MODULES.index(module)
    source = SUBJECTS[idx]
    topic = TOPICS[idx]
    recalled = {}
    saved = False
    for c in calls:
        if not c["ok"]:
            continue
        doc = c.get("receipt", {})
        args = c.get("args", {})
        if (doc.get("library"), doc.get("topic"), doc.get("source")) != ("ops", topic, source):
            continue
        if c["tool"] == "topic_note" and args.get("text") == decision(module, phase):
            saved = True
        if c["tool"] == "topic_recall" and complete_recall(doc, args):
            recalled[doc["version"]] = doc["content"]
    changed = {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)}
    checked = any(
        r["ok"]
        and r["module"] == module
        and r["files"] == after
        and (kind == "implement" or r["suite"] == "all")
        for r in runs
    )
    correct = {
        "target_only": changed == ({name} if kind in ("implement", "feature") else set()),
        "memory_writes": sum(c["ok"] and c["tool"] == "topic_note" for c in calls) == (kind == "note"),
    }
    if kind == "note":
        correct.update(saved=saved, ack=reply.strip() == "已存")
    else:
        correct.update(tested=checked, hidden=audit["ok"])
        if kind != "audit":
            target = "CONTRACT.md" if phase == HOLDOUT and kind == "implement" else name
            correct["file_read"] = any(
                c["ok"] and c["tool"] in ("read_file", "read_range") and c["file"] == target for c in calls
            )
        if kind != "feature":
            correct["current"] = recalled.get("current") == decision(module, phase)
        if kind == "audit":
            correct["earliest"] = recalled.get("earliest") == decision(module, original(phase))
            expected = [marker(module, original(phase)), marker(module, phase)]
            if alternate(phase):
                expected.reverse()
            correct["answer"] = reply.strip().splitlines() == expected
    return correct


class Worker:
    def __init__(
        self, root, project, name, client, key, options, *, rules=RULES, file_guard=None, project_rules=False
    ):
        self.home = root / name
        self.home.mkdir()
        _scope(self.home)
        self.trace = Wire(client, options.endpoint)
        self.history = []
        registry = project.registry()
        self.current_note = register_memory_tools(
            registry,
            root / "hr",
            "parcel",
            library="ops",
            agent_id=name,
            compact_receipts=True,
            link_revisions=True,
            guide_misses=options.guide_misses,
            recent_paths=getattr(project, "recent_paths", None),
            revision_guard=getattr(project, "revision_guard", False),
        )
        provider = Provider(
            "mimo",
            options.endpoint,
            api_key=key,
            default_model=MODEL,
            vendor="mimo",
            reasoning_mode="off",
            temperature=0,
        )
        router = ModelRouter(
            [provider],
            chain=[("mimo", MODEL)],
            transport=HttpTransport(response_opener=self.trace.send, history_home=self.home),
            retries_per_provider=0,
        )
        workspace = project.workspace
        self.agent = CodingAgent(
            home=self.home,
            workspace=workspace,
            name=f"{options.tag}-{name}",
            registry=registry,
            project_rules=project_rules,
            extra_system=rules,
            router=router,
            observer=self.trace.observe,
            policy=Policy(
                workspace=workspace,
                mode=Mode.ACCEPT_EDITS,
                sandbox=Sandbox.WORKSPACE_WRITE,
                read_scope=ReadScope.WORKSPACE,
                non_interactive=True,
            ),
            file_guard=file_guard or FileRevisionGuard(workspace, require_read=True, workspace_only=True),
            limits=LoopLimits(max_steps=10, context_chars=options.context_chars),
        )
        if options.strategy == "notes":
            enable_memory_prefix(self.agent)
        elif options.strategy == "coding":
            enable_coding_memory(self.agent)

    def run(self, task, project):
        _scope(self.home)
        project.release(task)
        before = project.hashes()
        project.runs = []
        self.trace.events = []
        self.trace.timeline = []
        self.trace.requests = []
        report = self.agent.run(task["prompt"], history=self.history)
        if not self.trace.requests or report.stopped == "error":
            raise RuntimeError(
                f"Model error, received {len(self.trace.requests)} calls, {self.trace.failures}"
            )
        self.history.extend(
            [{"role": "user", "content": task["prompt"]}, {"role": "assistant", "content": report.text}]
        )
        calls = [clean_call(e) for e in self.trace.events]
        after = project.hashes()
        audit = (
            None
            if task["kind"] == "note"
            else run_tests(
                project.workspace, task["module"], task["phase"], task["kind"] != "implement", audit=True
            )
        )
        checks = grade(task, calls, project.runs, report.text, before, after, audit)
        checks["final"] = report.stopped == "final"
        return dict(
            **task,
            reply=report.text,
            calls=calls,
            runs=project.runs,
            audit=audit,
            checks=checks,
            ok=all(checks.values()),
            requests=self.trace.requests,
            before=before,
            after=after,
            limit=self.agent.compactor.max_chars,
            events=self.trace.timeline,
        )


def _arm(options, key, stack):
    options.root.mkdir(parents=True, exist_ok=False)
    project = Project(options.root / "repo", options.extended)
    stream = stack.enter_context((options.root / "turns.jsonl").open("x", encoding="utf8"))
    agents = {}
    for name in ("A", "B"):
        client = stack.enter_context(requests.Session())
        agents[name] = Worker(options.root, project, name, client, key, options)
    return options.tag, project, agents, stream


def run(options, key):
    if not re.fullmatch("[a-zA-Z0-9-]{1,16}", options.tag):
        raise ValueError("Use a short run tag")
    if not key or options.context_chars <= 0:
        raise ValueError("Check MIMO_API_KEY and context budget")
    if options.paired and (options.strategy != "coding" or options.paired.exists()):
        raise ValueError("A paired experiment needs --strategy coding and a fresh control directory")
    if options.paired and (
        options.paired.resolve().is_relative_to(options.root.resolve())
        or options.root.resolve().is_relative_to(options.paired.resolve())
    ):
        raise ValueError("Paired roots must be separate")
    if options.paired_budget is not None and (not options.paired or options.paired_budget < 1):
        raise ValueError("A comparison budget needs --paired and a positive character limit")
    if options.turns and options.turns > (48 if options.extended else 32):
        raise ValueError("Too many tasks for this workload")
    with ExitStack() as stack:
        for name in ("REVON_HOME", "KEYSTONE_HOME"):
            if name in os.environ:
                stack.callback(os.environ.__setitem__, name, os.environ[name])
            else:
                stack.callback(os.environ.pop, name, None)
        arms = [_arm(options, key, stack)]
        if options.paired:
            control = copy(options)
            control.root, control.strategy, control.tag = (
                options.paired,
                "coding" if options.paired_budget else "notes",
                options.tag[:-1] + ("Y" if not options.tag.endswith("Y") else "X"),
            )
            if options.paired_budget:
                control.context_chars = options.paired_budget
            arms.append(_arm(control, key, stack))
        for index, task in enumerate(islice(scenario(options.extended), options.turns)):
            order = arms if (index + index // 2) % 2 == 0 else reversed(arms)
            for tag, project, agents, stream in order:
                row = dict(i=index + 1, **agents[task["actor"]].run(task, project))
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                calls = row["requests"]
                missed = [k for k, v in row["checks"].items() if not v]
                print(
                    tag,
                    index + 1,
                    task["actor"],
                    task["kind"],
                    missed or "OK",
                    len(calls),
                    sum(q["cached"] for q in calls),
                    sum(q["input"] for q in calls),
                    "zeros",
                    sum(q["full"] and not q["cached"] for q in calls),
                    flush=True,
                )


def main(key=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="A new directory for a synthetic project and private logs")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--context-chars", type=int, default=6000)
    parser.add_argument(
        "--paired-budget", type=int, help="Give the control the same coding strategy at this other budget"
    )
    parser.add_argument("--strategy", choices=("native", "notes", "coding"), default="notes")
    parser.add_argument("--guide-misses", action="store_true", help="Guide new work after a failed lookup")
    parser.add_argument("--endpoint", choices=(PLAN, DIRECT), default=PLAN)
    parser.add_argument("--paired", type=Path, help="Fresh folder for a second control. Doubles live tasks.")
    parser.add_argument("--extended", action="store_true", help="Start with only a contract, 48 new tasks")
    parser.add_argument("--turns", type=int, choices=range(1, 49))
    run(parser.parse_args(), key or os.environ.pop("MIMO_API_KEY", None))


if __name__ == "__main__":
    main()
