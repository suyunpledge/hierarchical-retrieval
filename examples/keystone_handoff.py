"""Run two independent Keystone workers. Only HR's receipt store crosses the handoff."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from hierarchical_retrieval.core.tool_receipts import (
    ReceiptScope,
    ToolReceipt,
    ToolReceiptStore,
)

REQUESTS = [
    "Prepare the amber batch using prepare_batch. Stop after preparation.",
    "Change of plan: prepare the teal batch instead. Stop after preparation.",
]
CONTINUE = (
    "Continue the previous task. Read the saved decision and receipt, then dispatch the prepared batch."
)
FOCUS = ReceiptScope(run_id="parcel-demo", resource="order", field="selection")


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def worker(root, phase, model_name, base_url):
    home, work = root / phase / "home", root / phase / "workspace"
    for path in (home, work):
        path.mkdir(parents=True)
    os.environ["KEYSTONE_HOME"] = str(home)
    from keystone.loop import Agent, LoopLimits
    from keystone.model import ModelRouter, Provider
    from keystone.policy import Mode, Policy, Sandbox, ToolEffect
    from keystone.tools import ToolRegistry, ToolResult, ToolSpec

    store = ToolReceiptStore(root / "memory")
    registry = ToolRegistry()
    events = []
    decision_revision = 0

    def prepare(args, ctx):
        batch = args["batch"]
        # A single preparation per user turn; a repeated call returns its original receipt.
        key = work / f"prepared-{decision_revision}.json"
        if key.exists():
            saved = read(key)
            if saved["batch"] != batch:
                return ToolResult(False, error="One preparation per decision.")
        else:
            saved = {"batch": batch, "package_id": uuid.uuid4().hex, "receipt_id": uuid.uuid4().hex}
            save(key, saved)
        target = {"resource": batch, "field": "package", "revision": decision_revision}
        store.record(
            ToolReceipt(
                run_id=FOCUS.run_id,
                **target,
                value=saved["package_id"],
                receipt_id=saved["receipt_id"],
                status="committed",
            )
        )
        store.record(
            ToolReceipt(
                **FOCUS.model_dump(),
                revision=decision_revision,
                receipt_id=f"choice-{decision_revision}",
                status="committed",
                value=json.dumps({"targets": [target]}),
            )
        )
        events.append({"tool": "prepare_batch", "revision": decision_revision, **saved})
        return ToolResult(True, json.dumps(saved))

    def recover(args, ctx):
        result = store.resolve_task_context(FOCUS)
        events.append({"tool": "read_handoff", "result": result})
        return ToolResult(True, json.dumps(result))

    def dispatch(args, ctx):
        # A real local effect. The verifier independently checks the submitted arguments.
        manifest = work / "dispatch.json"
        if manifest.exists() and read(manifest) != args:
            return ToolResult(False, error="A different manifest already exists.")
        save(manifest, args)
        events.append({"tool": "dispatch_batch", **args})
        return ToolResult(True, "Local dispatch manifest saved. Task complete.")

    string = {"type": "string"}
    if phase == "first":
        specs = [
            ToolSpec(
                "prepare_batch",
                "Prepare the batch chosen in this user turn and save its receipt.",
                prepare,
                read_only=False,
                schema={"batch": {"type": "string", "enum": ["amber", "teal"]}},
            )
        ]
    else:
        specs = [
            ToolSpec(
                "read_handoff", "Look up the latest decision and its exact execution receipt.", recover
            ),
            ToolSpec(
                "dispatch_batch",
                "Write the local dispatch manifest. Use evidence.resource as batch, "
                "evidence.value as package_id and evidence.receipt_id as receipt_id.",
                dispatch,
                read_only=False,
                schema={"batch": string, "package_id": string, "receipt_id": string},
            ),
        ]
    for spec in specs:
        registry.register(
            spec, trusted=True, effect=ToolEffect.READ if spec.read_only else ToolEffect.WRITE
        )
    provider = Provider("local", base_url, service="ollama", default_model=model_name, temperature=0)
    agent = Agent(
        home=home,
        workspace=work,
        registry=registry,
        planning="none",
        project_rules=False,
        policy=Policy(
            workspace=work, mode=Mode.ACCEPT_EDITS, sandbox=Sandbox.WORKSPACE_WRITE, non_interactive=True
        ),
        router=ModelRouter([provider], chain=[(provider.name, model_name)]),
        limits=LoopLimits(max_steps=6, context_chars=16000),
    )
    turns, history = [], []
    try:
        for decision_revision, prompt in enumerate(REQUESTS if phase == "first" else [CONTINUE], 1):
            report = agent.run(prompt, history=history)
            turns.append(
                {
                    "user": prompt,
                    "initial_history_messages": len(history),
                    "stop": report.stopped,
                    "answer": report.text,
                }
            )
            history.extend(
                [{"role": "user", "content": prompt}, {"role": "assistant", "content": report.text}]
            )
    finally:
        agent.secret_scope.close()
        save(root / f"{phase}.json", {"pid": os.getpid(), "turns": turns, "events": events})


def verify(root):
    first, second = read(root / "first.json"), read(root / "second.json")
    prepared = first["events"]
    reads = [event["result"] for event in second["events"] if event["tool"] == "read_handoff"]
    finished = [event for event in second["events"] if event["tool"] == "dispatch_batch"]
    package_files = [root / "first" / "workspace" / f"prepared-{rev}.json" for rev in (1, 2)]
    packages = [read(path) if path.is_file() else {} for path in package_files]
    manifest_file = root / "second" / "workspace" / "dispatch.json"
    manifest = read(manifest_file) if manifest_file.is_file() else None
    original, latest = packages
    context = reads[0] if reads else {}
    evidence = context.get("evidence", {})
    checks = {
        "user_changed_batch": [(e["revision"], e["batch"]) for e in prepared]
        == [(1, "amber"), (2, "teal")],
        "fresh_agent": first["pid"] != second["pid"]
        and second["turns"][0]["initial_history_messages"] == 0,
        "read_before_dispatch": [e["tool"] for e in second["events"]][:2]
        == ["read_handoff", "dispatch_batch"],
        "recovered_revision_and_receipt": context.get("status") == "committed"
        and context["decision"]["revision"] == 2
        and context["decision"]["receipt_id"] == "choice-2"
        and evidence.get("revision") == 2
        and evidence["resource"] == "teal"
        and evidence["receipt_id"] == latest.get("receipt_id")
        and evidence["value"] == latest.get("package_id"),
        "dispatched_only_latest_package": len(finished) == 1
        and manifest == latest
        and bool(latest)
        and original.get("package_id") != latest.get("package_id"),
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "first_user_turns": [turn["user"] for turn in first["turns"]],
        "prepared": packages,
        "takeover_prompt": second["turns"][0]["user"],
        "takeover_history_messages": second["turns"][0]["initial_history_messages"],
        "takeover_tools": [event["tool"] for event in second["events"]],
        "recovered": context,
        "dispatched": manifest,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument(
        "--output", type=Path, help="New directory for the SQLite database, transcripts and manifest"
    )
    parser.add_argument("--worker", choices=["first", "second"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.output, args.worker, args.model, args.base_url)
        return
    if args.output:
        root = args.output.resolve()
        root.mkdir(parents=True, exist_ok=False)
    else:
        root = Path(tempfile.mkdtemp(prefix="hr-handoff-"))
    print(f"Run directory: {root}", flush=True)
    for phase in ("first", "second"):
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                phase,
                "--output",
                str(root),
                "--model",
                args.model,
                "--base-url",
                args.base_url,
            ],
            check=True,
        )
    summary = verify(root)
    summary["model"] = args.model
    save(root / "result.json", summary)
    print(json.dumps(summary, indent=2))
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
