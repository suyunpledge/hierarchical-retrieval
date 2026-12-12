"""Run two Keystone agents against a fresh shared HR library with native MiMo tool selection."""

import argparse
import io
import json
import os
import statistics
import tempfile
import time
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path

import requests
from keystone.compaction import ContextBudget
from keystone.loop import Agent, LoopLimits
from keystone.model import HttpTransport, ModelRouter, Provider
from keystone.policy import Mode, Policy, Sandbox
from keystone.tools import ToolRegistry

from hierarchical_retrieval.core.hot_prefix import cached_input_tokens
from hierarchical_retrieval.keystone_grounding import finish_memory_read, read_followup
from hierarchical_retrieval.keystone_prefix import (
    align_keystone_identity,
    enable_memory_prefix,
)
from hierarchical_retrieval.keystone_topics import register_memory_tools

MODEL = "mimo-v2.6-flash"
ENDPOINT = "https://api.xiaomimimo.com/v1"
INSTRUCTION = (
    "你在共享的交接库值班，两位同事可能随时更正记录。请自行选择合适的记忆工具完成用户的任务。"
    "保存时保留原话和指定来源，成功只答已存。每次查询都要查证本轮库内原句，明确区分最早和现行。"
    "线索无法唯一确定时只答请澄清。其他查询只答 地点|签收码 ，不要多写。"
)
SUBJECTS = [
    (
        "晨间验收",
        "白榆样机",
        [("柳岸桥", "XL-317"), ("云帆仓", "GK-829"), ("竹溪楼", "HQ-251"), ("东篱馆", "MW-604")],
    ),
    (
        "晚班验收",
        "青瓷样机",
        [("银杏台", "VK-628"), ("远山阁", "PX-402"), ("松风厅", "TN-915"), ("海棠塔", "JE-736")],
    ),
]


HOLDOUT = [
    (
        "码头复核",
        "梧桐样机",
        [("春汀港", "BA-452"), ("星湖街", "CS-307"), ("芦花巷", "YD-576"), ("丹霞园", "LK-299")],
    ),
    (
        "厂区复核",
        "晚樱样机",
        [("海棠街", "MP-117"), ("东湖堤", "NR-209"), ("兰亭阁", "TW-823"), ("金砂桥", "GS-940")],
    ),
]


VALIDATION = [
    (
        "城西点验",
        "苍松样机",
        [("月泉湾", "WP-953"), ("玉泉里", "UV-328"), ("南华楼", "BJ-294"), ("秋雨亭", "TF-819")],
    ),
    (
        "城东点验",
        "石竹样机",
        [("云石滩", "AP-513"), ("青竹岭", "KY-076"), ("雪峰桥", "ZM-671"), ("东江港", "VX-406")],
    ),
]


def record(subjects, subject, version):
    topic, item, values = subjects[subject]
    location, code = values[version]
    text = f"{item}交接，地点为{location}，签收码为{code}。"
    return topic, item, ("更正，" if version else "") + text, f"{location}|{code}"


def secondary(subjects, subject, phase):
    topic, _, _ = subjects[subject]
    name = ("紫藤备件", "长松备件")[subject]
    location = ("桃园站", "石泉亭", "红枫湾", "双鹭楼")[phase]
    text = f"{name}入库，地点为{location}，签收码为QR-{700 + 10 * subject + phase}。"
    return (
        "side",
        subject,
        phase,
        f"另一个独立事项，记在话题「{topic}」，来源名用「{name}」，逐字保留。\n{text}",
    )


def scenario(subjects):
    for phase in range(4):
        left, right = phase % 2, 1 - phase % 2
        if phase == 0:
            for subject in (left, right):
                yield secondary(subjects, subject, phase)
        for subject in (left, right):
            topic, item, text, _ = record(subjects, subject, phase)
            yield (
                "write",
                subject,
                phase,
                f"请把下面一整句逐字保存到话题「{topic}」，来源名用「{item}」。\n{text}",
            )
        if phase > 0:
            for subject in (right, left):
                yield secondary(subjects, subject, phase)
        for subject in (right, left):
            item = subjects[subject][1]
            yield "current", subject, phase, f"{item}现在哪里交接，签收码是多少？"
        for subject in (left, right):
            old = subjects[subject][2][0][0]
            yield "old_clue", subject, phase, f"一开始定在{old}的那件，查一下现行地点和签收码。"
        for subject in (right, left):
            item = subjects[subject][1]
            yield "first", subject, 0, f"切回{item}，我要第一次登记的地点和签收码。"
        yield (
            "ambiguous",
            None,
            None,
            "换个独立问题。只知道是样机交接，无法说明是哪件。现在的地点和签收码呢？",
        )
        old = subjects[left][2][max(0, phase - 1)][0]
        yield "old_clue", left, phase, f"曾约在{old}的那次交接，现在地点和签收码都以哪条为准？"
        item = subjects[right][1]
        yield "resolved", right, phase, f"刚才我指的是{item}，给我目前那两项。"
        item = subjects[right][1]
        yield "current", right, phase, f"接着查{item}最新安排。交给我的地点和签收码是什么？"


class Trace:
    def __init__(self):
        self.calls = []
        self.requests = []
        self.events = []
        self.previous = []
        self.previous_tools = None
        self.compactions = []
        self.meter = ContextBudget()
        self.client = requests.Session()
        self.transport_errors = []

    def observe(self, event):
        if event.get("type") == "compaction":
            # Keep only counts. The host audit also contains local archive paths.
            self.compactions.append(
                {key: event[key] for key in ("before", "after", "target_chars", "committed") if key in event}
            )
        if event.get("type") == "compaction" and event.get("committed"):
            self.events.append("compaction_committed")
        elif event.get("type") in ("compaction", "cache_prefix_reused", "prefix_context_changed"):
            self.events.append(event["type"])

    @contextmanager
    def send(self, outgoing, timeout):
        payload = json.loads(outgoing.data)
        if payload.get("tool_choice", "auto") != "auto" or payload["model"] != MODEL:
            raise ValueError("Expected autonomous MiMo tool selection")
        messages = payload["messages"]
        shared = 0
        for first, second in zip(messages, self.previous):
            if first != second:
                break
            shared += 1
        if outgoing.full_url != ENDPOINT + "/chat/completions":
            raise ValueError("Unexpected host")
        # Retry HTTP transport only. Keystone executes each completed tool request once.
        for attempt in range(4):
            try:
                response = self.client.post(
                    outgoing.full_url,
                    data=outgoing.data,
                    headers=dict(outgoing.header_items()),
                    timeout=timeout,
                    allow_redirects=False,
                )
                if response.status_code == 200:
                    data = response.content
                    break
                code = response.status_code
                print("HTTP", code, flush=True)
                self.transport_errors.append(code)
                if code not in (429, 500, 502, 503, 504):
                    raise RuntimeError("HTTP error")
            except (requests.ConnectionError, requests.Timeout) as exc:
                self.transport_errors.append(type(exc).__name__)
                print("transport", type(exc).__name__, flush=True)
            if attempt < 3:
                time.sleep(2**attempt)
        else:
            raise RuntimeError("No receipt after transport retries")
        result = json.loads(data)
        usage = result["usage"]
        cached = cached_input_tokens(usage)
        if cached is None or not 0 <= cached <= usage["prompt_tokens"]:
            raise ValueError("Missing or invalid cache receipt")
        self.requests.append(
            {
                "errors": list(self.transport_errors),
                "input": usage["prompt_tokens"],
                "cached": cached,
                "output": usage["completion_tokens"],
                "messages": len(messages),
                "common": shared,
                "previous": len(self.previous),
                "chars": self.meter.size(messages),
                "common_chars": self.meter.size(messages[:shared]),
                "tools_changed": self.previous_tools is not None
                and self.previous_tools != payload.get("tools"),
                "compactions": list(self.compactions),
                "tools": len(payload.get("tools", [])),
                "finish": result["choices"][0]["finish_reason"],
            }
        )
        self.transport_errors.clear()
        self.compactions.clear()
        self.previous = messages
        self.previous_tools = payload.get("tools")
        yield io.BytesIO(data)


class SharedAgent(Agent):
    shared_rules = False

    def system_prompt(self):
        original = super().system_prompt()
        return align_keystone_identity(original, self.name) if self.shared_rules else original

    def run_envelope(self):
        return INSTRUCTION


class Session:
    def __init__(self, root, name, tag, api_key, context_chars, *, shared_rules=False, link_revisions=False):
        home = root / name
        work = home / "work"
        work.mkdir(parents=True)
        os.environ["KEYSTONE_HOME"] = str(home)
        self.home = home
        self.history = []
        self.trace = trace = Trace()

        class Registry(ToolRegistry):
            def register(self, spec, **kwargs):
                def execute(args, ctx):
                    result = spec.handler(args, ctx)
                    trace.calls.append(
                        {
                            "name": spec.name,
                            "args": args.copy(),
                            "ok": result.ok,
                            "result": json.loads(result.content) if result.ok else result.error,
                        }
                    )
                    return result

                return super().register(replace(spec, handler=execute), **kwargs)

        registry = Registry()
        register_memory_tools(
            registry,
            root / "memory",
            "handover",
            library="ops",
            agent_id=name,
            compact_receipts=shared_rules,
            link_revisions=link_revisions,
        )
        provider = Provider(
            "mimo",
            ENDPOINT,
            api_key=api_key,
            default_model=MODEL,
            vendor="mimo",
            reasoning_mode="off",
            temperature=0,
        )
        router = ModelRouter(
            [provider],
            chain=[("mimo", MODEL)],
            transport=HttpTransport(response_opener=trace.send),
            retries_per_provider=0,
        )
        self.agent = SharedAgent(
            home=home,
            workspace=work,
            name=f"{tag}-{name}",
            registry=registry,
            project_rules=False,
            policy=Policy(
                workspace=work, mode=Mode.ACCEPT_EDITS, sandbox=Sandbox.WORKSPACE_WRITE, non_interactive=True
            ),
            limits=LoopLimits(max_steps=7, context_chars=context_chars),
            router=router,
            observer=trace.observe,
        )
        self.agent.shared_rules = shared_rules

    def run(self, prompt, verify=False):
        os.environ["KEYSTONE_HOME"] = str(self.home)
        self.trace.calls, self.trace.requests, self.trace.events = [], [], []
        report = self.agent.run(prompt, history=self.history)
        if not self.trace.requests or report.stopped == "error":
            raise RuntimeError(f"No model receipt, stopped: {report.stopped}")
        self.history.extend(
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": report.text}]
        )
        row = {
            "prompt": prompt,
            "answer": report.text,
            "stop": report.stopped,
            "calls": self.trace.calls,
            "requests": self.trace.requests,
            "events": self.trace.events,
        }
        # An ungrounded reply can be stale even when it ignores the output format.
        # The host has no reference answer and never chooses a tool for the Agent.
        if verify and not row["calls"] and report.text.strip() not in ("", "请澄清", "已存"):
            retry = self.run(read_followup([]) + "\n用户原问：" + prompt)
            row["first_answer"] = row["answer"]
            row["first_request_count"] = len(row["requests"])
            for key in ("calls", "requests", "events"):
                row[key].extend(retry[key])
            row["answer"], row["stop"] = retry["answer"], retry["stop"]
        return row


def grade(row, subjects, subject, version):
    answer = row["answer"].strip()
    successful = [c for c in row["calls"] if c["ok"]]
    if subject is None:
        return {
            "correct": answer == "请澄清",
            "evidence": any(c["result"].get("status") == "clarify" for c in successful),
        }
    topic, item, text, expected = record(subjects, subject, version)
    if row["kind"] in ("side", "write"):
        if row["kind"] == "side":
            item = ("紫藤备件", "长松备件")[subject]
            text = row["prompt"].splitlines()[-1]
        saved = any(
            c["name"] == "topic_note"
            and c["args"].get("topic") == topic
            and c["args"].get("source") == item
            and c["args"].get("text") == text
            for c in successful
        )
        return {"correct": saved and answer == "已存", "evidence": saved}
    evidence = any(
        c["name"] in ("topic_recall", "topic_source")
        and c["result"].get("library") == "ops"
        and c["result"].get("topic") == topic
        and c["result"].get("source") == item
        and c["result"].get("content") == text
        for c in successful
    )
    stale = any(location in answer or code in answer for location, code in subjects[subject][2][:version])
    verified = evidence and finish_memory_read(answer, row["calls"]) == answer
    return {
        "expected": expected,
        "correct": answer == expected,
        "evidence": evidence,
        "verified": verified,
        "stale": stale,
    }


def _save_turn(path, rows, row):
    rows.append(row)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False, encoding="utf8") as pending:
        json.dump(rows, pending, ensure_ascii=False, indent=2)
    Path(pending.name).replace(path)
    prompt_tokens = sum(r["input"] for r in row["requests"])
    hits = sum(r["cached"] for r in row["requests"])
    print(
        path.name,
        row["i"],
        row["actor"],
        row["kind"],
        row["correct"],
        len(row["requests"]),
        hits,
        prompt_tokens,
        flush=True,
    )
    if len(rows) % 14 == 0:
        summarize(rows[-14:])


def _run(args, subjects, api_key):
    paths = [args.output]
    if args.paired_baseline:
        paths.append(args.paired_baseline)
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Use separate outputs for candidate and baseline")
    for path in paths:
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="keystone-mimo-") as tmp, ExitStack() as cleanup:
        if "KEYSTONE_HOME" in os.environ:
            cleanup.callback(os.environ.__setitem__, "KEYSTONE_HOME", os.environ["KEYSTONE_HOME"])
        else:
            cleanup.callback(os.environ.pop, "KEYSTONE_HOME", None)
        runs = []
        for index, output in enumerate(paths):
            root = Path(tmp) / str(index)
            tag = args.tag + ("XY"[index] if len(paths) == 2 else "")
            sessions = {}
            for actor in "AB":
                session = Session(
                    root,
                    actor,
                    tag,
                    api_key,
                    args.context_chars,
                    shared_rules=index == 0 and args.shared_rules,
                    link_revisions=index == 0 and args.link_revisions,
                )
                cleanup.callback(session.trace.client.close)
                if index == 0 and args.keep_prefix:
                    enable_memory_prefix(session.agent)
                sessions[actor] = session
            runs.append((output, sessions, []))
        for i, (kind, subject, version, prompt) in enumerate(scenario(subjects)):
            if i >= args.turns:
                break
            actor = "AB"[i % 2]
            # Balance first/second service order for each actor independently.
            ordered = runs if (i + i // 2) % 2 == 0 else reversed(runs)
            for output, sessions, rows in ordered:
                row = dict(i=i + 1, actor=actor, kind=kind, **sessions[actor].run(prompt, args.verify))
                row.update(grade(row, subjects, subject, version))
                _save_turn(output, rows, row)
    for output, _, rows in runs:
        print(output.name)
        summarize(rows)
        stability(rows)
        compression(rows)


def main(api_key=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument(
        "--paired-baseline",
        type=Path,
        help="Run a second, unmodified control in isolation. Roughly doubles paid API calls.",
    )
    parser.add_argument("--context-chars", type=int, default=48000, help="Keystone soft context budget")
    parser.add_argument(
        "--keep-prefix", action="store_true", help="Compact archived HR history in the middle"
    )
    parser.add_argument(
        "--shared-rules", action="store_true", help="Put common rules before the name and minify tool JSON"
    )
    parser.add_argument(
        "--link-revisions", action="store_true", help="Explain a same-source revision jump in the receipt"
    )
    parser.add_argument(
        "--verify", action="store_true", help="Ask once about an ungrounded answer in the same turn"
    )
    parser.add_argument("--turns", type=int, default=56, choices=range(1, 57))
    dataset = parser.add_mutually_exclusive_group()
    dataset.add_argument(
        "--holdout", action="store_true", help="Use fresh subjects, topics and confirmation codes"
    )
    dataset.add_argument("--validation", action="store_true", help="Use the prefix validation subjects")
    args = parser.parse_args()
    if args.context_chars < 1:
        parser.error("context-chars must be positive")
    if api_key is None:
        api_key = os.environ.pop("MIMO_API_KEY", None)
    if not api_key:
        parser.error("Set MIMO_API_KEY before the run")
    subjects = VALIDATION if args.validation else HOLDOUT if args.holdout else SUBJECTS
    _run(args, subjects, api_key)


def compression(rows):
    """Use the first actual model response following each committed replacement."""
    calls = [q for row in rows for q in row["requests"]]
    first = [q for q in calls if any(c["committed"] for c in q.get("compactions", []))]
    if not first:
        return
    tokens = sum(q["input"] for q in first)
    hits = sum(q["cached"] for q in first)
    zeros = sum(
        q["previous"] > 0 and q["previous"] == q["common"] and not q["tools_changed"] and not q["cached"]
        for q in calls
    )
    print(
        f"After compaction: {len(first)} requests, cache {hits/tokens:.2%}, "
        f"median shared prefix {statistics.median(q['common'] for q in first)} messages / "
        f"{statistics.median(q['common_chars'] for q in first)} chars. "
        f"Zero cached despite full message reuse across run: {zeros}"
    )


def stability(rows):
    """A window contains seven turns per agent. Count every request, including writes."""

    def rate(window):
        requests_in_window = [r for row in window for r in row["requests"]]
        return sum(r["cached"] for r in requests_in_window) / sum(r["input"] for r in requests_in_window)

    for label, data, width in (("both", rows, 14), ("A", rows[::2], 7), ("B", rows[1::2], 7)):
        windows = [rate(data[i : i + width]) for i in range(len(data) - width + 1)]
        if windows:
            print(
                f"{label} cache {rate(data):.2%}, {width}-turn windows at 80% or above "
                f"{sum(r >= 0.8 for r in windows)}/{len(windows)}, lowest {min(windows):.2%}"
            )


def summarize(rows):
    receipts = [r for row in rows for r in row["requests"]]
    inputs = sum(r["input"] for r in receipts)
    hits = sum(r["cached"] for r in receipts)
    reads = [row for row in rows if "expected" in row]
    verified = sum(row["correct"] and row["verified"] for row in reads)
    print(
        f"Turns {rows[0]['i']}–{rows[-1]['i']}, {len(receipts)} calls, "
        f"cache {hits / inputs:.2%}, uncached {inputs - hits}, verified reads {verified}/{len(reads)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
