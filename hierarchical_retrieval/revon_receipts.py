"""Optional Revon handoff checks and bounded navigation hints. No file contents are stored."""

import json
import re
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from weakref import WeakSet

from .keystone_grounding import complete_recall


_CODE = re.compile(
    r"[\w@+-][\w@+./-]{0,139}\.(?:tsx?|jsx?|mjs|cjs|py|rs|go|c|cc|cpp|hpp|h|java|kt|cs|rb|swift)"
)
_READS = {"read_file", "read_range", "grep", "find_files", "list_dir", "file_outline"}


def _unique_fields(pairs):
    # A later key must not turn a failed check into an apparent pass or
    # replace the version quoted by a previous key in the same receipt.
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("Ambiguous receipt")
    return record


def _receipt(event):
    try:
        data = json.loads(event.get("result"), object_pairs_hook=_unique_fields)
    except (TypeError, ValueError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


def _subject(data):
    return data["library"], data["topic"], data["source"]


def _verified_lookup(event):
    """Only a full original tool result may support another action."""
    doc = _receipt(event)
    if (
        event.get("ok") is not True
        or "_retained" in doc
        or "error" in doc
        or not complete_recall(doc, event.get("args"))
    ):
        return None
    return doc


def checked_current_quote(events, *, run_id, current_note):
    """For a failed check only, recover one already observed, still-current short note.

    Supply the host's completed tool events for this run. Keep the returned
    record in a tool result, never elevate it to a system instruction.
    """
    if not run_id or not callable(current_note) or not isinstance(events, (tuple, list)):
        return None
    quote = None
    for event in events:
        if (
            not isinstance(event, dict)
            or event.get("type") != "tool_completed"
            or event.get("run_id") != run_id
            or not isinstance(event.get("tool"), str)
        ):
            return None
        tool = event["tool"]
        if tool in _READS:
            continue
        if tool != "topic_recall":
            return None
        data = _verified_lookup(event)
        if data is None or data["version"] != "current" or data["chars"] > 480:
            return None
        candidate = {k: data[k] for k in ("library", "topic", "source", "version", "revision", "content")}
        if quote is not None and quote != candidate:
            return None
        quote = candidate
    if quote is not None and current_note(_subject(quote), quote["revision"]) is True:
        return quote
    return None


def verified_current_read(events, *, run_id, current_note, library, topic, source):
    """Check an explicitly required named lookup immediately before a dependent edit.

    Pass the host's ordered, completed events for this run, not assistant text.
    Reading a file or having recalled the record in a different task is insufficient.
    The host chooses whether a lookup is required. Never initiate one here.
    """
    key = (library, topic, source)
    if (
        not run_id
        or not callable(current_note)
        or not isinstance(events, (tuple, list))
        or not all(isinstance(v, str) and v.strip() for v in key)
    ):
        return False
    revision = None
    for event in events:
        if (
            not isinstance(event, dict)
            or event.get("type") != "tool_completed"
            or event.get("run_id") != run_id
            or not isinstance(event.get("tool"), str)
        ):
            return False
        if event["tool"] == "topic_note":
            revision = None
        if event["tool"] != "topic_recall":
            continue
        doc = _verified_lookup(event)
        if doc is None:
            revision = None
        elif _subject(doc) == key and doc["version"] == "current":
            revision = doc["revision"]
    return revision is not None and current_note(key, revision) is True


def _passed(event):
    result = _receipt(event)
    checks = result.get("checks", {})
    if not isinstance(checks, dict) or ("checks" in result and checks.get("ok") is not True):
        return False
    for record in (result, checks):
        if "_retained" in record or record.get("error") or record.get("errors"):
            return False
        if "failures" in record and (type(record["failures"]) is not int or record["failures"] != 0):
            return False
        if "count" in record and (type(record["count"]) is not int or record["count"] < 1):
            return False
    return event.get("ok") is True and result.get("ok") is True and "count" in result


def checked_handoff(report, module, suite="full"):
    """Return the unmodified answer only with a matching successful run_tests receipt.

    For hosts that require an explicit current test before a success handoff.
    Verify file revisions separately if concurrent writes are possible.
    """
    run = getattr(report, "run_id", None)
    if not run or not module or not suite or getattr(report, "stopped", None) != "final":
        return None
    passed = False
    for event in report.events:
        if event.get("type") != "tool_completed":
            continue
        if event.get("run_id") != run:
            return None
        name = event.get("tool")
        if name in _READS or name == "topic_recall":
            continue
        args = event.get("args")
        passed = (
            name == "run_tests"
            and isinstance(args, dict)
            and args.get("module") == module
            and args.get("suite") == suite
            and _passed(event)
        )
    return report.text if passed else None


def checked_note(report, *, library, topic, source, text):
    """Withhold an acknowledgment unless a single explicit verbatim save succeeded."""
    run = getattr(report, "run_id", None)
    if (
        not run
        or getattr(report, "stopped", None) != "final"
        or not all(isinstance(v, str) and v.strip() for v in (library, topic, source, text))
    ):
        return None
    saved = False
    for event in report.events:
        if event.get("type") != "tool_completed":
            continue
        if event.get("run_id") != run:
            return None
        if event.get("tool") in _READS or event.get("tool") == "topic_recall":
            continue
        args = event.get("args")
        doc = _receipt(event)
        if (
            saved
            or event.get("tool") != "topic_note"
            or event.get("ok") is not True
            or not isinstance(args, dict)
            or args.get("text") != text
            or (args.get("library", library), args.get("topic"), args.get("source"))
            != (library, topic, source)
            or (doc.get("library"), doc.get("topic"), doc.get("source")) != (library, topic, source)
            or type(doc.get("revision")) is not int
            or doc["revision"] < 1
            or any(k in doc for k in ("_retained", "status", "error"))
        ):
            return None
        saved = True
    return report.text if saved else None


def missing_note_followup(report, *, requested=False):
    """For an explicit save only, ask once when a final response used NO tools.

    The host must supply the original task, verify the resulting write and
    withhold success if no matching receipt arrives. Never retry uncertain
    outcomes or dispatch a write on the Agent's behalf.
    """
    run = getattr(report, "run_id", None)
    events = getattr(report, "events", None)
    if (
        requested is not True
        or not run
        or getattr(report, "stopped", None) != "final"
        or getattr(report, "steps", None) != []
        or not isinstance(events, list)
    ):
        return None
    observed = False
    for event in events:
        if not isinstance(event, dict) or event.get("run_id") != run:
            return None
        kind = event.get("type")
        if not isinstance(kind, str) or kind.startswith("tool_") or event.get("tool"):
            return None
        observed |= kind == "usage"
    if observed:
        return "本轮还没有写入回执。请按下面的原请求处理，只有拿到本轮成功回执才能确认。"
    return None


def scope_code_search(registry, directory, *, explicit_root=False):
    """Constrain a fresh Revon registry to the host's current search directory.

    Provide a no-arg callback returning a workspace-relative directory or None
    for unscoped tasks. Existing read policies, tools and arguments are preserved.
    A broad request is rejected with a narrower alternative, never rewritten.
    Opt in to a required root once at registration, never per request.
    """
    from revon.policy import ToolEffect
    from revon.tools import ToolRegistry, ToolResult

    if not isinstance(registry, ToolRegistry) or not callable(directory):
        raise TypeError("Expected a fresh Revon registry and a directory callback")

    def wrap(handler):
        def scoped(args, ctx):
            relative = directory()
            if relative is not None:
                try:
                    root = Path(ctx.workspace).resolve(strict=True)
                    allowed = (root / relative).resolve(strict=True)
                    raw = args.get("root", args.get("path", ".")) or "."
                    requested = (root / raw).resolve()
                    if not allowed.is_relative_to(root) or not allowed.is_dir():
                        return ToolResult(False, error="Unavailable task search directory")
                    if not requested.is_relative_to(allowed):
                        return ToolResult(
                            False,
                            error="Search only inside the assigned directory. "
                            "Use root=" + allowed.relative_to(root).as_posix(),
                        )
                except (OSError, TypeError, ValueError, RuntimeError):
                    return ToolResult(False, error="Invalid search scope")
            return handler(args, ctx)

        return scoped

    specs = [s for s in registry.visible() if s.name in ("grep", "find_files")]
    if any(not s.read_only or registry.effect(s.name) is not ToolEffect.READ for s in specs):
        raise ValueError("Expected the built-in read-only search tools")
    if explicit_root and any(not isinstance((s.schema or {}).get("root"), dict) for s in specs):
        raise ValueError("The search tools must already support root")
    for spec in specs:
        if explicit_root:
            if "root" not in spec.required:
                spec.required = (*spec.required, "root")
            spec.schema = {
                **spec.schema,
                "root": {
                    **spec.schema["root"],
                    "description": "Required workspace-relative root. Use the directory assigned in the task. Use '.' only when unrestricted.",
                },
            }
        spec.handler = wrap(spec.handler)


class RecentCodePaths:
    """Use one instance per trusted group, project and HR workspace.

    The host calls observe(agent, report) after each run. Only an unambiguous
    edit following a complete current lookup and followed by a passing check is
    recorded. The reader still needs a new file read, even for an identical note.
    """

    def __init__(self, project, storage_root, workspace_id, *, flag_revisions=False):
        self.project = Path(project).resolve(strict=True)
        self._store = (Path(storage_root).resolve(), workspace_id)
        self._recent = OrderedDict()
        self._lock = Lock()
        self._readers = WeakSet()
        self.flag_revisions = flag_revisions

    def link(self, registry):
        # Revon clones a registry for each session while sharing its handlers.
        with self._lock:
            for spec in registry.visible():
                if spec.name == "topic_recall":
                    self._readers.add(spec.handler)

    def _file(self, name):
        if not isinstance(name, str):
            return None
        name = name.replace("\\", "/")
        if not _CODE.fullmatch(name) or any(not s or s.startswith(".") for s in name.split("/")):
            return None
        path = self.project / name
        try:
            return name if path.resolve(strict=True) == path and path.is_file() else None
        except (OSError, RuntimeError):
            return None

    def observe(self, agent, report):
        run = getattr(report, "run_id", None)
        if (
            not run
            or run != getattr(agent, "_run_id", None)
            or report.stopped != "final"
            or Path(agent.workspace).resolve() != self.project
        ):
            return
        with self._lock:
            if not any(
                s.name == "topic_recall" and s.handler in self._readers for s in agent.registry.visible()
            ):
                return
        source = target = None
        passed = False
        for event in report.events:
            if event.get("type") != "tool_completed":
                continue
            if event.get("run_id") != run:
                return
            tool = event.get("tool")
            args = event.get("args")
            if tool in _READS:
                continue
            if not isinstance(args, dict):
                return
            if tool == "topic_recall":
                data = _verified_lookup(event)
                if data is None or data["version"] != "current":
                    return
                found = (_subject(data), data["revision"])
                if source and found != source:
                    return
                source = found
            elif tool in ("write_file", "edit_file"):
                path = self._file(args.get("path"))
                if not source or not path or (target and path != target) or event.get("ok") is not True:
                    return
                target = path
                passed = False
            elif tool in ("run_tests", "run_check"):
                passed = _passed(event)
            else:
                return
        if not target or not passed:
            return
        key, revision = source
        with self._lock:
            rev, paths = self._recent.get(key, (0, ()))
            if revision < rev:
                return
            self._recent[key] = (revision, (target, *[p for p in paths if p != target][:1]))
            self._recent.move_to_end(key)
            if len(self._recent) > 64:
                self._recent.popitem(last=False)

    def bind(self, registry, storage_root, workspace_id):
        """Preserve Revon's read policy, including explicit denies and asks."""
        from revon.policy import Decision, ToolEffect
        from revon.tools import ToolRegistry

        if (
            not isinstance(registry, ToolRegistry)
            or (Path(storage_root).resolve(), workspace_id) != self._store
        ):
            raise ValueError("Code path hints must stay in their original HR workspace")

        def attach(doc, args, ctx):
            if not complete_recall(doc, args) or doc["version"] != "current":
                return doc
            with self._lock:
                rev, paths = self._recent.get(_subject(doc), (0, ()))
            if (
                not paths
                or rev > doc["revision"]
                or "read_file" not in registry.names()
                or registry.effect("read_file") is not ToolEffect.READ
            ):
                return doc
            try:
                if (
                    ctx is None
                    or Path(ctx.workspace).resolve() != self.project
                    or Path(ctx.policy.workspace).resolve() != self.project
                ):
                    return doc
                allowed = [
                    p
                    for p in paths
                    if ctx.policy.evaluate("read_file", args={"path": p}, effect=ToolEffect.READ)
                    is Decision.ALLOW
                    and ctx.policy.allows_read(self.project / p)
                    and self._file(p)
                    and ctx.secret_scope.protect_text(p) == p
                ]
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
                # A vanished checkout or an incomplete read-policy context
                # invalidates navigation hints, not the actual HR lookup.
                return doc
            if not allowed:
                return doc
            result = {**doc, "prior_edits": allowed}
            if self.flag_revisions and rev < doc["revision"]:
                result["change"] = (
                    "同一来源已有更正。上次编辑依据旧版，文件可能仍有旧值。现行要求以本条原话为准。"
                )
            return result

        return attach
