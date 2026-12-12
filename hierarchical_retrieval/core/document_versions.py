"""Project explicit document revisions into per-library, source-backed facts."""

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import BoundedSemaphore, RLock


_WHEN = re.compile(
    r"(?P<when>现在|目前|当前|现行|最新(?:版本|稿)?|最早|最初|起初|第一版|原始(?:版本|稿)?)"
)
_UNITS = (
    r"千米|公里|厘米|毫米|微米|米|毫秒|微秒|秒钟|秒|分钟|小时|天|"
    r"千克|公斤|毫克|克|吨|万元|元|摄氏度|度|次|人|个|件|步|[%％]"
)
_AMOUNT = re.compile(rf"(?:是|为)?(?:多少|几)(?P<unit>{_UNITS})?呢?[？?。]?$")
_AMBIGUOUS = re.compile(r"分别|各自|对比|比较|相差|差值|还是|是否|如果|假如|不要|不用|而不是")
_TITLE_EDIT = re.compile(r"(?:的)?(?:再次|第[一二三四五六七八九十\d]+次)?(?:更正|修正|校订|更新)$")
_RECORD = re.compile(
    r"(?P<field>[^=＝:：,，。！？?；;]{4,90}?)\s*"
    r"(?P<verb>更正为|修正为|调整为|更新为|改为|改成|为|是|=|＝)\s*"
    r"(?P<value>[+-]?(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千万点半]+))\s*"
    rf"(?P<unit>{_UNITS})?"
    r"(?=\s*(?:[,，。.!！；;、]|$))"
)
_UNASSERTED = re.compile(r"是否|建议|暂定|拟定|拟将|假如|如果|未确认|待确认|不再|不得|不是|不能|不要|可能")
_HISTORICAL = ("最早", "最初", "起初", "第一版", "原始")
_EXTRA_ASSERTION = re.compile(
    r"改为|改成|更正为|修正为|调整为|更新为|(?:为|是|=|＝)\s*[+-]?[\d零〇一二两三四五六七八九十]"
)


_FIELDS = {
    '@person': ('负责人', '联系人', '经办人', '审批人', '验收人', '执行人', '维护人'),
    '@file': ('文件', '文件名', '路径', '目录', '附件'),
    '@decision': ('决定', '决策', '方案', '结论', '策略'),
    '@state': ('状态', '进度', '阶段'),
}
_TEXT_RECORD = re.compile(
    r'(?P<field>[\w\-]{2,48}?)\s*(?P<verb>更正为|修正为|调整为|更新为|改为|改成|为|是|=|＝)'
    r'\s*(?P<value>[^\n，,。；;！!?？]{1,160}?)\s*。?'
)
_UNCERTAIN_VALUE = re.compile(r"或者|还是|也许|可能|计划改|拟改|待定|尚未确定|但|并且|以及|不是|改成|改为|更正为|更新为")
_TEXT_ASK = re.compile(r'(?:是|为|改成了?|改为)?(?P<kind>谁|哪位|哪个文件|哪个目录|什么状态|什么方案|什么|哪个|哪一个|在哪儿|在哪里|在哪|怎么样)呢?[？?。]?$')


def _field_type(field):
    return next((kind for kind, endings in _FIELDS.items() if field.endswith(endings)), None)


def _statement(text):
    text = text.strip()
    # A titled record and its update share the title, field and unit. Restrict
    # inference to a single, explicitly asserted value at the start of the passage.
    parts = re.split(r"[：:]", text, maxsplit=1)
    if len(parts) != 2:
        return None
    title, body = parts
    if len(title) > 80 or "？" in text or "?" in text:
        return None
    body = body.strip()
    subject = _TITLE_EDIT.sub("", title.strip())
    anchor = subject.partition("的")[0]
    match = _RECORD.match(body)
    if not match or (_field_type(match["field"].strip()) and not match["unit"]):
        match = _TEXT_RECORD.fullmatch(body)
        if not match or _UNCERTAIN_VALUE.search(match["value"]):
            return None
        record_unit = _field_type(match['field'])
        if not record_unit or not match['value'].strip():
            return None
    else:
        record_unit = (match["unit"] or "").replace("秒钟", "秒")
    field = match["field"].strip()
    if _UNASSERTED.search(text) or _EXTRA_ASSERTION.search(body, match.end()):
        return None
    if len(anchor) < 4:
        return None
    edited = bool(subject != title.strip() or match["verb"] not in ("为", "是", "=", "＝"))
    return (subject, field, record_unit), edited, match["value"]


def requested_document_version(query):
    query = query.strip()
    amount = _AMOUNT.search(query)
    target = amount or _TEXT_ASK.search(query)
    if not target or _AMBIGUOUS.search(query):
        return None
    question = query[:target.start()]
    versions = list(_WHEN.finditer(question))
    if len(versions) != 1:
        return None
    asked = versions[0]
    focus = question[:asked.start()] + question[asked.end():]
    if amount:
        unit = (amount["unit"] or "").replace("秒钟", "秒")
    else:
        kind = target['kind']
        if kind in ('谁', '哪位'):
            unit = '@person'
        elif kind.startswith(('在哪', '哪个文件', '哪个目录')):
            unit = '@file'
        elif kind in ('什么状态', '怎么样'):
            unit = '@state'
        elif kind == '什么方案':
            unit = '@decision'
        else:
            unit = _field_type(focus) or '@text'
    return focus, unit, asked["when"].startswith(_HISTORICAL)


def _field_form(text, unit):
    text = re.sub(r"^(?:(?:本次|这次|此次)(?:观测|测试|试验)?的?|的)+", "", text)
    text = text.replace("的", "")
    if unit in ("毫秒", "微秒", "秒", "分钟", "小时", "天"):
        return re.sub(r"(?:时间间隔|间隔时间|周期)$", "间隔", text)
    return text


def _focus(text):
    return re.sub(r"^(?:请问|请查|查一下|帮我查一下|请告诉我)", "", text.strip())


def _matches(key, focus, unit):
    subject, field, record_unit = key
    if unit == '@text':
        if not record_unit.startswith('@'):
            return False
    elif unit == "" and record_unit.startswith("@"):
        return False
    elif unit and unit != record_unit:
        return False
    anchor = subject.partition("的")[0]
    if not re.match(re.escape(anchor) + r"(?![A-Za-z0-9_])", focus):
        return False
    rest = focus.removeprefix(subject if focus.startswith(subject) else anchor)
    asked = _field_form(rest.strip(), record_unit)
    stored = _field_form(field, record_unit)
    if not asked:
        return False
    if asked == stored:
        return True
    return len(asked) >= 4 and asked.endswith("间隔") and stored in ("同步" + asked, "异步" + asked)


def affects_version(request, text):
    statement = _statement(text)
    return statement is not None and _matches(statement[0], _focus(request[0]), None)


@dataclass(frozen=True)
class Revision:
    entry_id: str
    edited: bool
    timestamp: float
    value: str


def _valid_stamp(stamp):
    return type(stamp) in (int, float) and 0 < stamp < float("inf")


class _Fact:
    """Retain only the two answerable revisions plus provenance and conflict checks."""

    def __init__(self):
        self.original = None
        self.latest = None
        self.last_original = 0
        self.first_change = float("inf")
        self.change_times = set()
        self.conflict = False
        self.ids = set()
        self._related = None

    def add(self, row):
        if row.entry_id in self.ids:
            return
        self.ids.add(row.entry_id)
        self._related = None
        if row.edited:
            if row.timestamp in self.change_times:
                self.conflict = True
            self.change_times.add(row.timestamp)
            self.first_change = min(self.first_change, row.timestamp)
            if self.latest is None or row.timestamp > self.latest.timestamp:
                self.latest = row
        else:
            if self.original and row.value != self.original.value:
                self.conflict = True
            self.last_original = max(self.last_original, row.timestamp)
            if self.original is None or row.timestamp < self.original.timestamp:
                self.original = row

    @property
    def related(self):
        if self._related is None:
            self._related = frozenset(self.ids)
        return self._related


@dataclass(frozen=True)
class VersionEvidence:
    entry_id: str
    version: str
    quote: str
    related: frozenset = frozenset()


# Never queue an unbounded corpus during bulk import. A skipped or failed
# projection is recovered by the authoritative snapshot on the next read.
_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hr-facts")
_CAPACITY = BoundedSemaphore(64)


class DocumentMemory:
    """Project immutable source IDs into revision chains for a single library."""

    def __init__(self):
        self._seen = set()
        self._groups = {}
        self._by_anchor = {}
        self._lock = RLock()

    def warm(self, identity, passage, text):
        if not passage or passage['chunk_text'] != text.strip():
            return
        if not _CAPACITY.acquire(blocking=False):
            return
        try:
            _WORKER.submit(self._project, identity, passage['chunk_text'], passage.get('timestamp'))
        except RuntimeError:
            _CAPACITY.release()

    def _project(self, identity, quote, stamp):
        try:
            statement = _statement(quote)
            if not statement or not _valid_stamp(stamp):
                return
            key, edited, value = statement
            with self._lock:
                if identity not in self._seen:
                    self._merge(key, Revision(identity, edited, stamp, value))
                    self._seen.add(identity)
        finally:
            _CAPACITY.release()

    def _merge(self, key, revision):
        if key not in self._groups:
            self._groups[key] = _Fact()
            anchor = key[0].partition("的")[0]
            self._by_anchor.setdefault(anchor, []).append(key)
        self._groups[key].add(revision)

    def resolve(self, request, entries, load, committed, *, anchored=False):
        with self._lock:
            return self._resolve(request, entries, load, committed, anchored)

    def _resolve(self, request, entries, load, committed, anchored):
        focus, unit, historical = request
        if not focus.strip("的 "):
            return VersionEvidence("", "clarify", "请补充具体事项和字段。")
        if self._seen - entries:
            self._seen.clear()
            self._groups.clear()
            self._by_anchor.clear()
        additions = []
        pending = set()
        for identity in entries - self._seen:
            passage = load(identity)
            statement = _statement(passage["chunk_text"]) if passage else None
            if statement:
                stamp = passage.get("timestamp")
                if not _valid_stamp(stamp):
                    continue
                if not committed(identity, passage["chunk_text"]):
                    pending.add(identity)
                    continue
                key, edited, value = statement
                additions.append((key, Revision(identity, edited, stamp, value)))
        for key, revision in additions:
            self._merge(key, revision)
        self._seen = entries - pending
        focus = _focus(focus)
        candidates = [key for end in range(4, min(len(focus), 80) + 1)
                      for key in self._by_anchor.get(focus[:end], ())]
        matches = [key for key in candidates if _matches(key, focus, unit)]
        if not matches:
            if any(_matches(key, focus, None) for key in candidates):
                return VersionEvidence("", "clarify", "所问类型或单位与记录不符，请确认事项和字段。")
            if anchored:
                return VersionEvidence("", "clarify", "无法核实上一问对应的记录，请补充事项和字段。")
            return None
        if len(matches) > 1:
            return VersionEvidence("", "clarify", "多个记录匹配，请补充完整标题、字段或单位。")
        fact = self._groups[matches[0]]
        if fact.conflict or not fact.original or fact.last_original >= fact.first_change:
            return VersionEvidence("", "clarify", "版本依据不足或有冲突，请确认原始记录和更正顺序。")
        if not fact.latest and not anchored and not unit.startswith("@") and len(fact.ids) == 1:
            return None
        selected = fact.original if historical or not fact.latest else fact.latest
        passage = load(selected.entry_id)
        if not passage:
            return VersionEvidence("", "clarify", "缺少版本原文，请确认记录。")
        return VersionEvidence(selected.entry_id, "earliest" if historical else "current",
                               passage["chunk_text"], fact.related)
