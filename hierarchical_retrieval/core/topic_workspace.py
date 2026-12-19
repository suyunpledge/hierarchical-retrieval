"""Workspace-scoped topic bookmarks, navigation and append-only chat transcripts."""

import json
import os
import re
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from ..utils.summarizer import KeySentenceExtractor
from ..utils.text_processor import TextProcessor


class TopicConflict(ValueError):
    """The branch, navigation cursor or retry identity changed."""


_RESUME = re.compile(
    r"(?:回到|切回|转回|说回|聊回|接着(?:上次|写|讨论|做)|接回|之前那个|上次那个|继续(?:上次|之前|写|讨论|做))"
)
_PAST_REFERENCE = re.compile(
    r"^(?:(?:请问|还记得|我想问问|我想问|再说说|说回|回到|切回|接着|继续|关于)\s*)?(?:我们)?"
    r"(?:上次|那次|先前|之前)(?:我们)?"
    r"(?:聊(?:到|起)?|谈(?:论|到)?|提(?:起|到|及|过)|说(?:到|起|过)|讨论|记录|研究|做过|写过|"
    r"(?=那个|那件|那份|那条|的作业|作业))(?:过)?(?:的)?"
    r"(?:作业(?:[：:，,]\s*|(?:里|中)(?:提到|讨论|记录)?的?))?"
    r"(?:有关|关于)?(?:那个|那件|那条|那份|那段)?"
)
_BACK = re.compile(r"^(?:请)?(?:返回|回到|切回|退回)(?:上一个|上一|上个|刚才的)(?:话题|分支)[。？！?！\s]*$")
_NEW = re.compile(
    r"^(?:我们|今天|现在|接下来)?\s*(?:新建话题|开一个话题|开个话题|新话题|"
    r"(?:换个话题|换个话题来|换个话题，)?(?:来聊聊|聊一聊|聊聊|聊)|换到|换个话题)"
    r"\s*[：:]?\s*[《「“]?([^。，,；;？！?！\n》」”]{1,80})"
)
_NOTE = re.compile(r"(?:不(?:要)?(?:切换|切走|换)(?:当前)?话题|继续当前话题|话题先不换|只记在.{1,50}里)")
_PROGRESS = re.compile(r"(?:当前进度|停在|当前位置)[：:]\s*([^。；;\n]{1,200})")
_HERE = re.compile(r"(?:回到|继续|接着)(?:我|我们)?(?:手头|眼下|当前|眼前)的?(?:事|话题|工作|任务)")
_SELECT = re.compile(
    r"^(?:我们|今天|现在)?(?:回到|切回|转回|聊聊|说回|换到|再看|我指的是|我说的是|就是|选|是)"
)


def _identifier(value, label):
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 256:
        raise ValueError(f"{label} must be a nonempty string of at most 256 characters")
    return value.strip()


def _mentions(text, names):
    """Keep only whole labels; a longer label shadows the substring inside it."""
    folded = text.casefold()
    hits = []
    for name in names:
        pattern = re.escape(name.casefold())
        if name[0].isascii() and name[0].isalnum():
            pattern = r"(?<![a-z0-9_])" + pattern
        if name[-1].isascii() and name[-1].isalnum():
            pattern += r"(?![a-z0-9_])"
        hits.extend((m.start(), m.end(), name) for m in re.finditer(pattern, folded))
    return list(
        dict.fromkeys(
            name for a, b, name in hits if not any(c <= a and b <= d and d - c > b - a for c, d, _ in hits)
        )
    )


def _position(text):
    match = _PROGRESS.search(text)
    return match[1].strip() if match else None


def _evidence_anchor(text, reference):
    """Use a literal subject or action. Shared fragments and question boilerplate cannot vote."""
    if re.search(r"不是|并非|不要|或者|还是|也许|可能是", text):
        return ""
    tail = (
        text[reference.end() :]
        if reference
        else re.sub(r"^(?:我(?:说|指)的是|我记得|就是|选|是)?(?:那个|那段|那次|那件)?", "", text)
    )
    clue = re.split(
        r"[。；;？！?！,，\n]|后来|接下来|然后|接着怎么|最终|现在怎样|现在怎么|怎样|怎么样|"
        r"怎么了|怎么样了|如何|是什么|是多少|做了什么|发生了什么",
        tail,
        maxsplit=1,
    )[0].strip(" ：:《》“”「」\"' ")
    clue = re.sub(r"(?:的?那(?:一)?(?:段|次|条|件|个)(?:事|动作)?|的动作|的事情|呢)$", "", clue)
    distinct = re.sub(
        r"当时|刚才|那个|这个|之前|上次|那次|先前|前面|以前|一样|上面|下面|同一|"
        r"有关|相关|内容|事情|东西|问题|项目|任务|工作|作业|话题|动作|原来|那段|进度|"
        r"登记码|编号|框数|数值|数字|多少|什么|怎么|一下",
        "",
        clue,
    )
    if not re.fullmatch(r"[一-鿿a-zA-Z0-9._+ -]{4,64}", clue):
        return ""
    if len(re.findall(r"[一-鿿]", distinct)) >= 4 or re.search(
        r"(?=[\w.+-]*\d)[A-Za-z][A-Za-z0-9.+_-]{3,}", distinct
    ):
        return clue
    return ""


class TopicWorkspaceStore:
    def __init__(self, storage_root, *, agent_id=None):
        self.agent_id = _identifier(agent_id, "agent_id") if agent_id is not None else None
        folder = Path(storage_root)
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / "topic_workspaces.sqlite3"
        self.extractor = KeySentenceExtractor()
        with closing(self._connect()) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS topic_workspaces (
                    workspace TEXT PRIMARY KEY, revision INTEGER NOT NULL DEFAULT 0,
                    trail TEXT NOT NULL DEFAULT '[]', pending TEXT);
                CREATE TABLE IF NOT EXISTS topic_agent_cursors (
                    workspace TEXT NOT NULL, agent TEXT NOT NULL, revision INTEGER NOT NULL,
                    trail TEXT NOT NULL, pending TEXT, PRIMARY KEY(workspace,agent));
                CREATE TABLE IF NOT EXISTS topic_agent_bookmarks (
                    workspace TEXT NOT NULL, agent TEXT NOT NULL, topic TEXT NOT NULL,
                    position TEXT NOT NULL DEFAULT '', source TEXT NOT NULL DEFAULT '',
                    focus_revision INTEGER, source_revision INTEGER, scene TEXT, edition TEXT,
                    PRIMARY KEY(workspace,agent,topic));
                CREATE TABLE IF NOT EXISTS topic_agent_events (
                    workspace TEXT NOT NULL, topic TEXT NOT NULL, revision INTEGER NOT NULL,
                    agent TEXT NOT NULL, request_id TEXT, PRIMARY KEY(workspace,topic,revision),
                    UNIQUE(workspace,agent,request_id));
                CREATE TABLE IF NOT EXISTS topic_agent_clarifications (
                    workspace TEXT NOT NULL, agent TEXT NOT NULL, request_id TEXT NOT NULL,
                    user TEXT, fingerprint TEXT, reply TEXT, PRIMARY KEY(workspace,agent,request_id));
                CREATE TABLE IF NOT EXISTS topic_provider_cache (
                    workspace TEXT NOT NULL, topic TEXT NOT NULL, signature TEXT NOT NULL,
                    sent_at REAL NOT NULL, prefix_blocks INTEGER NOT NULL, PRIMARY KEY(workspace,topic));
                CREATE TABLE IF NOT EXISTS topic_hot_prefix (
                    workspace TEXT NOT NULL, topic TEXT NOT NULL, state TEXT NOT NULL, PRIMARY KEY(workspace,topic));
                CREATE TABLE IF NOT EXISTS topic_prefix_runs (
                    workspace TEXT NOT NULL, topic TEXT NOT NULL, signature TEXT NOT NULL,
                    sent_at REAL NOT NULL, missed_tokens INTEGER NOT NULL, tail_floor INTEGER NOT NULL, PRIMARY KEY(workspace,topic));
                CREATE TABLE IF NOT EXISTS topic_reading_focus (
                    workspace TEXT NOT NULL, topic TEXT NOT NULL, revision INTEGER NOT NULL,
                    source_revision INTEGER NOT NULL, scene TEXT NOT NULL, edition TEXT NOT NULL,
                    PRIMARY KEY(workspace,topic));
                CREATE TABLE IF NOT EXISTS topic_clarifications (
                    workspace TEXT, request_id TEXT, user TEXT, fingerprint TEXT, reply TEXT,
                    PRIMARY KEY(workspace,request_id));
                CREATE TABLE IF NOT EXISTS topic_branches (
                    workspace TEXT NOT NULL, topic TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 0,
                    position TEXT NOT NULL DEFAULT '', source TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY(workspace,topic));
                CREATE TABLE IF NOT EXISTS topic_events (
                    workspace TEXT NOT NULL, topic TEXT NOT NULL, revision INTEGER NOT NULL,
                    kind TEXT NOT NULL, user TEXT NOT NULL, assistant TEXT,
                    wire_content TEXT, source TEXT, request_id TEXT, fingerprint TEXT, finish_reason TEXT,
                    PRIMARY KEY(workspace,topic,revision), UNIQUE(workspace,request_id));
                CREATE INDEX IF NOT EXISTS topic_recent_model_turns ON topic_events(workspace) WHERE kind='turn';
                CREATE INDEX IF NOT EXISTS topic_named_note_revisions
                    ON topic_events(workspace,topic,source,revision) WHERE kind='note';
                CREATE VIEW IF NOT EXISTS topic_active_reading_focus AS
                    SELECT '' AS agent,f.* FROM topic_reading_focus f
                    WHERE NOT EXISTS (
                        SELECT 1 FROM topic_events e
                        WHERE e.workspace=f.workspace AND e.topic=f.topic AND e.kind='turn'
                            AND e.revision>f.revision AND NOT EXISTS (
                                SELECT 1 FROM topic_agent_events a WHERE (a.workspace,a.topic,a.revision)
                                    =(e.workspace,e.topic,e.revision)))
                    UNION ALL
                    SELECT agent,workspace,topic,focus_revision,source_revision,scene,edition
                    FROM topic_agent_bookmarks WHERE focus_revision IS NOT NULL;
                CREATE TABLE IF NOT EXISTS topic_message_refs (
                    workspace TEXT NOT NULL, topic TEXT NOT NULL, message_id INTEGER NOT NULL,
                    revision INTEGER NOT NULL, role TEXT NOT NULL,
                    PRIMARY KEY(workspace,topic,message_id), UNIQUE(workspace,topic,revision,role));
                CREATE TABLE IF NOT EXISTS topic_quotes (
                    id INTEGER PRIMARY KEY, workspace TEXT NOT NULL, topic TEXT NOT NULL,
                    message_id INTEGER NOT NULL, quote TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS topic_quote_messages ON topic_quotes(workspace,topic,message_id);
                CREATE INDEX IF NOT EXISTS topic_source_revisions ON topic_events(workspace,topic,revision)
                    WHERE kind='source';
                CREATE TABLE IF NOT EXISTS topic_source_coverage (
                    workspace TEXT NOT NULL, topic TEXT NOT NULL, revision INTEGER NOT NULL,
                    PRIMARY KEY(workspace, topic));
                CREATE TABLE IF NOT EXISTS topic_terms (
                    workspace TEXT NOT NULL, topic TEXT NOT NULL, term TEXT NOT NULL, quote_id INTEGER NOT NULL,
                    PRIMARY KEY(workspace,topic,term,quote_id)) WITHOUT ROWID;
                CREATE INDEX IF NOT EXISTS topic_period_terms ON topic_terms(workspace,topic,rtrim(term,'.'),quote_id)
                    WHERE term GLOB '*.';
                CREATE VIEW IF NOT EXISTS topic_search_terms AS
                    SELECT workspace,topic,term,quote_id FROM topic_terms
                    UNION ALL SELECT workspace,topic,rtrim(term,'.') AS term,quote_id
                        FROM topic_terms WHERE term GLOB '*.' AND length(rtrim(term,'.')) >= 2;
            """)
            # Older stores held one receipt and one optional demand record per topic.
            # Check inside a write transaction so concurrent openers migrate only once.
            with db:
                db.execute("BEGIN IMMEDIATE")
                if "finish_reason" not in {row["name"] for row in db.execute("PRAGMA table_info(topic_events)")}:
                    db.execute("ALTER TABLE topic_events ADD COLUMN finish_reason TEXT")
                if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='topic_cache_profiles'").fetchone():
                    db.execute("""CREATE TABLE topic_cache_profiles (
                        workspace TEXT NOT NULL, topic TEXT NOT NULL, signature TEXT NOT NULL,
                        sent_at REAL NOT NULL, prefix_blocks INTEGER NOT NULL,
                        missed_tokens INTEGER NOT NULL, tail_floor INTEGER NOT NULL,
                        PRIMARY KEY(workspace,topic,signature))""")
                    db.execute("""INSERT INTO topic_cache_profiles
                        SELECT c.workspace,c.topic,c.signature,c.sent_at,c.prefix_blocks,
                               coalesce(d.missed_tokens,0),coalesce(d.tail_floor,0)
                        FROM topic_provider_cache c LEFT JOIN topic_prefix_runs d
                        USING(workspace,topic,signature,sent_at)""")

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        return db

    @contextmanager
    def _session(self, write=False):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    def _state(self, db, workspace):
        if self.agent_id is None:
            row = db.execute("SELECT * FROM topic_workspaces WHERE workspace=?", (workspace,)).fetchone()
        else:
            row = db.execute("SELECT * FROM topic_agent_cursors WHERE workspace=? AND agent=?",
                             (workspace, self.agent_id)).fetchone()
        if row is None:
            return 0, [], None
        return (
            row["revision"],
            json.loads(row["trail"]),
            json.loads(row["pending"]) if row["pending"] else None,
        )

    def _save_state(self, db, workspace, trail, pending=None):
        values = (json.dumps(trail, ensure_ascii=False), json.dumps(pending, ensure_ascii=False) if pending else None)
        if self.agent_id is not None:
            db.execute("""INSERT INTO topic_agent_cursors(workspace,agent,revision,trail,pending) VALUES(?,?,1,?,?)
                          ON CONFLICT(workspace,agent) DO UPDATE SET revision=revision+1,
                          trail=excluded.trail, pending=excluded.pending""", (workspace, self.agent_id, *values))
            return
        db.execute(
            """INSERT INTO topic_workspaces(workspace,revision,trail,pending) VALUES(?,1,?,?)
            ON CONFLICT(workspace) DO UPDATE SET revision=revision+1, trail=excluded.trail, pending=excluded.pending""",
            (workspace, *values),
        )

    @staticmethod
    def _ensure_branch(db, workspace, topic):
        db.execute("INSERT OR IGNORE INTO topic_branches(workspace,topic) VALUES(?,?)", (workspace, topic))

    def _branches(self, db, workspace, topic=None):
        if self.agent_id is not None:
            query = """SELECT b.topic,b.revision,coalesce(m.position,'') AS position,coalesce(m.source,'') AS source
                       FROM topic_branches b LEFT JOIN topic_agent_bookmarks m
                       ON (m.workspace,m.topic)=(b.workspace,b.topic) AND m.agent=? WHERE b.workspace=?"""
            args = (self.agent_id, workspace)
        else:
            query = "SELECT b.topic,b.revision,b.position,b.source FROM topic_branches b WHERE b.workspace=?"
            args = (workspace,)
        if topic is not None:
            return db.execute(query + " AND b.topic=?", (*args, topic))
        return db.execute(query + " ORDER BY b.topic", args)

    def _metadata(self, db, workspace, topic):
        row = self._branches(db, workspace, topic).fetchone()
        return dict(row) if row else {"topic": topic, "revision": 0, "position": "", "source": ""}

    def _listing(self, db, workspace):
        revision, trail, pending = self._state(db, workspace)
        rows = self._branches(db, workspace)
        breadcrumb = self._snapshot(db, workspace, trail[-1], False)["breadcrumb"] if trail else [workspace]
        return {
            "current": trail[-1] if trail else None,
            "breadcrumb": breadcrumb,
            "topics": [dict(row) for row in rows],
            "workspace_revision": revision,
            "pending": pending,
        }

    def list_topics(self, workspace_id):
        workspace = _identifier(workspace_id, "workspace_id")
        with self._session() as db:
            return self._listing(db, workspace)

    def _bookmark(self, db, workspace, topic, position, source):
        if position is None and source is None:
            return
        if self.agent_id is None:
            db.execute("""UPDATE topic_branches SET position=coalesce(?,position),source=coalesce(?,source)
                          WHERE workspace=? AND topic=?""", (position,source,workspace,topic))
        else:
            db.execute("""INSERT INTO topic_agent_bookmarks(workspace,agent,topic,position,source)
                          VALUES(?,?,?,coalesce(?,''),coalesce(?,'')) ON CONFLICT(workspace,agent,topic)
                          DO UPDATE SET position=coalesce(?,position),source=coalesce(?,source)""",
                       (workspace,self.agent_id,topic,position,source,position,source))

    def open_topic(self, workspace_id, topic, *, position=None, source=None):
        workspace = _identifier(workspace_id, "workspace_id")
        topic = _identifier(topic, "topic")
        with self._session(write=True) as db:
            self._ensure_branch(db, workspace, topic)
            _, trail, _ = self._state(db, workspace)
            if not trail or trail[-1] != topic:
                trail.append(topic)
            self._bookmark(db, workspace, topic, position, source)
            self._save_state(db, workspace, trail)
            return self._listing(db, workspace)

    def back(self, workspace_id):
        workspace = _identifier(workspace_id, "workspace_id")
        with self._session(write=True) as db:
            _, trail, pending = self._state(db, workspace)
            if len(trail) > 1:
                trail.pop()
                self._save_state(db, workspace, trail)
            elif pending:
                self._save_state(db, workspace, trail)
            return self._listing(db, workspace)

    def bootstrap(self, workspace_id, topic, messages):
        """Import only the preceding turns of a previously unseen workspace."""
        workspace = _identifier(workspace_id, "workspace_id")
        topic = _identifier(topic, "topic")
        with self._session(write=True) as db:
            if (
                self._state(db, workspace)[0]
                or db.execute(
                    "SELECT 1 FROM topic_branches WHERE workspace=? LIMIT 1", (workspace,)
                ).fetchone()
            ):
                return False
            self._ensure_branch(db, workspace, topic)
            self._save_state(db, workspace, [topic])
            revision = 0
            for msg in messages:
                role = msg["role"]
                if role not in ("user", "assistant") or not isinstance(msg["content"], str):
                    raise ValueError("bootstrap accepts user/assistant text messages")
                revision += 1
                db.execute(
                    """INSERT INTO topic_events(workspace,topic,revision,kind,user,assistant)
                    VALUES (?,?,?,?,?,?)""",
                    (
                        workspace,
                        topic,
                        revision,
                        role,
                        msg["content"] if role == "user" else "",
                        msg["content"] if role == "assistant" else None,
                    ),
                )
            db.execute(
                "UPDATE topic_branches SET revision=? WHERE workspace=? AND topic=?",
                (revision, workspace, topic),
            )
            self._index_pending(db, workspace, topic)
            return True

    def _index_pending(self, db, workspace, topic):
        # A branch created by an earlier version has events but no message index.
        boundary = db.execute(
            """SELECT message_id,revision FROM topic_message_refs
                    WHERE workspace=? AND topic=? ORDER BY message_id DESC LIMIT 1""",
            (workspace, topic),
        ).fetchone()
        ordinal, revision = tuple(boundary) if boundary else (0, 0)
        rows = db.execute(
            """SELECT revision,kind,user,assistant,wire_content FROM topic_events
                        WHERE workspace=? AND topic=? AND revision>? ORDER BY revision""",
            (workspace, topic, revision),
        )
        for row in rows:
            parts = []
            if row["kind"] != "assistant":
                original = (
                    row["wire_content"] if row["kind"] == "note" and row["wire_content"] else row["user"]
                )
                parts.append(("user", original))
            if row["kind"] in ("turn", "assistant"):
                parts.append(("assistant", row["assistant"]))
            for role, content in parts:
                ordinal += 1
                db.execute(
                    "INSERT INTO topic_message_refs VALUES(?,?,?,?,?)",
                    (workspace, topic, ordinal, row["revision"], role),
                )
                seen = set()
                # Chunk contiguous input before extraction so even multiline quotes are
                # literal substrings of the original message.
                for offset in range(0, len(content), 512):
                    for quote in self.extractor.extract(content[offset : offset + 512]):
                        if quote in seen:
                            continue
                        seen.add(quote)
                        self._index_quote(db, workspace, topic, ordinal, quote)
        self._cover_sources(db, workspace, topic)

    @staticmethod
    def _index_quote(db, workspace, topic, message_id, quote):
        quote_id = db.execute(
            "INSERT INTO topic_quotes(workspace,topic,message_id,quote) VALUES(?,?,?,?)",
            (workspace, topic, message_id, quote),
        ).lastrowid
        db.executemany(
            "INSERT INTO topic_terms VALUES(?,?,?,?)",
            ((workspace, topic, term, quote_id) for term in TextProcessor.query_terms(quote)),
        )

    @staticmethod
    def _covered_source_revision(db, workspace, topic):
        row = db.execute(
            "SELECT revision FROM topic_source_coverage WHERE workspace=? AND topic=?", (workspace, topic)
        ).fetchone()
        return row[0] if row else 0

    def _cover_sources(self, db, workspace, topic):
        # Keep the usual key sentences, then cover the rest of each attached source.
        # An old archive is backfilled once, in the same transaction as its watermark.
        covered = self._covered_source_revision(db, workspace, topic)
        rows = db.execute(
            """SELECT e.revision,e.user,r.message_id FROM topic_events e
            JOIN topic_message_refs r ON r.workspace=e.workspace AND r.topic=e.topic
              AND r.revision=e.revision AND r.role='user'
            WHERE e.workspace=? AND e.topic=? AND e.kind='source' AND e.revision>? ORDER BY e.revision""",
            (workspace, topic, covered),
        )
        last = covered
        for last, content, ordinal in rows:
            seen = {
                r[0]
                for r in db.execute(
                    "SELECT quote FROM topic_quotes WHERE workspace=? AND topic=? AND message_id=?",
                    (workspace, topic, ordinal),
                )
            }
            for sentence in TextProcessor.split_sentences(content):
                # Keep exact substrings, including identifiers crossing a normal
                # window boundary inside an unpunctuated passage.
                for offset in range(0, len(sentence), 192):
                    quote = sentence[offset : offset + 256]
                    if quote not in seen:
                        seen.add(quote)
                        self._index_quote(db, workspace, topic, ordinal, quote)
                    if offset + 256 >= len(sentence):
                        break
        if last > covered:
            db.execute(
                """INSERT INTO topic_source_coverage VALUES(?,?,?)
                ON CONFLICT(workspace,topic) DO UPDATE SET revision=excluded.revision""",
                (workspace, topic, last),
            )

    @contextmanager
    def _indexed_session(self, workspace, topic):
        # On warm reads only touch the two small indexed boundaries. Avoid taking
        # a writer lock or loading unrelated source text to perform a lookup.
        with self._session() as db:
            revision = self._metadata(db, workspace, topic)["revision"]
            row = db.execute(
                """SELECT revision FROM topic_message_refs WHERE workspace=? AND topic=?
                              ORDER BY message_id DESC LIMIT 1""",
                (workspace, topic),
            ).fetchone()
            latest_source = (
                db.execute(
                    """SELECT max(revision) FROM topic_events
                WHERE workspace=? AND topic=? AND kind='source'""",
                    (workspace, topic),
                ).fetchone()[0]
                or 0
            )
            if (row[0] if row else 0) == revision and self._covered_source_revision(
                db, workspace, topic
            ) == latest_source:
                yield db
                return
        with self._session(write=True) as db:
            self._index_pending(db, workspace, topic)
            yield db

    def search(self, workspace_id, topic, query, limit=5):
        workspace = _identifier(workspace_id, "workspace_id")
        topic = _identifier(topic, "topic")
        if not isinstance(query, str) or type(limit) is not int or not 1 <= limit <= 50:
            raise ValueError("expected query text and a limit between 1 and 50")
        terms = sorted(TextProcessor.query_terms(query))[:128]
        if not terms:
            return []
        placeholders = ",".join("?" for _ in terms)
        with self._indexed_session(workspace, topic) as db:
            rows = db.execute(
                f"""WITH matches AS (
                SELECT quote_id,count(DISTINCT term) AS hits FROM topic_search_terms WHERE workspace=? AND topic=?
                AND term IN ({placeholders}) GROUP BY quote_id), ranked AS (
                SELECT q.message_id,q.quote,m.hits,row_number() OVER(
                    PARTITION BY q.message_id ORDER BY m.hits DESC,q.id ASC) AS choice
                FROM matches m JOIN topic_quotes q ON q.id=m.quote_id)
                SELECT k.message_id,k.quote,k.hits,r.role,r.revision,e.kind,e.source,b.revision AS topic_revision
                FROM ranked k JOIN topic_message_refs r ON r.workspace=? AND r.topic=? AND r.message_id=k.message_id
                JOIN topic_events e ON e.workspace=r.workspace AND e.topic=r.topic AND e.revision=r.revision
                JOIN topic_branches b ON b.workspace=r.workspace AND b.topic=r.topic
                WHERE choice=1 ORDER BY hits DESC,k.message_id DESC LIMIT ?""",
                (workspace, topic, *terms, workspace, topic, limit),
            )
            return [dict(row) for row in rows]

    def matching_messages(self, workspace_id, topic, terms, *, include_sources=False):
        """Find query terms co-occurring in a user message, including across its quotes."""
        workspace = _identifier(workspace_id, "workspace_id")
        topic = _identifier(topic, "topic")
        terms = sorted(set(terms))
        if not terms:
            return []
        placeholders = ",".join("?" for _ in terms)
        with self._indexed_session(workspace, topic) as db:
            rows = db.execute(
                f"""WITH words AS (
                    SELECT DISTINCT q.message_id,t.term FROM topic_search_terms t
                    JOIN topic_quotes q ON q.id=t.quote_id
                    JOIN topic_message_refs r ON (r.workspace,r.topic,r.message_id)=(q.workspace,q.topic,q.message_id)
                    WHERE t.workspace=? AND t.topic=? AND t.term IN ({placeholders}) AND r.role='user'
                    ORDER BY q.message_id,t.term
                ), evidence AS (
                    SELECT message_id,group_concat(term,' ') AS terms FROM words GROUP BY message_id
                ), ranked AS (
                    SELECT a.message_id,a.terms,r.revision,e.source,
                        row_number() OVER (PARTITION BY a.terms,CASE WHEN ? THEN e.source END
                                           ORDER BY a.message_id DESC) AS n
                    FROM evidence a JOIN topic_message_refs r ON r.workspace=? AND r.topic=? AND r.message_id=a.message_id
                    JOIN topic_events e ON (e.workspace,e.topic,e.revision)=(r.workspace,r.topic,r.revision)
                )
                SELECT message_id,revision,terms,source FROM ranked WHERE n<=5""",
                (workspace, topic, *terms, include_sources, workspace, topic),
            )
            if include_sources:
                return [(r["message_id"], r["revision"], frozenset(r["terms"].split()), r["source"]) for r in rows]
            return [(row["message_id"], row["revision"], frozenset(row["terms"].split())) for row in rows]

    def is_current_note(self, workspace_id, topic, source, revision):
        """Check an optional history anchor without fetching text or moving any cursor."""
        if (type(revision) is not int or not 0 < revision < 2**63
                or not isinstance(source, str) or not source.strip()):
            return False
        try:
            workspace = _identifier(workspace_id, "workspace_id")
            topic = _identifier(topic, "topic")
            # This is only an optimization. Under contention, skip the optional
            # opening exchange rather than delaying the new model request.
            uri = self.path.absolute().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=0.025)) as db:
                row = db.execute(
                    """SELECT revision FROM topic_events WHERE workspace=? AND topic=?
                        AND source=? AND kind='note' AND revision>=?
                        ORDER BY revision DESC LIMIT 1""",
                    (workspace, topic, source, revision),
                ).fetchone()
            return row == (revision,)
        except (sqlite3.Error, OSError, ValueError, TypeError):
            return False

    def source_message(self, workspace_id, topic, message_id, *, latest_note=False, earliest_note=False):
        workspace = _identifier(workspace_id, "workspace_id")
        topic = _identifier(topic, "topic")
        if type(message_id) is not int or message_id < 1:
            raise ValueError("message_id must be a positive integer")
        if latest_note and earliest_note:
            raise ValueError("choose one note version")
        with self._indexed_session(workspace, topic) as db:
            if latest_note or earliest_note:
                # A clue may exist only in an intermediate edit. Follow the named
                # note, never the most recent unrelated event on the same topic.
                direction = "ASC" if earliest_note else "DESC"
                selected = db.execute(
                    f"""SELECT target.message_id FROM topic_message_refs matched
                    JOIN topic_events original USING(workspace, topic, revision)
                    JOIN topic_events edit ON edit.workspace=original.workspace AND edit.topic=original.topic
                        AND edit.source=original.source AND edit.kind='note'
                    JOIN topic_message_refs target ON target.workspace=edit.workspace AND target.topic=edit.topic
                        AND target.revision=edit.revision AND target.role='user'
                    WHERE matched.workspace=? AND matched.topic=? AND matched.message_id=?
                        AND original.kind='note' AND original.source<>''
                    ORDER BY edit.revision {direction} LIMIT 1""", (workspace, topic, message_id),
                ).fetchone()
                if selected:
                    message_id = selected["message_id"]
            row = db.execute(
                """SELECT r.message_id,r.role,r.revision,e.kind,e.source,b.revision AS topic_revision,
                CASE WHEN r.role='assistant' THEN e.assistant WHEN e.kind='note' THEN coalesce(e.wire_content,e.user)
                ELSE e.user END AS content FROM topic_message_refs r JOIN topic_events e
                ON e.workspace=r.workspace AND e.topic=r.topic AND e.revision=r.revision
                JOIN topic_branches b ON b.workspace=r.workspace AND b.topic=r.topic
                WHERE r.workspace=? AND r.topic=? AND r.message_id=?""",
                (workspace, topic, message_id),
            ).fetchone()
            if row is None:
                raise KeyError("message not found in topic")
            return dict(row)

    def snapshot(self, workspace_id, topic, *, include_events=False, include_hot_prefix=False, include_cache_profiles=False):
        workspace = _identifier(workspace_id, "workspace_id")
        topic = _identifier(topic, "topic")
        with self._session() as db:
            snapshot = self._snapshot(db, workspace, topic, include_events=include_events)
            if include_cache_profiles:
                rows = db.execute("""SELECT signature,sent_at,prefix_blocks,missed_tokens,tail_floor
                                     FROM topic_cache_profiles WHERE workspace=? AND topic=?""", (workspace, topic))
                snapshot["provider_cache_profiles"] = {row["signature"]: dict(row) for row in rows}
            if include_hot_prefix:
                row = db.execute("SELECT state FROM topic_hot_prefix WHERE workspace=? AND topic=?",
                                 (workspace,topic)).fetchone()
                snapshot["hot_prefix"] = json.loads(row[0]) if row else None
            return snapshot

    def _snapshot(self, db, workspace, topic, include_messages=True, *, include_events=False, through_revision=None):
        meta = self._metadata(db, workspace, topic)
        historical = through_revision is not None and through_revision < meta["revision"]
        if historical:
            # A retried write acknowledges its own immutable event. Expose the
            # newer head separately without mixing its messages into that receipt.
            meta["head_revision"] = meta["revision"]
            meta["revision"] = through_revision
        if through_revision is not None:
            # Bookmarks can move independently of events. Only the source on
            # the acknowledged event is recoverable from a historical store.
            origin = db.execute(
                "SELECT source FROM topic_events WHERE workspace=? AND topic=? AND revision=?",
                (workspace, topic, through_revision),
            ).fetchone()
            meta["source"] = origin["source"] or ""
            meta["position"] = ""
        meta["breadcrumb"] = [workspace, topic] + ([meta["position"]] if meta["position"] else [])
        if not include_messages:
            return meta
        last_request = db.execute(
            """SELECT signature,sent_at,prefix_blocks,missed_tokens,tail_floor FROM topic_cache_profiles
               WHERE workspace=? AND topic=? ORDER BY rowid DESC LIMIT 1""",
            (workspace, topic),
        ).fetchone()
        meta["provider_cache"] = dict(last_request) if last_request and not historical else None
        messages = []
        rows = db.execute(
            """SELECT kind,user,assistant,wire_content FROM topic_events WHERE workspace=? AND topic=? AND revision<=?
                    ORDER BY revision""",
            (workspace, topic, meta["revision"]),
        )
        if include_events:
            meta["events"] = []
        for row in rows:
            if include_events:
                meta["events"].append({k: row[k] for k in ("kind", "user", "assistant")})
            if row["kind"] == "assistant":
                messages.append({"role": "assistant", "content": row["assistant"]})
                continue
            message = {"role": "user", "content": row["user"]}
            if row["wire_content"] is not None:
                message["wire_content"] = row["wire_content"]
            if row["kind"] == "note" and row["wire_content"]:
                message["content"] = row["wire_content"]
            messages.append(message)
            if row["kind"] == "turn":
                messages.append({"role": "assistant", "content": row["assistant"]})
        meta["messages"] = messages
        return meta

    def has_active_prefix_peer(self, workspace, topic, signature, since, now):
        """Check recent completed model turns before purchasing another cold opening."""
        with self._session() as db:
            return (
                db.execute(
                    """SELECT 1 FROM (
                       SELECT topic FROM topic_events WHERE workspace=? AND kind='turn'
                       ORDER BY rowid DESC LIMIT 4
                   ) recent JOIN topic_cache_profiles r ON r.workspace=? AND r.topic=recent.topic
                   WHERE r.topic<>? AND r.signature=? AND r.sent_at>? AND r.sent_at<=?
                   AND r.tail_floor>0 AND r.prefix_blocks>0 LIMIT 1""",
                    (workspace, workspace, topic, signature, since, now),
                ).fetchone()
                is not None
            )

    def _topics_with_anchor(self, db, workspace, candidates, anchor):
        terms = TextProcessor.query_terms(anchor)
        if not terms:
            return []
        # The postings narrow the search; the entire clue must occur in one quote.
        term = max(terms, key=lambda item: (len(item), item))
        pattern = re.escape(anchor)
        if anchor[0].isascii() and anchor[0].isalnum():
            pattern = r"(?<![a-z0-9_-])" + pattern
        if anchor[-1].isascii() and anchor[-1].isalnum():
            pattern += r"(?![a-z0-9_-])"
        matches = re.compile(pattern, re.I)
        selected = []
        for topic in candidates:
            self._index_pending(db, workspace, topic)
            rows = db.execute(
                """SELECT q.quote FROM topic_search_terms t JOIN topic_quotes q ON q.id=t.quote_id
                WHERE t.workspace=? AND t.topic=? AND t.term=? AND instr(lower(q.quote),lower(?))>0""",
                (workspace, topic, term, anchor),
            )
            if any(matches.search(row[0]) for row in rows):
                selected.append(topic)
        return selected

    def route(self, workspace_id, text, *, topic=None, request_id=None, fingerprint=None, allow_reading=True,
              hot_prefix=False):
        workspace = _identifier(workspace_id, "workspace_id")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be nonempty")
        raw_text = text
        anchor, observed = "", None
        locate = hot_prefix or os.getenv("HR_LOCATED_CHAPTER_PREFIX") == "1"
        if locate and allow_reading and topic is None:
            from .implicit_followup import _CLUE
            from . import scene_evidence

            clue = _CLUE.search(text) if hot_prefix or scene_evidence.mode() else None
            if clue:
                question = scene_evidence.factual_question(text[clue.end():])
                with self._session() as read:
                    cursor_revision, _, pending_read = self._state(read, workspace)
                    observed = (cursor_revision, self._content_revision(read, workspace))
                    documents = scene_evidence.source_documents(read, workspace)
                    bookmark = (scene_evidence.question_bookmark(read, workspace, question, agent_id=self.agent_id)
                                if scene_evidence.resume_enabled() else None)
                options = {}
                if pending_read and pending_read.get("reading") and scene_evidence.pending_evidence_enabled():
                    options["pending_question"] = pending_read["question"]
                anchor = scene_evidence.paraphrase_anchor(clue[1].strip(), documents, question, bookmark=bookmark, **options)
        with self._session(write=True) as db:
            if request_id is not None:
                previous = self._replay(db, workspace, request_id, text, fingerprint)
                if previous:
                    if previous.get("status") == "clarify":
                        return previous["route"]
                    return {"status": "replay", **previous}
            version, trail, pending = self._state(db, workspace)
            if pending and not pending["candidates"]:
                self._save_state(db, workspace, trail)
                version += 1
                pending = None
            branches = self._listing(db, workspace)["topics"]
            names = [b["topic"] for b in branches]
            current = trail[-1] if trail else None
            text = text.strip()
            hits = _mentions(text, names)
            reference = _PAST_REFERENCE.match(text)
            aside = re.search(r"顺(?:口|便|带)(?:说|提|补|记)|旁线(?:补记|更正)|先记(?:下|一下)", text)
            correction = re.search(r"更正|改(?:为|成|到)|补记|更新|记(?:下|一下)|登记", text)
            explicit_open = bool(_NEW.match(text))
            other_named = any(name != current for name in hits)
            is_note = bool(
                not explicit_open
                and (_NOTE.search(text) or (current and other_named and aside and correction))
            )
            if is_note:
                # A trailing "继续代码" describes the existing focus, not a second
                # destination for the note.
                note_part = re.split(r"[，,。；;]\s*(?:我们)?(?:还是)?继续", text, maxsplit=1)[0]
                hits = _mentions(note_part, names)
            status = "ready"
            question = text
            candidates = []
            back_requested = False
            implicit = None
            if allow_reading and topic is None and not is_note and (locate or os.getenv("HR_IMPLICIT_FOLLOWUPS") == "1"):
                from .implicit_followup import resolve

                if anchor and observed != (version, self._content_revision(db, workspace)):
                    # The embedding call ran outside this transaction. Another Agent can
                    # add a competing source without moving the requesting Agent's cursor.
                    anchor = ""
                implicit = resolve(db, workspace, text, names, current, pending, locate=locate,
                                   semantic_anchor=anchor, agent_id=self.agent_id)
            if implicit:
                chosen = implicit["chosen"]
                question = implicit.get("question", text)
                candidates = implicit.get("pending", {}).get("candidates", [])
            elif topic is not None:
                chosen = _identifier(topic, "topic")
                if pending and chosen in pending["candidates"] and _SELECT.match(text):
                    question = pending["question"] + "\n用户补充：" + text
                    is_note = pending.get("note", False)
            elif _BACK.fullmatch(text) and len(trail) > 1:
                chosen = trail[-2]
                back_requested = True
            elif is_note:
                chosen = hits[0] if len(hits) == 1 else None
                if not chosen:
                    candidates = hits or names
            elif intro := _NEW.match(text):
                chosen = intro[1].strip().strip("《》「」“”")
            elif pending and len(hits) == 1 and hits[0] in pending["candidates"]:
                chosen = hits[0]
                question = pending["question"] + "\n用户补充：" + text
                is_note = pending.get("note", False)
            elif _HERE.search(text) and current:
                chosen = current
            elif len(hits) == 1 and (
                _SELECT.match(text)
                or _RESUME.search(text)
                or (reference and text[reference.end() :].startswith(hits[0]))
                or text.rstrip("。！？?") == hits[0]
                or text.startswith(hits[0])
                or not current
            ):
                chosen = hits[0]
            elif len(hits) > 1 and (not current or reference or _RESUME.search(text) or _SELECT.match(text)):
                chosen = None
                candidates = hits
            elif reference or _RESUME.search(text) or pending:
                pool = pending["candidates"] if pending and pending["candidates"] else names
                clues = [
                    b["topic"]
                    for b in branches
                    if b["topic"] in pool
                    and any(
                        len(piece) >= 2 and piece.casefold() in text.casefold()
                        for piece in re.split(r"\s*(?:/|›|>|、|，|：|:|；)\s*", b["position"])
                        if piece
                    )
                ]
                candidates = clues or list(pool)
                anchored = []
                if (reference or pending) and len(clues) != 1:
                    anchor = _evidence_anchor(text, reference)
                    if anchor:
                        anchored = self._topics_with_anchor(db, workspace, candidates, anchor)
                    if anchored:
                        candidates = anchored
                confirmed = bool(clues or anchored or not (reference or pending))
                chosen = candidates[0] if confirmed and len(candidates) == 1 else None
                if pending and chosen:
                    question = pending["question"] + "\n用户补充：" + text
                    is_note = pending.get("note", False)
            else:
                chosen = current or "默认话题"

            if chosen is None:
                status = "clarify"
                updated = {
                    "question": pending["question"] if pending else text,
                    "candidates": candidates,
                    "note": pending.get("note", False) if pending else is_note,
                }
                if implicit:
                    updated = implicit["pending"]
                if not candidates:
                    updated = None
                if updated != pending:
                    self._save_state(db, workspace, trail, updated)
                    version += 1
            elif is_note:
                status = "note"
            reply = {
                "status": status,
                "topic": chosen,
                "question": question,
                "candidates": candidates,
                "workspace_revision": version,
                "current": current,
                "back_requested": back_requested,
            }
            if implicit and chosen:
                implicit["branch_revision"] = self._metadata(db, workspace, chosen)["revision"]
                reply["reading"] = implicit
            if status == "clarify":
                label = "、".join(candidates)
                reply["clarification"] = (
                    f"你是指哪个话题（{label}）？" if label else "这个工作区还没有话题。你想先聊什么？"
                )
                if implicit:
                    reply["clarification"] = implicit["clarification"]
                if request_id is not None:
                    values = (request_id, raw_text, fingerprint, json.dumps(reply, ensure_ascii=False))
                    if self.agent_id is None:
                        db.execute("INSERT INTO topic_clarifications VALUES(?,?,?,?,?)", (workspace, *values))
                    else:
                        db.execute("INSERT INTO topic_agent_clarifications VALUES(?,?,?,?,?,?)",
                                   (workspace, self.agent_id, *values))
            return reply

    @staticmethod
    def _content_revision(db, workspace):
        # Branch revisions only grow. Counting the branches' heads avoids walking their transcripts.
        return db.execute("SELECT coalesce(sum(revision),0) FROM topic_branches WHERE workspace=?",
                          (workspace,)).fetchone()[0]

    def _replay(self, db, workspace, request_id, user, fingerprint, *, shared=False, kind=None, note_input=None):
        if request_id is None:
            return None
        if self.agent_id is None or shared:
            row = db.execute("""SELECT topic,revision,kind,user,assistant,fingerprint,source,finish_reason,
                                       CASE WHEN kind='note' THEN wire_content END AS note_text FROM topic_events
                                WHERE workspace=? AND request_id=?""", (workspace, request_id)).fetchone()
        else:
            row = db.execute("""SELECT e.topic,e.revision,e.kind,e.user,e.assistant,e.fingerprint,e.source,e.finish_reason,
                                       CASE WHEN e.kind='note' THEN e.wire_content END AS note_text
                                FROM topic_agent_events a JOIN topic_events e USING(workspace,topic,revision)
                                WHERE a.workspace=? AND a.agent=? AND a.request_id=?""",
                             (workspace, self.agent_id, request_id)).fetchone()
        if row is None:
            if self.agent_id is None or shared:
                clarify = db.execute("""SELECT user,fingerprint,reply FROM topic_clarifications
                                        WHERE workspace=? AND request_id=?""", (workspace, request_id)).fetchone()
            else:
                clarify = db.execute("""SELECT user,fingerprint,reply FROM topic_agent_clarifications
                                        WHERE workspace=? AND agent=? AND request_id=?""",
                                     (workspace, self.agent_id, request_id)).fetchone()
            if clarify is None:
                return None
            if clarify["user"] != user or clarify["fingerprint"] != fingerprint:
                raise TopicConflict("request_id already used with different input")
            result = json.loads(clarify["reply"])
            return {
                "status": "clarify",
                "topic": None,
                "assistant": result["clarification"],
                "revision": result["workspace_revision"],
                "candidates": result["candidates"],
                "route": result,
            }
        if kind is not None and row["kind"] != kind:
            raise TopicConflict("request_id already used for another operation")
        if kind == "note" and (row["source"], row["note_text"]) != note_input:
            raise TopicConflict("request_id already used with different note input")
        if row["user"] != user or row["fingerprint"] != fingerprint:
            raise TopicConflict("request_id already used with different input")
        result = {"topic": row["topic"], "assistant": row["assistant"], "revision": row["revision"]}
        if row["finish_reason"] is not None:
            result["finish_reason"] = row["finish_reason"]
        return result

    def replay(self, workspace_id, request_id, user, *, fingerprint=None):
        workspace = _identifier(workspace_id, "workspace_id")
        with self._session() as db:
            return self._replay(db, workspace, request_id, user, fingerprint)

    def append_turn(
        self,
        workspace_id,
        topic,
        user,
        assistant,
        *,
        expected_revision,
        activate=True,
        position=None,
        source=None,
        wire_content=None,
        expected_workspace_revision=None,
        request_id=None,
        fingerprint=None,
        include_messages=True,
        provider_cache=None,
        reading_focus=None,
        hot_prefix=None,
        finish_reason=None,
    ):
        workspace = _identifier(workspace_id, "workspace_id")
        topic = _identifier(topic, "topic")
        return self._append(
            workspace,
            topic,
            "turn",
            user,
            assistant,
            expected_revision,
            activate,
            position if position is not None else _position(user),
            source,
            wire_content,
            expected_workspace_revision,
            request_id,
            fingerprint,
            include_messages,
            provider_cache,
            reading_focus,
            hot_prefix,
            finish_reason,
        )

    def add_note(
        self,
        workspace_id,
        topic,
        text,
        *,
        source=None,
        expected_workspace_revision=None,
        request_id=None,
        fingerprint=None,
        include_messages=True,
        acknowledgement=None,
        wire_content=None,
    ):
        workspace = _identifier(workspace_id, "workspace_id")
        topic = _identifier(topic, "topic")
        return self._append(
            workspace,
            topic,
            "note",
            text,
            acknowledgement or f"已记入「{topic}」，当前话题未切换。",
            None,
            False,
            None,
            source,
            wire_content,
            expected_workspace_revision,
            request_id,
            fingerprint,
            include_messages,
        )

    def attach_source(self, workspace_id, topic, text, *, source, request_id=None):
        """Attach an immutable reference without selecting or advancing its topic."""
        workspace = _identifier(workspace_id, "workspace_id")
        topic = _identifier(topic, "topic")
        if not isinstance(text, str) or not text.strip() or not isinstance(source, str) or not source.strip():
            raise ValueError("source and text must be nonempty")
        return self._append(
            workspace,
            topic,
            "source",
            text,
            None,
            None,
            False,
            None,
            source,
            "引用资料（来源：" + source + "）\n" + text,
            None,
            request_id,
            "source:" + source,
            False,
        )

    def _append(
        self,
        workspace,
        topic,
        kind,
        user,
        assistant,
        expected_revision,
        activate,
        position,
        source,
        wire_content,
        expected_workspace_revision,
        request_id,
        fingerprint,
        include_messages,
        provider_cache=None,
        reading_focus=None,
        hot_prefix=None,
        finish_reason=None,
    ):
        with self._session(write=True) as db:
            # An immutable L1 attachment belongs to the shared branch. Agent-local
            # retry keys only apply to personal questions, clarifications and notes.
            stored_wire = wire_content if wire_content != user else None
            replay = self._replay(
                db, workspace, request_id, user, fingerprint, shared=kind == "source",
                kind=kind, note_input=(source, stored_wire),
            )
            if replay:
                if replay["topic"] != topic:
                    raise TopicConflict("request_id already used for another topic")
                return self._snapshot(db, workspace, topic, include_messages, through_revision=replay["revision"])
            if kind == "source" and request_id is None:
                existing = db.execute(
                    """SELECT revision FROM topic_events WHERE workspace=? AND topic=? AND kind='source'
                       AND source=? AND user=? ORDER BY revision LIMIT 1""", (workspace, topic, source, user)
                ).fetchone()
                if existing:
                    return self._snapshot(db, workspace, topic, include_messages, through_revision=existing["revision"])
            version, trail, pending = self._state(db, workspace)
            if expected_workspace_revision is not None and expected_workspace_revision != version:
                raise TopicConflict("workspace navigation changed; retry against the current workspace")
            self._ensure_branch(db, workspace, topic)
            old = self._metadata(db, workspace, topic)
            if expected_revision is not None and old["revision"] != expected_revision:
                raise TopicConflict("topic changed; retry against the current revision")
            rev = old["revision"] + 1
            db.execute(
                """INSERT INTO topic_events(workspace,topic,revision,kind,user,assistant,wire_content,source,request_id,fingerprint,finish_reason)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    workspace,
                    topic,
                    rev,
                    kind,
                    user,
                    assistant,
                    stored_wire,
                    source,
                    request_id if self.agent_id is None or kind == "source" else None,
                    fingerprint,
                    finish_reason,
                ),
            )
            if self.agent_id is not None and kind != "source":
                db.execute("INSERT INTO topic_agent_events VALUES(?,?,?,?,?)",
                           (workspace, topic, rev, self.agent_id, request_id))
            db.execute(
                "UPDATE topic_branches SET revision=? WHERE workspace=? AND topic=?", (rev, workspace, topic)
            )
            self._bookmark(db, workspace, topic, position, None if kind == "source" else source)
            if hot_prefix is not None:
                db.execute("""INSERT INTO topic_hot_prefix VALUES(?,?,?) ON CONFLICT(workspace,topic)
                              DO UPDATE SET state=excluded.state""",
                           (workspace,topic,json.dumps(hot_prefix,ensure_ascii=False)))
            if self.agent_id is not None and kind == "turn":
                if reading_focus:
                    db.execute("""INSERT INTO topic_agent_bookmarks
                                    (workspace,agent,topic,focus_revision,source_revision,scene,edition)
                                  VALUES(?,?,?,?,?,?,?) ON CONFLICT(workspace,agent,topic) DO UPDATE SET
                                  focus_revision=excluded.focus_revision,source_revision=excluded.source_revision,
                                  scene=excluded.scene,edition=excluded.edition""",
                               (workspace,self.agent_id,topic,rev,reading_focus["source_revision"],
                                reading_focus["scene"],reading_focus["edition"]))
                else:
                    db.execute("""UPDATE topic_agent_bookmarks SET focus_revision=NULL,source_revision=NULL,
                                  scene=NULL,edition=NULL WHERE workspace=? AND agent=? AND topic=?""",
                               (workspace, self.agent_id, topic))
            elif reading_focus is not None:
                db.execute(
                    """INSERT INTO topic_reading_focus VALUES(?,?,?,?,?,?)
                       ON CONFLICT(workspace,topic) DO UPDATE SET revision=excluded.revision,
                       source_revision=excluded.source_revision,scene=excluded.scene,edition=excluded.edition""",
                    (
                        workspace,
                        topic,
                        rev,
                        reading_focus["source_revision"],
                        reading_focus["scene"],
                        reading_focus["edition"],
                    ),
                )
            if provider_cache is not None:
                signature, sent_at, blocks = provider_cache[:3]
                missed, floor = provider_cache[3:] if len(provider_cache) == 5 else (0, 0)
                # Replacing gives this signature the newest rowid even if the clock moved.
                db.execute(
                    "INSERT OR REPLACE INTO topic_cache_profiles VALUES (?,?,?,?,?,?,?)",
                    (workspace, topic, signature, sent_at, blocks, missed, floor),
                )
                db.execute("""DELETE FROM topic_cache_profiles WHERE rowid IN (
                    SELECT rowid FROM topic_cache_profiles WHERE workspace=? AND topic=?
                    ORDER BY rowid DESC LIMIT -1 OFFSET 8)""", (workspace, topic))
            self._index_pending(db, workspace, topic)
            if activate:
                if len(trail) > 1 and trail[-2] == topic and _BACK.fullmatch(user.strip()):
                    trail.pop()
                elif not trail or trail[-1] != topic:
                    trail.append(topic)
                self._save_state(db, workspace, trail)
            elif (
                kind == "note"
                and pending
                and pending.get("note")
                and topic in pending["candidates"]
                and wire_content
                and pending["question"] in wire_content
            ):
                self._save_state(db, workspace, trail)
            return self._snapshot(db, workspace, topic, include_messages)
