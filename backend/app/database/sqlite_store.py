"""SQLite persistence layer for Conversation (L1), Task (L2), and Project (L3) memory."""
import json
import logging
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config.settings import get_settings

logger = logging.getLogger(__name__)


class SQLiteStore:
    """Thread-safe SQLite database store for local agent persistence."""

    def __init__(self, db_path: str | Path = "localforge.db"):
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL;")
        self._init_schema()

    def _init_schema(self):
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, timestamp);

                CREATE TABLE IF NOT EXISTS task_memory (
                    task_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    workspace_root TEXT NOT NULL,
                    objective TEXT NOT NULL,
                    plan_json TEXT,
                    completed_steps_json TEXT,
                    failed_steps_json TEXT,
                    pending_tasks_json TEXT,
                    referenced_files_json TEXT,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_task_session ON task_memory(session_id, updated_at);
                CREATE INDEX IF NOT EXISTS idx_task_workspace ON task_memory(workspace_root, updated_at);

                CREATE TABLE IF NOT EXISTS project_memory (
                    workspace_root TEXT PRIMARY KEY,
                    structure_summary TEXT,
                    frameworks_json TEXT,
                    dependencies_json TEXT,
                    conventions_json TEXT,
                    architectural_decisions_json TEXT,
                    completed_tasks_json TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS episodic_memory (
                    id TEXT PRIMARY KEY,
                    workspace_root TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    file_paths_json TEXT NOT NULL,
                    source_swarm_id TEXT,
                    hit_count INTEGER DEFAULT 1,
                    confidence REAL DEFAULT 1.0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(workspace_root, kind, title)
                );

                CREATE INDEX IF NOT EXISTS idx_episodic_workspace ON episodic_memory(workspace_root, kind, updated_at);

                CREATE TABLE IF NOT EXISTS swarms (
                    swarm_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    workspace_root TEXT NOT NULL,
                    status TEXT NOT NULL,
                    coordinator_model TEXT NOT NULL,
                    steps_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_swarms_session ON swarms(session_id, updated_at);

                CREATE TABLE IF NOT EXISTS swarm_members (
                    swarm_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    model TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    status TEXT NOT NULL,
                    workspace_mode TEXT NOT NULL,
                    workspace_path TEXT NOT NULL,
                    branch_name TEXT,
                    brief TEXT NOT NULL,
                    error TEXT,
                    tokens_in INTEGER DEFAULT 0,
                    tokens_out INTEGER DEFAULT 0,
                    cost_usd REAL DEFAULT 0.0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (swarm_id, name),
                    FOREIGN KEY(swarm_id) REFERENCES swarms(swarm_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS swarm_board (
                    id TEXT PRIMARY KEY,
                    swarm_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    sender TEXT NOT NULL,
                    mentions_json TEXT NOT NULL,
                    refs_json TEXT NOT NULL,
                    reply_to_seq INTEGER,
                    content TEXT NOT NULL,
                    is_done INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    UNIQUE(swarm_id, seq),
                    FOREIGN KEY(swarm_id) REFERENCES swarms(swarm_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_swarm_board_seq ON swarm_board(swarm_id, seq);

                CREATE TABLE IF NOT EXISTS swarm_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    swarm_id TEXT NOT NULL,
                    member_name TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(swarm_id) REFERENCES swarms(swarm_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_swarm_logs_member ON swarm_logs(swarm_id, member_name, id);
                """
            )
            self._conn.commit()

    def close(self):
        with self._lock:
            self._conn.close()

    # ---------------- Level 1: Conversation Memory ----------------

    def ensure_session(self, session_id: str, title: str | None = None):
        now = datetime.now(UTC).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sessions (session_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET updated_at = excluded.updated_at
                """,
                (session_id, title or f"Session {session_id[:12]}", now, now),
            )
            self._conn.commit()

    def save_message(self, msg_id: str, session_id: str, role: str, content: str, timestamp: datetime):
        self.ensure_session(session_id)
        ts_str = timestamp.isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO messages (id, session_id, role, content, timestamp)
                VALUES (?, ?, ?, ?, ?)
                """,
                (msg_id, session_id, role, content, ts_str),
            )
            self._conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (ts_str, session_id),
            )
            self._conn.commit()

    def get_session_messages(self, session_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, session_id, role, content, timestamp
                FROM messages
                WHERE session_id = ?
                ORDER BY timestamp ASC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT s.session_id, s.title, s.created_at, s.updated_at, COUNT(m.id) AS message_count
                FROM sessions s
                LEFT JOIN messages m ON s.session_id = m.session_id
                GROUP BY s.session_id
                ORDER BY s.updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def clear_session_messages(self, session_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def delete_all_conversations(self):
        with self._lock:
            self._conn.execute("DELETE FROM messages")
            self._conn.execute("DELETE FROM sessions")
            self._conn.commit()

    # ---------------- Level 2: Task Memory ----------------

    def upsert_task_memory(
        self,
        task_id: str,
        session_id: str,
        workspace_root: str,
        objective: str,
        plan: dict[str, Any] | None = None,
        completed_steps: list[str] | None = None,
        failed_steps: list[str] | None = None,
        pending_tasks: list[str] | None = None,
        referenced_files: list[str] | None = None,
        status: str = "running",
    ):
        now = datetime.now(UTC).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO task_memory (
                    task_id, session_id, workspace_root, objective,
                    plan_json, completed_steps_json, failed_steps_json,
                    pending_tasks_json, referenced_files_json, status,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    plan_json = COALESCE(excluded.plan_json, task_memory.plan_json),
                    completed_steps_json = excluded.completed_steps_json,
                    failed_steps_json = excluded.failed_steps_json,
                    pending_tasks_json = excluded.pending_tasks_json,
                    referenced_files_json = excluded.referenced_files_json,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (
                    task_id,
                    session_id,
                    workspace_root,
                    objective,
                    json.dumps(plan) if plan is not None else None,
                    json.dumps(completed_steps or []),
                    json.dumps(failed_steps or []),
                    json.dumps(pending_tasks or []),
                    json.dumps(referenced_files or []),
                    status,
                    now,
                    now,
                ),
            )
            self._conn.commit()

    def get_tasks_for_session(self, session_id: str, limit: int = 10) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM task_memory
                WHERE session_id = ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
            results = []
            for r in rows:
                d = dict(r)
                results.append({
                    "task_id": d["task_id"],
                    "session_id": d["session_id"],
                    "workspace_root": d["workspace_root"],
                    "objective": d["objective"],
                    "plan": json.loads(d["plan_json"]) if d["plan_json"] else None,
                    "completed_steps": json.loads(d["completed_steps_json"] or "[]"),
                    "failed_steps": json.loads(d["failed_steps_json"] or "[]"),
                    "pending_tasks": json.loads(d["pending_tasks_json"] or "[]"),
                    "referenced_files": json.loads(d["referenced_files_json"] or "[]"),
                    "status": d["status"],
                    "created_at": d["created_at"],
                    "updated_at": d["updated_at"],
                })
            return results

    def get_tasks_by_workspace(self, workspace_root: str, limit: int = 10) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM task_memory
                WHERE workspace_root = ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (workspace_root, limit),
            ).fetchall()
            results = []
            for r in rows:
                d = dict(r)
                results.append({
                    "task_id": d["task_id"],
                    "session_id": d["session_id"],
                    "workspace_root": d["workspace_root"],
                    "objective": d["objective"],
                    "plan": json.loads(d["plan_json"]) if d["plan_json"] else None,
                    "completed_steps": json.loads(d["completed_steps_json"] or "[]"),
                    "failed_steps": json.loads(d["failed_steps_json"] or "[]"),
                    "pending_tasks": json.loads(d["pending_tasks_json"] or "[]"),
                    "referenced_files": json.loads(d["referenced_files_json"] or "[]"),
                    "status": d["status"],
                    "created_at": d["created_at"],
                    "updated_at": d["updated_at"],
                })
            return results

    def delete_tasks_by_workspace(self, workspace_root: str | None = None) -> int:
        with self._lock:
            if workspace_root:
                cur = self._conn.execute("DELETE FROM task_memory WHERE workspace_root = ?", (workspace_root,))
            else:
                cur = self._conn.execute("DELETE FROM task_memory")
            self._conn.commit()
            return int(cur.rowcount or 0)

    # ---------------- Level 3: Project Memory ----------------

    def upsert_project_memory(
        self,
        workspace_root: str,
        structure_summary: str = "",
        frameworks: list[str] | None = None,
        dependencies: list[str] | None = None,
        conventions: list[str] | None = None,
        architectural_decisions: list[str] | None = None,
        completed_tasks: list[str] | None = None,
    ):
        now = datetime.now(UTC).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO project_memory (
                    workspace_root, structure_summary, frameworks_json,
                    dependencies_json, conventions_json, architectural_decisions_json,
                    completed_tasks_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(workspace_root) DO UPDATE SET
                    structure_summary = excluded.structure_summary,
                    frameworks_json = excluded.frameworks_json,
                    dependencies_json = excluded.dependencies_json,
                    conventions_json = excluded.conventions_json,
                    architectural_decisions_json = excluded.architectural_decisions_json,
                    completed_tasks_json = excluded.completed_tasks_json,
                    updated_at = excluded.updated_at
                """,
                (
                    workspace_root,
                    structure_summary,
                    json.dumps(frameworks or []),
                    json.dumps(dependencies or []),
                    json.dumps(conventions or []),
                    json.dumps(architectural_decisions or []),
                    json.dumps(completed_tasks or []),
                    now,
                ),
            )
            self._conn.commit()

    def get_project_memory(self, workspace_root: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM project_memory WHERE workspace_root = ?",
                (workspace_root,),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            return {
                "workspace_root": d["workspace_root"],
                "structure_summary": d["structure_summary"],
                "frameworks": json.loads(d["frameworks_json"] or "[]"),
                "dependencies": json.loads(d["dependencies_json"] or "[]"),
                "conventions": json.loads(d["conventions_json"] or "[]"),
                "architectural_decisions": json.loads(d["architectural_decisions_json"] or "[]"),
                "completed_tasks": json.loads(d["completed_tasks_json"] or "[]"),
                "updated_at": d["updated_at"],
            }

    def clear_project_memory(self, workspace_root: str | None = None):
        with self._lock:
            if workspace_root:
                self._conn.execute("DELETE FROM project_memory WHERE workspace_root = ?", (workspace_root,))
            else:
                self._conn.execute("DELETE FROM project_memory")
            self._conn.commit()

    # ---------------- Level 4: Episodic Memory ----------------

    @staticmethod
    def _deserialize_episode(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        return {
            "id": d["id"],
            "workspace_root": d["workspace_root"],
            "kind": d["kind"],
            "title": d["title"],
            "detail": d["detail"],
            "tags": json.loads(d["tags_json"] or "[]"),
            "file_paths": json.loads(d["file_paths_json"] or "[]"),
            "source_swarm_id": d["source_swarm_id"],
            "hit_count": int(d["hit_count"] or 1),
            "confidence": float(d["confidence"] if d["confidence"] is not None else 1.0),
            "created_at": d["created_at"],
            "updated_at": d["updated_at"],
        }

    def upsert_episode(
        self,
        episode_id: str,
        workspace_root: str,
        kind: str,
        title: str,
        detail: str,
        tags: list[str] | None = None,
        file_paths: list[str] | None = None,
        source_swarm_id: str | None = None,
        confidence: float = 1.0,
    ) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat()
        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
        clean_paths = [str(p).strip().replace("\\", "/") for p in (file_paths or []) if str(p).strip()]
        with self._lock:
            existing = self._conn.execute(
                """
                SELECT tags_json, file_paths_json FROM episodic_memory
                WHERE workspace_root = ? AND kind = ? AND title = ?
                """,
                (workspace_root, kind, title),
            ).fetchone()
            if existing:
                merged_tags = list(dict.fromkeys(json.loads(existing["tags_json"] or "[]") + clean_tags))[:20]
                merged_paths = list(dict.fromkeys(json.loads(existing["file_paths_json"] or "[]") + clean_paths))[:30]
            else:
                merged_tags = list(dict.fromkeys(clean_tags))[:20]
                merged_paths = list(dict.fromkeys(clean_paths))[:30]

            self._conn.execute(
                """
                INSERT INTO episodic_memory (
                    id, workspace_root, kind, title, detail, tags_json,
                    file_paths_json, source_swarm_id, hit_count, confidence,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                ON CONFLICT(workspace_root, kind, title) DO UPDATE SET
                    detail = excluded.detail,
                    tags_json = excluded.tags_json,
                    file_paths_json = excluded.file_paths_json,
                    source_swarm_id = COALESCE(excluded.source_swarm_id, episodic_memory.source_swarm_id),
                    hit_count = episodic_memory.hit_count + 1,
                    confidence = MAX(episodic_memory.confidence, excluded.confidence),
                    updated_at = excluded.updated_at
                """,
                (
                    episode_id,
                    workspace_root,
                    kind,
                    title,
                    detail,
                    json.dumps(merged_tags),
                    json.dumps(merged_paths),
                    source_swarm_id,
                    float(confidence),
                    now,
                    now,
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                """
                SELECT * FROM episodic_memory
                WHERE workspace_root = ? AND kind = ? AND title = ?
                """,
                (workspace_root, kind, title),
            ).fetchone()
            return self._deserialize_episode(row)

    def query_episodes(
        self,
        workspace_root: str | None = None,
        kind: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM episodic_memory WHERE 1=1"
        params: list[Any] = []
        if workspace_root:
            sql += " AND workspace_root = ?"
            params.append(workspace_root)
        if kind:
            sql += " AND kind = ?"
            params.append(kind)
        sql += " ORDER BY updated_at DESC, hit_count DESC LIMIT ?"
        params.append(max(1, limit))
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
            return [self._deserialize_episode(r) for r in rows]

    def delete_episodes(
        self,
        workspace_root: str | None = None,
        episode_id: str | None = None,
    ) -> int:
        with self._lock:
            if episode_id:
                cur = self._conn.execute("DELETE FROM episodic_memory WHERE id = ?", (episode_id,))
            elif workspace_root:
                cur = self._conn.execute("DELETE FROM episodic_memory WHERE workspace_root = ?", (workspace_root,))
            else:
                cur = self._conn.execute("DELETE FROM episodic_memory")
            self._conn.commit()
            return int(cur.rowcount or 0)

    # ---------------- Swarm Persistence ----------------

    def create_swarm(
        self,
        swarm_id: str,
        session_id: str,
        title: str,
        goal: str,
        workspace_root: str,
        coordinator_model: str,
        status: str = "running",
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO swarms (
                    swarm_id, session_id, title, goal, workspace_root,
                    status, coordinator_model, steps_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (swarm_id, session_id, title, goal, workspace_root, status, coordinator_model, "[]", now, now),
            )
            self._conn.commit()

    def update_swarm(
        self,
        swarm_id: str,
        *,
        title: str | None = None,
        status: str | None = None,
        steps: list[dict[str, Any]] | None = None,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._lock:
            row = self._conn.execute("SELECT title, status, steps_json FROM swarms WHERE swarm_id = ?", (swarm_id,)).fetchone()
            if not row:
                return
            self._conn.execute(
                """
                UPDATE swarms
                SET title = ?, status = ?, steps_json = ?, updated_at = ?
                WHERE swarm_id = ?
                """,
                (
                    title if title is not None else row["title"],
                    status if status is not None else row["status"],
                    json.dumps(steps) if steps is not None else row["steps_json"],
                    now,
                    swarm_id,
                ),
            )
            self._conn.commit()

    def get_swarm(self, swarm_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM swarms WHERE swarm_id = ?", (swarm_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["steps"] = json.loads(d.pop("steps_json") or "[]")
            return d

    def list_swarms(self, session_id: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            if session_id:
                rows = self._conn.execute(
                    "SELECT * FROM swarms WHERE session_id = ? ORDER BY updated_at DESC LIMIT ?",
                    (session_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM swarms ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["steps"] = json.loads(d.pop("steps_json") or "[]")
                out.append(d)
            return out

    def upsert_swarm_member(
        self,
        swarm_id: str,
        name: str,
        *,
        role: str,
        model: str,
        provider: str,
        status: str,
        workspace_mode: str,
        workspace_path: str,
        branch_name: str | None = None,
        brief: str = "",
        error: str | None = None,
        tokens_in: int = 0,
        tokens_out: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO swarm_members (
                    swarm_id, name, role, model, provider, status,
                    workspace_mode, workspace_path, branch_name, brief, error,
                    tokens_in, tokens_out, cost_usd, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(swarm_id, name) DO UPDATE SET
                    role = excluded.role,
                    model = excluded.model,
                    provider = excluded.provider,
                    status = excluded.status,
                    workspace_mode = excluded.workspace_mode,
                    workspace_path = excluded.workspace_path,
                    branch_name = COALESCE(excluded.branch_name, swarm_members.branch_name),
                    brief = CASE WHEN excluded.brief != '' THEN excluded.brief ELSE swarm_members.brief END,
                    error = excluded.error,
                    tokens_in = excluded.tokens_in,
                    tokens_out = excluded.tokens_out,
                    cost_usd = excluded.cost_usd,
                    updated_at = excluded.updated_at
                """,
                (
                    swarm_id,
                    name,
                    role,
                    model,
                    provider,
                    status,
                    workspace_mode,
                    workspace_path,
                    branch_name,
                    brief,
                    error,
                    tokens_in,
                    tokens_out,
                    cost_usd,
                    now,
                    now,
                ),
            )
            self._conn.commit()

    def get_swarm_members(self, swarm_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM swarm_members WHERE swarm_id = ? ORDER BY created_at ASC",
                (swarm_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_swarm_member(self, swarm_id: str, name: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM swarm_members WHERE swarm_id = ? AND name = ?",
                (swarm_id, name),
            ).fetchone()
            return dict(row) if row else None

    def append_swarm_board_message(
        self,
        msg_id: str,
        swarm_id: str,
        sender: str,
        mentions: list[str],
        refs: list[int],
        content: str,
        *,
        reply_to_seq: int | None = None,
        is_done: bool = False,
    ) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat()
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM swarm_board WHERE swarm_id = ?",
                (swarm_id,),
            ).fetchone()
            next_seq = int(row["max_seq"]) + 1
            self._conn.execute(
                """
                INSERT INTO swarm_board (
                    id, swarm_id, seq, sender, mentions_json, refs_json,
                    reply_to_seq, content, is_done, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    swarm_id,
                    next_seq,
                    sender,
                    json.dumps(mentions),
                    json.dumps(refs),
                    reply_to_seq,
                    content,
                    1 if is_done else 0,
                    now,
                ),
            )
            self._conn.commit()
            return {
                "id": msg_id,
                "swarm_id": swarm_id,
                "seq": next_seq,
                "sender": sender,
                "mentions": mentions,
                "refs": refs,
                "reply_to_seq": reply_to_seq,
                "content": content,
                "is_done": is_done,
                "created_at": now,
            }

    def read_swarm_board(self, swarm_id: str, since_seq: int = 0, limit: int | None = 200) -> list[dict[str, Any]]:
        sql = "SELECT * FROM swarm_board WHERE swarm_id = ? AND seq > ? ORDER BY seq ASC"
        params: list[Any] = [swarm_id, since_seq]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["mentions"] = json.loads(d.pop("mentions_json") or "[]")
                d["refs"] = json.loads(d.pop("refs_json") or "[]")
                d["is_done"] = bool(d["is_done"])
                out.append(d)
            return out

    def append_swarm_log(
        self,
        swarm_id: str,
        member_name: str,
        event_type: str,
        payload: dict[str, Any],
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO swarm_logs (swarm_id, member_name, event_type, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (swarm_id, member_name, event_type, json.dumps(payload), now),
            )
            self._conn.commit()

    def get_swarm_logs(
        self,
        swarm_id: str,
        member_name: str | None = None,
        limit: int | None = 200,
    ) -> list[dict[str, Any]]:
        sql = (
            "SELECT id, swarm_id, member_name, event_type, payload_json, created_at "
            "FROM swarm_logs WHERE swarm_id = ?"
        )
        params: list[Any] = [swarm_id]
        if member_name:
            sql += " AND member_name = ?"
            params.append(member_name)
        sql += " ORDER BY id ASC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["payload"] = json.loads(d.pop("payload_json") or "{}")
                out.append(d)
            return out


_global_store: SQLiteStore | None = None


def get_sqlite_store() -> SQLiteStore:
    """Singleton getter for SQLiteStore."""
    global _global_store
    if _global_store is None:
        settings = get_settings()
        _global_store = SQLiteStore(db_path=settings.database_path)
    return _global_store
