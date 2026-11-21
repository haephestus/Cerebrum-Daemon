"""Per-bubble chat history.

Chat is bubble-scoped, so the history lives next to the bubble:

    study_bubbles/<bubble_id>/chat/history.db

A note id partitions the thread inside that DB. `note_id=""` is the
bubble-wide thread; any other value is the thread for that note. This keeps
the common query ("show me this note's conversation") a single indexed
lookup without opening a DB per note.

Two tables:

- `chat_messages`   — the transcript.
- `chat_compactions` — the summaries themselves, each carrying the
                      `from_seq`/`to_seq` boundary the client uses to render
                      the event inline. Original messages are never deleted
                      by compaction; they are tagged with `compaction_id` so
                      history stays auditable.

Compaction is a storage concern here. Deciding *when* to compact and calling
the summarizer belongs to the chat route.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from datetime import datetime
from pathlib import Path

from features.filesystem.paths import CerebrumPaths

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS chat_messages (
    id            TEXT PRIMARY KEY,
    bubble_id     TEXT NOT NULL,
    note_id       TEXT NOT NULL DEFAULT '',
    seq           INTEGER NOT NULL,
    role          TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    kind          TEXT NOT NULL DEFAULT 'message'
                  CHECK (kind IN ('message', 'compaction')),
    content       TEXT NOT NULL,
    sources       TEXT NOT NULL DEFAULT '[]',
    status        TEXT NOT NULL DEFAULT 'ok',
    compaction_id TEXT,
    created_at    TEXT NOT NULL,
    UNIQUE (bubble_id, note_id, seq)
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_thread
    ON chat_messages (bubble_id, note_id, seq);

CREATE TABLE IF NOT EXISTS chat_compactions (
    id            TEXT PRIMARY KEY,
    bubble_id     TEXT NOT NULL,
    note_id       TEXT NOT NULL DEFAULT '',
    from_seq      INTEGER NOT NULL,
    to_seq        INTEGER NOT NULL,
    summary       TEXT NOT NULL,
    model         TEXT,
    message_count INTEGER NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chat_compactions_thread
    ON chat_compactions (bubble_id, note_id, to_seq);
"""

# Bubble ids are generated hex/ULID strings. Rejecting anything else before it
# becomes a path component is the difference between "history for this bubble"
# and "write a sqlite file wherever `..` points".
_BUBBLE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")

# One lock per DB path. Writes are short; the point is to serialize seq
# allocation, not to hold a connection open.
_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _now() -> str:
    return datetime.utcnow().isoformat()


def _new_id() -> str:
    return uuid.uuid4().hex


def _lock_for(path: Path) -> threading.Lock:
    key = str(path)
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _LOCKS[key] = lock
        return lock


class ChatHistoryRepository:
    """SQLite-backed transcript for one bubble."""

    def __init__(self, bubble_id: str, db_path: Path | None = None):
        if not _BUBBLE_ID_RE.fullmatch(bubble_id or ""):
            raise ValueError("invalid bubble id")

        self.bubble_id = bubble_id
        if db_path is None:
            db_path = CerebrumPaths().chat_root_dir(bubble_id) / "history.db"
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = _lock_for(self.db_path)
        self._ensure_schema()

    # ------------------------------------------------------------------ #
    # Plumbing
    # ------------------------------------------------------------------ #

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.db_path, timeout=30, check_same_thread=False
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    def _ensure_schema(self) -> None:
        with self._lock:
            conn = self._get_conn()
            try:
                conn.executescript(_SCHEMA_SQL)
                conn.commit()
            finally:
                conn.close()

    @staticmethod
    def _note_key(note_id: str | None) -> str:
        return note_id or ""

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> dict:
        message = dict(row)
        try:
            message["sources"] = json.loads(message.get("sources") or "[]")
        except (TypeError, ValueError):
            message["sources"] = []
        return message

    # ------------------------------------------------------------------ #
    # Messages
    # ------------------------------------------------------------------ #

    def append_messages(
        self, note_id: str | None, messages: list[dict]
    ) -> list[dict]:
        """Append one turn atomically, allocating contiguous `seq` values.

        Each input dict accepts `role`, `content`, optional `sources` (list)
        and optional `kind`/`status`. Returns the persisted rows.
        """
        if not messages:
            return []

        note_key = self._note_key(note_id)
        created_at = _now()
        persisted: list[dict] = []

        with self._lock:
            conn = self._get_conn()
            try:
                row = conn.execute(
                    """
                    SELECT COALESCE(MAX(seq), 0)
                    FROM chat_messages
                    WHERE bubble_id = ? AND note_id = ?
                    """,
                    (self.bubble_id, note_key),
                ).fetchone()
                seq = int(row[0])

                for message in messages:
                    seq += 1
                    message_id = _new_id()
                    sources = json.dumps(message.get("sources") or [])
                    conn.execute(
                        """
                        INSERT INTO chat_messages
                            (id, bubble_id, note_id, seq, role, kind,
                             content, sources, status, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            message_id,
                            self.bubble_id,
                            note_key,
                            seq,
                            message["role"],
                            message.get("kind") or "message",
                            message["content"],
                            sources,
                            message.get("status") or "ok",
                            created_at,
                        ),
                    )
                    persisted.append(
                        {
                            "id": message_id,
                            "bubble_id": self.bubble_id,
                            "note_id": note_key,
                            "seq": seq,
                            "role": message["role"],
                            "kind": message.get("kind") or "message",
                            "content": message["content"],
                            "sources": message.get("sources") or [],
                            "status": message.get("status") or "ok",
                            "compaction_id": None,
                            "created_at": created_at,
                        }
                    )

                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

        return persisted

    def list_messages(
        self,
        note_id: str | None,
        *,
        limit: int | None = None,
        after_seq: int | None = None,
        before_seq: int | None = None,
    ) -> list[dict]:
        """Return messages in chronological order.

        `limit` returns the most recent N that satisfy the seq bounds, still
        in chronological order (that is what the UI and the prompt want).
        """
        note_key = self._note_key(note_id)
        where = ["bubble_id = ?", "note_id = ?"]
        params: list = [self.bubble_id, note_key]

        if after_seq is not None:
            where.append("seq > ?")
            params.append(int(after_seq))
        if before_seq is not None:
            where.append("seq < ?")
            params.append(int(before_seq))

        order = "DESC" if limit is not None else "ASC"
        sql = (
            "SELECT * FROM chat_messages WHERE "
            + " AND ".join(where)
            + f" ORDER BY seq {order}"
        )
        if limit is not None:
            sql += " LIMIT ?"
            params.append(max(0, int(limit)))

        conn = self._get_conn()
        try:
            rows = conn.execute(sql, params).fetchall()
        finally:
            conn.close()

        messages = [self._row_to_message(row) for row in rows]
        if limit is not None:
            messages.reverse()
        return messages

    def clear(self, note_id: str | None) -> int:
        """Delete a thread's messages and compactions. Returns rows removed."""
        note_key = self._note_key(note_id)
        with self._lock:
            conn = self._get_conn()
            try:
                cur = conn.execute(
                    "DELETE FROM chat_messages WHERE bubble_id = ? AND note_id = ?",
                    (self.bubble_id, note_key),
                )
                deleted = cur.rowcount
                conn.execute(
                    "DELETE FROM chat_compactions WHERE bubble_id = ? AND note_id = ?",
                    (self.bubble_id, note_key),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
        return int(deleted)

    # ------------------------------------------------------------------ #
    # Compaction
    # ------------------------------------------------------------------ #

    def latest_compaction(self, note_id: str | None) -> dict | None:
        note_key = self._note_key(note_id)
        conn = self._get_conn()
        try:
            row = conn.execute(
                """
                SELECT * FROM chat_compactions
                WHERE bubble_id = ? AND note_id = ?
                ORDER BY to_seq DESC
                LIMIT 1
                """,
                (self.bubble_id, note_key),
            ).fetchone()
        finally:
            conn.close()
        return dict(row) if row else None

    def list_compactions(self, note_id: str | None) -> list[dict]:
        note_key = self._note_key(note_id)
        conn = self._get_conn()
        try:
            rows = conn.execute(
                """
                SELECT * FROM chat_compactions
                WHERE bubble_id = ? AND note_id = ?
                ORDER BY to_seq ASC
                """,
                (self.bubble_id, note_key),
            ).fetchall()
        finally:
            conn.close()
        return [dict(row) for row in rows]

    def uncompacted_messages(self, note_id: str | None) -> list[dict]:
        """Real turns since the last compaction, excluding system markers."""
        latest = self.latest_compaction(note_id)
        after_seq = latest["to_seq"] if latest else None
        messages = self.list_messages(note_id, after_seq=after_seq)
        return [
            message
            for message in messages
            if message["kind"] == "message" and message["status"] == "ok"
        ]

    def context_window(
        self, note_id: str | None, limit: int
    ) -> tuple[list[dict], dict | None]:
        """Prior turns plus the latest summary for the next model call.

        `limit <= 0` means "do not use history at all" — the caller asked for
        a stateless answer, so the compaction summary is withheld too.
        """
        if limit <= 0:
            return [], None

        latest = self.latest_compaction(note_id)
        after_seq = latest["to_seq"] if latest else None
        messages = self.list_messages(
            note_id, limit=limit, after_seq=after_seq
        )
        usable = [
            message
            for message in messages
            if message["kind"] == "message" and message["status"] == "ok"
        ]
        return usable, latest

    def record_compaction(
        self,
        note_id: str | None,
        messages: list[dict],
        summary: str,
        *,
        model: str | None = None,
    ) -> dict:
        """Persist a compaction and mark the summarized messages.

        The original rows stay put (history remains auditable); the compaction
        row is what future context windows use, and its `to_seq` is the
        boundary clients use to place the event in the transcript.
        """
        if not messages:
            raise ValueError("cannot compact an empty message set")

        note_key = self._note_key(note_id)
        from_seq = min(int(message["seq"]) for message in messages)
        to_seq = max(int(message["seq"]) for message in messages)
        compaction_id = _new_id()
        created_at = _now()

        with self._lock:
            conn = self._get_conn()
            try:
                conn.execute(
                    """
                    INSERT INTO chat_compactions
                        (id, bubble_id, note_id, from_seq, to_seq, summary,
                         model, message_count, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        compaction_id,
                        self.bubble_id,
                        note_key,
                        from_seq,
                        to_seq,
                        summary,
                        model,
                        len(messages),
                        created_at,
                    ),
                )
                conn.execute(
                    """
                    UPDATE chat_messages
                    SET compaction_id = ?
                    WHERE bubble_id = ? AND note_id = ?
                      AND seq BETWEEN ? AND ?
                    """,
                    (
                        compaction_id,
                        self.bubble_id,
                        note_key,
                        from_seq,
                        to_seq,
                    ),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

        return {
            "id": compaction_id,
            "bubble_id": self.bubble_id,
            "note_id": note_key,
            "from_seq": from_seq,
            "to_seq": to_seq,
            "summary": summary,
            "model": model,
            "message_count": len(messages),
            "created_at": created_at,
        }
