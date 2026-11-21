"""
database.note_engram_repository.engrams
================================================================
Everything that reads or writes the `engrams` table itself, plus the
type-specific constructors (add_mcq/add_flashcard/add_short_question/
add_long_question) that take raw generator-output dicts. The actual
per-type column mapping lives in content_codecs.py — this file is about
orchestration (create the engrams row, hand off to the right codec, wire
mastery joins for reads), not about knowing every content table's shape.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict

from features.engrams.core.types import Engram, EngramType, MasteryState

from . import content_codecs
from ._base import _id


class EngramsMixin:
    # -----------------------------------------------------------------------
    # Reads
    # -----------------------------------------------------------------------

    def get_engram(self, engram_id: str) -> Engram | None:
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT * FROM engrams WHERE id = ?", (engram_id,)
            ).fetchone()
            if not row:
                return None
            return self._row_to_engram(conn, row)
        finally:
            conn.close()

    def get_engram_for_user(
        self, engram_id: str, user_id: str
    ) -> Engram | None:
        """User-scoped read for mutations. `get_engram` above is intentionally
        unscoped for internal/worker use; never use it to authorize a client
        request — that would give IDOR on any user's engram.

        CROSS-REPO CONTRACT: ownership is derived from `notes.user_id`, never
        from a client-supplied id, and inactive engrams are not mutable.
        """
        conn = self._get_conn()
        try:
            row = conn.execute(
                """
                SELECT e.* FROM engrams e
                JOIN notes n ON n.id = e.note_id
                WHERE e.id = ? AND n.user_id = ? AND e.is_active = 1
                """,
                (engram_id, user_id),
            ).fetchone()
            return self._row_to_engram(conn, row) if row else None
        finally:
            conn.close()

    def deactivate_engram(self, engram_id: str, user_id: str) -> bool:
        """Retire a bad engram without deleting its attempt history."""
        conn = self._get_conn()
        try:
            cur = conn.execute(
                """
                UPDATE engrams SET is_active = 0,
                       updated_at = datetime('now')
                WHERE id = ? AND EXISTS (
                    SELECT 1 FROM notes n
                    WHERE n.id = engrams.note_id AND n.user_id = ?
                )
                """,
                (engram_id, user_id),
            )
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()

    def get_engrams(
        self,
        user_id: str,
        *,
        note_id: str | None = None,
        bubble_id: str | None = None,
        topic: str | None = None,
        state: str | None = None,
        cognitive_level: int | None = None,
        engram_type: EngramType | None = None,
        severity: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> list[Engram]:
        """One filterable scan of active engrams OWNED BY user_id.

        Replaces the old per-scope get_all_engrams / get_note_engrams /
        get_bubble_engrams / get_topic_engrams: each of those was the same
        query (JOIN notes for ownership scoping, optional mastery-state
        predicate) with a different WHERE clause, and every new filter meant
        cloning another near-copy. Here scope and attribute filters are
        orthogonal and AND together — combine note_id / bubble_id / topic /
        state / cognitive_level / engram_type / severity freely. The notes
        JOIN keeps ownership scoping on `n.user_id` always, so a caller
        can't fetch engrams for an id they don't own.

        `state` / `due_at` are always populated from the mastery LEFT JOIN
        (the old note/bubble/topic variants selected `e.*` only and left
        them None; get_all_engrams populated them — this unifies that).

        `severity` is the one post-load filter: severity lives on the
        per-type content tables (mcq_content / flashcard_content /
        short_question / long_question_content), not on the parent `engrams`
        row, so it can't be a single clean indexed WHERE. Matching is "ANY
        question": a short_question engram matches if any of its per-index
        questions carries the severity; the other three types carry exactly
        one severity on their content row. limit/offset are applied
        post-filter in that case so pagination stays honest."""
        conn = self._get_conn()
        try:
            where = ["n.user_id = ?", "e.is_active = 1"]
            params: list = [user_id]

            if note_id is not None:
                where.append("e.note_id = ?")
                params.append(note_id)
            if bubble_id is not None:
                where.append("n.bubble_id = ?")
                params.append(bubble_id)
            if topic is not None:
                topic_id = self._lookup_topic_id(conn, user_id, topic)
                if topic_id is None:
                    return []
                where.append("n.topic_id = ?")
                params.append(topic_id)
            if state is not None:
                where.append("em.state = ?")
                params.append(state)
            if cognitive_level is not None:
                where.append("e.target_cognitive_level = ?")
                params.append(cognitive_level)
            if engram_type is not None:
                where.append("e.type = ?")
                params.append(engram_type.value)

            sql = f"""
                SELECT e.*, em.next_due_at AS due_at, em.state AS mastery_state
                FROM engrams e
                JOIN notes n ON n.id = e.note_id
                LEFT JOIN engram_mastery em
                  ON em.engram_id = e.id AND em.user_id = ?
                WHERE {" AND ".join(where)}
                ORDER BY e.created_at DESC, e.id DESC
            """
            # user_id is bound twice: once for the mastery join, once for the
            # ownership predicate.
            params.insert(0, user_id)

            if severity is None:
                if limit is not None:
                    sql += " LIMIT ?"
                    params.append(limit)
                elif offset is not None:
                    # SQLite rejects a bare OFFSET; LIMIT -1 means unlimited.
                    sql += " LIMIT -1"
                if offset is not None:
                    sql += " OFFSET ?"
                    params.append(offset)
                rows = conn.execute(sql, params).fetchall()
                return [self._row_to_engram(conn, r) for r in rows]

            rows = conn.execute(sql, params).fetchall()
            engrams = []
            for r in rows:
                engram = self._row_to_engram(conn, r)
                if self._matches_severity(engram, severity):
                    engrams.append(engram)
            if offset is not None:
                engrams = engrams[offset:]
            if limit is not None:
                engrams = engrams[:limit]
            return engrams
        finally:
            conn.close()

    def _matches_severity(self, engram: Engram, severity: str) -> bool:
        """True when the engram carries `severity` on its content — "ANY
        question matches" for the one-to-many short_question shape."""
        if engram.type == EngramType.SHORT_QUESTION:
            questions = getattr(engram.content, "questions", None)
            if questions is None:
                return False
            return any(q.severity == severity for q in questions)
        return getattr(engram.content, "severity", None) == severity

    # -----------------------------------------------------------------------
    # Generic creation (already-built Engram dataclass)
    # -----------------------------------------------------------------------

    def create_engram(self, engram: Engram) -> None:
        conn = self._get_conn()
        try:
            conn.execute(
                """
                INSERT INTO engrams (id, bubble_id, note_id, type, target_cognitive_level, tags, is_active)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    engram.id,
                    engram.bubble_id,
                    engram.note_id,
                    engram.type.value,
                    engram.target_cognitive_level,
                    json.dumps(engram.tags),
                    int(engram.is_active),
                ),
            )
            self._insert_typed_content(
                conn, engram.id, engram.type, asdict(engram.content)
            )
            conn.commit()
        finally:
            conn.close()

    # -----------------------------------------------------------------------
    # Generic deletion (already-built Engram dataclass)
    # -----------------------------------------------------------------------

    # TODO: should be filterable by tags and etc
    def delete_engram(self, engram: Engram) -> None:
        conn = self._get_conn()
        try:
            conn.execute(
                """
                DELETE FROM engrams where id = ? 
                AND bubble_id = ? 
                AND note_id = ? 
                AND type = ?
                AND target_cognitive_level  = ?
                """,
                (
                    engram.id,
                    engram.bubble_id,
                    engram.note_id,
                    engram.type.value,
                    engram.target_cognitive_level,
                    # json.dumps(engram.tags),
                    # int(engram.is_active),
                ),
            )
            conn.commit()
        finally:
            conn.close()

    # -----------------------------------------------------------------------
    # Type-specific engram creation — take the RAW dict(s) a generator
    # emits (matching engram_mcq_v1 / engram_flashcard_v1 /
    # engram_short_question_v1 / engram_long_question_v1 shapes) and write
    # both the parent `engrams` row and the type table in one call, so the
    # generator pipeline doesn't need to hand-build an Engram/*Content
    # dataclass first. Each returns the new engram_id.
    #
    # These are thin wrappers around create_engram's two-step insert
    # (engrams row + content codec); create_engram itself is still there
    # for callers that already have a fully-built Engram dataclass.
    # -----------------------------------------------------------------------

    def _create_engram_row(
        self,
        conn: sqlite3.Connection,
        note_id: str,
        bubble_id: str,
        etype: EngramType,
        target_cognitive_level: int,
        tags: list | None,
        engram_id: str | None,
    ) -> str:
        engram_id = engram_id or _id()
        conn.execute(
            """
            INSERT OR IGNORE INTO engrams
              (id, bubble_id, note_id, type, target_cognitive_level, tags, is_active)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                engram_id,
                bubble_id,
                note_id,
                etype.value,
                target_cognitive_level,
                json.dumps(tags or []),
                1,
            ),
        )
        return engram_id

    def add_mcq(
        self,
        note_id: str,
        bubble_id: str,
        data: dict,
        target_cognitive_level: int = 1,
        tags: list | None = None,
        engram_id: str | None = None,
    ) -> str:
        """Create an mcq engram from a raw engram_mcq_v1 output dict
        (one item from MCQ_SCHEMA's output array — keys: finding_index,
        question_number, stem, options, correct_option,
        correct_explanation, distractor_notes, severity)."""
        conn = self._get_conn()
        try:
            eid = self._create_engram_row(
                conn,
                note_id,
                bubble_id,
                EngramType.MCQ,
                target_cognitive_level,
                tags,
                engram_id,
            )
            self._insert_typed_content(conn, eid, EngramType.MCQ, data)
            conn.commit()
            return eid
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def add_flashcard(
        self,
        note_id: str,
        bubble_id: str,
        data: dict,
        target_cognitive_level: int = 1,
        tags: list | None = None,
        engram_id: str | None = None,
    ) -> str:
        """Create a flashcard engram from a raw engram_flashcard_v1 output
        dict (one item from FLASHCARD_SCHEMA's output array — keys:
        finding_index, card_number, front, back, bridge_concept, severity,
        diagnostic_note)."""
        conn = self._get_conn()
        try:
            eid = self._create_engram_row(
                conn,
                note_id,
                bubble_id,
                EngramType.FLASHCARD,
                target_cognitive_level,
                tags,
                engram_id,
            )
            self._insert_typed_content(conn, eid, EngramType.FLASHCARD, data)
            conn.commit()
            return eid
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def add_short_question(
        self,
        note_id: str,
        bubble_id: str,
        questions: list[dict],
        target_cognitive_level: int = 1,
        tags: list | None = None,
        engram_id: str | None = None,
    ) -> str:
        """Create a short_question engram from the FULL raw
        engram_short_question_v1 output array (SHORT_QUESTION_SCHEMA's
        output — a list of question dicts, each with keys: finding_index,
        question_number, level, stem, expected_answer, hint,
        context_anchored, severity). One short_question engram holds many
        short_question rows, one per question_index — mirrors the existing
        one-row-per-question_index shape."""
        conn = self._get_conn()
        try:
            eid = self._create_engram_row(
                conn,
                note_id,
                bubble_id,
                EngramType.SHORT_QUESTION,
                target_cognitive_level,
                tags,
                engram_id,
            )
            for q in questions:
                self._insert_typed_content(conn, eid, EngramType.SHORT_QUESTION, q)
            conn.commit()
            return eid
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def add_long_question(
        self,
        note_id: str,
        bubble_id: str,
        data: dict,
        target_cognitive_level: int = 1,
        tags: list | None = None,
        engram_id: str | None = None,
    ) -> str:
        """Create a long_question (long_question) engram from a raw
        engram_long_question_v1 output dict (LONG_QUESTION_SCHEMA's output —
        keys: finding_index, question_stem, answer, parts (list of
        part/level/question/marks/mark_scheme/note), severity,
        total_marks). Writes one long_question_content row plus one
        long_question_parts row per part."""
        conn = self._get_conn()
        try:
            eid = self._create_engram_row(
                conn,
                note_id,
                bubble_id,
                EngramType.LONG_QUESTION,
                target_cognitive_level,
                tags,
                engram_id,
            )
            self._insert_typed_content(conn, eid, EngramType.LONG_QUESTION, data)
            conn.commit()
            return eid
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # -----------------------------------------------------------------------
    # Codec glue — kept as methods (not just module-level content_codecs
    # calls inline) so any existing subclass overriding these private hooks
    # keeps working; they just delegate to content_codecs now.
    # -----------------------------------------------------------------------

    def _insert_typed_content(
        self, conn: sqlite3.Connection, engram_id: str, etype: EngramType, data: dict
    ) -> None:
        content_codecs.insert_typed_content(conn, engram_id, etype, data)

    def _load_content(
        self, conn: sqlite3.Connection, engram_id: str, etype: EngramType
    ):
        return content_codecs.load_content(conn, engram_id, etype)

    def _row_to_engram(self, conn: sqlite3.Connection, row: sqlite3.Row) -> Engram:
        etype = EngramType(row["type"])
        engram = Engram(
            id=row["id"],
            bubble_id=row["bubble_id"],
            note_id=row["note_id"],
            type=etype,
            target_cognitive_level=int(row["target_cognitive_level"]),
            content=self._load_content(conn, row["id"], etype),
            tags=json.loads(row["tags"]) if row["tags"] else [],
            is_active=bool(row["is_active"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
        if "due_at" in row.keys():
            engram.due_at = row["due_at"]
            engram.state = row["mastery_state"]

        return engram
