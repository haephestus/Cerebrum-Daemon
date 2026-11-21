"""
void-and-regenerate (MCQ only)
================================
A learner can mark a wrong answer key, void the attempts that used it, and
queue a fresh MCQ from the same source. No score is recomputed — a void is
not a regrade (ADR-0011).
"""

from __future__ import annotations

from typing import Any

from features.engrams.core.mastery_service import (
    create_initial_mastery,
    recompute_topic_mastery,
)

VOID_REASON = "wrong_answer_key"


def void_and_regenerate(
    repo: Any,
    *,
    engram_id: str,
    user_id: str,
) -> dict[str, Any] | None:
    """Void an MCQ engram + its attempts and enqueue a replacement.

    Returns None when the engram is missing, inactive, not owned by the user,
    or not an MCQ — the route maps that to 404 so ownership and absence are
    indistinguishable to a caller guessing ids.
    """
    engram = repo.get_engram_for_user(engram_id, user_id)
    if engram is None or engram.type.value != "mcq":
        return None

    voided = repo.void_attempts_for_engram(engram_id, user_id, VOID_REASON)
    repo.deactivate_engram(engram_id, user_id)

    # Reset the scheduling oracle for the retired engram. This is not a
    # regrade: scores and response rows are untouched, they simply stop
    # counting because get_recent_attempt_scores skips voided rows and the
    # engram no longer appears in active listings.
    repo.upsert_mastery(create_initial_mastery(engram_id, user_id))

    note = repo.get_note(engram.note_id)
    topic = note.get("topic") if note else None
    if topic:
        recompute_topic_mastery(repo, user_id, topic)

    repo.queue_engram_generation(
        note_id=engram.note_id,
        bubble_id=engram.bubble_id,
        user_id=user_id,
        trigger="void_regenerate",
        trigger_ref=engram_id,
        target_cognitive_level=engram.target_cognitive_level,
        target_type="mcq",
        instructions=None,
    )

    return {
        "voided_attempt_ids": voided,
        "old_engram_id": engram_id,
        "status": "queued",
        "note_id": engram.note_id,
        "engram_type": "mcq",
        "target_cognitive_level": engram.target_cognitive_level,
    }
