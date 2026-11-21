"""Engram practice: fetch due items and record student attempts."""

import logging

from features.engrams.core import mastery_service
from features.engrams.core.types import EngramType, FlashcardRating
from features.engrams.scheduler.scheduler import build_study_queue

logger = logging.getLogger(__name__)


def _fetch_next_engram(
    repo: "mastery_service.MasteryRepository",
    user_id: str,
    engram_type: EngramType,
    topic: str | None = None,
) -> dict | None:
    """Returns the highest-priority due engram of `engram_type` for this
    student, or None if nothing of that type is currently due.

    Return shape: {"engram": Engram, "mastery": EngramMastery,
    "reason": str, "priority": float} — reason/priority pass through
    QueuedEngram so callers/UI can distinguish e.g. "lapsed" from "new".
    """
    masteries = repo.get_all_due_masteries(user_id)
    if topic is not None:
        topic_engram_ids = {e.id for e in repo.get_engrams(user_id, topic=topic)}
        masteries = [m for m in masteries if m.engram_id in topic_engram_ids]

    for queued in build_study_queue(masteries):
        engram = repo.get_engram(queued.engram_id)
        if engram is not None and engram.type == engram_type:
            return {
                "engram": engram,
                "mastery": queued.mastery,
                "reason": queued.reason,
                "priority": queued.priority,
            }
    return None


def fetch_flashcards(
    repo: "mastery_service.MasteryRepository",
    user_id: str,
    topic: str | None = None,
) -> dict | None:
    return _fetch_next_engram(repo, user_id, EngramType.FLASHCARD, topic)


def fetch_short_question(
    repo: "mastery_service.MasteryRepository",
    user_id: str,
    topic: str | None = None,
) -> dict | None:
    return _fetch_next_engram(repo, user_id, EngramType.SHORT_QUESTION, topic)


def fetch_long_questions(
    repo: "mastery_service.MasteryRepository",
    user_id: str,
    topic: str | None = None,
) -> dict | None:
    return _fetch_next_engram(repo, user_id, EngramType.LONG_QUESTION, topic)


def fetch_mcq(
    repo: "mastery_service.MasteryRepository",
    user_id: str,
    topic: str | None = None,
) -> dict | None:
    return _fetch_next_engram(repo, user_id, EngramType.MCQ, topic)


def _topic_for_engram(
    repo: "mastery_service.MasteryRepository", engram_id: str
) -> str | None:
    engram = repo.get_engram(engram_id)
    if not engram:
        return None
    note = repo.get_note(engram.note_id)
    return note.get("topic") if note else None


# ---------------------------------------------------------------------------
# Submit a student's response: thin wrappers around mastery_service's
# process_*_attempt functions, which already handle scoring, scheduling,
# and (on promotion/misconception) queueing further generation. These add
# only a topic-mastery recompute on top, so a student's dashboard reflects
# the attempt immediately rather than waiting for whatever next triggers
# recompute_topic_mastery.
#
# submit_long_question is deliberately NOT auto-recomputed here: it's graded
# asynchronously by the worker, and mastery_service.apply_grading_result
# already calls recompute_topic_mastery once the AI grade actually lands.
# ---------------------------------------------------------------------------


def submit_mcq_answer(
    repo: "mastery_service.MasteryRepository",
    *,
    engram_id: str,
    user_id: str,
    selected_option: str,
    correct_option: str,
    target_cognitive_level: int,
    time_spent_ms: int | None = None,
    topic: str | None = None,
    attempt_id: str | None = None,
    attempted_at: str | None = None,
):
    attempt, mastery = mastery_service.process_mcq_attempt(
        repo,
        engram_id=engram_id,
        user_id=user_id,
        selected_option=selected_option,
        correct_option=correct_option,
        target_cognitive_level=target_cognitive_level,
        time_spent_ms=time_spent_ms,
        attempt_id=attempt_id,
        attempted_at=attempted_at,
    )
    mastery_service.recompute_topic_mastery(
        repo, user_id, topic or _topic_for_engram(repo, engram_id) or ""
    )
    return attempt, mastery


def submit_flashcard_rating(
    repo: "mastery_service.MasteryRepository",
    *,
    engram_id: str,
    user_id: str,
    rating: FlashcardRating,
    target_cognitive_level: int,
    time_to_flip_ms: int | None = None,
    topic: str | None = None,
    attempt_id: str | None = None,
    attempted_at: str | None = None,
):
    attempt, mastery = mastery_service.process_flashcard_attempt(
        repo,
        engram_id=engram_id,
        user_id=user_id,
        rating=rating,
        target_cognitive_level=target_cognitive_level,
        time_to_flip_ms=time_to_flip_ms,
        attempt_id=attempt_id,
        attempted_at=attempted_at,
    )
    mastery_service.recompute_topic_mastery(
        repo, user_id, topic or _topic_for_engram(repo, engram_id) or ""
    )
    return attempt, mastery


def submit_short_question_answers(
    repo: "mastery_service.MasteryRepository",
    *,
    engram_id: str,
    user_id: str,
    responses: list[dict],
    target_cognitive_level: int,
    time_spent_ms: int | None = None,
    attempt_id: str | None = None,
    attempted_at: str | None = None,
) -> tuple[str, str]:
    """Queues async AI grading (see grading/worker.py) — no score or mastery
    update happens synchronously here. Returns (attempt_id, job_id).

    Short questions are open-response, so (like long questions) they can't be
    scored inline; topic-mastery recompute is deferred to the grading worker's
    apply_short_question_grading_result, same as submit_long_question_answer.
    `responses` is a list of {"question_index": int, "raw_answer": str}.
    """
    return mastery_service.submit_short_question(
        repo,
        engram_id=engram_id,
        user_id=user_id,
        responses=responses,
        target_cognitive_level=target_cognitive_level,
        time_spent_ms=time_spent_ms,
        attempt_id=attempt_id,
        attempted_at=attempted_at,
    )


def submit_long_question_answer(
    repo: "mastery_service.MasteryRepository",
    *,
    engram_id: str,
    user_id: str,
    raw_answer: str,
    target_cognitive_level: int,
    time_spent_ms: int | None = None,
    note_version: int | None = None,
    context_snapshot: list[str] | None = None,
    attempt_id: str | None = None,
    attempted_at: str | None = None,
) -> tuple[str, str]:
    """Queues async AI grading (see grading/worker.py) — no score or
    mastery update happens synchronously here. Returns (attempt_id, job_id).
    """
    return mastery_service.submit_long_question(
        repo,
        engram_id=engram_id,
        user_id=user_id,
        raw_answer=raw_answer,
        target_cognitive_level=target_cognitive_level,
        time_spent_ms=time_spent_ms,
        note_version=note_version,
        context_snapshot=context_snapshot,
        attempt_id=attempt_id,
        attempted_at=attempted_at,
    )
