"""Engram HTTP routes: grading, listing, generation."""

import logging
from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from features.engrams.core.types import Engram, EngramType, FlashcardRating
from features.user.service.context import get_current_user_id
from features.engrams.models.engram import EngramGenerationRequest, FlashcardSubmission, LongQuestionSubmission, MCQSubmission, ShortQuestionSubmission
from features.engrams.service.attempts import (
    fetch_flashcards,
    fetch_long_questions,
    fetch_mcq,
    fetch_short_question,
    submit_flashcard_rating,
    submit_long_question_answer,
    submit_mcq_answer,
    submit_short_question_answers,
)
from features.engrams.service.voiding import void_and_regenerate

router_engrams = APIRouter(prefix="/learn", tags=["Learning Center API"])

logger = logging.getLogger(__name__)


def _sanitize_for_presentation(engram: Engram) -> dict:
    """Strip answer-bearing fields so this is safe to hand to a student
    before they've attempted the item.

    CROSS-REPO CONTRACT ⇄ client: the Flutter client's OFFLINE answer-comparison
    (and offline MCQ grading) DEPEND on being able to fetch these stripped fields
    via list_engrams(include_answers=true). The client caches them and gates
    reveal until after the student answers (client-side enforcement). If you
    role-gate include_answers or change which fields are stripped, coordinate with
    the client (engram_models.dart parses correct_option / expected_answer /
    mark_scheme; mcq.dart grades offline off correct_option)."""
    content = asdict(engram.content)

    if engram.type == EngramType.MCQ:
        content.pop("correct_option", None)
        content.pop("explanation", None)
        content.pop("distractor_notes", None)
    elif engram.type == EngramType.SHORT_QUESTION:
        for q in content.get("questions", []):
            q.pop("expected_answer", None)
    elif engram.type == EngramType.LONG_QUESTION:
        content.pop("answer", None)
        for part in content.get("parts", []):
            part.pop("mark_scheme", None)
    # FLASHCARD: front/back are the point of a flashcard — nothing to strip

    return {
        "id": engram.id,
        "note_id": engram.note_id,
        "type": engram.type.value,
        "target_cognitive_level": engram.target_cognitive_level,
        "tags": engram.tags,
        "content": content,
        "due_at": engram.due_at,
        "state": engram.state,
    }


@router_engrams.get("/engrams/list")
def list_engrams(
    request: Request,
    user_id: str = Depends(get_current_user_id),
    note_id: str | None = Query(
        None, description="Filter to a specific note (requires bubble_id)"
    ),
    bubble_id: str | None = Query(None, description="Filter to a specific bubble"),
    topic: str | None = Query(None, description="Filter by topic name"),
    state: str | None = Query(None, description="Filter by mastery state"),
    severity: str | None = Query(
        None,
        description=(
            "Filter by severity (high|medium|low). Matches engrams where ANY "
            "content question carries this severity."
        ),
    ),
    cognitive_level: int | None = Query(
        None,
        ge=1,
        le=7,
        description="Filter by target_cognitive_level (1-7)",
    ),
    engram_type: str | None = Query(
        None,
        alias="type",
        description="Filter by engram type (mcq|flashcard|short_question|long_question)",
    ),
    include_answers: bool = Query(
        False, description="Include answer-bearing fields (review/admin use only)"
    ),
):
    """
    Read-only: list engrams, scoped by what's provided.
      - no params            -> all engrams, every bubble/note
      - bubble_id only       -> all engrams in that bubble
      - bubble_id + note_id  -> engrams for that specific note

    Scope and attribute filters AND together: bubble_id/note_id/topic select
    where, state/severity/type/cognitive_level narrow what's returned (e.g.
    ?bubble_id=x&severity=high&type=mcq&cognitive_level=3).

    By default, answer-bearing fields are stripped so this is safe to
    serve directly to a student. Pass include_answers=true for a
    review/admin view that shows correct answers/mark schemes.
    """
    repo = request.app.state.note_registry

    if note_id is not None:
        if bubble_id is None:
            raise HTTPException(
                status_code=400, detail="note_id requires bubble_id to also be provided"
            )
        note = repo.get_note(note_id)
        if not note:
            raise HTTPException(status_code=404, detail=f"Note not found: {note_id}")
        if note.get("bubble_id") != bubble_id:
            raise HTTPException(
                status_code=400,
                detail=f"bubble_id {bubble_id} does not match note's bubble {note.get('bubble_id')}",
            )
        scope = {"bubble_id": bubble_id, "note_id": note_id}
    elif bubble_id is not None:
        scope = {"bubble_id": bubble_id}
    else:
        scope = {}

    if severity is not None and severity not in ("high", "medium", "low"):
        raise HTTPException(
            status_code=400, detail="severity must be one of: high, medium, low"
        )
    if engram_type is not None:
        if engram_type not in (
            "mcq",
            "flashcard",
            "short_question",
            "long_question",
        ):
            raise HTTPException(
                status_code=400,
                detail="type must be one of: mcq, flashcard, short_question, long_question",
            )
        engram_type = EngramType(engram_type)

    engrams = repo.get_engrams(
        user_id=user_id,
        note_id=note_id,
        bubble_id=bubble_id,
        topic=topic,
        state=state,
        severity=severity,
        cognitive_level=cognitive_level,
        engram_type=engram_type,
    )

    if include_answers:
        payload = [asdict(e) for e in engrams]
    else:
        payload = [_sanitize_for_presentation(e) for e in engrams]

    return {**scope, "count": len(engrams), "engrams": payload}


# NOTE: the two catch-all `/engrams/...` routes (`request_engram_generation`,
# `list_topic_engrams`) live at the BOTTOM of this file on purpose. Starlette
# resolves routes first-match-wins in registration order — a concrete path
# registered after a parameterized pattern that can absorb it NEVER runs. See
# the banner above `request_engram_generation`.


@router_engrams.get("/engrams/jobs/{bubble_id}/{note_id}")
def list_generation_jobs(bubble_id: str, note_id: str, request: Request):
    """Read-only: current pending/done/failed generation jobs for a note."""
    repo = request.app.state.note_registry
    # fetch_pending_generation_jobs only returns pending rows today —
    # if you want done/failed visibility here too, that needs a repo
    # method beyond what's on NoteEngramRepository currently (it only
    # exposes the pending-fetch, done-mark, failed-mark trio).
    jobs = repo.fetch_pending_generation_jobs(limit=50)
    return {"note_id": note_id, "jobs": [j for j in jobs if j["note_id"] == note_id]}


# CROSS-REPO CONTRACT ⇄ client LearningCenterApi.submit{Mcq,Flashcard,
# ShortQuestion,LongQuestion}: the client POSTs
# `/learn/engrams/{type}/{engram_id}/submit`. These four routes MUST stay
# registered BEFORE the parameterized catch-alls at the bottom of this file —
# `{engram_type}/{bubble_id}/{note_id}` otherwise absorbs every submit
# (`note_id="submit"` → 404 "Note not found: submit") and `{bubble_id}/{topic}`
# absorbs `/engrams/next/{type}`. Starlette is first-match-wins; ordering is
# part of the contract, not a style choice.


@router_engrams.post("/engrams/mcq/{engram_id}/submit")
def submit_mcq(
    engram_id: str,
    body: MCQSubmission,
    request: Request,
    user_id: str = Depends(get_current_user_id),
):
    repo = request.app.state.note_registry
    engram = repo.get_engram(engram_id)
    if not engram or engram.type.value != "mcq":
        raise HTTPException(404, f"MCQ engram not found: {engram_id}")
    attempt, mastery = submit_mcq_answer(
        repo,
        engram_id=engram_id,
        user_id=user_id,
        selected_option=body.selected_option,
        correct_option=engram.content.correct_option,  # server-side, not client-supplied
        target_cognitive_level=body.target_cognitive_level,
        attempt_id=body.attempt_id,
        attempted_at=body.attempted_at,
    )
    return {
        "attempt_id": attempt.id,
        "is_correct": attempt.score == 1.0,
        "mastery_state": mastery.state.value,
    }


# CROSS-REPO CONTRACT: wrong-key recovery (ADR-0011). MCQ only. The client
# sends no body and no user id — ownership is resolved from notes.user_id via
# get_engram_for_user. Every attempt on the engram is marked void, never
# regraded: scores and response rows stay intact for audit. The old engram is
# deactivated, its mastery row reset, and a replacement MCQ enqueued at the
# same cognitive level. Response keys are load-bearing for the client review
# screen: voided_attempt_ids, old_engram_id, status, note_id, engram_type,
# target_cognitive_level. No new engram id until generation completes.
@router_engrams.post("/engrams/mcq/{engram_id}/void-and-regenerate")
def void_and_regenerate_mcq(
    engram_id: str,
    request: Request,
    user_id: str = Depends(get_current_user_id),
):
    repo = request.app.state.note_registry
    result = void_and_regenerate(repo, engram_id=engram_id, user_id=user_id)
    if result is None:
        raise HTTPException(404, f"MCQ engram not found: {engram_id}")
    return result


@router_engrams.post("/engrams/flashcard/{engram_id}/submit")
def submit_flashcard(
    engram_id: str,
    body: FlashcardSubmission,
    request: Request,
    user_id: str = Depends(get_current_user_id),
):
    repo = request.app.state.note_registry
    attempt, mastery = submit_flashcard_rating(
        repo,
        engram_id=engram_id,
        user_id=user_id,
        rating=FlashcardRating(body.self_rating),
        target_cognitive_level=body.target_cognitive_level,
        attempt_id=body.attempt_id,
        attempted_at=body.attempted_at,
    )
    return {"attempt_id": attempt.id, "mastery_state": mastery.state.value}


@router_engrams.post("/engrams/long_question/{engram_id}/submit")
def submit_long_question(
    engram_id: str,
    body: LongQuestionSubmission,
    request: Request,
    user_id: str = Depends(get_current_user_id),
):
    """Async grading — returns immediately with a job to poll, doesn't score inline."""
    repo = request.app.state.note_registry
    attempt_id, job_id = submit_long_question_answer(
        repo,
        engram_id=engram_id,
        user_id=user_id,
        raw_answer=body.raw_answer,
        target_cognitive_level=body.target_cognitive_level,
        attempt_id=body.attempt_id,
        attempted_at=body.attempted_at,
    )
    return {"attempt_id": attempt_id, "job_id": job_id, "status": "pending_grading"}


@router_engrams.post("/engrams/short_question/{engram_id}/submit")
def submit_short_question(
    engram_id: str,
    body: ShortQuestionSubmission,
    request: Request,
    user_id: str = Depends(get_current_user_id),
):
    """Async grading — short answers are open-response, so this returns
    immediately with a job to poll and doesn't score inline (same contract as
    long_question). Each response is {question_index, raw_answer}."""
    repo = request.app.state.note_registry
    engram = repo.get_engram(engram_id)
    if not engram or engram.type.value != "short_question":
        raise HTTPException(404, f"Short-question engram not found: {engram_id}")
    attempt_id, job_id = submit_short_question_answers(
        repo,
        engram_id=engram_id,
        user_id=user_id,
        responses=[r.dict() for r in body.responses],
        target_cognitive_level=body.target_cognitive_level,
        attempt_id=body.attempt_id,
        attempted_at=body.attempted_at,
    )
    return {"attempt_id": attempt_id, "job_id": job_id, "status": "pending_grading"}


@router_engrams.get("/engrams/grading/jobs/{job_id}")
def get_grading_job_status(
    job_id: str,
    request: Request,
    user_id: str = Depends(get_current_user_id),
):
    """Poll an async grading job (long_question / short_question submissions
    return a job_id). Reports the job status; once status is 'done', includes
    the attempt's overall score and grader. Returns 404 if the job doesn't
    exist or isn't owned by the caller (404 rather than 403 to avoid leaking
    which job ids exist).

    CROSS-REPO CONTRACT ⇄ client LearningCenterApi.fetchGradingJob: the client
    polls THIS path (`/engrams/grading/jobs/{id}`) and branches on `status`
    (pending|processing|done|failed). Rename the route or a status value and
    client-side grades never resolve (it polls forever / 404s). `done` must carry
    `score`+`grader`."""
    repo = request.app.state.note_registry
    job = repo.get_grading_job(job_id)
    if not job or job["attempt_user_id"] != user_id:
        raise HTTPException(404, f"Grading job not found: {job_id}")

    result = {
        "job_id": job["job_id"],
        "attempt_id": job["attempt_id"],
        "status": job["status"],
        "error": job["error"],
        "created_at": job["created_at"],
        "completed_at": job["completed_at"],
    }
    if job["status"] == "done":
        result["score"] = job["attempt_score"]
        result["grader"] = job["attempt_grader"]
    return result


@router_engrams.get("/engrams/next/{engram_type}")
def get_next_engram(
    engram_type: str,
    request: Request,
    topic: str | None = None,
    user_id: str = Depends(get_current_user_id),
):
    fetchers = {
        "mcq": fetch_mcq,
        "flashcard": fetch_flashcards,
        "short_question": fetch_short_question,
        "long_question": fetch_long_questions,
    }
    fn = fetchers.get(engram_type)
    if not fn:
        raise HTTPException(400, f"Invalid engram type: {engram_type}")
    result = fn(request.app.state.note_registry, user_id, topic)
    if result is None:
        return {"status": "nothing_due"}
    return result


# ════════════════════════════════════════════════════════════════════════════
# CATCH-ALL `/engrams` ROUTES — REGISTRATION ORDER IS LOAD-BEARING.
#
# Starlette matches routes first-pattern-wins in registration order. Both
# routes below are multi-segment parameterized patterns that would silently
# swallow the concrete routes above them if registered earlier:
#
#   • POST /engrams/{engram_type}/{bubble_id}/{note_id}
#       matches `/engrams/mcq/{engram_id}/submit` with
#       note_id="submit" → the note lookup 404s "Note not found: submit"
#       and the real submit handler never runs.
#   • GET /engrams/{bubble_id}/{topic}
#       matches `/engrams/next/{engram_type}` → the topic-list handler runs
#       instead of get_next_engram (wrong payload, 200, no error).
#
# Do NOT move these above the concrete routes. Add new concrete routes ABOVE
# this banner. (This bug shipped once already — every submit 404'd with
# "Note not found: submit".)
# ════════════════════════════════════════════════════════════════════════════

# TODO: make target_cognitive_level responsive to the users current mastery
@router_engrams.post("/engrams/{engram_type}/{bubble_id}/{note_id}")
def request_engram_generation(
    engram_type: str,
    bubble_id: str,
    note_id: str,
    body: EngramGenerationRequest,
    request: Request,
    user_id: str = Depends(get_current_user_id),
):
    """
    Enqueue engram generation for a note. Does not generate inline —
    generation runs LLM calls per finding and belongs entirely in the
    background worker path (process_generation_queue), never in a
    request handler.

    Generation content (gaps, confused concepts, weak areas, etc.) is
    pulled automatically from the note's analysis JSON — nothing about
    what to target is passed in here.
    """
    valid_types = ["all", "mcq", "flashcard", "short_question", "long_question"]
    if engram_type not in valid_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid engram type. Must be one of: {valid_types}",
        )
    if not (1 <= body.target_cognitive_level <= 7):
        raise HTTPException(
            status_code=400, detail="target_cognitive_level must be between 1 and 7"
        )

    repo = request.app.state.note_registry
    note = repo.get_note(note_id)
    if not note:
        raise HTTPException(status_code=404, detail=f"Note not found: {note_id}")

    repo.queue_engram_generation(
        note_id=note_id,
        bubble_id=bubble_id,
        user_id=user_id,
        trigger="manual_request",
        target_cognitive_level=body.target_cognitive_level,
        target_type=engram_type,
        instructions=None,
    )
    return {"status": "queued", "note_id": note_id, "engram_type": engram_type}


@router_engrams.get("/engrams/{bubble_id}/{topic}")
def list_topic_engrams(
    bubble_id: str,
    topic: str,
    request: Request,
    user_id: str = Depends(get_current_user_id),
):
    """Read-only: engrams generated so far for a topic."""
    repo = request.app.state.note_registry
    engrams = repo.get_engrams(user_id=user_id, topic=topic)
    return {"topic": topic, "count": len(engrams), "engrams": engrams}
