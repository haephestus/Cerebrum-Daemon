"""Engram generation: level-aware prompts and the generation queue worker."""

import asyncio
import logging
from typing import TYPE_CHECKING

from features.prompts.rose import RosePrompts
from cerebrum_core.constants import (
    FLASHCARD_SCHEMA,
    LONG_QUESTION_SCHEMA,
    MCQ_SCHEMA,
    SHORT_QUESTION_SCHEMA,
)
from features.engrams.core import mastery_service
from features.engrams.generator.engram_generator import EngramGenerator

if TYPE_CHECKING:
    from database.note_engram_repository import NoteEngramRepository

logger = logging.getLogger(__name__)


def generate_engram_for_level(
    bubble_id: str,
    note_id: str,
    engram_type: str,
    target_cognitive_level: int,
) -> list[dict]:
    """
    Mastery-triggered engram generation.

    Runs the same two-pass EngramGenerator flow as the base generators
    (_mcq_generator, _short_question_generator, etc.) but injects a level-aware
    prompt suffix so the output demands deeper cognitive engagement.

    All content-targeting (gaps, confused concepts, weak areas, student
    claims) is pulled automatically from the note's analysis JSON by
    EngramGenerator/_analysis_retriever — nothing about what to focus on
    is passed in here.

    Args:
        bubble_id:        Bubble the note belongs to.
        note_id:          Note to generate from.
        engram_type:      One of 'mcq' | 'flashcard' | 'short_question' | 'long_question'.
        target_cognitive_level:  Target Bloom level (1–7). Drives the prompt suffix.
    """
    schema_map = {
        "mcq": (MCQ_SCHEMA, "rose_mcq_generator"),
        "flashcard": (FLASHCARD_SCHEMA, "rose_flashcard_generator"),
        "short_question": (SHORT_QUESTION_SCHEMA, "rose_short_question_generator"),
        "long_question": (LONG_QUESTION_SCHEMA, "rose_long_question_generator"),
    }

    if engram_type not in schema_map:
        raise ValueError(
            f"Unknown engram_type '{engram_type}'. "
            f"Must be one of: {list(schema_map)}"
        )

    schema, prompt_key = schema_map[engram_type]
    base_prompt = RosePrompts.get_prompt(prompt_key)
    if base_prompt is None:
        raise RuntimeError(f"Prompt '{prompt_key}' not found in RosePrompts")

    level_suffix = LEVEL_SUFFIX.get(target_cognitive_level, "")
    augmented_prompt = base_prompt + level_suffix

    engram = EngramGenerator(
        bubble_id=bubble_id,
        note_id=note_id,
    )

    engram.target_cognitive_level = target_cognitive_level
    schema_id = schema["schema_id"]

    logger.info(
        "generate_engram_for_level: note=%s type=%s level=%d",
        note_id,
        engram_type,
        target_cognitive_level,
    )

    # Pass 1 — embedding model: RAG retrieval, caches results
    engram.retrieval_pass(
        engram_prompt=augmented_prompt,
        schema_id=schema_id,
    )
    # Pass 2 — chat model: reads from cache, produces long_question output
    outcomes = engram.generation_pass(
        schema_id=schema_id,
        engram_schema=schema,
    )
    return outcomes


# ---------------------------------------------------------------------------
# 1. MODULE-LEVEL CONSTANT  (paste near the top, after imports)
# ---------------------------------------------------------------------------

# Prompt suffixes appended to the base generator prompts when producing
# mastery-triggered engrams at a specific cognitive level. 7 levels:
# Remember/Understand/Apply/Analyse/Synthesise/Evaluate/Doctoral. All
# levels have explicit generation instructions — none are blank, since a
# blank suffix gives the model no signal about what "level 1" or "level 2"
# actually means beyond the base prompt.
LEVEL_SUFFIX: dict[int, str] = {
    1: (
        "\n\nGenerate questions that test RECALL only. The student must retrieve a "
        "fact, term, definition, or basic concept directly stated in the notes — "
        "define, list, name, identify, or state it verbatim or near-verbatim. "
        "Do not require explanation, application, or comparison. A correct answer "
        "should be gradable by exact or near-exact match to the source material."
    ),
    2: (
        "\n\nGenerate questions that require UNDERSTANDING, not just recall. The "
        "student must explain, describe, paraphrase, classify, or summarise the "
        "concept in their own words, or identify a correct example of it. The "
        "correct answer must demonstrate comprehension of meaning, not just "
        "recitation of the source text — reject answers that only copy the notes' "
        "phrasing without showing the idea has been understood."
    ),
    3: (
        "\n\nGenerate questions that require APPLYING this concept to new scenarios. "
        "The student must demonstrate they can use the knowledge, not just recall it. "
        "Do not ask for definitions."
    ),
    4: (
        "\n\nGenerate questions that require ANALYSING this concept — breaking it down, "
        "explaining why it occurs, identifying edge cases, and evaluating the underlying "
        "mechanism. Surface-level recall is not sufficient for a passing answer."
    ),
    5: (
        "\n\nGenerate questions that require SYNTHESISING this concept with at least one "
        "other concept from the source material. The student must propose or explain a "
        "connection that is not explicitly stated in the notes. "
        "A correct but isolated answer scores poorly."
    ),
    6: (
        "\n\nGenerate questions that require EVALUATING and CRITIQUING. The student must "
        "defend a position with evidence, identify the limitations of a given approach, "
        "and argue against at least one counterpoint. "
        "There is no single correct answer — assess quality of reasoning."
    ),
    7: (
        "\n\nGenerate DOCTORAL-LEVEL questions. Ask about open problems, research gaps, "
        "competing hypotheses, or novel applications not covered in the notes. "
        "The student is expected to reason at the frontier of the topic. "
        "Assess depth of independent thought, not factual recall."
    ),
}

LEVEL_NAME: dict[int, str] = {
    1: "recall",
    2: "understand",
    3: "apply",
    4: "analyse",
    5: "synthesise",
    6: "evaluate",
    7: "doctoral",
}

# ---------------------------------------------------------------------------
# 2. generate_engram_for_level()  (paste alongside _mcq_generator etc.)
# ---------------------------------------------------------------------------


def process_generation_queue(repo: "NoteEngramRepository", limit: int = 10) -> int:
    jobs = repo.fetch_pending_generation_jobs(limit=limit)
    if not jobs:
        return 0

    processed = 0
    for job in jobs:
        job_id = job["id"]
        try:
            note = repo.get_note(job["note_id"])
            if not note:
                repo.mark_generation_job_failed(job_id, "note not found in DB")
                logger.warning(
                    "Generation job %s skipped: note %s not found",
                    job_id,
                    job["note_id"],
                )
                continue

            bubble_id = note.get("bubble_id")
            if not bubble_id:
                repo.mark_generation_job_failed(job_id, "note has no bubble_id")
                logger.warning(
                    "Generation job %s skipped: note %s has no bubble_id",
                    job_id,
                    job["note_id"],
                )
                continue

            outcomes = generate_engram_for_level(
                bubble_id=bubble_id,
                note_id=job["note_id"],
                engram_type=job["target_type"],
                target_cognitive_level=int(job["target_cognitive_level"]),
            )

            succeeded = [o for o in outcomes if o["engram_id"] is not None]
            failed = [o for o in outcomes if o["engram_id"] is None]

            # Seed mastery=NEW rows for this job's target student. Without
            # this, a freshly generated engram is invisible to
            # scheduler.build_study_queue (which iterates EngramMastery
            # rows, not engrams) until the student has already attempted
            # it once — which never happens if they can't see it to
            # attempt it in the first place. mastery_service._update_mastery
            # still does the same lazy-create for the general case (an
            # engram a student reaches some other way); this just also
            # covers the queue-driven path where we already know exactly
            # who the engram is for.
            target_user_id = job.get("user_id")
            if target_user_id:
                seeded_engram_ids: set[str] = set()
                for outcome in succeeded:
                    eid = outcome["engram_id"]
                    if eid in seeded_engram_ids:
                        continue
                    seeded_engram_ids.add(eid)
                    if repo.get_mastery(eid, target_user_id) is None:
                        repo.upsert_mastery(
                            mastery_service.create_initial_mastery(eid, target_user_id)
                        )

            if not outcomes:
                # generation_pass had cache files but produced zero outcomes —
                # shouldn't happen given the loop structure above, but treat
                # defensively as a failure rather than a silent success.
                repo.mark_generation_job_failed(
                    job_id, "generation_pass returned no outcomes"
                )
                logger.error("Generation job %s failed: no outcomes produced", job_id)
                continue

            if not succeeded:
                error_summary = "; ".join(
                    o["error"] or "unknown error" for o in failed[:5]
                )
                repo.mark_generation_job_failed(
                    job_id,
                    f"all {len(failed)} item(s) failed: {error_summary}",
                )
                logger.error(
                    "Generation job %s failed: 0/%d items produced an engram",
                    job_id,
                    len(outcomes),
                )
                continue

            if failed:
                # Partial success: some engrams landed, some didn't. Marked
                # done since the job did produce usable content, but the
                # failures are logged loudly rather than swallowed.
                logger.warning(
                    "Generation job %s partially failed: %d/%d items succeeded",
                    job_id,
                    len(succeeded),
                    len(outcomes),
                )

            repo.mark_generation_job_done(job_id)
            processed += 1

            logger.info(
                "Generation job %s done: note=%s type=%s level=%d trigger=%s",
                job_id,
                job["note_id"],
                job["target_type"],
                job["target_cognitive_level"],
                job.get("trigger", "unknown"),
            )

        except Exception as exc:
            logger.error(
                "Generation job %s failed: %s",
                job_id,
                exc,
                exc_info=True,
            )
            repo.mark_generation_job_failed(job_id, str(exc))

    return processed


# ---------------------------------------------------------------------------
# Background poll loop for process_generation_queue.
#
# process_generation_queue existed but nothing called it — rows written by
# mastery_service.queue_engram_generation (on misconception detection and
# level promotion) just accumulated. This mirrors grading.worker.run_worker's
# poll shape so the two queues (grading_jobs, engram_generation_queue) are
# drained the same way; run this alongside grading.worker.run_worker in
# whatever process/lifespan hosts the background workers, e.g.:
#
#     asyncio.gather(
#         worker.run_worker(repo, vector_store, embedder, SQLiteWorkerLoop(repo)),
#         run_generation_queue_worker(repo),
#     )
# ---------------------------------------------------------------------------

GENERATION_QUEUE_POLL_INTERVAL = 60  # seconds
GENERATION_QUEUE_BATCH_SIZE = 10


async def run_generation_queue_worker(
    repo: "NoteEngramRepository",
    poll_interval: int = GENERATION_QUEUE_POLL_INTERVAL,
    limit: int = GENERATION_QUEUE_BATCH_SIZE,
) -> None:
    """Continuously drains engram_generation_queue via process_generation_queue.

    process_generation_queue() is synchronous end-to-end (file I/O in
    EngramGenerator plus blocking ollama_cloud_call/ollama_local_call calls),
    so each poll is pushed onto a worker thread rather than run inline —
    otherwise it would block this event loop for the duration of every
    generation job, same reasoning as ai_grading.call_grading_model's
    asyncio.to_thread wrapping.
    """
    logger.info(
        "Engram generation queue worker started (polling every %ds)", poll_interval
    )
    while True:
        try:
            n = await asyncio.to_thread(process_generation_queue, repo, limit)
            if n:
                logger.info("Generation queue: processed %d job(s)", n)
        except Exception:
            logger.exception("Generation queue poll failed")
        await asyncio.sleep(poll_interval)
