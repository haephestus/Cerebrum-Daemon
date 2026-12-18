"""
Background worker construction + standalone entrypoint (cloud/always-on deploys).

Runs the DB-backed grading + engram-generation drain loops without serving HTTP.
The file-processing queue is intentionally NOT started here: it is an in-memory
asyncio queue fed by the web process's upload routes, so it belongs with the API.

Usage:
    PYTHONPATH=src python -m features.worker
"""
from __future__ import annotations

import asyncio
import logging
import signal

from database.note_engram_repository import NoteEngramRepository
from features.engrams.grading.worker import SQLiteWorkerLoop, run_worker
from features.engrams.service.generation import run_generation_queue_worker
from features.filesystem.paths import CerebrumPaths
from features.notes.service.chunking_queue import file_processing_queue

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("cerebrum.worker")


def start_workers(
    note_registry, *, start_file_queue: bool
) -> tuple[asyncio.Task, asyncio.Task]:
    """Start background worker loops and return (generation_task, grading_task).

    Shared by the local in-process lifespan and the standalone worker process.
    The file-processing queue is an in-memory asyncio queue fed by upload
    routes, so it only makes sense in the web process; the standalone worker
    drains the DB-backed grading/generation queues only.
    """
    if start_file_queue:
        file_processing_queue.start()
    queue_task = asyncio.create_task(run_generation_queue_worker(note_registry))
    # vector_store/embedder are None — note-grading context comes from the
    # concrete cached->KB retriever (grading.context_retrieval), and the
    # answer-embedding/regression path is gated off until a concrete answer
    # vector store is supplied. use_cloud=None defers to should_use_cloud().
    grading_task = asyncio.create_task(
        run_worker(
            note_registry,
            vector_store=None,  # type: ignore[arg-type]
            embedder=None,  # type: ignore[arg-type]
            loop=SQLiteWorkerLoop(note_registry),
        )
    )
    return queue_task, grading_task


async def _run() -> None:
    CerebrumPaths().init_cerebrum_dirs()
    repo = NoteEngramRepository()
    generation_task, grading_task = start_workers(repo, start_file_queue=False)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            # Windows: add_signal_handler is unsupported on the default loop.
            signal.signal(sig, lambda *_: stop.set())

    logger.info("Worker running (generation + grading). Waiting for signal.")
    await stop.wait()

    for task in (generation_task, grading_task):
        task.cancel()
    for task in (generation_task, grading_task):
        try:
            await task
        except asyncio.CancelledError:
            pass
    logger.info("Worker stopped cleanly.")


def main() -> None:
    asyncio.run(_run())


if __name__ == "__main__":
    main()
