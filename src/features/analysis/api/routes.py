"""Analysis HTTP routes: triggering, status, cached reads, archives."""

import logging
import re

logging.basicConfig(level=logging.INFO)
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    Header,
    HTTPException,
    Query,
    Request,
)

from features.prompts.rose import RosePrompts
from features.analysis.repository.archive import AnalysisArchiveInator, list_archived_note_ids
from features.analysis.service.chunk_analyser import hydrate_context_refs
from features.knowledgebase.repository.file_chunk_registry import (
    FileChunkRegisterInator,
)
from features.knowledgebase.repository.file_registry import FileRegisterInator
from features.filesystem.paths import CerebrumPaths
from features.notes.repository.note_chunk_registry import NoteChunkRegisterInator
from features.analysis.models.analysis import AnalysisResponse, CacheStatusResponse
from features.analysis.service.pipeline import active_analysis, passive_analysis
from features.cache.cache_inator import AnalysisCacheInator
from features.notes.service.note_util import NoteChunkerInator, _load_note, _load_note_skip_ink, _note_exists, read_note_overview, read_page_analysis

router_analysis = APIRouter(prefix="/learn", tags=["Learning Center API"])

logger = logging.getLogger(__name__)


def chunking_task(bubble_id: str, note_id: str) -> dict:
    # Was: building a flat `<note_id>.json` path and `.read_text()`-ing it
    # directly — broke once notes moved to folder-form storage. `_load_note`
    # is the shared storage-shape-aware loader (see note_util_inator.py).
    notes_dir = CerebrumPaths().note_root_dir(bubble_id)
    filename = f"{note_id}.json"
    note = _load_note(notes_dir, filename)
    # Pass the full note (not just page-0 content) so ALL pages get chunked.
    _, documents = NoteChunkerInator(generate_artifacts=True).chunk_note(
        note=note,
        note_id=note_id,
        bubble_id=bubble_id,
    )
    logger.info(f"[CHUNK TASK] Note {note_id} → {len(documents)} chunks registered")
    return {"note_id": note_id, "chunks": len(documents)}


# ============================================================================
# ACTIVE ANALYSIS
# ============================================================================


@router_analysis.get("/analysis_status/{note_id}")
def check_analysis_status(note_id: str, request: Request):
    status = request.app.state.note_registry.get_analysis_status(note_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"Note not found: {note_id}")
    return status


@router_analysis.post("/active_analysis/{bubble_id}/{filename}")
def run_active_analysis(
    request: Request, bubble_id: str, filename: str, background_tasks: BackgroundTasks
):
    # TODO: For now chunking is coupled to analysis, find alternative later
    note_id = filename.strip(".json")
    if not CerebrumPaths().chunked_note_file(bubble_id, note_id).exists():
        background_tasks.add_task(chunking_task, bubble_id, note_id)

    # Update note repo on status
    repo = request.app.state.note_registry
    repo.mark_analysis_status(filename, "pending")
    background_tasks.add_task(active_analysis, bubble_id, filename)
    return {"status": "pending", "bubble_id": bubble_id, "filename": filename}


# ============================================================================
# PASSIVE ANALYSIS - WITH CACHING
# ============================================================================


@router_analysis.get(
    "/passive_analysis/{bubble_id}/{filename}", response_model=AnalysisResponse
)
def run_passive_analysis(
    request: Request,
    bubble_id: str,
    filename: str,
    background_tasks: BackgroundTasks,
    force: bool = Query(False, description="Force re-analysis, bypass cache"),
):
    notes_dir = CerebrumPaths().note_root_dir(bubble_id)

    if not _note_exists(notes_dir, filename):
        raise HTTPException(status_code=404, detail=f"Note not found: {filename}")

    try:
        note = _load_note(notes_dir, filename)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to load note: {str(e)}")

    current_version = note.manifest.content_version
    cache_manager = AnalysisCacheInator(bubble_id=bubble_id, note_id=note.note_id)

    if not force:
        cached_analysis = cache_manager.get_cached_analysis(current_version)

        if cached_analysis:
            logger.info(f"Cache HIT for note {note.note_id} v{current_version}")
            return AnalysisResponse(
                status="completed",
                cached=True,
                version=current_version,
                analysis=cached_analysis,
                message="Retrieved from cache",
            )

        logger.info(f"Cache MISS for note {note.note_id} v{current_version}")
    else:
        logger.info(
            f"Force refresh requested for note {note.note_id} v{current_version}"
        )

    prompt = RosePrompts.get_prompt("rose_note_analyser")
    if not prompt:
        raise HTTPException(
            status_code=500, detail="Analysis prompt 'rose_note_analyser' not found"
        )

    logger.info(f"Scheduling analysis for note {note.note_id} v{current_version}")

    background_tasks.add_task(
        passive_analysis,
        bubble_id=bubble_id,  # ← added
        note=note,
        prompt=prompt,
    )
    request.app.state.note_registry.mark_analysed_inator(note_id=note.note_id)
    request.app.state.note_registry.mark_analysis_status(note.note_id, "pending")

    return AnalysisResponse(
        status="pending",
        cached=False,
        version=current_version,
        message="Analysis scheduled in background",
    )


# ============================================================================
# CACHE STATUS ENDPOINTS
# ============================================================================


@router_analysis.get(
    "/analysis_status/{bubble_id}/{filename}", response_model=CacheStatusResponse
)
def get_analysis_status(bubble_id: str, filename: str):
    notes_dir = CerebrumPaths().note_root_dir(bubble_id)

    if not _note_exists(notes_dir, filename):
        raise HTTPException(status_code=404, detail=f"Note not found: {filename}")

    try:
        note = _load_note(notes_dir, filename)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to load note: {str(e)}")

    current_version = note.manifest.content_version
    cache_manager = AnalysisCacheInator(bubble_id=bubble_id, note_id=note.note_id)
    cache_info = cache_manager.get_cache_info()

    if cache_info:
        cached_version = cache_info["content_version"]
        is_current = cached_version == current_version

        return CacheStatusResponse(
            exists=True,
            is_current=is_current,
            cached_version=cached_version,
            current_version=current_version,
            needs_update=not is_current,
            cached_at=cache_info["cached_at"],
        )

    return CacheStatusResponse(
        exists=False,
        is_current=False,
        current_version=current_version,
        needs_update=True,
    )


@router_analysis.delete("/invalidate_analysis_cache/{bubble_id}/{filename}")
def invalidate_analysis_cache(bubble_id: str, filename: str):
    notes_dir = CerebrumPaths().note_root_dir(bubble_id)

    if not _note_exists(notes_dir, filename):
        raise HTTPException(status_code=404, detail=f"Note not found: {filename}")

    try:
        note = _load_note(notes_dir, filename)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to load note: {str(e)}")

    cache_manager = AnalysisCacheInator(bubble_id=bubble_id, note_id=note.note_id)
    cache_manager.invalidate_cache()

    return {
        "detail": "Analysis cache invalidated",
        "note_id": note.note_id,
        "bubble_id": bubble_id,
    }


# ============================================================================
# CACHE MANAGEMENT
# ============================================================================
def _optional_user_id(
    request: Request, x_user_id: str | None = Header(default=None)
) -> str | None:
    """Identity if the caller supplied a valid one, else None.

    This endpoint predates auth and must keep serving analysis to anonymous
    local callers. It is only the newly-added per-user `suggested_readings`
    that requires an owner match; that's withheld when identity is absent.
    """
    user_id = getattr(request.state, "user_id", None) or x_user_id
    if not user_id:
        return None
    repo = request.app.state.note_registry
    return user_id if repo.get_user(user_id) else None


def _visible_context_refs(
    refs: list | None, user_id: str | None, org_ids: list[str] | None
) -> list[dict]:
    """Drop persisted refs the caller can no longer read.

    Retrieval is filtered when analysis runs, but refs are durable: a grant can
    be revoked afterwards, or a row can predate the filter. Anonymous local
    callers keep the legacy unfiltered behaviour (ADR-0001: local daemon is a
    trusted principal). Note-origin refs have no file fingerprint and are not
    produced by analysis, so they are not surfaced here.
    """
    clean = [dict(r) for r in (refs or []) if isinstance(r, dict)]
    if not clean or user_id is None:
        return clean
    fingerprints = [r["file_fingerprint"] for r in clean if r.get("file_fingerprint")]
    if not fingerprints:
        return []
    visible = set(
        FileRegisterInator().filter_visible(fingerprints, user_id, org_ids or [])
    )
    return [
        r for r in clean if r.get("file_fingerprint") in visible
    ]


def _collect_page_analyses(
    bubble_id: str,
    note_id: str,
    *,
    user_id: str | None = None,
    org_ids: list[str] | None = None,
) -> dict | None:
    """Read the CANONICAL per-page analysis (pages/<page_id>/analysis.json) +
    the note overview (manifest.json) and shape it for the client:

        {"chunks": [ {chunk_id, chunk_index, page_id, context_refs: [...],
                      chunk_diagnostics: [{chunk_id, chunk_excerpt, findings}]} ],
         "overview": {...}, "content_version": <v>, "cached_at": <iso>}

    CROSS-REPO CONTRACT: `context_refs` is canonical at `chunks[].context_refs`,
    never nested under `chunk_diagnostics[0]`. Each stored chunk becomes one
    "outer" record with a single diagnostic group, matching the client's
    flattener. `_attach_block_refs` stamps source_block_ids. Returns None if the
    note doesn't exist."""
    notes_dir = CerebrumPaths().note_root_dir(bubble_id)
    filename = f"{note_id}.json"
    if not _note_exists(notes_dir, filename):
        return None

    note = _load_note_skip_ink(notes_dir, filename)
    order = sorted(note.manifest.page_order.items(), key=lambda kv: kv[1])

    chunks: list[dict] = []
    content_version = None
    cached_at = None
    chunk_registry = FileChunkRegisterInator()
    for pid, _idx in order:
        page_analysis = read_page_analysis(notes_dir, filename, pid)
        if not page_analysis:
            continue
        content_version = page_analysis.get("content_version", content_version)
        cached_at = page_analysis.get("cached_at", cached_at)
        for ch in page_analysis.get("chunks", []):
            refs = hydrate_context_refs(
                [dict(r) for r in (ch.get("context_refs") or []) if isinstance(r, dict)],
                chunk_registry,
            )
            refs = _visible_context_refs(refs, user_id, org_ids)
            chunks.append(
                {
                    "chunk_id": ch.get("chunk_id"),
                    "chunk_index": ch.get("chunk_index"),
                    "page_id": pid,
                    # Canonical provenance location (CROSS-REPO CONTRACT).
                    "context_refs": refs,
                    "chunk_diagnostics": [
                        {
                            "chunk_id": ch.get("chunk_id"),
                            "chunk_excerpt": ch.get("chunk_excerpt", ""),
                            "findings": ch.get("findings", []),
                        }
                    ],
                }
            )

    overview = note.manifest.overview or read_note_overview(notes_dir, filename)
    return {
        "chunks": chunks,
        "overview": overview,
        "content_version": content_version,
        "cached_at": cached_at,
    }


@router_analysis.get("/fetch/analysis")
def get_cached_note_analysis(
    bubble_id: str,
    note_id: str,
    version: float,
    request: Request,
    user_id: str | None = Depends(_optional_user_id),
) -> list[dict] | None:
    data = _collect_page_analyses(
        bubble_id,
        note_id,
        user_id=user_id,
        org_ids=(
            request.app.state.note_registry.get_user_org_ids(user_id)
            if user_id
            else []
        ),
    )
    if data is None or not data["chunks"]:
        return None
    if version is not None and data["content_version"] != version:
        return None
    _attach_block_refs(note_id, data["chunks"])
    return data["chunks"]


def _attach_block_refs(note_id: str, chunks: list | None) -> None:
    """Stamp each chunk in-place with the block ids it covers
    (`source_block_ids`), joined from the chunk↔block registry table by the
    chunk's global `chunk_index`. This lets the client map a chunk's analysis
    back to specific blocks — tap-a-block → its findings. `page_id` is already
    set by the per-page reader; the page_map is only a legacy fallback.

    Block ids are POSITIONAL (`blk{i}`, the block's index within its page's
    children). Best-effort: any failure leaves the chunks unenriched rather than
    breaking the analysis fetch."""
    if not chunks:
        return
    try:
        registry = NoteChunkRegisterInator()
        page_map = registry.page_map(note_id)
    except Exception:
        logging.warning("block-ref enrichment skipped", exc_info=True)
        return
    for outer in chunks:
        try:
            idx = outer.get("chunk_index")
            if idx is None:  # legacy fallback: parse trailing int from chunk_id
                m = re.search(r"(\d+)\D*$", str(outer.get("chunk_id", "")))
                if not m:
                    continue
                idx = int(m.group(1))
            outer["source_block_ids"] = [
                b["block_id"] for b in registry.blocks_for_chunk(note_id, idx)
            ]
            if not outer.get("page_id"):
                page_id = page_map.get(idx)
                if page_id is not None:
                    outer["page_id"] = page_id
        except Exception:
            continue


@router_analysis.get("/fetch/analysis/full")
def get_full_cached_analysis(
    bubble_id: str,
    note_id: str,
    request: Request,
    current_version: float | None = None,
    user_id: str | None = Depends(_optional_user_id),
) -> dict | None:
    """
    Return whatever analysis is cached (chunk_diagnostics + note_overview),
    regardless of the note's current content_version. Pass current_version
    to also get an is_current flag so the caller can show a staleness
    notice instead of just silently serving old content.

    `suggested_readings` is the canonical, context-grounded suggestion set
    (the same rows `/suggested-reading/note/...` serves). The client's gap
    rollup reads this instead of re-deriving readings from
    `note_overview.suggested_sources`, so display and resolution can't drift.
    """
    data = _collect_page_analyses(
        bubble_id,
        note_id,
        user_id=user_id,
        org_ids=(
            request.app.state.note_registry.get_user_org_ids(user_id)
            if user_id
            else []
        ),
    )
    if data is None or not data["chunks"]:
        return None

    cached_version = data["content_version"]
    chunks = data["chunks"]
    _attach_block_refs(note_id, chunks)

    repo = request.app.state.note_registry
    note_row = repo.get_note(note_id) or {}
    # Suggestions are per-user. Only the note's owner sees them; a note that
    # belongs to someone else still returns analysis (existing behaviour) but
    # never another user's KB filenames/snippets.
    suggested_readings = (
        repo.list_suggestions(user_id, note_id)
        if user_id and note_row.get("user_id") == user_id
        else []
    )

    return {
        "chunk_diagnostics": chunks,
        "note_overview": data["overview"],
        "suggested_readings": suggested_readings,
        "cached_version": cached_version,
        "cached_at": data["cached_at"],
        "is_current": (
            current_version is not None and cached_version == current_version
        ),
    }


@router_analysis.get("/archive/{bubble_id}/{note_id}")
def get_archived_analysis(bubble_id: str, note_id: str):
    notes_dir = CerebrumPaths().note_root_dir(bubble_id)
    filename = f"{note_id}.json"
    if not _note_exists(notes_dir, filename):
        raise HTTPException(status_code=404, detail=f"Note not found: {note_id}")

    try:
        note = _load_note(notes_dir, filename)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to load note: {str(e)}")

    archive_path = CerebrumPaths().note_archive_path(bubble_id=bubble_id)
    archive_manager = AnalysisArchiveInator(
        note=note, archives_path=str(archive_path), chunks=[]
    )

    result = archive_manager.archive_browser_inator(bubble_id)
    if result is None or note_id not in result:
        raise HTTPException(
            status_code=404, detail=f"No archive found for note: {note_id}"
        )

    return result[note_id]


@router_analysis.get("/archive/{bubble_id}")
def list_bubble_archives(bubble_id: str):
    archive_path = CerebrumPaths().note_archive_path(bubble_id=bubble_id)
    note_ids = list_archived_note_ids(str(archive_path))
    return {
        "bubble_id": bubble_id,
        "count": len(note_ids),
        "note_ids": note_ids,
    }


@router_analysis.delete("/archive/clear/{bubble_id}")
def clear_bubble_cache(bubble_id: str, note_id: str):
    notes_dir = CerebrumPaths().note_root_dir(bubble_id)
    filename = f"{note_id}.json"
    if not _note_exists(notes_dir, filename):
        raise HTTPException(status_code=404, detail=f"Note not found: {note_id}")

    try:
        note = _load_note(notes_dir, filename)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to load note: {str(e)}")

    archive_path = CerebrumPaths().note_archive_path(bubble_id=bubble_id)
    AnalysisArchiveInator(
        note=note, archives_path=str(archive_path), chunks=[]
    ).archive_cleaner_inator()
    raise HTTPException(
        status_code=501, detail="Bulk cache clearing not yet implemented"
    )
