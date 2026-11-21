"""Analysis pipeline: chunk analysis, synthesis, persistence, and entrypoints."""

import logging

from features.prompts.rose import RosePrompts
from features.filesystem.paths import CerebrumPaths
from features.notes.repository.note_chunk_registry import NoteChunkRegisterInator
from features.notes.models.storage import Note
from features.analysis.service.chunk_analyser import ChunkAnalyserInator
from features.notes.service.note_util import _load_note

logger = logging.getLogger(__name__)


def _synthesise_note_overview(
    bubble_id: str,
    note: Note,
    chunk_analyses: dict[int, dict],
    chunk_to_page: dict[int, str],
) -> tuple[dict | None, dict[str, dict]]:
    """Run the one cross-chunk synthesis pass. Returns (overview, page_overviews).

    Both None/empty when the pass fails — the caller must not overwrite a
    previously persisted overview with nothing. Never raises: a failed
    synthesis leaves the note's findings intact and the analysis usable, it
    just means no note-level verdict this run.
    """
    try:
        from features.prompts.rose import RosePrompts
        from features.analysis.service.synthesis import NoteSynthesiserInator

        prompt = RosePrompts.get_prompt("rose_note_synthesiser")
        if not prompt:
            logger.error("[SYNTH] prompt 'rose_note_synthesiser' not found")
            return None, {}

        return NoteSynthesiserInator(prompt).synthesise_inator(
            chunk_analyses=chunk_analyses,
            chunk_to_page=chunk_to_page,
            # Historical analyses drive progress/regressions only. The chunk
            # analyser already loaded the bubble archive for its own prompts;
            # re-deriving it here would duplicate I/O for one extra field.
            historical_data=None,
        )
    except Exception:
        logger.exception(
            "[SYNTH] note synthesis failed for %s — findings kept, no overview",
            note.note_id,
        )
        return None, {}


def _collect_context_refs(chunk_analyses: dict[int, dict]) -> list[dict]:
    """Union of the KB chunks each note chunk was analysed against.

    `context_refs` lives on each chunk's analysis, so the union has to be
    built here before the analyser goes out of scope. Deduplicate by
    (file_fingerprint, chunk_index) and collect the note chunk indices that
    used each ref — that is the provenance link suggestion generation needs
    to build readings from the *actual* analysis context rather than a fresh
    similarity search.
    """
    by_key: dict[tuple[str, int], dict] = {}
    for chunk_index in sorted(chunk_analyses):
        for ref in chunk_analyses[chunk_index].get("context_refs", []) or []:
            if not isinstance(ref, dict):
                continue
            fp = ref.get("file_fingerprint")
            kb_chunk = ref.get("chunk_index")
            if not fp or kb_chunk is None:
                continue
            key = (fp, kb_chunk)
            slot = by_key.get(key)
            if slot is None:
                slot = {**ref, "note_chunk_indices": []}
                by_key[key] = slot
            if chunk_index not in slot["note_chunk_indices"]:
                slot["note_chunk_indices"].append(chunk_index)
    return list(by_key.values())


def _run_chunk_analysis(bubble_id: str, note: Note, prompt: str) -> dict:
    """
    Canonical analysis engine — every analysis entrypoint (active or passive)
    funnels through this. There is no whole-note analysis path anymore;
    chunk-based is the only mode.

    Three stages, in order:
      1. per-chunk analysis   → chunk-scoped findings (`chunk_diagnostics`)
      2. cross-chunk synthesis→ note_overview (manifest.json) + page_overviews
      3. persistence          → per-page analysis.json, manifest.json, caches

    Stages 1 and 2 are strictly separated: a chunk sees one slice of the note
    and cannot produce a whole-note verdict, so it must not try.
    """
    registry = NoteChunkRegisterInator()
    note_chunks = registry.fetch_chunks_inator(note.note_id)
    if not note_chunks:
        logger.warning(f"No chunks in registry for note {note.note_id}")
        return {"error": "Note has no registered chunks — run chunking pipeline first"}

    if note.analyse_note is False:
        return {}

    analyser = ChunkAnalyserInator(
        bubble_id=bubble_id,
        note_id=note.note_id,
        note_chunks=note_chunks,
        note=note,
    )

    chunk_analyses: dict[int, dict] = {}
    errors: list[str] = []
    for result in analyser.chunk_stream_inator(prompt=prompt, top_k_chunks=5):
        if result.status == "error":
            logger.warning(f"Chunk {result.chunk_index} failed: {result.error}")
            errors.append(f"chunk_{result.chunk_index}: {result.error}")
        else:
            logger.info(f"Chunk {result.chunk_index} — {result.status}")
            chunk_analyses[result.chunk_index] = result.analysis

    if not chunk_analyses:
        logger.warning("No chunks analysed successfully")
        return {"error": "No chunks could be analysed", "details": errors}

    chunk_to_page = registry.page_map(note.note_id)

    # Cross-chunk synthesis — the ONLY producer of a note-level overview. It
    # runs after the chunk loop because it needs every chunk's findings; a
    # single chunk cannot judge the note. Returns None on failure, in which case
    # the previously persisted overview (if any) is left untouched rather than
    # overwritten with nothing.
    note_overview, page_overviews = _synthesise_note_overview(
        bubble_id, note, chunk_analyses, chunk_to_page
    )

    result = {
        "chunk_diagnostics": [
            finding
            for idx in sorted(chunk_analyses)
            for finding in chunk_analyses[idx].get("chunk_diagnostics", [])
        ],
        "note_overview": note_overview or {},
        # The exact KB chunks the chunk analyses were grounded against. The
        # suggestion precompute consumes this so suggested readings are built
        # from what the analysis actually read, not just its conclusions.
        "context_refs": _collect_context_refs(chunk_analyses),
        "metadata": {
            "note_id": note.note_id,
            "bubble_id": bubble_id,
            "content_version": note.manifest.content_version,
            "note_title": note.manifest.title,
            "chunks_count": len(note_chunks),
            "errors": errors,
        },
    }

    # Page-aware analysis is the CANONICAL output: group chunk results by page
    # and write each page's analysis.json into its folder, and the note-level
    # overview into manifest.json. Best-effort — never break the analysis flow.
    #
    # Per-page shape (what the display routes read back):
    #   { page_id, note_id, content_version, cached_at,
    #     chunks: [ { chunk_id: "<page_id>-chunk<local>",  # page-scoped, display
    #                 chunk_index: <global>,               # registry join key
    #                 chunk_excerpt: "...",                # ONCE per chunk
    #                 findings: [ ... ],                   # flattened
    #                 context_refs: [ ... ] } ],          # retrieval provenance
    #     page_overview: { ... } }                         # synthesised, per page
    #
    # `context_refs` is copied verbatim from the chunk's analysis — it records
    # which KB chunks were the grounding context, and the reader needs those
    # page/byte coordinates to open the source. It is an input fact, never
    # something this stage derives.
    try:
        from datetime import datetime as _dt

        from features.filesystem.paths import CerebrumPaths
        from features.notes.service.note_util import write_note_overview, write_page_analysis

        notes_root = CerebrumPaths().note_root_dir(bubble_id)
        filename = f"{note.note_id}.json"

        # note-level overview → manifest.json (general note data lives there).
        # Only written when synthesis actually produced one — a failed pass must
        # not blank out a good overview from a previous analysis of this note.
        if note_overview:
            write_note_overview(notes_root, filename, note_overview)
            # Keep the in-memory manifest in step with what we just wrote:
            # _update_profile_from_note_analysis and _precompute_kb_suggestions
            # run on this same `note` object and read manifest.overview.
            note.manifest.overview = note_overview
        else:
            logger.warning(
                "[ANALYSIS] No synthesised overview for note %s — manifest.json "
                "left as-is",
                note.note_id,
            )

        cv = note.manifest.content_version
        now_iso = _dt.now().isoformat()
        page_analyses: dict[str, dict] = {}
        page_local: dict[str, int] = {}  # per-page running chunk number
        for cidx in sorted(chunk_analyses):
            pid = chunk_to_page.get(cidx)
            if not pid:
                continue
            groups = chunk_analyses[cidx].get("chunk_diagnostics", []) or []
            # The analyser emits chunk_diagnostics as finding-groups, each with a
            # duplicated chunk_excerpt. Flatten to one record per chunk: findings
            # collected, excerpt kept once.
            findings: list = []
            excerpt = ""
            for g in groups:
                findings.extend(g.get("findings", []) or [])
                if not excerpt:
                    excerpt = g.get("chunk_excerpt", "") or ""
            local = page_local.get(pid, 0)
            page_local[pid] = local + 1
            bucket = page_analyses.setdefault(
                pid,
                {
                    "page_id": pid,
                    "note_id": note.note_id,
                    "content_version": cv,
                    "cached_at": now_iso,
                    "chunks": [],
                    "page_overview": {},
                },
            )
            bucket["chunks"].append(
                {
                    "chunk_id": f"{pid}-chunk{local}",
                    "chunk_index": cidx,
                    "chunk_excerpt": excerpt,
                    "findings": findings,
                    "context_refs": chunk_analyses[cidx].get("context_refs", []),
                }
            )
        # Per-page overviews come from the synthesis pass (scoped to that
        # page's chunks), never from whichever chunk was analysed last.
        for pid, overview in page_overviews.items():
            if pid in page_analyses:
                page_analyses[pid]["page_overview"] = overview
        if page_analyses:
            write_page_analysis(notes_root, filename, page_analyses)
    except Exception:
        logger.debug("per-page analysis write skipped", exc_info=True)

    # Completion: this is where analysis results actually land in the system.
    # The current analysis is already up to date as version-keyed JSON (the
    # chunk cache written during chunk_stream_inator). Now (1) assign the
    # note's topic from the overview so mastery/engrams/planner can group on
    # it, and (2) persist this completed analysis into the queryable
    # vectorstore analysis cache for overview development. Best-effort: a
    # failure here is logged but doesn't discard the analysis result.
    _finalise_analysis(bubble_id, note, result)
    return result


def _finalise_analysis(bubble_id: str, note: Note, result: dict) -> None:
    """Persist side-effects of a completed analysis: topic assignment on the
    note (topic entity) and historical persistence of the overview/findings
    into the vectorstore analysis cache."""
    overview = result.get("note_overview") or {}
    findings = result.get("chunk_diagnostics") or []

    # (1) Assign the topic to the note via the topic entity.
    topic = overview.get("topic")
    if topic:
        try:
            from database.note_engram_repository import NoteEngramRepository

            resolved = NoteEngramRepository().assign_note_topic(note.note_id, topic)
            if resolved:
                logger.info(
                    "Assigned topic %r (id=%s) to note %s",
                    resolved["name"],
                    resolved["id"],
                    note.note_id,
                )
            else:
                logger.warning(
                    "Topic assignment skipped for note %s (note not registered?)",
                    note.note_id,
                )
        except Exception:
            logger.exception("Failed to assign topic for note %s", note.note_id)

    # (2) Historically persist the analysis into the vectorstore analysis cache.
    try:
        from features.cache.cache_inator import AnalysisVectorCacheInator

        AnalysisVectorCacheInator(note.note_id, bubble_id).persist(
            note.manifest.content_version, overview, findings
        )
    except Exception:
        logger.exception("Failed to persist analysis history for note %s", note.note_id)


def _update_profile_from_note_analysis(bubble_id: str, note) -> None:
    """Best-effort write-time learning-profile inference from a fresh note
    analysis. Resolves the note's owner (NoteStorage.user_id) and folds the
    analysis overview's structural signals (e.g. confused_links) into their
    inferred profile. Isolated + swallowed so it can never break analysis."""
    try:
        from features.user.service import profile_inference as lpi
        from database.note_engram_repository import NoteEngramRepository

        repo = NoteEngramRepository()
        # Owner lives in the notes table, not on NoteStorage.
        user_id = (repo.get_note(note.note_id) or {}).get("user_id")
        if not user_id:
            return
        # The synthesised overview lives on the note manifest (written by
        # _run_chunk_analysis just before this runs), not in any chunk's cache
        # file — chunks no longer carry one.
        overview = note.manifest.overview
        if not overview:
            return
        lpi.apply_note_analysis(repo, user_id, overview, note_id=note.note_id)
    except Exception:
        logger.debug("learning-profile note-analysis update skipped", exc_info=True)


def _precompute_kb_suggestions(
    bubble_id: str, note, context_refs: list[dict] | None = None
) -> None:
    """Best-effort: after analysis, precompute KB-first (offline) suggested
    readings for the note so they're ready when the client asks. External
    providers stay on-demand (they cost network); this only touches the KB.
    Stamps the seed_hash so the route's read-through serves these candidates
    without a fresh search. `context_refs` is the analysis retrieval union;
    the primary candidates are built from it. Never raises into analysis."""
    try:
        from features.knowledgebase.service.manager import KnowledgebaseManager
        from features.suggested_reading.service.orchestrator import (
            build_seed_from_overview,
            hash_seed,
            suggest,
        )
        from features.user.service.context import build_effective_profile
        from features.knowledgebase.repository.file_registry import FileRegisterInator
        from database.note_engram_repository import NoteEngramRepository

        repo = NoteEngramRepository()
        # Owner lives in the notes table, not on NoteStorage.
        note_row = repo.get_note(note.note_id) or {}
        user_id = note_row.get("user_id")
        if not user_id:
            return
        # Same source as the profile update: the synthesised overview on the
        # note manifest. Reading it from a chunk cache file would mean reading
        # an overview that no longer exists there.
        overview = note.manifest.overview
        if not overview:
            return
        seed = build_seed_from_overview(overview, context_refs=context_refs)
        suggest(
            repo,
            seed=seed,
            seed_ref=note.note_id,
            user_id=user_id,
            manager=KnowledgebaseManager(),
            file_registry=FileRegisterInator(),
            org_ids=repo.get_user_org_ids(user_id),
            include_external=False,  # offline-safe; external is on-demand
            effective_profile=build_effective_profile(repo, user_id),
            seed_hash=hash_seed(seed),
            note_domain=(note_row.get("domain") or None),
        )
    except Exception:
        logger.debug("kb suggested-reading precompute skipped", exc_info=True)


def active_analysis(bubble_id: str, filename: str) -> dict:
    # Was: reading `CerebrumPaths().note_path(...)` directly with
    # `.read_text()` — broke once notes moved to folder-form storage
    # (content.json + ink.json), since that path stopped existing for
    # any migrated note. `_load_note` is the shared, storage-shape-aware
    # loader used everywhere else (see note_util_inator.py) — this now
    # goes through the same path as bubble_router.py's endpoints instead
    # of re-deriving note storage layout itself.
    notes_dir = CerebrumPaths().note_root_dir(bubble_id)
    note = _load_note(notes_dir, filename)
    prompt = RosePrompts.get_prompt("rose_note_analyser")
    if not prompt:
        return {"error": "Prompt cannot be none"}
    try:
        logger.info(
            f"Starting active analysis (chunk) for note {note.note_id} "
            f"v{note.manifest.content_version}"
        )
        result = _run_chunk_analysis(bubble_id, note, prompt)
        _update_profile_from_note_analysis(bubble_id, note)
        _precompute_kb_suggestions(
            bubble_id, note, result.get("context_refs") or []
        )
        return result
    except Exception as e:
        logger.error(
            f"Failed chunk analysis for note {note.note_id}: {e}", exc_info=True
        )
        raise


def passive_analysis(
    bubble_id: str,
    note: Note,
    prompt: str,
) -> dict:
    logger.info(
        f"Starting passive analysis for note {note.note_id} v{note.manifest.content_version}"
    )
    result = _run_chunk_analysis(bubble_id, note, prompt)
    if not result:
        return {"result": "no analysis for this note"}
    _update_profile_from_note_analysis(bubble_id, note)
    _precompute_kb_suggestions(
        bubble_id, note, result.get("context_refs") or []
    )
    logger.info(f"Completed passive analysis for note {note.note_id}")
    return result
