"""
api.routes_suggested_reading — suggested-reading endpoints (gap 3).

Phase 0: KB-first, offline. `GET /suggested-reading/note/{bubble_id}/{note_id}`
is read-through: candidates stamped with the note's current seed hash come
straight from the DB; a changed overview (or ?refresh=true) re-runs the search
and re-persists. `GET /suggested-reading/list` reads back persisted suggestions.
Accept/dismiss + external providers arrive in later phases.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from features.knowledgebase.service.manager import KnowledgebaseManager
from features.suggested_reading.service.orchestrator import build_seed_from_overview, hash_seed, suggest
from features.user.service.context import build_effective_profile, get_current_user_id
from features.suggested_reading.service import license_policy
from features.filesystem.paths import CerebrumPaths
from features.notes.service.note_util import _load_note, read_note_context_refs, read_note_overview
from features.suggested_reading.sources.kb_source_inator import _MAX_L2_DISTANCE

logger = logging.getLogger(__name__)

router_suggested_reading = APIRouter(
    prefix="/suggested-reading", tags=["suggested-reading"]
)


def _load_overview(bubble_id: str, note_id: str):
    """(note_overview, resolved_note_id) for the note's current analysis, or
    (None, note_id) if the note or its analysis isn't available yet.

    Reads `manifest.json["overview"]` — the cross-chunk synthesis written by
    _run_chunk_analysis. Not a chunk cache file: chunks carry findings only,
    so there is no per-chunk overview to seed a search from."""
    try:
        filename = note_id if note_id.endswith(".json") else f"{note_id}.json"
        notes_dir = CerebrumPaths().note_root_dir(bubble_id)
        note = _load_note(notes_dir, filename)
        overview = read_note_overview(notes_dir, filename) or note.manifest.overview
        return overview or None, note.note_id
    except Exception as e:
        logger.info(
            "suggested-reading: no analysis overview for %s/%s: %s",
            bubble_id,
            note_id,
            e,
        )
        return None, note_id


def _load_context_refs(bubble_id: str, note_id: str) -> list[dict]:
    """The note's analysis retrieval union, or [] when unavailable."""
    try:
        filename = note_id if note_id.endswith(".json") else f"{note_id}.json"
        notes_dir = CerebrumPaths().note_root_dir(bubble_id)
        return read_note_context_refs(notes_dir, filename)
    except Exception as e:
        logger.info(
            "suggested-reading: no context refs for %s/%s: %s",
            bubble_id,
            note_id,
            e,
        )
        return []


def _resolve_citation(
    *,
    query: str,
    repo,
    file_registry,
    manager,
    user_id: str,
    note_id: str | None = None,
) -> dict:
    """Resolve a citation string to a visible KB document.

    Resolution is by the citation text itself — the old client path called the
    note-seeded `/note/...` endpoint and opened the first KB row, which is a
    different question ("what is relevant to this note") from "where is the
    document the model cited". First try an exact/substring match against the
    note's canonical suggestions (they already carry a fingerprint + page);
    otherwise search the KB with the citation text and apply the same access
    filter + relevance floor as suggestion generation.
    """
    needle = (query or "").strip().lower()

    if note_id and needle:
        for row in repo.list_suggestions(user_id, note_id):
            title = (row.get("title") or "").strip().lower()
            if not title:
                continue
            # Exact, or the citation names the title. A short title being a
            # substring of a longer citation ("AI" in "said") is not a match.
            if not (row.get("file_fingerprint") or row.get("url")):
                continue  # advisory row — nothing resolvable here
            if (
                needle == title
                or needle in title
                or (len(title) >= 5 and title in needle)
            ):
                return {
                    "found": True,
                    "title": row.get("title"),
                    "file_fingerprint": row.get("file_fingerprint"),
                    "page": row.get("page"),
                    "snippet": row.get("snippet") or "",
                    "source": row.get("source") or "knowledgebase",
                    "in_kb": bool(row.get("in_kb")),
                    "url": row.get("url"),
                }

    if not needle:
        return {"found": False, "query": query}

    hits = manager.search_across_collections(query=query, k=5)
    by_fp: dict[str, dict] = {}
    for hit in hits:
        distance = hit.get("distance")
        if not isinstance(distance, (int, float)) or distance > _MAX_L2_DISTANCE:
            continue
        meta = hit.get("metadata") or {}
        fp = meta.get("file_fingerprint")
        if not fp:
            continue
        slot = by_fp.get(fp)
        if slot is None or distance < slot["distance"]:
            by_fp[fp] = {"hit": hit, "distance": distance}

    if not by_fp:
        return {"found": False, "query": query}

    visible = set(
        file_registry.filter_visible(
            list(by_fp), user_id, repo.get_user_org_ids(user_id)
        )
    )
    for fp, slot in sorted(by_fp.items(), key=lambda kv: kv[1]["distance"]):
        if fp not in visible:
            continue
        hit = slot["hit"]
        meta = hit.get("metadata") or {}
        info = file_registry.get_by_fingerprint(fp) or {}
        page = meta.get("pdf_page_start")
        return {
            "found": True,
            "title": info.get("original_name")
            or info.get("sanitized_name")
            or fp,
            "file_fingerprint": fp,
            "page": page if isinstance(page, int) and page > 0 else None,
            "snippet": (hit.get("content") or "")[:280],
            "source": "knowledgebase",
            "in_kb": True,
        }
    return {"found": False, "query": query}


@router_suggested_reading.get("/resolve")
def resolve_citation(
    request: Request,
    q: str = Query(..., min_length=1, description="Citation text to resolve."),
    note_id: str | None = Query(
        None, description="Optional note whose canonical suggestions to match first."
    ),
    user_id: str = Depends(get_current_user_id),
):
    """Resolve a citation string (e.g. 'CLRS') to a KB document by its text.

    This is deliberately not the note-seeded `/note/...` search: a citation
    asks "where is this document", not "what is relevant to this note". A
    canonical suggestion whose title matches is returned directly; otherwise
    the citation is used as the search query, with the same visibility and
    relevance-floor rules as suggested-reading generation.
    """
    repo = request.app.state.note_registry
    return _resolve_citation(
        query=q,
        repo=repo,
        file_registry=request.app.state.file_registry,
        manager=KnowledgebaseManager(),
        user_id=user_id,
        note_id=note_id,
    )


@router_suggested_reading.get("/note/{bubble_id}/{note_id}")
def suggest_for_note(
    bubble_id: str,
    note_id: str,
    request: Request,
    user_id: str = Depends(get_current_user_id),
    include_external: bool = Query(
        False, description="Also query free external providers (needs network)."
    ),
    refresh: bool = Query(
        False,
        description="Force a fresh search even when the cached candidates "
        "still match this note's overview.",
    ),
):
    """Suggested readings for a note, seeded from its analysis. KB-first
    (offline); pass include_external=true to also pull free OER/academic sources.

    Read-through: candidates whose seed_hash matches the note's current
    overview are returned as-is (one SELECT — no search, no write). A changed
    overview (the analysis precompute re-stamps them), include_external, or
    refresh=true re-runs the search and re-persists the candidates. Zero
    candidates (never run, or all dismissed) re-runs too — same self-healing
    with a grown KB as before the hash existed. Returns [] (with a hint) if
    the note hasn't been analysed yet."""
    repo = request.app.state.note_registry
    file_registry = request.app.state.file_registry

    overview, resolved_id = _load_overview(bubble_id, note_id)
    if not overview:
        return {
            "note_id": resolved_id,
            "suggestions": [],
            "message": "No analysis available yet — run analysis first.",
        }

    context_refs = _load_context_refs(bubble_id, resolved_id)
    seed = build_seed_from_overview(overview, context_refs=context_refs)
    seed_hash = hash_seed(seed)

    if not refresh and not include_external:
        cached = repo.list_suggestions(user_id, resolved_id)
        candidates = [s for s in cached if s.get("status") == "candidate"]
        # Fresh = candidates exist AND every one was written from this very
        # seed (NULL/older hash → mismatch → re-run). Dismissed rows don't
        # block a re-run; they're kept by replace_candidate_suggestions.
        if candidates and all(s.get("seed_hash") == seed_hash for s in candidates):
            return {
                "note_id": resolved_id,
                "seed": {
                    "topic": seed.topic,
                    "weak_areas": seed.weak_areas,
                    "knowledge_gaps": seed.knowledge_gaps,
                },
                "suggestions": cached,
            }

    # Domain of the note (its own subject area) feeds the cross-domain
    # penalty in the KB source; empty/unknown → None → penalty never applies.
    note_domain = ((repo.get_note(resolved_id) or {}).get("domain") or None)
    manager = KnowledgebaseManager()
    org_ids = repo.get_user_org_ids(user_id)
    effective = build_effective_profile(repo, user_id)
    suggestions = suggest(
        repo,
        seed=seed,
        seed_ref=resolved_id,
        user_id=user_id,
        manager=manager,
        file_registry=file_registry,
        org_ids=org_ids,
        include_external=include_external,
        effective_profile=effective,
        seed_hash=seed_hash,
        note_domain=note_domain,
    )
    return {
        "note_id": resolved_id,
        "seed": {
            "topic": seed.topic,
            "weak_areas": seed.weak_areas,
            "knowledge_gaps": seed.knowledge_gaps,
        },
        "suggestions": suggestions,
    }


@router_suggested_reading.get("/list")
def list_suggestions(
    request: Request,
    seed_ref: str | None = None,
    user_id: str = Depends(get_current_user_id),
):
    """Read back a user's persisted suggestions (optionally for one seed)."""
    repo = request.app.state.note_registry
    return {"suggestions": repo.list_suggestions(user_id, seed_ref)}


def _owned_suggestion(repo, user_id: str, suggestion_id: str) -> dict:
    sug = repo.get_suggestion(suggestion_id)
    if not sug or sug.get("user_id") != user_id:
        # 404 (not 403) so we don't reveal that someone else's id exists.
        raise HTTPException(status_code=404, detail="Suggestion not found")
    return sug


@router_suggested_reading.post("/accept/{suggestion_id}")
def accept_suggestion(
    suggestion_id: str,
    request: Request,
    user_id: str = Depends(get_current_user_id),
):
    """Accept a suggestion.

    - KB reading (already in the KB): just pin it as 'accepted'.
    - External reading: the license decides — 'ingest' (fetch→embed into the
      KB) vs 'pointer' (surface the link only). Phase 0/1 records the decision;
      the actual fetch+embed lands with the external providers (Phase 2), which
      is where there's real content and a live embed to run it through.
    """
    repo = request.app.state.note_registry
    sug = _owned_suggestion(repo, user_id, suggestion_id)

    if sug.get("in_kb"):
        repo.set_suggestion_status(suggestion_id, "accepted")
        return {"id": suggestion_id, "status": "accepted", "in_kb": True}

    action, reason = license_policy.decide(sug.get("license"))
    if action == "pointer":
        repo.set_suggestion_status(suggestion_id, "pointer")
        return {"id": suggestion_id, "status": "pointer", "reason": reason}

    # Ingestable per license → fetch the content and graduate it into the KB.
    # Guarded: if fetch or embed fails (e.g. no embedding service, unfetchable
    # URL, HTML with trafilatura missing), keep 'accepted' as recorded intent
    # rather than 500 — the user's accept still stands.
    from features.knowledgebase.service.ingest import ingest_external_document
    from features.suggested_reading.service.content_fetch import fetch_as_markdown

    try:
        md = fetch_as_markdown(sug.get("url"))
        if not md:
            repo.set_suggestion_status(suggestion_id, "accepted")
            return {
                "id": suggestion_id,
                "status": "accepted",
                "reason": reason,
                "note": "accepted, but content could not be fetched yet",
            }
        fp = ingest_external_document(
            markdown_text=md,
            title=sug["title"],
            file_registry=request.app.state.file_registry,
            source=sug.get("source", "external"),
            url=sug.get("url"),
            license=sug.get("license"),
        )
        repo.set_suggestion_status(
            suggestion_id, "ingested", in_kb=True, file_fingerprint=fp
        )
        return {"id": suggestion_id, "status": "ingested", "file_fingerprint": fp}
    except Exception as e:
        logger.warning("ingest failed for %s: %s", suggestion_id, e)
        repo.set_suggestion_status(suggestion_id, "accepted")
        return {
            "id": suggestion_id,
            "status": "accepted",
            "reason": reason,
            "note": "accepted; ingestion into the KB failed (needs the embedding service)",
        }


@router_suggested_reading.post("/dismiss/{suggestion_id}")
def dismiss_suggestion(
    suggestion_id: str,
    request: Request,
    user_id: str = Depends(get_current_user_id),
):
    """Hide a suggestion (won't be replaced on the next candidate refresh)."""
    repo = request.app.state.note_registry
    _owned_suggestion(repo, user_id, suggestion_id)
    repo.set_suggestion_status(suggestion_id, "dismissed")
    return {"id": suggestion_id, "status": "dismissed"}
