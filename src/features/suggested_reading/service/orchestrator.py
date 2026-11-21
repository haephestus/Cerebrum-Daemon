"""
cerebrum_core.suggested_reading_inator
======================================
Domain orchestrator for suggested reading (gap 3).

Phase 0: KB-first, offline. Builds a Seed from a note's analysis overview
(topic + weak areas + confused links + knowledge gaps), runs the Tier-1
knowledge-base source, and persists the candidates. External (online) tiers and
the accept→ingest→KB loop arrive in later phases; the flow here is deliberately
provider-agnostic so they slot in without changing callers.
"""

from __future__ import annotations

import hashlib
import json
import logging

from features.suggested_reading.models.seed import Seed, SuggestedReading
from features.suggested_reading.sources.kb_source_inator import KnowledgeBaseSource

logger = logging.getLogger(__name__)

# Sources that are books/textbooks vs. short reference articles vs. papers —
# used to bias ranking toward a learner's effective profile.
_BOOK_SOURCES = {"openstax", "gutenberg", "doab", "ncbi_bookshelf"}
_PAPER_SOURCES = {"openalex", "semantic_scholar"}
_ARTICLE_SOURCES = {"wikipedia", "wikibooks"}


def _canonical_context_refs(refs: list[dict] | None) -> list[dict]:
    """Stable projection of the analysis retrieval refs for hashing/persistence.

    The raw refs carry per-chunk `ref` numbers and a source label; neither is
    stable across runs. Only the join key (fingerprint + chunk index), the
    location snapshot, and the note chunks that used the ref are retained.
    """
    out: list[dict] = []
    for ref in refs or []:
        if not isinstance(ref, dict):
            continue
        fp = ref.get("file_fingerprint")
        chunk_index = ref.get("chunk_index")
        if not fp or chunk_index is None:
            continue
        note_indices: list[int] = []
        for idx in ref.get("note_chunk_indices") or []:
            try:
                note_indices.append(int(idx))
            except (TypeError, ValueError):
                continue
        out.append(
            {
                "file_fingerprint": fp,
                "chunk_index": chunk_index,
                "pdf_page_start": ref.get("pdf_page_start"),
                "pdf_page_end": ref.get("pdf_page_end"),
                "byte_start": ref.get("byte_start"),
                "byte_end": ref.get("byte_end"),
                "note_chunk_indices": sorted(set(note_indices)),
            }
        )
    out.sort(key=lambda r: (r["file_fingerprint"], str(r["chunk_index"])))
    return out


def hash_seed(seed: Seed) -> str:
    """Stable freshness fingerprint for a Seed: sha256 over the canonical
    JSON of (topic, weak_areas, knowledge_gaps, context_refs). hashlib is used
    deliberately — Python's builtin hash() is salted per-process, so the
    route's re-run check would never match across daemon restarts.

    Context refs are part of the hash: if a re-analysis retrieves a different
    grounding set, the persisted candidates are stale even when the overview's
    weak areas happen to be unchanged."""
    payload = json.dumps(
        {
            "topic": seed.topic,
            "weak_areas": list(seed.weak_areas),
            "knowledge_gaps": list(seed.knowledge_gaps),
            "context_refs": _canonical_context_refs(seed.context_refs),
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_seed_from_overview(
    overview: dict | None,
    *,
    context_refs: list[dict] | None = None,
) -> Seed:
    """Distil a note-analysis `note_overview` into a search Seed. Confused
    links become 'A vs B' weak-area queries; knowledge gaps ride alongside.
    `context_refs` is the note's actual analysis retrieval set — the primary
    suggested readings are built from it, not only from the overview text."""
    overview = overview or {}
    cmap = overview.get("concept_map") or {}
    weak = list(cmap.get("weak_areas") or [])
    confused = [
        f'{c.get("concept_a")} vs {c.get("concept_b")}'
        for c in (cmap.get("confused_links") or [])
        if c.get("concept_a") and c.get("concept_b")
    ]
    gaps = list(overview.get("knowledge_gaps_summary") or [])
    return Seed(
        topic=overview.get("topic", "") or "",
        weak_areas=weak + confused,
        knowledge_gaps=gaps,
        context_refs=list(context_refs or []),
    )


def _to_row(r: SuggestedReading) -> dict:
    return {
        "title": r.title,
        "source": r.source,
        "url": r.url,
        "file_fingerprint": r.file_fingerprint,
        "license": r.license,
        "snippet": r.snippet,
        "reason": r.reason,
        "addresses": r.addresses,
        "score": r.score,
        "in_kb": r.in_kb,
        "page": r.page,
        "context_refs": _canonical_context_refs(r.context_refs),
        "addresses_findings": list(r.addresses_findings),
        "origin": r.origin,
    }


def _profile_bias(source: str, effective: dict | None) -> float:
    """Small ±0.1 nudge toward source types that suit the learner's effective
    profile: depth-first → books; breadth-first → articles; abstract → papers;
    concrete → textbooks. No profile → no bias."""
    if not effective:
        return 0.0
    axes = effective.get("axes") or {}

    def v(name: str) -> float:
        return (axes.get(name) or {}).get("effective", 0.0)

    bias = 0.0
    depth = v("breadth_depth")          # + depth, - breadth
    if source in _BOOK_SOURCES:
        bias += 0.1 * max(0.0, depth)
    if source in _ARTICLE_SOURCES:
        bias += 0.1 * max(0.0, -depth)
    abstraction = v("abstraction_concrete")  # + abstract, - concrete
    if source in _PAPER_SOURCES:
        bias += 0.1 * max(0.0, abstraction)
    if source in _BOOK_SOURCES:
        bias += 0.08 * max(0.0, -abstraction)  # concrete → textbooks
    return round(bias, 4)


def _rank(readings: list[SuggestedReading], effective: dict | None) -> list[SuggestedReading]:
    """Re-score: KB first ("from what the user has"), ingestable-license nudge,
    profile bias, then the provider's own relevance."""
    from features.suggested_reading.service import license_policy as lp

    for r in readings:
        final = r.score
        if r.origin == "context":
            final += 1.0                                   # actual analysis grounding wins
        elif r.in_kb:
            final += 0.5                                   # user's own material first
        elif lp.is_ingestable(r.license):
            final += 0.15                                  # can graduate into the KB
        final += _profile_bias(r.source, effective)
        r.score = round(final, 4)
    readings.sort(key=lambda r: r.score, reverse=True)
    return readings


def suggest_from_kb(
    repo,
    *,
    seed: Seed,
    seed_ref: str,
    user_id: str,
    manager,
    file_registry,
    org_ids: list,
    k: int = 3,
    limit: int = 12,
    persist: bool = True,
    seed_hash: str | None = None,
    note_domain: str | None = None,
) -> list[dict]:
    """Tier-1 suggestion run: KB search for `seed`, persist as candidates for
    `seed_ref`, return the stored rows (or the raw rows if persist=False).

    `seed_hash` (from `hash_seed`) is stamped on the persisted rows so the
    route can tell "candidates still match this note's current overview" from
    "the note was re-analysed since". `note_domain` feeds the cross-domain
    penalty when known (may be None — penalty then never applies).
    """
    src = KnowledgeBaseSource(manager, file_registry, user_id, org_ids)
    readings = src.search(seed, k=k, note_domain=note_domain)[:limit]
    rows = [_to_row(r) for r in readings]
    if not persist:
        return rows
    repo.replace_candidate_suggestions(user_id, seed_ref, rows, seed_hash=seed_hash)
    return repo.list_suggestions(user_id, seed_ref)


def suggest(
    repo,
    *,
    seed: Seed,
    seed_ref: str,
    user_id: str,
    manager,
    file_registry,
    org_ids: list,
    include_external: bool = False,
    enabled_providers: set | None = None,
    effective_profile: dict | None = None,
    k: int = 3,
    limit: int = 15,
    persist: bool = True,
    seed_hash: str | None = None,
    note_domain: str | None = None,
) -> list[dict]:
    """Full suggestion run: Tier-1 KB always, plus external providers when
    `include_external` (each degrades to [] offline/on error). Merges, ranks
    (KB-first + ingestable nudge + learning-profile bias), persists candidates.

    KB-only (the default) is offline-safe and cheap; external is opt-in because
    it costs network + latency. See `suggest_from_kb` for seed_hash/note_domain.
    """
    readings: list[SuggestedReading] = KnowledgeBaseSource(
        manager, file_registry, user_id, org_ids
    ).search(seed, k=k, note_domain=note_domain)

    if include_external:
        from features.suggested_reading.sources.registry import external_providers

        for provider in external_providers(enabled_providers):
            try:
                readings.extend(provider.search(seed, k=k))
            except Exception as e:  # a broken provider must not sink the run
                logger.warning("provider %s failed: %s", getattr(provider, "name", "?"), e)

    ranked = _rank(readings, effective_profile)[:limit]
    rows = [_to_row(r) for r in ranked]
    if not persist:
        return rows
    repo.replace_candidate_suggestions(user_id, seed_ref, rows, seed_hash=seed_hash)
    return repo.list_suggestions(user_id, seed_ref)
