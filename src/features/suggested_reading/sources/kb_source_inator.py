"""
features.suggested_reading.sources.kb_source_inator — Tier-1 suggested-reading provider over the local
knowledge base.

Offline: similarity search across the user's *visible* KB collections, grouped
to source documents. This is the primary tier ("first from what the user has").
Access is enforced with the same `file_registry.filter_visible` used by the KB
search route, so private files never leak into suggestions.

Relevance policy (deliberate: a wrong-document redirect is worse than none):
  * L2 floor — hits past [_MAX_L2_DISTANCE] are dropped, not just demoted.
  * rank scores use the distance-sorted merged list from
    `KnowledgebaseManager.search_across_collections`, so rank means relevance
    (collection iteration order is directory order and says nothing).
  * coverage — the raw score sums each addressed weak-area's best rank score,
    normalized by the query count: one lucky top hit can't beat a document
    that addresses most of the note's gaps.
  * deterministic bonuses/penalties — topic stems in the filename add; a
    cross-domain hit loses, when the note's own domain is known.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from features.suggested_reading.models.seed import Seed, SuggestedReading

logger = logging.getLogger(__name__)

# Relevance floor: L2 distance in the qwen3-embedding:0.6b space, calibrated
# 2026-10 against the live stores with the real seed queries of a
# search-algorithms note — the on-topic textbook sits at 0.79–0.96 while
# cross-domain noise (biology papers sharing the words "invariant"/
# "property") starts at 1.25. 1.1 keeps ~0.15 margin either side of that gap.
# Recalibrate if the embedding model changes (distances are model-specific).
_MAX_L2_DISTANCE = 1.1

# Deterministic filename bonus: distinct seed-topic stems found in the
# source document's original name. Model-free signal that "Search
# Algorithms" prefers the file literally named *Algorithms*.
_TITLE_BONUS_PER_STEM = 0.05
_TITLE_BONUS_CAP = 0.2

# Soft cross-domain penalty (not a hard filter: an off-domain doc may still
# be the best available material). Only applies when BOTH sides carry a
# domain — the note's domain column is not populated for every note.
_DOMAIN_PENALTY = 0.2

_STOPWORDS = frozenset(
    {"and", "the", "of", "in", "for", "vs", "a", "an", "to", "on", "with", "is"}
)


def _topic_stems(topic: str) -> set[str]:
    """Significant topic tokens, lightly stemmed ("algorithms"→"algorithm",
    "properties"→"property"). Short tokens and stopwords dropped so only
    real topical words count toward the filename bonus."""
    stems: set[str] = set()
    for tok in re.findall(r"[a-z0-9]+", topic.lower()):
        if len(tok) < 5 or tok in _STOPWORDS:
            continue
        if tok.endswith("ies"):
            tok = tok[:-3] + "y"
        elif tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        stems.add(tok)
    return stems


class KnowledgeBaseSource:
    name = "knowledgebase"
    requires_network = False

    def __init__(self, manager, file_registry, user_id: str, org_ids: list):
        self._manager = manager
        self._files = file_registry
        self._user_id = user_id
        self._org_ids = org_ids or []

    def search(
        self,
        seed: Seed,
        k: int = 3,
        note_domain: str | None = None,
    ) -> list[SuggestedReading]:
        """Return suggested readings in priority order.

        Context-origin rows come first: they are the exact KB chunks the
        note's analysis was grounded against. The gap-seeded similarity search
        runs second and is merged in by fingerprint, so a document that both
        grounded the analysis and matches a weak area appears once, with the
        context provenance intact.
        """
        context = self._context_readings(seed)
        gap = self._gap_readings(seed, k=k, note_domain=note_domain)
        merged = self._merge(context, gap)
        merged.sort(key=lambda r: (r.origin != "context", -r.score))
        return merged

    def _context_readings(self, seed: Seed) -> list[SuggestedReading]:
        """Build readings from the analysis's actual retrieval set.

        This is the fix for the old drift: suggested reading used to be a
        fresh similarity search seeded only from the overview's topic/weak
        areas, so it could recommend documents the analysis never read (and
        miss the ones it did). Here every ref the analysis used becomes a
        candidate, carrying the passage snippet and page captured at
        retrieval time.
        """
        groups: dict[str, list[dict]] = {}
        for ref in seed.context_refs or []:
            if not isinstance(ref, dict):
                continue
            fp = ref.get("file_fingerprint")
            if not fp:
                continue
            groups.setdefault(fp, []).append(ref)
        if not groups:
            return []

        # Re-apply the access filter: refs persisted before the analyser
        # started filtering can name a file this user cannot see. Never
        # surface one here.
        visible = set(
            self._files.filter_visible(list(groups), self._user_id, self._org_ids)
        )

        readings: list[SuggestedReading] = []
        for fp, refs in groups.items():
            if fp not in visible:
                continue
            info = self._doc_info(fp)
            title = info.get("original_name") or info.get("sanitized_name") or fp
            snippet = ""
            page = None
            for ref in refs:
                text = ref.get("snippet")
                if text and not snippet:
                    snippet = str(text)[:280]
                p = ref.get("pdf_page_start")
                if page is None and isinstance(p, int) and p > 0:
                    page = p
            readings.append(
                SuggestedReading(
                    title=title,
                    source=self.name,
                    snippet=snippet,
                    file_fingerprint=fp,
                    in_kb=True,
                    # Context refs carry which *note chunks* used the passage,
                    # not which weak area it addresses. Do not claim an
                    # addresses match we can't prove; a gap-search row for the
                    # same document contributes its real addresses in _merge.
                    addresses=[],
                    reason=(
                        "Retrieved as grounding context for this note's "
                        "analysis. Read the surrounding section to build depth."
                    ),
                    # Context rows outrank gap-search rows before `_rank` adds
                    # its bonuses; more grounded refs means a stronger signal.
                    score=round(1.0 + min(0.5, 0.1 * len(refs)), 4),
                    page=page,
                    context_refs=[dict(r) for r in refs],
                    origin="context",
                )
            )
        return readings

    def _gap_readings(
        self,
        seed: Seed,
        k: int = 3,
        note_domain: str | None = None,
    ) -> list[SuggestedReading]:
        # Accumulate at the DOCUMENT level (keyed by file_fingerprint): many
        # chunk hits across several weak-area queries collapse to one reading
        # per source document, carrying the best score + every area it addresses.
        queries = seed.queries()
        n_queries = max(1, len(queries))
        title_stems = _topic_stems(seed.topic)
        by_doc: dict[str, dict] = {}
        for query, addresses in queries:
            if not query.strip():
                continue
            try:
                hits = self._manager.search_across_collections(query=query, k=k)
            except Exception as e:
                logger.warning("KB suggested-reading search failed for %r: %s", query, e)
                continue
            for rank, hit in enumerate(hits):
                distance = hit.get("distance")
                if not isinstance(distance, (int, float)) or distance > _MAX_L2_DISTANCE:
                    continue  # past the relevance floor — no doc wins on this hit
                meta = hit.get("metadata") or {}
                fp = meta.get("file_fingerprint")
                if not fp:
                    continue  # can't identify/access-check the doc — skip
                score = 1.0 / (1 + rank)  # merged hits arrive distance-sorted
                slot = by_doc.setdefault(
                    fp,
                    {
                        "best_score": 0.0,
                        "hit_scores": {},
                        "addresses": set(),
                        "snippet": "",
                        "page": None,
                        "domain": hit.get("domain"),
                    },
                )
                if addresses:
                    # Best rank score THIS weak area got for this doc — the
                    # per-area max keeps repeat hits of the same area from
                    # inflating the sum.
                    area = slot["hit_scores"]
                    area[addresses] = max(area.get(addresses, 0.0), score)
                    slot["addresses"].add(addresses)
                if score > slot["best_score"]:
                    slot["best_score"] = score
                    # Page/domain of the doc's strongest hit — the client's
                    # reader opens at page (initialPageNumber), so only a
                    # stronger hit may replace it. 1-indexed pdf_page_start;
                    # None/0/absent means "no page info" and stays None.
                    page = meta.get("pdf_page_start")
                    slot["page"] = page if isinstance(page, int) and page > 0 else None
                    slot["domain"] = hit.get("domain") or slot["domain"]
                if not slot["snippet"]:
                    slot["snippet"] = (hit.get("content") or "")[:280]

        if not by_doc:
            return []

        # Access filter: only files this user (or one of their orgs) may see.
        visible = set(
            self._files.filter_visible(list(by_doc), self._user_id, self._org_ids)
        )

        readings: list[SuggestedReading] = []
        for fp, slot in by_doc.items():
            if fp not in visible:
                continue
            info = self._doc_info(fp)
            title = info.get("original_name") or info.get("sanitized_name") or fp
            readings.append(
                SuggestedReading(
                    title=title,
                    source=self.name,
                    snippet=slot["snippet"],
                    file_fingerprint=fp,
                    in_kb=True,
                    addresses=sorted(a for a in slot["addresses"] if a),
                    reason="Already in your knowledge base and relevant to your weak areas.",
                    score=round(
                        self._raw_score(
                            slot, title, title_stems, note_domain, n_queries
                        ),
                        4,
                    ),
                    page=slot["page"],
                    origin="kb_search",
                )
            )
        readings.sort(key=lambda r: r.score, reverse=True)
        return readings

    @staticmethod
    def _merge(
        context: list[SuggestedReading],
        gap: list[SuggestedReading],
    ) -> list[SuggestedReading]:
        """One row per document, context provenance winning.

        A document that grounded the analysis *and* matches a weak area keeps
        the context row (with its exact refs/page/snippet) and absorbs the
        gap row's addressed areas and any stronger score.
        """
        merged: dict[str, SuggestedReading] = {}
        for reading in context:
            key = reading.file_fingerprint or f"context:{reading.title}"
            merged[key] = reading
        for reading in gap:
            key = reading.file_fingerprint or f"kb:{reading.title}"
            existing = merged.get(key)
            if existing is None:
                merged[key] = reading
                continue
            existing.addresses = sorted(
                set(existing.addresses) | set(reading.addresses)
            )
            existing.score = max(existing.score, reading.score)
        return list(merged.values())

    @staticmethod
    def _raw_score(
        slot: dict,
        title: str,
        title_stems: set[str],
        note_domain: str | None,
        n_queries: int,
    ) -> float:
        """Coverage sum (each addressed area's best rank score, normalized by
        the SEED's query count, not the areas this doc happened to hit — so a
        doc addressing 1 of 7 gaps at rank 0 scores ~0.14, not 1.0) + filename
        bonus − cross-domain penalty."""
        raw = sum(slot["hit_scores"].values()) / n_queries
        name = title.lower()
        raw += min(
            sum(_TITLE_BONUS_PER_STEM for s in title_stems if s in name),
            _TITLE_BONUS_CAP,
        )
        doc_domain = slot.get("domain")
        if note_domain and doc_domain and doc_domain != note_domain:
            raw -= _DOMAIN_PENALTY
        return raw

    def _doc_info(self, fp: str) -> dict[str, Any]:
        try:
            return self._files.get_by_fingerprint(fp) or {}
        except Exception:
            return {}
