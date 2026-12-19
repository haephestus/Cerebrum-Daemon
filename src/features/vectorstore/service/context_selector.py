"""Post-retrieval structural selection for grounded context.

The vector store carries `file_fingerprint` and `chunk_index` but not the
structural fields needed to tell a body paragraph from an index entry. The
chunk registry does. This module joins the two after retrieval, drops
structurally useless zones, ranks the survivors, caps section dominance, and
optionally expands neighbors.

It deliberately does not query FAISS, run embeddings, translate queries, or
format prompts. Those belong to `RetrieverInator` and
`build_grounded_context`.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Callable, Sequence

from langchain_core.documents import Document

from features.knowledgebase.repository.file_chunk_registry import FileChunkRegisterInator
from features.knowledgebase.repository.file_registry import FileRegisterInator

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_MARKUP_CHARS = frozenset("|<>*#`")
_STOPWORDS = frozenset(
    "a an the of to in on for and or is are was were be been being what "
    "which who whom how why when where this that these those it its as at "
    "by from with about into over under can could should would do does did "
    "i me my we our you your they them their he she his her".split()
)


@dataclass(frozen=True)
class SelectionPolicy:
    """Structural selection rules. Counts are method arguments; rules live here."""

    # Hard exclusions. Never relaxed: an index entry is not an answer.
    blocked_zones: frozenset[str] = frozenset(
        {"index", "bibliography", "front_matter"}
    )
    # Soft exclusions. Used only when the allowed set can't fill top_k.
    soft_blocked_zones: frozenset[str] = frozenset({"appendix"})
    allowed_zones: frozenset[str] = frozenset({"body", "glossary"})

    max_per_section: int = 2
    max_per_file: int = 3
    neighbor_budget: int = 2
    neighbor_radius: int = 1

    header_penalty: float = 0.30
    question_bonus: float = 0.20
    section_match_bonus: float = 0.30
    markup_penalty: float = 0.30
    markup_ratio_threshold: float = 0.15
    unknown_zone_penalty: float = 0.10

    # Step 3 hooks. Empty in step 1.
    analysis_ref_bonus: float = 0.50
    same_file_bonus: float = 0.20
    attached_file_bonus: float = 0.30


CHAT_POLICY = SelectionPolicy()
# Chain mode keeps broader source-level continuity: more chunks per file and
# per section, plus more neighbors, while still dropping index/bibliography.
CHAIN_POLICY = SelectionPolicy(
    max_per_section=4,
    max_per_file=8,
    neighbor_budget=4,
)
ANALYSIS_POLICY = SelectionPolicy(max_per_section=3, neighbor_budget=1)


@dataclass
class _Candidate:
    doc: Document
    ref: tuple[str, int] | None
    row: dict | None
    doc_type: str | None
    rank: int = 0
    score: float = 0.0
    zone: str | None = None
    zone_decision: str = "allow"
    section_key: tuple = ()

    @property
    def fingerprint(self) -> str | None:
        return self.ref[0] if self.ref else None


def _doc_ref(doc: Document) -> tuple[str, int] | None:
    metadata = doc.metadata or {}
    fingerprint = metadata.get("file_fingerprint")
    chunk_index = metadata.get("chunk_index")
    if fingerprint is None or chunk_index is None:
        return None
    try:
        return (str(fingerprint), int(chunk_index))
    except (TypeError, ValueError):
        return None


def _tokens(text: str | None) -> set[str]:
    if not text:
        return set()
    return {
        token
        for token in _TOKEN_RE.findall(text.lower())
        if len(token) > 1 and token not in _STOPWORDS
    }


def _markup_ratio(text: str) -> float:
    if not text:
        return 0.0
    markup = sum(1 for char in text if char in _MARKUP_CHARS)
    return markup / len(text)


def _section_path(row: dict | None) -> tuple[str, ...]:
    if not row:
        return ()
    raw = row.get("section_path")
    if not raw:
        return ()
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return ()
    if not isinstance(parsed, list):
        return ()
    return tuple(str(part) for part in parsed if part)


def _section_key(row: dict | None, fallback: object) -> tuple:
    if not row:
        return ("__unresolved__", fallback)
    fingerprint = row.get("file_fingerprint")
    path = _section_path(row)
    if path:
        return (fingerprint, "path", path)
    chapter = row.get("chapter_title") or ""
    section = row.get("section_title") or ""
    if chapter or section:
        return (fingerprint, "titles", chapter, section)
    page = row.get("pdf_page_start")
    if page is not None:
        return (fingerprint, "page", page)
    return (fingerprint, "chunk", row.get("chunk_index"))


def _zone_decision(zone: str | None, policy: SelectionPolicy) -> str:
    if not zone:
        return "allow"  # unknown structure: keep, but score it down
    normalized = zone.lower()
    if normalized in policy.blocked_zones:
        return "block"
    if normalized in policy.allowed_zones:
        return "allow"
    if normalized in policy.soft_blocked_zones:
        return "soft"
    return "allow"


def _flatten_round_robin(routes: Sequence[Sequence[Document]]) -> list[Document]:
    """Interleave per-route results so route one can't fill every slot."""
    merged: list[Document] = []
    longest = max((len(route) for route in routes), default=0)
    for position in range(longest):
        for route in routes:
            if position < len(route):
                merged.append(route[position])
    return merged


class ContextSelectorInator:
    """Select structurally useful chunks from already-retrieved candidates."""

    def __init__(
        self,
        chunk_registry: FileChunkRegisterInator | None = None,
        file_registry: FileRegisterInator | None = None,
    ) -> None:
        self.chunk_registry = chunk_registry or FileChunkRegisterInator()
        self.file_registry = file_registry or FileRegisterInator()

    def select(
        self,
        routes: Sequence[Sequence[Document]],
        *,
        query_text: str,
        top_k: int,
        policy: SelectionPolicy = CHAT_POLICY,
        boost_refs: set[tuple[str, int]] | None = None,
        boost_files: set[str] | None = None,
        resolve_neighbor: Callable[[str, int], Document | None] | None = None,
    ) -> list[Document]:
        """Return up to `top_k` selected docs, plus neighbor expansion.

        `routes` is per-route result lists, not a flat list. The merge is
        round-robin so the first translated route can't monopolize the
        context. A flat list is passed as `[docs]`.
        """
        if top_k <= 0:
            return []

        merged = _flatten_round_robin(routes)
        if not merged:
            return []

        candidates = self._hydrate(merged)
        query_tokens = _tokens(query_text)

        allowed: list[_Candidate] = []
        soft: list[_Candidate] = []
        blocked_count = 0
        for rank, candidate in enumerate(candidates):
            candidate.rank = rank
            candidate.zone_decision = _zone_decision(candidate.zone, policy)
            if candidate.zone_decision == "block":
                blocked_count += 1
                continue
            candidate.score = self._score(
                candidate,
                query_tokens,
                policy,
                boost_refs or set(),
                boost_files or set(),
            )
            if candidate.zone_decision == "soft":
                soft.append(candidate)
            else:
                allowed.append(candidate)

        allowed.sort(key=lambda candidate: candidate.score, reverse=True)
        soft.sort(key=lambda candidate: candidate.score, reverse=True)

        logger.info(
            "[SELECT] candidates=%d allowed=%d soft=%d blocked=%d top_k=%d",
            len(candidates),
            len(allowed),
            len(soft),
            blocked_count,
            top_k,
        )

        if not allowed and not soft:
            return []

        max_per_file = policy.max_per_file
        distinct_files = {
            candidate.fingerprint
            for candidate in allowed
            if candidate.fingerprint
        }
        # A single-file KB shouldn't be capped at 3 and then under-filled.
        if len(distinct_files) <= 1:
            max_per_file = top_k

        selected: list[_Candidate] = []
        section_counts: dict[tuple, int] = {}
        file_counts: dict[str, int] = {}

        self._pick(
            allowed,
            top_k,
            policy.max_per_section,
            max_per_file,
            selected,
            section_counts,
            file_counts,
        )
        if len(selected) < top_k:
            self._pick(
                allowed,
                top_k,
                top_k,
                top_k,
                selected,
                section_counts,
                file_counts,
            )
        if len(selected) < top_k and soft:
            logger.info(
                "[SELECT] allowed zones under-filled (%d/%d); relaxing to soft-blocked zones",
                len(selected),
                top_k,
            )
            self._pick(
                soft,
                top_k,
                top_k,
                top_k,
                selected,
                section_counts,
                file_counts,
            )

        if resolve_neighbor and policy.neighbor_budget > 0 and selected:
            selected = self._expand_neighbors(selected, policy, resolve_neighbor)

        self._log_selection(selected)
        return [candidate.doc for candidate in selected]

    def select_chain(
        self,
        routes: Sequence[Sequence[Document]],
        *,
        query_text: str,
        top_k: int,
        policy: SelectionPolicy = CHAIN_POLICY,
        resolve_neighbor: Callable[[str, int], Document | None] | None = None,
    ) -> list[Document]:
        """Select then order chunks as a readable evidence chain.

        Relevance decides which files enter the chain and in what order. Inside
        each file, registry coordinates decide the order, so consecutive chunks
        stay together instead of being scattered by score.
        """
        selected = self.select(
            routes,
            query_text=query_text,
            top_k=top_k,
            policy=policy,
            resolve_neighbor=resolve_neighbor,
        )
        if not selected:
            return []

        route_order: dict[tuple[str, int], int] = {}
        for rank, doc in enumerate(_flatten_round_robin(routes)):
            ref = _doc_ref(doc)
            if ref is not None:
                route_order.setdefault(ref, rank)

        by_file: dict[str, list[_Candidate]] = {}
        unresolved: list[_Candidate] = []
        for candidate in self._hydrate(selected):
            if candidate.ref is None:
                unresolved.append(candidate)
                continue
            by_file.setdefault(candidate.ref[0], []).append(candidate)

        def file_rank(candidates: list[_Candidate]) -> int:
            return min(
                route_order.get(candidate.ref, 1_000_000)
                for candidate in candidates
                if candidate.ref is not None
            )

        def source_order(candidate: _Candidate) -> tuple:
            row = candidate.row or {}
            page = row.get("pdf_page_start")
            byte_start = row.get("byte_start")
            return (
                page is None,
                page or 0,
                byte_start is None,
                byte_start or 0,
                candidate.ref[1] if candidate.ref else 0,
            )

        ordered: list[_Candidate] = []
        for fingerprint in sorted(by_file, key=lambda fp: file_rank(by_file[fp])):
            ordered.extend(sorted(by_file[fingerprint], key=source_order))
        ordered.extend(unresolved)

        logger.info("[SELECT] chain ordered %d doc(s) across %d file(s)", len(ordered), len(by_file))
        return [candidate.doc for candidate in ordered]

    def _hydrate(self, docs: Sequence[Document]) -> list[_Candidate]:
        refs = [ref for ref in (_doc_ref(doc) for doc in docs) if ref]
        rows = self.chunk_registry.get_chunks(refs)

        doc_types: dict[str, str | None] = {}
        for fingerprint in {ref[0] for ref in refs}:
            row = self.file_registry.get_by_fingerprint(fingerprint)
            doc_types[fingerprint] = row.get("doc_type") if row else None

        candidates: list[_Candidate] = []
        for doc in docs:
            ref = _doc_ref(doc)
            row = rows.get(ref) if ref else None
            zone = None
            if row:
                zone = (row.get("zone") or "").lower() or None
            candidates.append(
                _Candidate(
                    doc=doc,
                    ref=ref,
                    row=row,
                    doc_type=doc_types.get(ref[0]) if ref else None,
                    zone=zone,
                    section_key=_section_key(row, id(doc)),
                )
            )
        return candidates

    @staticmethod
    def _score(
        candidate: _Candidate,
        query_tokens: set[str],
        policy: SelectionPolicy,
        boost_refs: set[tuple[str, int]],
        boost_files: set[str],
    ) -> float:
        score = 1.0 / (candidate.rank + 1)
        row = candidate.row or {}

        if candidate.zone is None:
            score -= policy.unknown_zone_penalty

        chunk_type = (row.get("chunk_type") or "").lower()
        if chunk_type == "header":
            score -= policy.header_penalty
        elif chunk_type == "question":
            score += policy.question_bonus

        title_tokens = _tokens(row.get("section_title")) | _tokens(
            row.get("chapter_title")
        )
        overlap = len(query_tokens & title_tokens)
        if overlap:
            score += min(policy.section_match_bonus, 0.10 * overlap)

        if _markup_ratio(candidate.doc.page_content) > policy.markup_ratio_threshold:
            score -= policy.markup_penalty

        if candidate.ref and candidate.ref in boost_refs:
            score += policy.analysis_ref_bonus
        if candidate.ref and boost_refs:
            ref_files = {ref[0] for ref in boost_refs}
            if candidate.ref[0] in ref_files and candidate.ref not in boost_refs:
                score += policy.same_file_bonus
        if candidate.ref and candidate.ref[0] in boost_files:
            score += policy.attached_file_bonus

        return score

    @staticmethod
    def _pick(
        candidates: Sequence[_Candidate],
        limit: int,
        max_per_section: int,
        max_per_file: int,
        selected: list[_Candidate],
        section_counts: dict[tuple, int],
        file_counts: dict[str, int],
    ) -> None:
        selected_ids = {id(candidate) for candidate in selected}
        for candidate in candidates:
            if len(selected) >= limit:
                return
            if id(candidate) in selected_ids:
                continue
            if section_counts.get(candidate.section_key, 0) >= max_per_section:
                continue
            fingerprint = candidate.fingerprint
            if fingerprint and file_counts.get(fingerprint, 0) >= max_per_file:
                continue
            selected.append(candidate)
            selected_ids.add(id(candidate))
            section_counts[candidate.section_key] = (
                section_counts.get(candidate.section_key, 0) + 1
            )
            if fingerprint:
                file_counts[fingerprint] = file_counts.get(fingerprint, 0) + 1

    def _expand_neighbors(
        self,
        selected: list[_Candidate],
        policy: SelectionPolicy,
        resolve_neighbor: Callable[[str, int], Document | None],
    ) -> list[_Candidate]:
        neighbor_refs: list[tuple[str, int]] = []
        for candidate in selected:
            if not candidate.ref:
                continue
            fingerprint, chunk_index = candidate.ref
            for delta in range(1, policy.neighbor_radius + 1):
                neighbor_refs.append((fingerprint, chunk_index - delta))
                neighbor_refs.append((fingerprint, chunk_index + delta))

        rows = self.chunk_registry.get_chunks(neighbor_refs)
        selected_refs = {candidate.ref for candidate in selected if candidate.ref}
        expanded: list[_Candidate] = []
        used = 0

        for candidate in selected:
            if not candidate.ref or used >= policy.neighbor_budget:
                expanded.append(candidate)
                continue

            fingerprint, chunk_index = candidate.ref
            before: list[_Candidate] = []
            after: list[_Candidate] = []

            for delta in range(1, policy.neighbor_radius + 1):
                for neighbor_index in (chunk_index - delta, chunk_index + delta):
                    ref = (fingerprint, neighbor_index)
                    if ref in selected_refs or ref not in rows:
                        continue
                    row = rows[ref]
                    if _zone_decision(row.get("zone"), policy) == "block":
                        continue
                    if not self._same_section(candidate.row, row):
                        continue
                    doc = resolve_neighbor(*ref)
                    if doc is None:
                        continue
                    neighbor = _Candidate(
                        doc=doc,
                        ref=ref,
                        row=row,
                        doc_type=candidate.doc_type,
                        score=candidate.score,
                        zone=(row.get("zone") or "").lower() or None,
                        section_key=_section_key(row, id(doc)),
                    )
                    if neighbor_index < chunk_index:
                        before.append(neighbor)
                    else:
                        after.append(neighbor)

            for neighbor in sorted(before, key=lambda item: item.ref[1]):
                if used >= policy.neighbor_budget:
                    break
                expanded.append(neighbor)
                selected_refs.add(neighbor.ref)
                used += 1
            expanded.append(candidate)
            for neighbor in sorted(after, key=lambda item: item.ref[1]):
                if used >= policy.neighbor_budget:
                    break
                expanded.append(neighbor)
                selected_refs.add(neighbor.ref)
                used += 1

        return expanded

    @staticmethod
    def _same_section(anchor: dict | None, neighbor: dict | None) -> bool:
        """Don't pull a neighbor across a section boundary."""
        if not anchor or not neighbor:
            return False

        anchor_path = _section_path(anchor)
        neighbor_path = _section_path(neighbor)
        if anchor_path and neighbor_path:
            return anchor_path == neighbor_path

        anchor_parent = anchor.get("parent_chunk_index")
        neighbor_parent = neighbor.get("parent_chunk_index")
        if anchor_parent is not None and neighbor_parent is not None:
            return anchor_parent == neighbor_parent

        anchor_page = anchor.get("pdf_page_start")
        neighbor_page = neighbor.get("pdf_page_start")
        if anchor_page is not None and neighbor_page is not None:
            return anchor_page == neighbor_page

        return False

    @staticmethod
    def _log_selection(selected: Sequence[_Candidate]) -> None:
        for candidate in selected:
            row = candidate.row or {}
            logger.info(
                "[SELECT] score=%.3f zone=%s type=%s section=%r pages=%s-%s ref=%s",
                candidate.score,
                candidate.zone,
                row.get("chunk_type"),
                row.get("section_title"),
                row.get("pdf_page_start"),
                row.get("pdf_page_end"),
                candidate.ref,
            )
