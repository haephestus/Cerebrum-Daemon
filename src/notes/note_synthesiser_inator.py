"""Whole-note synthesis — the ONE stage allowed to produce a `note_overview`.

Why this module exists
----------------------
Per-chunk analysis used to be required to emit a full `note_overview`
(`CHUNK_ANALYSIS_SCHEMA` listed it under `required`). That was structurally
impossible to do honestly: a chunk sees one slice of the note plus one
retrieval context, so it cannot know the note's topic, its overall mastery,
or which concepts other chunks already cover well. Every chunk emitted its own
confident guess, and `learning_center_inator` then persisted whichever chunk
happened to be analysed last — so the note's "mastery signal" was decided by
loop order.

The split is now:

  * `ChunkAnalyserInator`  → chunk-scoped findings only (`chunk_diagnostics`)
  * `NoteSynthesiserInator` (this module) → one cross-chunk pass that compares
    every chunk's findings and emits the note-level overview (→ the note
    folder's `manifest.json` under `overview`) plus a per-page breakdown
    (→ each page's `analysis.json` under `page_overview`).

Provenance, not synthesis
--------------------------
`context_refs` is deliberately NOT an input to synthesis and is never written
by this module. It records which KB chunks were retrieved as grounding context
for the analysis — an immutable fact about *inputs*, captured at retrieval time
in `ChunkAnalyserInator._build_context`. It is carried on each chunk's record
in the page `analysis.json` and must survive verbatim. Overview fields are
outputs derived from comparing findings; letting synthesis touch provenance
records would destroy the record of what was actually read.
"""

from __future__ import annotations

import json
import logging

from cerebrum_core.constants import NOTE_SYNTHESIS_SCHEMA, NOTE_OVERVIEW_SCHEMA
from common.ollama_compat.invoker_inator import ollama_local_call

logger = logging.getLogger(__name__)

# Findings are capped per chunk before serialisation. A pathological chunk can
# emit dozens of near-identical findings; the synthesis prompt's job is to
# deduplicate across chunks, and it cannot do that well through a wall of
# noise. Kept per-chunk (not globally) so a note with many chunks keeps
# representation from each of them.
MAX_FINDINGS_PER_CHUNK = 12

# Absolute ceiling on the serialised findings blob. Past this the prompt would
# blow the model's context window and the synthesis fails outright, which is
# worse than a coarser overview. Chunks are dropped from the TAIL (highest
# chunk_index) so the truncation is visible in the log rather than silent.
MAX_FINDINGS_CHARS = 60_000


def _finding_ref(chunk_id: str, index: int) -> str:
    return f"{chunk_id}:{index}"


def _normalise_findings(
    chunk_analyses: dict[int, dict],
    chunk_to_page: dict[int, str],
) -> list[dict]:
    """Flatten per-chunk analysis into one tagged record per chunk.

    The analyser's output is `chunk_diagnostics`: a list of finding-groups that
    each duplicate `chunk_excerpt`. Collapse to one record per chunk, stitch the
    finding indices into a globally-unique `finding_ref` per finding, and tag
    the owning `page_id` so the model can scope its page overviews.

    `chunk_id` is rebuilt as `<page_id>-chunk<local>` to match what the page
    `analysis.json` writes, so the identifiers the model is told to cite
    (`<chunk_id>:<finding_index>`) resolve against the persisted records.
    """
    records: list[dict] = []
    # page_id → running chunk number, mirroring the page-analysis writer so
    # both sides agree on what `<page_id>-chunk<n>` refers to.
    page_local: dict[str, int] = {}

    for chunk_index in sorted(chunk_analyses):
        groups = chunk_analyses[chunk_index].get("chunk_diagnostics") or []
        findings: list[dict] = []
        excerpt = ""
        for group in groups:
            if not isinstance(group, dict):
                continue
            if not excerpt:
                excerpt = group.get("chunk_excerpt", "") or ""
            for finding in group.get("findings") or []:
                if isinstance(finding, dict):
                    findings.append(dict(finding))

        page_id = chunk_to_page.get(chunk_index)
        local = page_local.get(page_id, 0)
        page_local[page_id] = local + 1
        chunk_id = f"{page_id}-chunk{local}"

        for position, finding in enumerate(findings):
            # The model cites "<chunk_id>:<finding_index>". Overwrite whatever
            # index came out of the LLM with the positional one so a citation
            # can never point at a finding that isn't there.
            finding["finding_index"] = position
            finding["finding_ref"] = _finding_ref(chunk_id, position)

        if len(findings) > MAX_FINDINGS_PER_CHUNK:
            logger.warning(
                "[SYNTH] chunk %s: %d findings, keeping the first %d for synthesis",
                chunk_id,
                len(findings),
                MAX_FINDINGS_PER_CHUNK,
            )
            findings = findings[:MAX_FINDINGS_PER_CHUNK]

        records.append(
            {
                "page_id": page_id,
                "chunk_id": chunk_id,
                "chunk_index": chunk_index,
                "chunk_excerpt": excerpt,
                "findings": findings,
            }
        )
    return records


def _serialise(records: list[dict]) -> str:
    blob = json.dumps(records, indent=2, ensure_ascii=False, default=str)
    if len(blob) <= MAX_FINDINGS_CHARS:
        return blob
    # Drop whole chunks from the tail until it fits — a truncated findings list
    # would leave the model citing identifiers whose findings it never saw.
    trimmed = list(records)
    while trimmed and len(json.dumps(trimmed, indent=2, ensure_ascii=False, default=str)) > MAX_FINDINGS_CHARS:
        trimmed.pop()
    logger.warning(
        "[SYNTH] findings blob %d chars > %d — dropping %d trailing chunk(s) from synthesis",
        len(blob),
        MAX_FINDINGS_CHARS,
        len(records) - len(trimmed),
    )
    return json.dumps(trimmed, indent=2, ensure_ascii=False, default=str)


def _validate_overview(overview: object, label: str) -> dict | None:
    """Return `overview` if it satisfies NOTE_OVERVIEW_SCHEMA, else None.

    Coarse by design: it rejects a missing/!dict overview and any required key
    the model dropped, without re-checking every nested enum. Downstream
    consumers index straight into `concept_map.weak_areas` and `topic`, so a
    partial overview is worse than none — the caller falls back rather than
    letting a half-overview become the note's persisted truth.
    """
    if not isinstance(overview, dict):
        logger.warning("[SYNTH] %s is %s, not an object", label, type(overview).__name__)
        return None
    required = NOTE_OVERVIEW_SCHEMA["required"]
    missing = [key for key in required if key not in overview]
    if missing:
        logger.warning("[SYNTH] %s missing required keys: %s", label, missing)
        return None
    concept_map = overview.get("concept_map")
    if not isinstance(concept_map, dict):
        logger.warning("[SYNTH] %s concept_map is %s, not an object", label, type(concept_map).__name__)
        return None
    return overview


class NoteSynthesiserInator:
    """Builds the note-level overview from chunk findings. One LLM call."""

    def __init__(self, prompt: str) -> None:
        if not prompt:
            raise ValueError("NoteSynthesiserInator requires the synthesis prompt")
        self.prompt = prompt

    def synthesise_inator(
        self,
        chunk_analyses: dict[int, dict],
        chunk_to_page: dict[int, str],
        historical_data: object = None,
    ) -> tuple[dict | None, dict[str, dict]]:
        """Return `(note_overview, page_overviews)` from the chunk findings.

        Both are None/empty when the pass fails — a note with no findings still
        yields the schemas' empty arrays rather than an error, but a *failed*
        call yields nothing, and the caller must not overwrite a previously
        good overview with nothing.
        """
        records = _normalise_findings(chunk_analyses, chunk_to_page)
        if not records:
            logger.warning("[SYNTH] no chunk analyses to synthesise from")
            return None, {}

        filled = self.prompt.replace(
            "{findings}", _serialise(records)
        ).replace(
            "{historical_data}", json.dumps(historical_data or {}, default=str)
        )

        total_findings = sum(len(r["findings"]) for r in records)
        logger.info(
            "[SYNTH] synthesising %d chunks / %d findings → note + %d page overview(s)",
            len(records),
            total_findings,
            len({r["page_id"] for r in records}),
        )

        # Transport failures, non-JSON replies and schema-invalid output are all
        # "no overview this run" — not crashes. The caller only needs to know
        # whether it got one, not which stage failed.
        try:
            raw = ollama_local_call(prompt=filled, analyses_schema=NOTE_SYNTHESIS_SCHEMA)
            parsed = json.loads(raw)
        except Exception:
            logger.exception("[SYNTH] synthesis call failed")
            return None, {}
        if not isinstance(parsed, dict):
            logger.error("[SYNTH] response is %s, not an object", type(parsed).__name__)
            return None, {}

        note_overview = _validate_overview(
            parsed.get("note_overview"), "note_overview"
        )

        raw_pages = parsed.get("page_overviews")
        page_overviews: dict[str, dict] = {}
        if isinstance(raw_pages, dict):
            known_pages = {r["page_id"] for r in records if r["page_id"]}
            for page_id, candidate in raw_pages.items():
                # A page_id the model invented would be written into a page
                # folder that may not exist, or worse, into the wrong one.
                if page_id not in known_pages:
                    logger.warning("[SYNTH] dropping unknown page_id %r", page_id)
                    continue
                valid = _validate_overview(candidate, f"page_overviews[{page_id}]")
                if valid is not None:
                    page_overviews[page_id] = valid
            absent = known_pages - page_overviews.keys()
            if absent:
                logger.warning("[SYNTH] no overview returned for page(s): %s", sorted(absent))
        else:
            logger.warning(
                "[SYNTH] page_overviews is %s, not an object", type(raw_pages).__name__
            )

        if note_overview is None:
            logger.error("[SYNTH] synthesis produced no usable note_overview")
        else:
            logger.info(
                "[SYNTH] topic=%r mastery=%r pages=%d",
                note_overview.get("topic"),
                note_overview.get("mastery_signal"),
                len(page_overviews),
            )
        return note_overview, page_overviews