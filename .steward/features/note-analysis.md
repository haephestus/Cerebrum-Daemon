# Feature: Note analysis

> Phase: core feature
> Status: DONE (P1, page-aware since 817b974)

## Goals
- [x] Structured feedback on user notes grounded strictly in retrieved source material.

## Scope
- Active analysis (per bubble/note/filename) and passive analysis paths through `learning_center_inator` (mirrors planner's service-layer discipline: router never touches registries directly)
- Page-aware since 817b974: `page_id` recorded in `note_chunks`, per-page `analysis.json`
- Caching + versioning: analysis cached per note version; invalidate endpoint; `analysis_status` polling; full-analysis fetch variant
- Archive endpoints per bubble/note (+ clear)
- **FOLLOW-ON (needed by client unaddressed-notes surface): persisted gap
  resolution state.** Gaps are currently derived from each analysis run, so
  there is no way to tell "gap the person addressed" from "gap still open".
  Store a resolved/dismissed lifecycle keyed by
  (user_id, note_id, gap_signature[, analysis_version]) so flags survive
  re-analysis; expose minimal read/update endpoints with the same scoping and
  service-layer discipline as the rest of this feature.

- **FOLLOW-ON (grounding provenance → reader):** `context_refs` are captured by `ChunkAnalyserInator._build_context` and persisted both per chunk in page `analysis.json` and as a note-level union, but the client drops them at `EditorScaffold._flattenAndSortChunks` — `AnalysisFindingsWindow` receives only excerpt/findings/blockIds, and the editor has no "open at ref" action (reader opens only via the file-library picker). Requirement: point the user at the exact KB document/page/chunk that grounded each analysis chunk. Canonical ref identity is `(file_fingerprint, chunk_index)`; page/byte coords are display hints; resolve via `GET /kb/files/{file_fingerprint}/chunks/{chunk_index}` (access-checked). Settle the open `filter_visible` analysis-retrieval item before surfacing refs. Wire shape goes through [[cross-repo/contracts]] before implementation (ADR-0004).

## Dependencies
[[features/kb-ingestion]] retrieval; [[features/bubbles-notes]] page model.

## Notes
- Analysis keys on `page_id`s — churning them breaks client sync (CROSS-REPO CONTRACT).
