# Phase 2 spec — features

> Status: **in progress** — 8 of 11 items shipped. This is the live phase.

## Subtasks
- [x] Engram generation queue (mcq/flashcard/short_question/long_question)
- [x] Grading: sync mcq/flashcard; async short/long via grading_jobs worker
- [x] Mastery + SM-2 scheduler w/ cognitive gating + regression detection
- [x] Study planner: generate/phases/weeks/metrics/densify/progress/review-queue/tasks complete-reopen
- [x] Learning profiles + inference
- [x] Offline sync gap-1 streams A/B/C ([[features/offline-sync]])
- [x] Suggested reading gap-3 Phase 0 ([[features/suggested-reading]])
- [ ] Suggested reading: online tiers + accept→ingest→KB loop
  - Provider-agnostic orchestrator already slots tiers in without caller changes
  - Ingest side must pass through license policy gate first (ADR-0006)
- [ ] Gap-1 closeout vs client offline-first layer (client-side work was in flight at HEAD 41897c1)
- [ ] Decide/descope grading answer-embedding regression path (worker launched with `vector_store=None, embedder=None`)
- [ ] Async file-processing scheduling TODO (`cerebrum_inator.py` line ~69): schedule md_conversion + md_chunking so files are ready for analysis
- [ ] Engram performance API — client-facing results endpoint over `engram_attempts` + per-type response tables ([[features/engram-performance-api]]); unblocks client [[features/engram-performance-report]]

- [ ] Engram review + void-and-regenerate, MCQ only ([[features/engram-review-reconstruction]])
  - Review screen shows stem/options/key/outcome; learner flags a wrong key.
  - Daemon voids all attempts on the engram (schema columns), deactivates it, resets that mastery row, recomputes topic mastery, and enqueues a replacement MCQ at the same cognitive level.
  - No regrade: stored scores and feedback are untouched; voided attempts simply stop counting.
  - Ownership from `notes.user_id`; client invalidates cached engram + attempt rows.
- [ ] Gap-resolution state — persisted resolved/dismissed per gap signature (note-analysis follow-on); unblocks client unaddressed-notes surface
- [ ] Suggested-reading `opened_at` marker ([[features/suggested-reading]] follow-on); unblocks client unaddressed-notes surface
- [ ] Wire `ContextSelectorInator` into note analysis (`ChunkAnalyserInator`) — selector currently guards chat only ([[features/rag-chat]])
- [ ] Fix missing access filter in analysis retrieval — analysis retrieves KB-wide without `filter_visible` (security; blocks selector use in analysis)
- [ ] Note-scoped chat: `POST /chat/notes/{note_id}` — ground on note content + `context_refs` + KB retrieval; sources tagged `kind: note|kb` ([[features/rag-chat]])

- [ ] Surface analysis grounding provenance in the client chunk-review UI — canonical `context_refs` on `GET /fetch/analysis/full` at `chunks[].context_refs` (mirror the on-disk per-page shape; stop nesting under `chunk_diagnostics[0]`), carried through `EditorScaffold._flattenAndSortChunks` into `AnalysisFindingsWindow`, with an "open at ref" action into the reader via `GET /kb/files/{file_fingerprint}/chunks/{chunk_index}` ([[features/note-analysis]])
  - Ref identity is `(file_fingerprint, chunk_index)`; `pdf_page_start`/`pdf_page_end` + byte coords are display hints; byte offsets stay server-side.
  - Resolve the open analysis-retrieval `filter_visible` item first — never surface a ref to a document the user cannot read.
  - Wire shape is a CROSS-REPO CONTRACT; agree it with the client before implementation (ADR-0004).
- [ ] Reference docs: `resource_links` table (bubble|note scope, file fingerprint, origin manual|analysis|bubble_default, weight) + selector boost via `boost_refs`/`boost_files` ([[features/rag-chat]])
- [ ] Vector metadata enrichment — carry `zone`/`section_path`/`section_title`/`chapter_title`/`question_number`/`marks` into embeddings + table/quality tagging; re-embed path ([[features/rag-chat]])
- [ ] Migrate `engram_generator` retrieval to `ContextSelectorInator` (consistency; selector currently covers chat only)

## Definition of done for the phase
All wire shapes above stable and contract-grepped; no gated-off code paths left undecided.
