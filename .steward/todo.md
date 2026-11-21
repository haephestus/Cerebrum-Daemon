# Cerebrum-Daemon — PM todo

> Managed by Steward. Phase structure syncs to the tracker on save.
> Subtask checkboxes reflect current status. Edit freely — Steward
> keeps the DB in sync.

## foundation
- [x] Begin

## core feature
- [x] Note analysis — Structured feedback on user notes grounded strictly in retrieved source material. [[features/note-analysis]]

## features
- [ ] Finish suggested-reading client implementation (HEAD 41897c1 was saved mid-work: "save before suggestend reading client impelementation")
- [ ] Suggested reading gap-3 next slice: online tiers + accept→ingest→KB loop ([[plan/features]])
- [ ] Gap-1 sync closeout vs client offline-first layer — verify remaining stream scope ([[features/offline-sync]])
- [ ] Decide fate of grading answer-embedding/regression path (gated off at `vector_store=None`) or descope it explicitly ([[decisions]])
- [ ] Engram performance API route over `engram_attempts` + per-type response tables ([[features/engram-performance-api]]) — unblocks client dashboard performance card
- [ ] Gap-resolution state (resolved/dismissed per gap signature) + suggested_readings `opened_at` — unblocks client unaddressed-notes surface
- [ ] Surface analysis `context_refs` in client chunk review + open KB at cited page/chunk ([[features/note-analysis]])
- [ ] Engram review + void-and-regenerate — daemon route, attempt void columns + migration, mastery reset, regeneration enqueue ([[features/engram-review-reconstruction]])
- [ ] Engram review + void-and-regenerate — client MCQ review screen + stale cache invalidation ([[features/engram-review-reconstruction]])
- [ ] Engram review + void-and-regenerate — agree cross-repo wire shape before implementation ([[features/engram-review-reconstruction]])
- [ ] Engram performance API — New route family `/engrams/performance` (list attempts + aggregates, auth-scoped to user_id) [[features/engram-performance-api]]
- [ ] Engram performance API — Service-layer discipline: router → repository mixin (`attempts.py` read methods), never direct DB from the router [[features/engram-performance-api]]
- [ ] Engram performance API — Cross-repo wire shape agreed with client in [[cross-repo/contracts]] before implementation [[features/engram-performance-api]]
- [ ] Engram review & void-and-regenerate (MCQ) — Learner can review an MCQ engram's question, options, key and outcome [[features/engram-review-reconstruction]]
- [ ] Engram review & void-and-regenerate (MCQ) — Learner can void a bad MCQ engram + its attempts and queue a fresh MCQ from the same source [[features/engram-review-reconstruction]]
- [ ] Engram review & void-and-regenerate (MCQ) — Voided attempts no longer affect mastery; no scores are recomputed [[features/engram-review-reconstruction]]
- [ ] Suggested reading (gap 3) — Recommend reading material from the learner's weak areas and pull accepted sources into the KB under license policy. [[features/suggested-reading]]

## hardening
- [ ] Begin

## ship
- [ ] Begin

## Tasks
- Scratch todos live here (promote real work into a phase)

## Notes
- Root `TODO.md` is a stale copy of this file's template — delete or symlink; don't maintain both.
- README §3/§4/§8 are stale (FAISS not ChromaDB; old module names; engrams shipped). Tracked under [[plan/hardening]], not blocking.
- Link to [[decisions]] for architecture choices · Link to [[roadmap]] for phase structure
