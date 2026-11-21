# Feature: Engram performance API

> Phase: features
> Status: PLANNED (P2)

## Goals
- [ ] New route family `/engrams/performance` (list attempts + aggregates, auth-scoped to user_id)
- [ ] Service-layer discipline: router → repository mixin (`attempts.py` read methods), never direct DB from the router
- [ ] Cross-repo wire shape agreed with client in [[cross-repo/contracts]] before implementation

## Current state (verified 2026-09-10)
- `engram_attempts` persists `id, engram_id, user_id, attempted_at, score,
  grader, time_spent_ms, note_version, target_cognitive_level,
  context_snapshot` with indexes on `(engram_id, user_id)`,
  `(user_id, attempted_at)`, `(grader)`.
- Per-type response tables hold outcome detail: `mcq_responses`
  (`is_correct`, `selected_option`), `flashcard_responses` (`self_rating`,
  `time_to_flip_ms`), short/long open-response tables (score/is_correct/
  feedback). Grades that are still `pending` live in `grading_jobs`.
- `get_recent_attempt_scores` already reads back through `engram_attempts`
  (mastery ordering) — the read path pattern exists.
- No client-facing results route exists. `list_engrams` serves the scheduled
  queue with answers stripped by default; it is NOT a results endpoint.

## Scope
- New route family (e.g. `/engrams/performance`):
  - list attempts for a user (filters: bubble/note? engram_id, type,
    date range) with outcome detail per type
  - aggregates the client card needs: counts by type, correct/total,
    graded-vs-pending, trend over time — computed service-side, or explicit
    list + client aggregation (decide with client; either way the wire shape
    is a CROSS-REPO CONTRACT)
- Service-layer discipline: router → repository mixin (`attempts.py`
  read methods), never direct DB from the router route.
- Auth-scoped to the caller's user_id (mirrors existing daemon auth).

## Dependencies
[[features/engram-grading-mastery]] — the attempt/response tables and
idempotent insert paths this reads; [[features/engram-generation]] for the
engram-type join.
Cross-repo: wire shape agreed with client in [[cross-repo/contracts]] before
implementation (client `engram-performance-report` card is blocked on this
route).

## Out of scope
- Changing mastery semantics or the SM-2 scheduler (daemon-authoritative state
  stays where it is).
- Answer-embedding/regression grading path (separately tracked decision).

## Notes
- The answer columns on the per-type tables are the grading inputs; the
  performance endpoint must NOT leak them beyond correctness counts/score —
  follow the `_sanitize_for_presentation` answer-stripping contract.
- Client TODO(agent) #1 originally read "blocked on an API" — the data model
  was never the blocker; this route is the missing piece.