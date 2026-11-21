# Feature: Engram review & void-and-regenerate (MCQ)

> Phase: features
> Status: PLANNED (P2)

## Goals
- [ ] Learner can review an MCQ engram's question, options, key and outcome
- [ ] Learner can void a bad MCQ engram + its attempts and queue a fresh MCQ from the same source
- [ ] Voided attempts no longer affect mastery; no scores are recomputed

Trigger case: an MCQ keyed LILO as correct for a stack question whose correct answer is LIFO. Grading was correct; the stored key was wrong.

## Confirmed decisions (2026-11-21; supersedes ADR-0010)
- **MCQ only.**
- **Review, then regenerate** when the answer key is wrong. Do not edit the existing question/answer in place.
- **Do not regrade.** Void the bad attempt(s) instead; stored scores and feedback are left untouched.
- **Self-service, own engrams only**: ownership comes from `notes.user_id`, not a client-supplied user id.

## Scope
- Daemon mutation: `POST /learn/engrams/mcq/{engram_id}/void-and-regenerate`. Router → repository mixin, never direct DB in the route.
- Authorization: resolve the engram through a user-scoped read and return 404 on mismatch. Do **not** reuse `EngramsMixin.get_engram` (`engrams.py:29-39`), which is unscoped and already backs the submit routes.
- Void: add `voided`/`voided_at`/`void_reason` columns to `engram_attempts` (schema migration, ADR-0002) and mark every attempt on that engram for that learner. No score, `is_correct`, or feedback is recomputed.
- Retire the bad engram: set `is_active=0`, reset its `(engram_id, user_id)` mastery row to initial state, and run the single mastery sink `recompute_topic_mastery`. No replay, no level-promotion side effects.
- Regenerate: enqueue a replacement MCQ via the existing `queue_engram_generation` using the same `note_id`/`bubble_id`/`target_cognitive_level`, `trigger="void_regenerate"`, `trigger_ref=<old engram id>`. Generation stays async (ADR-0007).
- Wire shape: return `{voided_attempt_ids, old_engram_id, status:"queued", note_id, engram_type:"mcq", target_cognitive_level}`. No new engram id is returned because generation has not run yet.
- Client: MCQ review screen showing stem/options/key/outcome with a "key is wrong — void & regenerate" action; on success invalidate the cached engram and its attempt rows and show the replacement as pending.
- In-code `CROSS-REPO CONTRACT` markers in both repos before implementation (ADR-0004).

## Non-goals
- No in-place edit of question text, options, or correct answer.
- No source-grounding panel: engram wire models carry no provenance fields; the review surface shows stem, options, correct key and outcome only.
- No regrade, score recomputation, or mastery replay.
- No flashcard, short-question, or long-question scope.

## Dependencies
[[features/engram-grading-mastery]] (attempt snapshots, daemon-owned mastery), [[features/note-analysis]] (separate provenance work; engram review is key/outcome only), [[cross-repo/contracts]] (wire shape), [[decisions]] ADR-0009 (mastery is the scheduling oracle), ADR-0011 (void-not-regrade policy).
