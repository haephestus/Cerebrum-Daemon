# Bug — Grading jobs stuck at `pending_grading`; failed rows requeued manually

- **Bug**: 0009 grading-requeue
- **Severity**: medium
- **Status**: open
- **Issue**: no issue filed (found while hunting ADR-0009 engram-scheduling context)
- **Files**: `src/api/routes_learning_center.py`, `src/database/note_engram_repository/grading_jobs.py`, `src/cerebrum_core/engrams/grading/ai_grading.py`

## Symptoms
Two `grading_jobs` rows stalled at `pending_grading` — never advancing to
`done`/`failed`, despite the grading worker being present in-tree (`grading/
worker.py` drains `grading_jobs`; `routes_learning_center.py` returns
`status: "pending_grading"` on enqueue and polls `grading/jobs/{id}`).

## Root cause (working hypothesis, tied to ADR-0007)
Broad-side checks showed grading workers **start only when
`deploy_config_inator.is_local()`** (ADR-0007). On a non-local boot —
serverless/Leapcell — the process freezes between requests and in-process
drain loops stall, so `pending_grading` rows sit forever with nothing to
drain them. The rows were **manually requeued** (2 rows flipped back to a
drainable status) and are awaiting repeat observation; the true cause needs
a repro on a local boot before this is promoted past "open" to "resolved".

## Workaround applied
Manually requeued the 2 failed job rows. Pending verification that they
complete on next local-boot drain.

## Next step
Repro on local (`is_local()==True`) boot and confirm the grading worker
drains the requeued rows; then either close this bug or keep it open and
gate the manual-requeue path behind a proper admin endpoint (ADR-0007
cloud-mode consequence: cloud needs an always-on worker before grading
works there).

See [[bugs/_index]] for the regenerated tracker row on next vault sync.
