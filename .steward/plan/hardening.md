# Phase 3 spec — hardening

> Status: **in progress** (verified 2026-09-13). Checkbox deltas below are
> evidence-tagged against committed code — see [[roadmap]] §Phase 3 which is
> the load-bearing tracker and must not drift from this page.

## Subtasks
### Tests
- [ ] Inventory `src/tests/` coverage vs subsystems — **partial 2026-09-13**: confirmed `src/tests/` holds exactly 3 files (`analyser_test.py`, `test2.py`, `test.py`), no pytest discovery wired to `cerebrum_core`/sync-merge/grading state machine; explicit suite + assertion coverage net is the remaining work
- [ ] Priority targets: sync merge engine (pure logic, high blast radius), attempts idempotency (INSERT OR IGNORE CONTRACT), grading job state machine (`pending|processing|done|failed`)
### Failure surfaces
- [ ] Concurrent-write audit beyond 5701a7c (manifest fix): remaining SQLite multi-writer paths, outbox drain races — **this session surfaced the live instance**: 2 `grading_jobs` rows stalled at `pending_grading` under ADR-0007's local-only worker gate; requeued manually, verification pending → [[bugs/grading-stuck-requeue]]
- [ ] Worker crash/restart semantics: generation + grading queues must resume, not duplicate — resolved-by-hypothesis only; no crash-restart test yet
### Security pass
- [x] CORS `allow_origins=["*"]` + `allow_credentials=True` — **still live 2026-09-13** at `cerebrum_inator.py:152-153`; per browser spec this combo is invalid and browsers reject credentialed cross-origin requests to `*`. Pick real origins or drop credentials; do NOT deploy cloud mode before this lands ([[roadmap]] §Phase 4 block)
- [x] Upload surface: **allowlist enforced** — `_ALLOWED_IMAGE_EXTS` checked before `write_bytes` (`routes_bubble.py:605,624-636`); **image traversal guarded** — serving rejects `/` `\` `..` in `image_name` (`routes_bubble.py:652-653`); archive handling (`archive_inator`) ingestion path still to review
- [x] Password-reset token lifecycle: **attempt-lock + entropy + TTL present** — `MAX_CODE_ATTEMPTS=5`, `CODE_TTL_SECONDS=15*60`, `secrets.token_urlsafe(32)` / `secrets.randbelow(1_000_000)`, lock enforced on verify (`routes_user.py:210-214`) — remaining: rate-limit breadth on the request endpoint
- [ ] Cloud bearer scope vs local daemon key equivalence review — open

## Notes
- 2026-09-13: hardest item is unchanged CORS; keep block on cloud deploy until [[plan/ship]]'s CORS/token-scope gate clears.
### Hygiene
- [ ] `.gitignore` is empty (0 bytes): ignore `src/.env/`, `src/.direnv/`, `src/logs/`, venvs, `__pycache__`; untrack `src/logs/cerebrum_debug.log`
- [ ] Root `TODO.md` duplicates `.steward/todo.md` template — remove one
- [ ] README fixes: ChromaDB → FAISS (§3); root-level module names → current `src/` layout (§3–4); "engram generation planned" is false (§8); requirements say Python 3.12 but local dev runs 3.13 (.direnv/.env)

## Notes
- Do not start P4 ship before the security pass lands ([[plan/ship]] depends on it).
