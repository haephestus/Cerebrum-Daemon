# AGENTS.md — coding-agent routing for Cerebrum-Daemon

This repo is managed by Steward. Project management is NOT your job; it lives
in `.steward/` and the Steward daemon. Read before working:

1. **Plan & state**: `.steward/todo.md` (phases + subtask checkboxes) and
   `.steward/plan/*.md` (per-phase specs). Computed status: `GET /pm/today`
   on the Steward daemon.
2. **Conventions & history**: `.steward/decisions.md` (ADR log — obey it),
   `.steward/research/` (architecture, constraints), and
   `.steward/cross-repo/contracts.md` (wire shapes are sacred).
3. **Rules of the road**:
   - NEVER invent phases or phase numbers. Phase structure comes from Steward's
     plan templates and the daemon — never from you.
   - Don't hand-create vault structure. If `.steward/` is missing or wrong,
     stop and ask the user to run adoption (`POST /pm/projects/adopt`) instead
     of improvising files.
   - Vault writes go through `PUT /pm/projects/{project_id}/vault/{path}`.
     Malformed structure is rejected there with reasons — fix and resend;
     don't bypass by writing files directly.
   - Every commit journals itself via the post-commit hook. No manual
     progress reporting.

In-code anchors (`TODO: PHASE N -> ...`) map to `.steward/plan/roadmap.md`
phases. If an anchor contradicts the roadmap, the roadmap wins — flag the
anchor as stale; don't follow it.
