# The ExoplanetAI agent system

**Files in this folder:**
- `design.md`: the Phase 1 design.
- `decisions.md`: D1–D3 and the added lessons.
- `guard_tests.md`: red-team results.
- `backlog_seed.md`: the committed seed of the backlog.

**Elsewhere in the repository:**
- `CLAUDE.md`: the rules.
- `.claude/agents/`: the roles.
- `.claude/hooks/guard.py` and `.claude/settings.json`: the guardrails.
- `tools/`: the loop, the queue, `approve.py` and the verifiers.
- `tests/`: the D1 test and the red-team suite.

## Local files you read (gitignored; in the main checkout)

| File | What it is |
|---|---|
| `docs/approvals_pending.md` | everything waiting for you; approve with `python3 tools/approve.py <id>` |
| `docs/daily_summary.md` | one line per cycle and per stop |
| `docs/backlog.md` | the live backlog, kept by the planner |
| `docs/tasks/<id>.md`, `docs/reviews/<id>.md` | task prompts and reviews (reports are committed on the task branch) |
| `.agent/` | loop state, the TLS lock, the protected snapshot, logs; `.agent/STOP` is the kill switch |

## Running one cycle (interactive, D3)

Say "run one cycle" in a session at the repository root. The session does the following, and stops at the first
failing step.

1. **Prechecks.** `python3 tools/agent_loop.py status`, then `python3 tools/agent_loop.py precheck`. Add `--tls`
   before TLS-heavy work.
2. **Plan.** Use the planner agent. It updates `docs/backlog.md` and writes `docs/tasks/<id>.md`.
3. **Start.** `python3 tools/agent_loop.py start <id>` creates `../ExoplanetAI-<id>` on `task/<id>`.
4. **Work.** The worker agent, or a worker session in that worktree, follows `docs/tasks/<id>.md`.
   - For a long run: `agent_loop.py lock <id>`, then a detached run, then `agent_loop.py wait <id> <pid> <log>`.
   - Later ticks call `agent_loop.py poll`.
5. **Review.** `agent_loop.py set <id> REVIEW`, then the reviewer agent in fresh context. It writes
   `docs/reviews/<id>.md` and ends with PASS, NEEDS-FIX or NEEDS-HUMAN.
6. **Close.**
   - **PASS:** `set <id> DONE`; a merge request is queued for you; `agent_loop.py summary "<line>"`; the planner adds
     follow-ups. Chain to step 1 if under the daily cap of 6.
   - **NEEDS-FIX:** back to step 4. A third round becomes NEEDS-HUMAN.
   - **NEEDS-HUMAN, or a blocked action:** `set <id> BLOCKED`, a summary line, then the next unblocked item or stop.
7. **Check.** `agent_loop.py check-snapshot` must pass after every worker step.

Headless runs (launchd plus `claude -p`) wait until you approve a week of interactive cycles (D3).

## Going live (the queue holds these in order)

| Entry | Step |
|---|---|
| A-0001 | merge `agent-system` into main. From then on, sessions in the main checkout load the guard hook. |
| A-0002 | `git config core.hooksPath tools/githooks` |
| A-0003 | `python3 tools/approve.py lock-model`; do it together with A-0004 |
| A-0004 | restart the service (the time guard is checked), so the alert-only retrain code (D1) runs |
| A-0005 | push |
| A-0006 | already done: the end-to-end red team ran and passed on 2026-12-19 (`guard_tests.md`); reject it as done |
| A-0007 | commit the label-watch rows appended to training.csv (verified; independent of the steps above) |
