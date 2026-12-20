# Agent system: decisions and added lessons (2026-11-29)

These are the user's decisions on the Phase 1 design (`design.md`), recorded before Phase 2 was built. Where this
file and `design.md` differ, this file wins.

## Decisions

- **D1, promotion: alert-only.**
  - When the service's retrain tick produces a challenger that clears the bar, the challenger is saved to
    `models/challengers/<timestamp>/` and queued in `docs/approvals_pending.md`. Production is not replaced.
  - Label appends to `training.csv` continue, but `training.csv` is committed only through an approval.
  - `models/best_model.joblib` carries `chflags uchg`; unlocking it is an approval step.
- **D2, stale allow rules:** removed from `.claude/settings.local.json`: the broad `cd …` chains, `kill -9` and
  `pkill -9`.
- **D3, interactive only for now.** Headless runs come after the user approves a week of cycles.
- **The 40 uncommitted training.csv rows.** Verify them first:
  - the first rows are byte-identical to the committed file;
  - there are no duplicate hosts or TICs;
  - the labels match the label-watch queue.

  Then queue the commit for approval.
- **C4 model for P.7: fe3fa82f.** Recorded with the caveat from `docs/feature_failure_investigation.md` §6, on
  branch cleaning-v23: fe3fa82f scores 97% of DEV no-transit stars above τ, so its Δp is near zero by saturation.

## Lessons added to CLAUDE.md and the reviewer's checklist

1. No `&&`-chained multi-step destructive or history-rewriting commands. Check each step. A chained failure once
   silently produced a wrong commit.
2. Every scanner or check runs a positive control. zsh's `$path` and `PIPESTATUS` once made a scan report "0 hits"
   while it ran nothing.
3. Never trust a hash, parent commit or count written in a plan; re-derive it. A wrong parent hash nearly dropped a
   commit.
4. Fair test bars only:
   - no criterion that a baseline passes by construction;
   - no bar without a measured baseline;
   - no samples selected by the thing being tested.

   These are the P.4 and P.6 lessons.
5. Never rewrite pushed history. Force-push is blocked outright.
6. The repo is public. No `audit/`, secrets, absolute paths or withheld data files go into commits. The reviewer
   scans every diff.
7. Untracked model and data files under `models/` must be gitignored, never added.
8. Check AC power and memory before TLS. Low Power Mode doubles run time.
9. The 2026-11-29 lightkurve cache cleanup deleted the reference files of P.7's cache-reader unit test. The
   housekeeper must check test references before proposing any deletion.
