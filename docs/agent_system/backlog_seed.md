# Backlog seed (2026-11-29)

This is the committed seed of `docs/backlog.md`. The live backlog is local and gitignored, in the main checkout, and
the planner keeps it current.

**Types:** F = fix, I = improve, E = expand.

**Goals:**
- (a) a detector with high, measured yield on real planets;
- (b) per-star completeness;
- (c) every candidate attacked automatically before it is shown;
- (d) a published leakage audit with each model;
- (e) a candidate good enough to submit to ExoFOP.

**Costs:** TLS time is estimated at 36–46 s per TLS run (P.4, P.6).

| id | item | type | goal | pri | cost | needs you | status / depends | source |
|---|---|---|---|---|---|---|---|---|
| B01 | **Feature rule "relaxed2"** in 06's two gates, plus period_uncertainty inf → NaN. Pre-register an evaluation, then change. | F | a | **P0** | ~0.5 TLS-h; no downloads | merge (live scoring path) | ready: pre-registration task first | `docs/feature_failure_investigation.md` (cleaning-v23) |
| B02 | P.7's C4 model | F | a | — | — | — | **DECIDED 2026-11-29: fe3fa82f.** Caveat: it scores 97% of DEV no-transit stars above τ, so Δp ≈ 0 by saturation. The P.7 draft gets updated in B05. | user decision |
| B03 | Why v2.x's TLS picks another period on curves it already masked (10 of 21 DEV masked misses): read-only DEV study | I | a | P1 | ~0.3 TLS-h | no | ready | cleaning-v23 design §3.4 |
| B04 | P.7's cache-reader unit test lost its reference files (duplicates deleted 2026-11-29): choose a new reference | F | a | P1 | none | no | ready | `audit/lightkurve_deletion_log.csv`; P.7 draft |
| B05 | Register P.7 (C4 = fe3fa82f) and run it | I | a | P1 | ≈ 47 CPU-h ≈ 8 h on 6 workers; no downloads | registration review; AC power | after B01, B03, B04 | cleaning-v23 |
| B06 | Recurrence gate v0.3: d0 from a re-cleaned original (upward clip), new split salt, new pre-registration | E | c | P1 | v0.2 took 8 h DEV + 48 min HOLDOUT; downloads ~5–8 GB | downloads; merges | after the B05 cleaning decision | recurrence-gate branch |
| B07 | Merge the recurrence-gate branch's runner fix (8ebd4d60) and docs | F | c | P2 | none | merge | ready | recurrence-gate |
| B08 | Gaia epoch-2016 fix: finish the fixture tests, then pre-register the feature change | F | a, e | P1 | small; Gaia queries are downloads | downloads; merge | WIP | gaia-epoch-fix; register N |
| B09 | One-path rebuild of every training row (register R) into a new versioned file | F | a, d | P1 | ≈ 63 CPU-h ≈ 10.5 h on 6 workers | use for a model → promotion | after B01 | register R |
| B10 | "40 uncommitted training.csv rows" | F | a | — | — | — | **CLOSED as stale 2026-11-29.** They were committed in 917ad8f3 (71 rows); 0a373b7d, f326d8ca and e46b64c6 added 57, 10 and 20 more. The working file equals HEAD. `tools/verify_training_appends.py` passes on all 158 appended rows: append-only, no duplicate hosts or TICs, labels match the queue. | register (STILL OPEN list, item 1) |
| B11 | Service auto-promotion policy (D1) | F | — | **P0** | none | **go-live approvals** | **BUILT** (0d523b4a, tested on scratch). Waiting for: merge, `core.hooksPath`, `lock-model`, restart. | `web/retrain_pipeline.py` |
| B12 | Conformal exchangeability diagnostic crashes (37/34-column exports into a 33-feature builder) | F | d | P2 | tiny | merge | ready | register §6 #1 |
| B13 | `db.mark_watch_label_processed` doesn't clear `error_message` | F | — | P3 | tiny | merge (live-DB code) | ready | register §6 #4 |
| B14 | 15 training rows missing computable var_* | F | a | P2 | small | folded into B09 | after B09 | register §6 #2 |
| B15 | 9 model features invisible in the UI | I | e | P3 | none | merge (UI) | ready | register §6 #3 |
| B16 | Per-star completeness map: pilot on 50 stars | E | b | P2 | ≈ 11 CPU-h | no | after B01 | goal (b) |
| B17 | Automatic attack battery before display (recurrence, aliases, geometry, centroid) | E | c, e | P1 | design task first | merge (display) | ready (design) | register I/M; goal (c) |
| B18 | Standard leakage audit script shipped with each model | E | d | P2 | small | no | ready | register (sky-band, circularity) |
| B19 | SAP-flux fallback pilot | E | a | P3 | small | go-ahead | NEEDS-HUMAN | register §6 #6 |
| B20 | Multi-sector stacking, pipeline-wide | E | a, b | P3 | cost-estimated in the register | decision | NEEDS-HUMAN | register STILL OPEN #6 |
| B21 | ExoFOP readiness review of the top candidates | E | e | P2 | small | submission is yours | after B17, B08 | register M |
| B22 | **End-to-end guard red-team with a real `claude -p` session** (`tests/guard/redteam_e2e.py`) | F | — | **P0** | minutes | **re-authenticate the `claude` CLI** (its OAuth session expired) | NEEDS-HUMAN, then run | agent system |
| B23 | Append a register note that "40 uncommitted rows" (STILL OPEN, item 1) is closed, with B10's evidence | F | — | P3 | none | merge | ready | B10 |
| B24 | Guard: one intermittent "internal error" on 2 kill cases in one matrix run (not reproduced in 4 reruns; it failed closed). Add stderr logging and find the cause. | F | — | P2 | none | merge (guard files are yours to change) | ready | `docs/agent_system/guard_tests.md` |
| B25 | Update the P.7 draft (cleaning-v23) to C4 = fe3fa82f, recording the saturation caveat | F | a | P1 | none | no | ready | B02 |
