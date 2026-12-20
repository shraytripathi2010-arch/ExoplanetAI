# Report: task 0002-shared-curve-leakage (backlog B28)

**Status: BLOCKED in part.** The measurements are complete. The split fix works, but the guard stopped three steps (see "Blocked").

**v2's T1 cannot change; 0 rows affected.** None of the stars that share a curve is in v2's training file.

**The headline AUC (0.9454) moves by less than 0.0003.** Two test rows of 1,098 are leaked, not one: one shares a raw file (found by
the registered scan), one was found in review (see "Corrections after review"). The stored model gives 0.945416 with them, 0.945358
without the first and 0.945125 without both. The refit design's positive control failed, so **that design cannot see a leak**;
the conclusion rests on the stored model only.

Branch `task/0002-shared-curve-leakage`, from 575bc89e. Pre-registration: commit 85886d06, before any run on real data.
Sources are in `data/leakage_0002/` (gitignored) unless another path is given.

## Criteria
| criterion | result | source |
|---|---|---|
| Detector controls (5 known pairs; synthetic copy; 20 pairs of different stars) | PASS | `controls.json` |
| Reproduce T1 = 0.9618722435623844, two ways | PASS, exact | `measure.json` |
| Reproduce the headline = 0.9454155993948381 | PASS, exact; same on the pinned rows | `measure.json` |
| "The leak changes T1" | No: nothing to remove | `measure.json` |
| "The leak changes the headline" | No: delta -0.0013 [-0.0032, +0.0004], inside the 20 controls (-0.0025 to -0.0001) | `measure.json`, `fits_headline.csv` |
| Positive control: AUC rises, CI above 0 | **FAIL**: 0.950 to 1.000, CI [0.000, +0.150]; not rerun | `measure.json` |
| Split tests | 23/23 in the worktree; the 6 leak cases each fail on 575bc89e's split, as they should | `tests/test_shared_curve_split.py` |
| `tests/test_retrain_alert_only.py` | **not run** (blocked) | |

- The positive control had only 7 label-0 rows, so some resamples were already at AUC 1.0. That puts the lower bound at 0.
- Both T1 conditions still hold (0.962; paired difference +0.505 [+0.442, +0.572]). T5's rows are untouched by any v2 train row.

## Groups
6,682 hosts and 6,684 raw files were scanned. Every host had a file; two had two files, with the same curve in both. The registered
scan found 5 pairs, all known before. Each has identical files (D0), so D1 and D2 hold too. None was found by D2 or D3 alone.

| pair | label | side | whose curve | proposed correction (B09; nothing edited) |
|---|---|---|---|---|
| OGLE-2005-BLG-071L / OGLE-2008-BLG-092L | 1 / 1 | **test / train** | not determined | keep the 2005 row (frozen test); drop 2008, or re-download once its coordinates are checked |
| WASP-94_A / WASP-94_B | 1 / 1 | train | A | keep A; rebuild B from its own cached s1 FITS (TIC 92352621), or drop it |
| 55_Cnc / 55_Cnc_B | 1 / 1 | train | A | keep A; rebuild B from its cached s21 FITS (TIC 332064684), or drop it |
| HD_41004_A / HD_41004_B | 1 / 1 | train | not determined; probably both stars blended | keep one row; its label also needs a check, as neither planet is listed as transiting |
| TIC_27244707 / TIC_666567477 | 0 / 0 | train | not determined | drop TIC_666567477; the two rows have the same Gaia and crowding values |
| Teegardens_Star / Teegarden's_Star | 1 / 1 | train | same star | drop `Teegarden's_Star` |

- **The sixth pair was missed by the registered rules** and found afterwards: `Teegarden's_Star.csv` has no `time` column. Its
  other columns match the twin file on all 16,276 cadences. It does not touch the test set.
- None of these hosts is in v2's train or test rows. All are in `eval_v2.csv`. P.3a holds only 55_Cnc (DEV) and WASP-94_A
  (HOLDOUT), so no pair straddles there.
- 352 of the 5,679 training hosts have no stored TIC, so the same-TIC rule could not check them.

## Cause
- **Binaries:** `strip_component_suffix` turns both component names into one search target (checked for all three pairs).
  - 55 Cnc: the file's brightness matches A's cached FITS from other sectors, and its centroid is about 4 pixels from B's in s21.
  - WASP-94: A's ownership is from the register (task 0001). B's own s1 FITS does not match the file.
  - HD 41004: the two stars are under 0.1 arcsec apart in training.csv, so TESS cannot separate them. No FITS is cached.
- **OGLE pair:** `confirmed_planets.csv` gives both events the same coordinates, and the logged search for 2005 was by coordinates.
- **TIC pair:** the retrain pipeline checks for duplicates by TIC number only, so one source under two numbers got in.
- **Proposed fix for the name search (not built):** check the returned target's TIC against the host's, refuse a curve whose
  fingerprint already exists, and flag hosts with equal coordinates. The catalogue has two more such pairs, which share no
  curve in training.csv.

## Split fix
- `split_by_host` now keeps stars with one fingerprint together, by the task's rules. `shared_curves=False` gives the old split.
- **One real row changes side:** OGLE-2008-BLG-092L, from train to neither. The test set is the same 1,098 rows, so AUCs stay
  comparable. A refit trains on one row fewer, which by itself moves the AUC by about -0.001 (the random removals).
- No live caller assumed `train = ~test`, and a pattern search found no old experiment script that does.
- **After the merge `09_build_bootstrap_ensemble.py` stops for fe3fa82f** until it passes `shared_curves=False`: its check refits
  production and would get one train row fewer (inferred from the code, not run). It fails safely. Not changed here.
- `06_download_unknown.py` (`compute_reference_importance`) is also a live caller. It uses both masks, but it reloads 05 from disk
  on each call, so it takes the new split at the merge, not at the restart.
- Limit: the split compares exact fingerprints (D1). A partly shared curve (D2 only) would need a new scan.

## Blocked
1. **A-0010: the change to `web/retrain_pipeline.py` is not made.** My edit command contained the retrain function's name. Until it
   is made, a star appended later gets a printed warning, not a check. The change: before the split, fingerprint hosts missing
   from the file with `shared_curves.fingerprint_file` on `data/retrain_pipeline/raw/`, and pass them as `extra_curves`.
2. **A-0011: the alert-only test was not run.** It calls `chflags` on its scratch copies.
3. **A-0012: `data/training_dataset/shared_curves.csv` is not committed** (5,679 hosts, 250 KB, md5 7a248649; host and hash only).
   It is untracked in the task worktree. **Without it the fix does nothing except warn, and 3 of the 23 tests fail (checked). Do not merge before it.**

**Do not approve A-0010 or A-0012 as queued:** each would rerun a whole old command, and A-0012 would add the register entry twice.
Reject them, commit the one file by hand, and allow the retrain edit as a new step.
The live retrain needs your merge and a restart (rule 12) before any of this takes effect.

## Corrections after review (2026-12-19, post-hoc; nothing registered was rerun)
- **A second leaked test row.** TIC_1717732429 (manifest test) and TIC_232679662 (manifest train) are one source: 0.13 arcsec apart,
  both label 0, the same period to all digits, depth equal to 3e-9. Their rows came from one curve, but the raw files on disk now
  differ, so a scan of today's files cannot see them. Neither star is in v2's file.
- **The split fix does not cover this pair.** Covering it would move TIC_232679662 from train to neither. That needs a rule beyond the
  registered ones, so it is left for a separate, pre-registered task (backlog B33).
- **How far the second check went.** Over all 5,679 rows, by equal period, duration, transit count and FAP, 5 pairs: the two
  TIC_27244707 / Teegarden pairs above, the one just named, and two more, both label 0 and train side: TIC_387664866 / TIC_387664868
  (4.2 arcsec) and TIC_1965256662 / TIC_313408643. The OGLE row has no period, so this check cannot see it.
- **v2's T1 is unaffected:** no v2 row shares those four values with another v2 row or with a frozen-test row (reviewer).
- **The same-TIC rule (D3) had no positive control,** and it cannot see one star under two TIC numbers.
- **For B09:** drop TIC_232679662; keep one row each of the other two pairs. Nothing edited.
- `nice` was not recorded in the logs.

## Not done
The three blocked steps; any training-row correction; the name-search fix; a rerun of the failed positive control.

Wall time: scan 148 s, measurements 176 s (23 fits), 4 workers. No TLS, no downloads. md5s are in the register entry.
Tokens: 208,730 new (worker, counted from its transcript) against a budget of 150,000.

**For the daily summary:** Task 0002: shared light curves cannot have changed v2's T1 (0 rows affected) and do not move the 0.9454
headline by more than 0.0003 (2 leaked test rows, the second found in review); split fix built and tested 23/23, but it
needs `shared_curves.csv` committed and the retrain change made, both blocked by the guard.
