# Pre-registration: task 0002, shared raw curves across the train/test split (backlog B28)

2026-12-19, committed before any detection or measurement run on real data. **Seen before this commit:** the 5 known
pairs (from task 0001 and the planner), run through the detector's self-test (all 5 under D0, synthetic copy under D2
only); `measure.py --synthetic` on made-up data; a count of which hosts have a raw file; the stored results named below.
No AUC was computed on real rows. Later changes are dated amendments that say what had been seen.

## Inputs (md5)
| input | md5 |
|---|---|
| training.csv at 575bc89e, 5,679 rows | 3ab29adef1e62b692ae868f28cdf68e7 |
| training.csv at cc8182c4, 5,494 rows | 16d77ded4ae0ddf0766a54fee53020e9 |
| data/negbuild/training_v2.csv, 1,458 rows | 78ddd39df53b74a5408467425139864f |
| data/negbuild/eval_v2.csv | 11f6ad0ee30c79fb0c805b82f31727e3 |
| data/cleaning_v2_validation/split/split.csv (P.3a) | d188e53df42aaeef9d124b1b45ffe26d |
| data/training_dataset/split_manifest.json | c19c5dc85512efdb92aec3eda4d95edc |
| data/negbuild/results/scores_t1.csv; train_v2.json | 69abdb096929bf810ff056780ce4c5ad; d5d9044eebdddb2830b4b411da76986d |
| models/v2_candidate/model.joblib; models/best_model.joblib | f7c18661ef903f11ac999dc2fddd8448; fe3fa82f36cc978396c68be07d6057f9 |
| code/experiments/positive_class_tic_ids.csv | a9d9a9db357cf93982d1c6d1712b1870 |

## Code (md5)
| file | md5 |
|---|---|
| code/shared_curves.py | 494af1ee721ff58224d2f92393b8829a |
| code/experiments/shared_curve_leakage/detect.py | d4d281d872a5adb46764066653dd9efb |
| code/experiments/shared_curve_leakage/measure.py | 9150b45b57fc51bd69c94e8ae882ed3e |
| code/05_train_models.py (feature matrix only) | 194d07bd972a0fbfcd55490dc2d6365f |

## Part 2: groups
- **Hosts:** every pinned host and every training_v2.csv host (6,682 names). **Files:** the four folders in the task, plus
  `data/negpilot/raw` and `data/negpilot/v2/raw` (65 v2 hosts have their raw file only there). All files of a host
  are compared. Where one is needed, the order is known, negative, retrain, negbuild, negpilot, negpilot v2.
- **Link between two hosts**, any of:
  - **D0** same md5 of the decompressed file;
  - **D1** same fingerprint (`shared_curves.curve_fingerprint`: finite (time, flux) rows, time to 1e-5 d, flux to 6
    significant digits, sorted, md5). Reformatting can move a value across a rounding edge; D2 covers that case;
  - **D2** shared unique (time, flux) keys >= 50% of the shorter curve's. Candidates: at least one shared key, and at
    least 10% of the smaller sample, in an index of the cadences whose time hash is 0 mod 50 (~2%); then full curves;
  - **D3** same TIC, from `TIC_<id>` names and positive_class_tic_ids.csv (any resolution status; the status is
    reported). nasa_pscomppars_cache.csv has no TIC column, so it cannot add a link.
- **Groups** are the connected components over D0-D3. D3-only groups are reported apart.
- A curve with no finite row has no D1 or D2. Curves under 500 finite rows can be missed by the D2 index; counted.
- **Controls, all must pass or the task stops:** the 5 known pairs under D0; a copy of 55_Cnc's curve with rows shuffled,
  numbers reformatted to 10 digits and 10% of rows dropped, under D2 and not D0 or D1; 20 pairs of different stars with
  the same first and last cadence number (same sector; names sorted; known pairs left out) each sharing < 50%.

## Part 3: v2's T1
- Split: `split_by_host` as at 575bc89e, copied into measure.py. Recipe: `CalibratedClassifierCV(clone(
  fe3fa82f.estimator), cv=5, method="sigmoid")`, 33 features, one thread per fit.
- **Reproduce:** scores_t1.csv and the stored model on the 596 test rows each give 0.9618722435623844 within 1e-6, or stop.
- **M1 (primary):** drop every v2 train row in a group with a v2 test row; refit; score the same 596 rows.
  Delta = AUC(handled) - AUC(refit control with no row dropped); paired bootstrap, 1,500 resamples, seed 42.
- **Noise control:** 20 refits (seeds 2000-2019), each dropping as many ungrouped train rows with the same labels.
- **M2 (secondary):** stored models; drop test rows in a group with a train row of v2 or of the pinned training.csv.
- **Wording:** "the leak changes T1" only if the CI excludes 0 **and** Delta is outside the range of the 20 control deltas.
  If M1 drops no row: "T1 cannot change; 0 rows affected", and no refit.

## Part 4: fe3fa82f's headline
- **Reproduce** 0.9454155993948381 within 1e-6 on the manifest-test rows of the cc8182c4 file, or stop Part 4. The pinned
  rows' AUC is also given.
- Same design and wording rule on the cc8182c4 rows: train = the old split's train side, test = manifest-test rows.
- **Positive control:** 50 manifest-test rows (seed 42) added to the train rows; their AUC must rise against the refit
  control, with the paired bootstrap's lower bound above 0. If not, the design cannot see a leak, and the report says so.
