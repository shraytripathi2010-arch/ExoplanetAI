# Report: task 0001-cache-reader-ref (backlog B04)

**Status: complete. The pre-registered reader check FAILED (1 of 3 pairs equal).** A usable reference now exists, but it
has not been tested.

**For the daily summary:** Task 0001: P.7's cache-reader check failed 1/3 on the pairs that survived the cleanup, mostly
because the cleanup had kept the mismatches; 26 new untested pairs (22 at 2-min, 4 at 20-s) can replace P.5's deleted
references with no download, if they are protected.

Branch `task/0001-cache-reader-ref`, cut from main 2009e9cf, which has not moved. Sources below are in
`data/0001-cache-reader-ref/` (gitignored) unless another path is given.

## What was done

| Part | When | Outcome |
|---|---|---|
| 0 and 1, setup and pre-registration | 2026-11-29 | `docs/cache_reader_ref_prereg.md`, commit 9efed109 at 20:54:37 |
| 2, inventory | 2026-11-29 20:54:42 | 5 surviving pairs; both derivations agree |
| 3, reader check | 2026-11-29 20:55:39 | FAIL, 1/3 |
| Failure diagnostic (post-hoc) | 2026-11-29 20:56:57 | what differs in the two failures |
| Recheck (post-hoc) | 2026-12-19 | counts re-derived; 27 new pairs found |
| 4 and 5, memo, register and report | 2026-12-19 | `docs/cache_reader_ref.md`, and the last section of `RESULTS_SUMMARY.md` |

A first worker ran Parts 0 to 3 and stopped at a usage limit. A second worker checked that work and finished the task.

## Results against the pre-registration

| Item | Result | Source |
|---|---|---|
| Reader check | **FAIL: 1/3 equal** (2-min 1/3; no 20-s pair) | `reader_check.txt`, `reader_check.csv` |
| (a) Eligibility: P.5's 12 pair with P.5's CSVs, and none is cached | PASS | `positive_controls.txt` |
| (b) Comparison: equal to itself; one changed digit and one dropped column are caught | PASS | `positive_controls.txt` |
| (c) Count equals `find` (11,942) | PASS | `positive_controls.txt` |
| (v) Verbatim copy of test_v22.py lines 25-39 | PASS; the diff was empty again on 2026-12-19, and a changed copy was caught | `positive_controls.txt` |
| (n) Network block | PASS | `positive_controls.txt` |
| (h) Header windows, (s) staleness rule, (t) DEV TIC scan | PASS | `inventory.txt` |

The failures:
- **TIC 92352621 s1, `WASP-94_B.csv`:** 18,230 rows against 18,266.
- **TIC 271164755 s74, `Kepler-108.csv`:** the `time` column differs.

**How to read the FAIL.** The cleanup had kept these two files because it could not verify them as duplicates. The sample
was therefore selected by nearly the same comparison as the test, and the result says little about the reader. The
result itself stands as registered.

## Numbers

| | 2026-11-29 (`inventory.txt`) | 2026-12-19 (`recheck_20261219.txt`) |
|---|---|---|
| Cached FITS | 11,942 | 11,969 (27 new, 0 gone, 0 resized) |
| Surviving pairs | 3 single-sector, 2 multi-sector | the same 5, all still cached |
| Pairs added since | not applicable | 27; 26 single-sector (22 at 2-min, 4 at 20-s) |
| DEV-star FITS | 1,443 at 2-min, 371 at 20-s, 6 TPF | the same files |
| P.5's 12 references | 62,985,600 bytes, none cached | the same |

## Check of the first worker's files

- **Scripts:** the 5 pre-registered scripts and 9 inputs still have their registered md5s. Nothing changed after the
  commit.
- **Order of events:** no FITS-reading output predates the commit. The earliest, `cache_fits.csv`, was written at
  20:54:43. Only `positive_controls_precommit.txt` is older, and its controls open no FITS.
- **`diagnose_failures.py`** was written after the result, so it is post-hoc. It is complete, and its output carries the
  md5 of the script as it is now. It did not change the verdict.

Problems found:
1. **The pre-registration missed the selection problem** described above.
2. **The inventory did not notice truncated files.** The two multi-sector survivors are 65,536 bytes each. Across the
   cache, 698 FITS are truncated by size. The check was not affected, because the three tested files are whole.
3. **The diagnostic listed the differences but gave no cause.** The recheck adds one: `WASP-94_B.csv` is byte-identical to
   `WASP-94_A.csv`. For `Kepler-108.csv`, the second worker's first guess, TIC 271164763, was tested and ruled out.
4. **Not recorded:** whether the 2026-11-29 runs used `nice` and `OMP_NUM_THREADS=1`. The recheck did.

## For the backlog

- **training.csv has rows for both WASP-94_A and WASP-94_B, made from the same light curve.** Other hosts could have the
  same problem, because `01_download_known.py` searches by name and keeps the first hit. Nobody has searched for them.
- **The 698 truncated FITS** would fail or mislead anything that reads their flux.
- **The housekeeper's reference check** needs the memo's protection list. The 26 new FITS duplicate CSVs, so the next
  cleanup would propose deleting them.

## md5s

The guard's frozen list is not on main, so the pre-registered files are listed here instead.

| File | md5 |
|---|---|
| `docs/cache_reader_ref_prereg.md` | 74a89f18023b057e204ee4035a37cfa7 |
| `common.py` | fe4e0d7c349501ea5165e013987aee92 |
| `p5_compare.py` | 1902814c80c03891ddf4859201563c3d |
| `controls.py` | 7471ad3b6c922eb634be7e126ee93789 |
| `inventory.py` | 545c80351dbecdf16508c45936e71254 |
| `reader_check.py` | 1f89f437eb57aab519636a704fd1207b |
| `diagnose_failures.py` (post-hoc) | cb19ef8401f5312067053696685ed4a6 |
| `recheck_20261219.py` (post-hoc) | 9b3d6e045cbddb9491b0c1960d167138 |
| `inventory.txt` | 4cf27685db9f71d3ee028d23baeda7f0 |
| `pairs.csv` | f45cda9503e766fe9354e451025d898d |
| `positive_controls.txt` | 5e7a3c4d24ac94b78ea611ecc372548f |
| `reader_check.csv` | 5aeee9f549762306c526f94446b11eac |
| `reader_check.txt` | 75fa3cf9b9875b2430bb51ab1957daec |
| `diagnose_failures.txt` | f9189163fe72d5feeab1a8bfb4efd4b0 |
| `recheck_20261219.txt` | 0ec50c7f62ce4fd76a165148b799a99f |
| `recheck_option_c.csv` | e62b57b87a0357a86858091caac4c44c |

The 9 input md5s are in the pre-registration.

**Wall time:** inventory 25 s, reader check 10 s, diagnostic 3 s, recheck 25 s (a 19 s version ran first, before the new
CSVs were added to its pairing). No TLS and no downloads.

## Not done

- **The reader check on the 26 new pairs.** They appeared after the registered run. Whoever adopts them should register
  them first, then run the test once on all 26.
- **The choice of reference,** which is the user's or P.7's owner's (backlog B25).
- **Any download, deletion, push or merge,** and any change to P.5, test_v22.py or the P.7 draft.
