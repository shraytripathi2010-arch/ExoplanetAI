# Pre-registration: a new reference for P.7's cache-reader unit test (task 0001-cache-reader-ref, backlog B04)

**Date:** 2026-11-29. **Branch:** `task/0001-cache-reader-ref`, cut from main `2009e9cf` (re-derived with
`git rev-parse main`).

**Status.** This file is committed alone, before any FITS file is opened.
- Before this commit, only the controls that open no FITS file were run: (v), (n), (a) and (b) (section 4).
- The first pre-commit run of (b) **failed** for a construction reason: its edit pattern did not match flux written in
  scientific notation (`4.6800235e+06`). No edit was made, and the control reported 0 cells changed. The edit was
  fixed to change the last mantissa digit. Every later run passed, including the run with the final scripts
  (section 7).
- Nothing below is changed after a result is seen. A correction would be a dated amendment saying what was seen.

**Why.** P.5's unit test (i) compared 12 cached FITS with their raw CSVs (12/12 equal). All 12 FITS were deleted by
the 2026-11-29 cache cleanup. P.7's draft (branch cleaning-v23, "Unit tests", item (iv)) reuses that test, so it
needs a new reference. This task measures what is left and proposes options. It does not choose one.

## Paths and inputs

- **ROOT** is the main checkout. Scripts take it as `--root`.
- **CACHE** is `~/.cache/lightkurve/mastDownload/TESS`. Scripts find it with `os.path.expanduser`.
- Both are read-only. Outputs go only to this worktree's `data/0001-cache-reader-ref/`, which is gitignored (`*`).

Inputs (paths relative to ROOT; md5 recorded 2026-11-29 20:41, and again by every script run):

| File | md5 |
|---|---|
| `data/cleaning_v2_validation/code/test_v22.py` | `4e6959a0a0d3ffef3aacf53001ef3207` |
| `data/cleaning_v2_validation/results/test_v22.txt` | `2a33a024be573728999b611d78f678cb` |
| `data/cleaning_v2_validation/code/diskplan.py` | `58079a31113ba96769d27be6a09b2f0a` |
| `data/cleaning_v2_validation/results/diskplan_fits.csv` | `e2f066dcc45850529c4287dd8e9c3b4b` |
| `data/cleaning_v2_validation/p5/csv_inventory.csv` | `80bf0ff9568044d5c2e53ff99635ff4a` |
| `audit/lightkurve_delete_list.csv` | `ef67dbfcaca92df9890cc26c85e7f370` |
| `audit/lightkurve_deletion_log.csv` | `605e7b3cd9165287f1f1073aec88c3f3` |
| `audit/lightkurve_header_extract.csv` | `1554f4860cfc590be02fef32c601cf7f` |
| `data/cleaning_v2_validation/split/split.csv` | `d188e53df42aaeef9d124b1b45ffe26d` |

diskplan.py's host-to-TIC map files in `code/experiments/` are also read. Their md5s are recorded in the inventory
output.

**Environment:** Python 3.11.4, lightkurve 2.6.0, astropy 8.0.1, pandas 2.3.3, numpy 2.4.6. Runs use one process,
`nice -n 10` and `OMP_NUM_THREADS=1`. Sockets and astropy downloads are disabled inside every script (control (n)).

## 1. Eligibility

**Cached FITS.** Every entry named `*.fits` under CACHE. TIC, sector and kind come from the file name:
- `-s_lc.fits` is 2-min;
- `-a_fast-lc.fits` is 20-s;
- `_tp.fits` or `-tp.fits` is a TPF;
- anything else is "other".

Only 2-min and 20-s files can pair.

**Raw CSVs.**
- **Source.** The 12,188 rows of `csv_inventory.csv`, which give TIC, t0 and t1. Added to them is any CSV in
  diskplan.py's RAWDIRS that is missing from the inventory. For those, the TIC follows diskplan's rule (a
  `TIC_<n>` file name, or the host map built from diskplan's files), and t0 and t1 come from diskplan's `span()`.
- **Changed files.** A CSV whose mtime is later than `csv_inventory.csv`'s has its t0 and t1 recomputed from the
  file with diskplan's `span()`.
- **Cadence kind.** Computed as diskplan computed it: the median spacing of the first 60 or fewer time values in the
  file. Under 0.5 min is 20-s, under 2.5 min is 2-min, and the rest is "other".

**Sector window.** TSTART and TSTOP from the FITS file's own extension-1 header. Only headers are read, never flux.
In control (a), the window comes instead from `h1_TSTART`/`h1_TSTOP` in the header extract, because those FITS are
gone.

**Pair.** A FITS file and a CSV pair when they have the same TIC and the same kind, and the CSV span overlaps the
window: t0 ≤ TSTOP and t1 ≥ TSTART. This is diskplan's rule. Every overlapping CSV is kept, not only the first.

**Eligible pair.** A pair is eligible when all three hold:
- the CSV exists now;
- t1 − t0 < 30 d (P.5's single-sector rule);
- the CSV's kind equals the FITS kind.

A pair with t1 − t0 ≥ 30 d is multi-sector. Multi-sector pairs are counted and listed, but not tested.

**The tested set** is the union of two groups:
- every eligible pair from the independent pairing;
- every pair from the diskplan join (`diskplan_fits.csv` rows whose FITS is in today's cache) whose CSV exists and
  is single-sector by the rule above.

So no pair found by either derivation escapes the test. Pairs on which the two derivations disagree are reported,
with the reason.

## 2. No selection

- Every pair in the tested set is run once.
- None is dropped or chosen because of its result.
- An exception counts as a failure and is reported with its message.

## 3. The check (exactly P.5's test (i))

1. `lk.read(fits).to_pandas().reset_index()`.
2. `to_csv(index=False)` into an in-memory buffer (`io.StringIO`), then `read_csv` of that buffer. Control (b) has an
   informative line showing that `to_csv` writes the same text to a buffer as to a file.
3. Compare with `read_csv(raw CSV)` using test_v22.py's `frame_equal` and `same`, unchanged.
   - They are copied verbatim into `p5_compare.py`, between BEGIN and END markers.
   - Control (v) checks the copy at run time.
   - `diff <(sed -n 25,39p test_v22.py) <block>` is empty, while the same diff on a copy with one character changed
     is not.

**Per pair:** equal, or not equal with `frame_equal`'s reason (or the error).

**Overall:**
- **PASS** if all n tested pairs are equal and n ≥ 1;
- **FAIL** if any is not equal;
- **NO ELIGIBLE PAIR** if n = 0.

The result is reported as k/n, by kind. It changes nothing in P.5 or P.7.

## 4. Positive controls

Each must come out as stated, or the run is invalid.

**(a) Eligibility** (`controls.py`, opens no FITS).
- P.5's reference selection (test_v22.py lines 99–102) is re-run unchanged, with n = 8, on `diskplan_fits.csv` and
  `csv_inventory.csv`.
- It must give the same 12 (TIC, sector) as test_v22.txt's test (i) lines.
- For each of the 12, the eligibility code is run with the window from the header extract. P.5's CSV must be among
  the eligible CSVs. Any other eligible CSV is listed.
- P.5's own lookup (`glob CACHE/*/<name>`) must find none of the 12 FITS. That same lookup must find exactly one hit
  for a FITS that exists (lookup control).

**(b) Comparison** (opens no FITS). Uses the first of P.5's 12 reference CSVs in its selection order:
- `frame_equal` returns `(True, "equal")` for the CSV against itself;
- it returns not equal against a copy with one `flux` value changed in its last significant digit (text level, then
  `read_csv`). Exactly one cell must differ;
- it returns not equal against a copy with its last column dropped.

**(c) Count.** The count of `*.fits` entries in the cache listing (`os.walk`, files and directories, as `find`
matches) equals `find <CACHE> -name '*.fits' | wc -l`, run in bash with pipefail.

**Extra guards, each with its own positive control:**
- **(v) Verbatim copy.** The copy equals test_v22.py lines 25–39, and a one-character mutation is detected.
- **(n) Network block.** A loopback `socket.connect` and a `urlopen` both raise `NetworkDisabled`.

**Inventory scans** (`inventory.py`):
- **(h) Header windows.** The TSTART/TSTOP read by inventory.py equal the header extract's to 1e-9 d, for every FITS
  in both. At least one such FITS must exist.
- **(s) Staleness rule.** `csv_inventory.csv` tests newer than `diskplan_fits.csv`, and `diskplan_fits.csv` does not
  test newer than itself.
- **(t) DEV TIC scan.** A TIC known to be cached, typed as csv_inventory's TICs are, is counted.

A failure of (h), (s) or (t) invalidates only the part it controls, and is reported.

`reader_check.py` re-runs (v), (n), (a), (b) and (c) in its own process before the check. If any of them fails, the
check is not run.

## 5. Inventory (Part 2), as defined before it is run

- **Cached FITS by kind:** count and bytes.
- **Diskplan join:** the rows of `diskplan_fits.csv` that have a CSV and whose FITS name is in today's cache.
- **Independent pairing:** as in section 1. Agreement with the diskplan join is reported at pair level and at FITS
  level.
- **Staleness:**
  - CSVs in RAWDIRS (`glob <ROOT>/<dir>/*.csv*`, diskplan's pattern) whose mtime is later than `diskplan_fits.csv`'s;
  - their pairs with cached FITS, by the same rule. These pairs are part of the independent pairing.
- **Survivors:** for every FITS in any pair, its status in the delete list (`ok`, `protected`), the deletion log
  (`status`) and the header extract (`verified_duplicate`, `protected`, `matched_csv`). Also:
  - header-extract rows that are not on the delete list;
  - delete-list FITS still in the cache, expected 0.
- **DEV-star FITS:**
  - DEV stars are the `split.csv` rows with `part == DEV`;
  - each one's TIC comes from csv_inventory by its `raw` path, or else by diskplan's rule;
  - cached FITS of those TICs are counted by kind, with bytes. Names and sizes only: the inventory reads no DEV flux.
- **Split of tested pairs.** Each tested pair's split part is reported (DEV, HOLDOUT or not in split). The Part 3
  check reads every tested pair, whatever its split, as P.5's test did.

## 6. Outputs

All outputs go to `data/0001-cache-reader-ref/`, which is gitignored:
- `positive_controls.txt` (the reader-check run) and `positive_controls_precommit.txt` (controls (a) and (b) before
  this commit);
- `inventory.txt`, `pairs.csv`, `cache_fits.csv`, `headers.csv`, `stale_csvs.csv`, `dev_fits.csv`;
- `reader_check.csv`: TIC, sector, kind, CSV path relative to ROOT, FITS name, rows, columns, and equal or the
  reason it is not;
- `reader_check.txt`.

Temporary files go only to `tmp/` inside that folder.

## 7. Scripts (`code/experiments/cache_reader_ref/`), fixed by this commit

| Script | md5 | Role |
|---|---|---|
| `common.py` | `fe4e0d7c349501ea5165e013987aee92` | paths, guards, cache listing, CSV kind and span, pairing rule, P.5's selection |
| `p5_compare.py` | `1902814c80c03891ddf4859201563c3d` | verbatim `same` and `frame_equal` (test_v22.py lines 25–39) |
| `controls.py` | `7471ad3b6c922eb634be7e126ee93789` | controls (v), (n), (a), (b), (c) |
| `inventory.py` | `545c80351dbecdf16508c45936e71254` | Part 2, with controls (c), (h), (s), (t) |
| `reader_check.py` | `1f89f437eb57aab519636a704fd1207b` | Part 3, after re-running the controls |

The scripts are committed with the memo and the report, after the run, with these same md5s. Run order:
`controls.py --which ab` (done before this commit), then `inventory.py`, then `reader_check.py`, each with `--root`.

**Pre-commit evidence** (`positive_controls_precommit.txt`, final scripts, 2026-11-29 20:53):
- (v), (n), (a) and (b) all PASS.
- (a): P.5's selection re-runs to the same 12 (TIC, sector) as test_v22.txt (8 × 2-min, 4 × 20-s). All 12 pair with
  P.5's CSVs, and with no other eligible CSV. None of the 12 FITS is in today's cache. All 12 are on the delete list,
  totalling 63.0 MB (62,985,600 bytes).
- (b): `11_Com.csv` (15,467 rows, 24 columns) equals itself. Changing flux `4.7431625e+06` to `4.7431626e+06` gives
  `(False, 'column flux differs')`. Dropping `pos_corr2` gives not equal.

## 8. Not done, by design

- No download, network, TLS, BLS or feature computation.
- No deletion outside `data/0001-cache-reader-ref/tmp/`.
- No change to test_v22.py, P.5, the P.7 draft or any cleaning code.
- **No frozen list.** The guard's frozen list is not on main. Following the task, it is not created. The
  pre-registered files and their md5s are listed in the report instead. This supersedes the worker definition's
  `frozen.txt` step for this task.
- **The choice of reference** is left to the user or P.7's owner (backlog B25). The memo
  (`docs/cache_reader_ref.md`) is a proposal.
