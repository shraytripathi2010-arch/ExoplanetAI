# Options: a new reference for P.7's cache-reader unit test (task 0001-cache-reader-ref)

**This is a proposal.** The choice belongs to the user or to P.7's owner (backlog B25). Nothing here changes P.5 or
the P.7 draft.

**The question.** P.7's unit test (iv) reuses P.5's test (i): a cached FITS, read the way the harness reads it, must
reproduce the raw CSV of the same star and sector exactly. The 2026-11-29 cache cleanup deleted all 12 FITS that P.5
used. Which files should P.7 use instead?

**Recommendation: option A2.** Use the 26 single-sector pairs that the live service has created since the cleanup
(22 at 2-min, 4 at 20-s). They cover both cadences and need no download. They have not been tested yet, and they must
be protected before the next cleanup. If P.5's own files are preferred, option B restores them with a 63 MB download.

Sources: `inventory.txt`, `reader_check.txt` and `diagnose_failures.txt` (2026-11-29), and `recheck_20261219.txt`
(2026-12-19, post-hoc). All are in `data/0001-cache-reader-ref/`, which is gitignored.

## What was found

**The pre-registered check failed: 1 of 3 pairs is equal** (2026-11-29; all 2-min; no 20-s pair existed).

| Pair | Result | What differs |
|---|---|---|
| TIC 152358293 s104, `TIC_152358293.csv` | equal | nothing |
| TIC 92352621 s1, `WASP-94_B.csv` | not equal | 18,230 rows against 18,266, and most values |
| TIC 271164755 s74, `Kepler-108.csv` | not equal | `time` and `timecorr` by up to 2e-8 d; PDCSAP flux by about 388 (median) |

**This FAIL is weak evidence about the reader,** because of how these three files survived.
- The cleanup deleted 6,792 of the 6,793 FITS it had verified as duplicates of a CSV. It kept the other one,
  TIC 152358293, because it was protected.
- It also kept the 4 FITS it could not verify as duplicates. The two failing pairs are among those 4.
- So the surviving sample was selected by almost the same comparison that the test makes. The pre-registration did not
  note this.

**The two failures look like CSVs taken from another target** (post-hoc).
- `WASP-94_B.csv` is byte-identical to `WASP-94_A.csv`, which the cleanup had verified against TIC 92352620's own FITS
  (18,181 of 18,181 good cadences). So it holds WASP-94 A's light curve, not B's.
- `Kepler-108.csv` has the same cadences, SAP flux and centroids as the FITS. Its PDCSAP flux and barycentric
  correction differ, as they would if the same pixels had been processed for a slightly different target position.
  Which target is not known. The neighbour TIC 271164763 is ruled out: it is 193 arcsec away, and its time correction
  fits worse.
- The cause was not confirmed. `code/01_download_known.py` searches by host name and keeps the first hit, which could
  explain these two. It cannot be the only cause, because a file downloaded by TIC number has the same problem (see A2).

**The cache has changed since.** It held 11,942 FITS on 2026-11-29 and holds 11,969 on 2026-12-19.
- None is gone, and none changed size.
- The 27 new FITS all pair with new CSVs in `data/retrain_pipeline/raw/`. Of these pairs, 26 are single-sector. The
  other, TIC 43868600 s98, spans 57 d.
- The service also wrote 2 other raw CSVs, TIC 284700791 and TIC 453972375. They are 3.3-min data from TESS-SPOC FITS,
  which are cached in a separate folder. P.5's test covers only 2-min and 20-s files, so they cannot pair.

## The options

| Option | 2-min | 20-s | Download | Who approves |
|---|---|---|---|---|
| A1. Pairs that survived the cleanup | 3 (1 equal) | 0 | none | P.7's owner |
| **A2. Pairs created since the cleanup** | **22** | **4** | none; keeps 89.2 MB cached | P.7's owner |
| B. P.5's 12 files, downloaded again | 8 | 4 | 63.0 MB | the user |
| C. Frozen hashes from DEV-star FITS | 8 | 4 | none; keeps 62.5 MB cached | P.7's owner |
| D. A2 + B | 30 | 8 | 63.0 MB | the user |

### A1. The pairs that survived the cleanup
- **Tests:** that the reader reproduces a CSV exactly.
- **Coverage:** one usable 2-min pair, in sector 104, and no 20-s pair.
- **Cannot catch:** anything specific to 20-s files. Keeping only the pair that passed would also be selecting on the
  result.

### A2. The pairs created since the cleanup
- **Tests:** the same thing as P.5's test, on 26 pairs from 22 sectors (1 to 92).
- **Why these pairs are fair:** they are every single-sector pair whose CSV is in `data/retrain_pipeline/raw/`. The
  rule uses no result.
- **Could a CSV hold the wrong star?** The retrain pipeline searches by TIC number, but that does not guarantee the right
  star: its `TIC_666567477.csv` is byte-identical to `TIC_27244707.csv`. For these 26 pairs the risk is low: the 27 new
  FITS and the 27 new 2-min and 20-s CSVs match one to one by TIC, cadence and time. If a pair fails when the test is
  run, first check whether the CSV holds another star's curve. The failure still counts.
- **Separation:** none of the 26 TICs is in `split.csv`.
- **Cannot catch:** an error that the service and the harness share. Both use lightkurve 2.6.0, and the CSVs were
  written only weeks ago. P.5's test had the same limit.
- **Risks:**
  - The FITS are now duplicates of CSVs, which is exactly what the cleanup deletes.
  - The CSVs belong to the live service, so P.7 should record the md5s of both files when it adopts them.
- **To adopt it:** P.7's registration names the 26 pairs, and the test then runs once on all of them. A failure there
  stops P.7, as the draft says.

### B. P.5's 12 files, downloaded again
- **Tests:** P.5's test exactly as registered.
- **Cost:** 62,985,600 bytes (2-min 15,422,400; 20-s 47,563,200), from the delete list.
- **Cannot catch:** the same shared errors as A2. If MAST has reprocessed a sector, a mismatch would come from the data
  and not the reader. Compare size, DATA_REL and PROCVER with this table first:

| Cadence | FITS | Bytes | DATA_REL | PROCVER |
|---|---|---|---|---|
| 2-min | `tess2022057073128-s0049-0000000072437047-0221-s_lc.fits` | 1,964,160 | 97 | spoc-5.0.96-20230729 |
| 2-min | `tess2025127075000-s0092-0000000333314269-0289-s_lc.fits` | 1,949,760 | 126 | spoc-5.0.121-20250526 |
| 2-min | `tess2021232031932-s0042-0000000422487869-0213-s_lc.fits` | 1,863,360 | 60 | spoc-5.0.43-20210918 |
| 2-min | `tess2020160202036-s0026-0000000164781116-0188-s_lc.fits` | 1,820,160 | 37 | spoc-5.0.3-20200718 |
| 2-min | `tess2024196212429-s0081-0000000272080244-0276-s_lc.fits` | 1,946,880 | 114 | spoc-5.0.107-20240830 |
| 2-min | `tess2021175071901-s0040-0000000137155210-0211-s_lc.fits` | 2,062,080 | 57 | spoc-5.0.40-20210812 |
| 2-min | `tess2024003055635-s0074-0000000417659078-0269-s_lc.fits` | 1,952,640 | 105 | spoc-5.0.104-20240131 |
| 2-min | `tess2021232031932-s0042-0000000399967279-0213-s_lc.fits` | 1,863,360 | 60 | spoc-5.0.43-20210918 |
| 20-s | `tess2022244194134-s0056-0000000200532605-0243-a_fast-lc.fits` | 12,078,720 | 80 | spoc-5.0.76-20221004 |
| 20-s | `tess2022357055054-s0060-0000000021267079-0249-a_fast-lc.fits` | 11,128,320 | 85 | spoc-5.0.79-20221214 |
| 20-s | `tess2025099153000-s0091-0000000068504570-0288-a_fast-lc.fits` | 11,897,280 | 125 | spoc-5.0.120-20250522 |
| 20-s | `tess2022273165103-s0057-0000000427761355-0245-a_fast-lc.fits` | 12,458,880 | 82 | spoc-5.0.77-20221025 |

### C. Frozen hashes from DEV-star FITS
- **Tests:** only that the reader's output does not change after the day it is hashed.
- **Available:** 1,443 2-min and 371 20-s files, none of them truncated. DEV stars are excluded from every P.7 sample.
- **Proposed rule:** whole DEV files in md5("P7reader|<file name>") order, one per star: the first 8 at 2-min, then the
  first 4 at 20-s. The resulting 12 files are in `recheck_option_c.csv`. Only names, sizes and file md5s were used.
- **Cannot catch:** a reader that already disagrees with 06's raw CSVs.

### D. A combination
- **A2 + B** gives 38 pairs. It adds P.5's own files, but A2 already covers both cadences.
- **A1 + B** and **A1 + C** also reach 20-s, but they were worth considering only while A2 did not exist.

## Why A2

1. It is the only option that tests exact agreement at both cadences without a download.
2. It has more pairs than P.5 had: 22 against 8 at 2-min, and 4 each at 20-s.
3. Its pairs were not chosen by the thing being tested (CLAUDE.md rule 3), unlike A1's.

**What would change this:** if the user wants the test to be literally P.5's, choose B. If the A2 files are deleted
before they are protected, B is the next best.

## Proposed protection list (CLAUDE.md rule 13)

A future cleanup should keep these files. Nothing enforces this yet: the list takes effect only when the housekeeper's
checks include it.
- **If A2 is chosen:** the 26 FITS below, and their CSVs, `data/retrain_pipeline/raw/TIC_<n>.csv`.
- **In any case:** `tess2026137223500-s0104-0000000152358293-0306-s_lc.fits`, the one surviving pair that is equal. The
  2026-11-29 cleanup already treated it as protected.
- **If B is chosen:** the 12 FITS in option B's table, once downloaded.
- **If C is chosen:** the 12 FITS in `recheck_option_c.csv`.

| Cadence | Sector | FITS |
|---|---|---|
| 2-min | 1 | `tess2018206045859-s0001-0000000141527965-0120-s_lc.fits` |
| 2-min | 2 | `tess2018234235059-s0002-0000000117549294-0121-s_lc.fits` |
| 2-min | 7 | `tess2019006130736-s0007-0000000443823169-0131-s_lc.fits` |
| 2-min | 9 | `tess2019058134432-s0009-0000000048331751-0139-s_lc.fits` |
| 2-min | 11 | `tess2019112060037-s0011-0000000207778235-0143-s_lc.fits` |
| 2-min | 14 | `tess2019198215352-s0014-0000000459220381-0150-s_lc.fits` |
| 2-min | 15 | `tess2019226182529-s0015-0000000224298134-0151-s_lc.fits` |
| 2-min | 19 | `tess2019331140908-s0019-0000000002507547-0164-s_lc.fits` |
| 2-min | 24 | `tess2020106103520-s0024-0000000017542166-0180-s_lc.fits` |
| 2-min | 28 | `tess2020212050318-s0028-0000000299780329-0190-s_lc.fits` |
| 2-min | 34 | `tess2021014023720-s0034-0000000174599051-0204-s_lc.fits` |
| 2-min | 47 | `tess2021364111932-s0047-0000000022705558-0218-s_lc.fits` |
| 2-min | 57 | `tess2022273165103-s0057-0000000375850439-0245-s_lc.fits` |
| 2-min | 60 | `tess2022357055054-s0060-0000000021291176-0249-s_lc.fits` |
| 2-min | 62 | `tess2023043185947-s0062-0000000310537530-0254-s_lc.fits` |
| 2-min | 62 | `tess2023043185947-s0062-0000000383806208-0254-s_lc.fits` |
| 2-min | 63 | `tess2023069172124-s0063-0000000034737413-0255-s_lc.fits` |
| 2-min | 63 | `tess2023069172124-s0063-0000000462072242-0255-s_lc.fits` |
| 2-min | 64 | `tess2023096110322-s0064-0000000280857321-0257-s_lc.fits` |
| 2-min | 64 | `tess2023096110322-s0064-0000000316236118-0257-s_lc.fits` |
| 2-min | 80 | `tess2024170053053-s0080-0000000365259442-0275-s_lc.fits` |
| 2-min | 87 | `tess2024353092137-s0087-0000000409264172-0284-s_lc.fits` |
| 20-s | 43 | `tess2021258175143-s0043-0000000016048383-0214-a_fast-lc.fits` |
| 20-s | 57 | `tess2022273165103-s0057-0000000378291076-0245-a_fast-lc.fits` |
| 20-s | 58 | `tess2022302161335-s0058-0000000050120414-0247-a_fast-lc.fits` |
| 20-s | 92 | `tess2025127075000-s0092-0000000444147275-0289-a_fast-lc.fits` |
