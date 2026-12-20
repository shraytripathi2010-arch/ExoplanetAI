"""Part 3: the cache-reader check for task 0001-cache-reader-ref (pre-registered in docs/cache_reader_ref_prereg.md,
section 3). First runs controls (v), (n), (a), (b) and (c) in this same process and writes positive_controls.txt; if any
control fails, the check is not run. Then, for every pair that inventory.py marked `tested` in pairs.csv, exactly P.5's
test (i): lk.read(FITS).to_pandas().reset_index(), written with to_csv(index=False) to an in-memory buffer and read
back with read_csv, compared with read_csv(raw CSV) by P.5's frame_equal (p5_compare.py, a verbatim copy).
Writes reader_check.csv and reader_check.txt to data/0001-cache-reader-ref/. One process, no network.
Usage: python3 -I reader_check.py --root <ROOT>"""
import argparse, io, os, sys, time, warnings
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm  # noqa: E402
import controls  # noqa: E402
from p5_compare import frame_equal  # noqa: E402

warnings.filterwarnings("ignore")  # as test_v22.py line 17


def main(root):
    t_start = time.time()
    import astropy, lightkurve as lk, numpy as np
    vers = f"python {sys.version.split()[0]}; lightkurve {lk.__version__}; astropy {astropy.__version__}; pandas {pd.__version__}; numpy {np.__version__}"
    head = [f"task 0001-cache-reader-ref reader check; {time.strftime('%Y-%m-%d %H:%M:%S')}; {vers}",
            "inputs md5: " + "; ".join(f"{k} {v}" for k, v in cm.input_md5s(root).items()),
            "scripts md5: " + "; ".join(f"{f} {cm.md5(os.path.join(cm.HERE, f))}" for f in sorted(os.listdir(cm.HERE)) if f.endswith(".py"))]
    L = cm.cache_listing()
    ok, lines = controls.run(root, "abc", listing=L)
    text = "\n".join(head + lines) + "\n"; print(text, end="", flush=True)
    open(cm.out_path(root, "positive_controls.txt"), "w").write(text)
    if not ok:
        msg = "A POSITIVE CONTROL FAILED: the reader check is invalid and was not run.\n"
        print(msg, end=""); open(cm.out_path(root, "reader_check.txt"), "w").write("\n".join(head) + "\n" + msg)
        return False
    pairs_path = cm.out_path(root, "pairs.csv"); P = pd.read_csv(pairs_path); T = P[P.tested.astype(bool)]
    paths = dict(zip(L.fits, L.path)); rows = []
    for r in T.itertuples():
        row = dict(tic=int(r.tic), sector=int(r.sector), kind=r.kind, csv=r.csv, fits=r.fits)
        try:
            df = lk.read(paths[r.fits]).to_pandas().reset_index(); buf = io.StringIO()
            df.to_csv(buf, index=False); buf.seek(0)
            x = pd.read_csv(buf); y = pd.read_csv(os.path.join(root, r.csv))
            eq, why = frame_equal(x, y)
            row.update(rows=len(x), columns=len(x.columns), csv_rows=len(y), csv_columns=len(y.columns), equal=bool(eq), result=why)
        except Exception as e:
            row.update(rows=None, columns=None, csv_rows=None, csv_columns=None, equal=False, result=f"error {type(e).__name__}: {e}")
        rows.append(row); print(f"  {'equal' if row['equal'] else 'NOT EQUAL'} {r.kind} TIC {r.tic} s{r.sector}: {row['result']}", flush=True)
    R = pd.DataFrame(rows, columns=["tic", "sector", "kind", "csv", "fits", "rows", "columns", "csv_rows", "csv_columns", "equal", "result"])
    R.to_csv(cm.out_path(root, "reader_check.csv"), index=False)
    n, k = len(R), int(R.equal.sum()) if len(R) else 0
    verdict = "NO ELIGIBLE PAIR" if n == 0 else ("PASS" if k == n else "FAIL")
    out = head + [f"pairs.csv md5 {cm.md5(pairs_path)}: {len(P)} pairs, {n} tested",
                  f"reader check: {verdict}: {k}/{n} equal; " + ", ".join(f"{kd} {int(g.equal.sum())}/{len(g)}" for kd, g in R.groupby("kind"))]
    out += [f"  {'equal    ' if r.equal else 'NOT EQUAL'} {r.kind} TIC {r.tic} s{r.sector} {r.fits} <-> {r.csv}: rows {r.rows}, columns {r.columns}; {r.result}"
            for r in R.itertuples()]
    out.append(f"wall {time.time() - t_start:.0f} s (controls included)")
    print("\n".join(out[3:])); open(cm.out_path(root, "reader_check.txt"), "w").write("\n".join(out) + "\n")
    return verdict != "FAIL"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); a = ap.parse_args()
    cm.guard_network()
    sys.exit(0 if main(a.root) else 1)
