"""POST-HOC diagnostic for task 0001-cache-reader-ref; NOT pre-registered, and it does not change the verdict in
reader_check.txt. For each NOT EQUAL pair in reader_check.csv, it says what differs between the FITS round trip and
the raw CSV:
  - cadences (cadenceno) present in only one side, with their quality flags;
  - on shared cadences, the number of differing values per column (exact, NaN == NaN), and the largest |difference|;
  - the FITS's DATA_REL and PROCVER, from the audit header extract.
Positive controls: the same routine on the equal pair must report no difference; on a copy of it with one flux value
nudged it must report exactly one differing cell.
Writes diagnose_failures.txt to data/0001-cache-reader-ref/. Usage: python3 -I diagnose_failures.py --root <ROOT>"""
import argparse, io, os, sys, time, warnings
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm  # noqa: E402

warnings.filterwarnings("ignore")


def roundtrip(lk, path):
    df = lk.read(path).to_pandas().reset_index(); buf = io.StringIO(); df.to_csv(buf, index=False); buf.seek(0)
    return pd.read_csv(buf)


def diff(x, y):
    """What differs between two frames with the same columns, aligned on cadenceno."""
    out = dict(rows_fits=len(x), rows_csv=len(y), cols_same=list(x.columns) == list(y.columns))
    cx, cy = set(x.cadenceno), set(y.cadenceno)
    ox, oy = sorted(cx - cy), sorted(cy - cx)
    out["only_fits"] = (len(ox), (ox[0], ox[-1]) if ox else None, {} if not ox else x[x.cadenceno.isin(ox)].quality.value_counts().to_dict())
    out["only_csv"] = (len(oy), (oy[0], oy[-1]) if oy else None, {} if not oy else y[y.cadenceno.isin(oy)].quality.value_counts().to_dict())
    xa, ya = x.set_index("cadenceno"), y.set_index("cadenceno"); common = sorted(cx & cy)
    xa, ya = xa.loc[common], ya.loc[common]; cols = {}
    for c in xa.columns:
        if c not in ya.columns:
            continue
        a, b = xa[c].to_numpy(), ya[c].to_numpy()
        if a.dtype.kind in "fiu" and b.dtype.kind in "fiu":
            a, b = a.astype(float), b.astype(float); d = ~((a == b) | (np.isnan(a) & np.isnan(b)))
            if d.any():
                dd = np.abs(a[d] - b[d]); cols[c] = (int(d.sum()), float(np.nanmax(dd)) if np.isfinite(dd).any() else float("nan"),
                                                       float(np.nanmedian(dd)) if np.isfinite(dd).any() else float("nan"))
        else:
            d = np.array([str(p) != str(q) for p, q in zip(a, b)])
            if d.any():
                cols[c] = (int(d.sum()), float("nan"), float("nan"))
    out["shared_cadences"] = len(common); out["columns_differing"] = cols
    return out


def fmt(o):
    s = [f"    rows: FITS {o['rows_fits']}, CSV {o['rows_csv']}; same columns {o['cols_same']}; shared cadences {o['shared_cadences']}",
         f"    cadences only in the FITS: {o['only_fits'][0]} (range {o['only_fits'][1]}, quality {o['only_fits'][2]})",
         f"    cadences only in the CSV: {o['only_csv'][0]} (range {o['only_csv'][1]}, quality {o['only_csv'][2]})"]
    if o["columns_differing"]:
        s.append("    differing on shared cadences (column: n values, max |diff|, median |diff|): " + "; ".join(
            f"{c}: {n}, {mx:.3g}, {md:.3g}" for c, (n, mx, md) in o["columns_differing"].items()))
    else:
        s.append("    no value differs on shared cadences")
    return s


def main(root):
    t0 = time.time(); import lightkurve as lk
    lines = [f"task 0001-cache-reader-ref POST-HOC failure diagnostic (not pre-registered; the verdict is unchanged); {time.strftime('%Y-%m-%d %H:%M:%S')}",
             f"diagnose_failures.py md5 {cm.md5(os.path.abspath(__file__))}; reader_check.csv md5 {cm.md5(cm.out_path(root, 'reader_check.csv'))}"]
    R = pd.read_csv(cm.out_path(root, "reader_check.csv")); L = cm.cache_listing(); paths = dict(zip(L.fits, L.path))
    HX = pd.read_csv(os.path.join(root, cm.INPUTS["lightkurve_header_extract.csv"])).drop_duplicates("fits").set_index("fits")
    # positive controls on the equal pair
    eq = R[R.equal.astype(bool)]
    if len(eq):
        r = eq.iloc[0]; x = roundtrip(lk, paths[r.fits]); y = pd.read_csv(os.path.join(root, r.csv)); o = diff(x, y)
        c1 = not o["columns_differing"] and o["only_fits"][0] == 0 and o["only_csv"][0] == 0
        y2 = y.copy(); i = int(np.flatnonzero(np.isfinite(y2.flux.to_numpy()))[0]); y2.loc[i, "flux"] = np.nextafter(y2.loc[i, "flux"], np.inf)
        o2 = diff(x, y2); c2 = list(o2["columns_differing"]) == ["flux"] and o2["columns_differing"]["flux"][0] == 1
        lines.append(f"positive controls on the equal pair (TIC {r.tic} s{r.sector}): no difference reported: {c1}; one flux value nudged by one ulp "
                     f"-> exactly one differing cell reported: {c2}")
    else:
        c1 = c2 = False; lines.append("positive controls: no equal pair to run them on")
    for r in R[~R.equal.astype(bool)].itertuples():
        x = roundtrip(lk, paths[r.fits]); y = pd.read_csv(os.path.join(root, r.csv)); o = diff(x, y)
        h = HX.loc[r.fits] if r.fits in HX.index else None
        lines.append(f"NOT EQUAL {r.kind} TIC {r.tic} s{r.sector} {r.fits} <-> {r.csv}"
                     + (f"; FITS DATA_REL {h.h0_DATA_REL}, PROCVER {h.h0_PROCVER}" if h is not None else ""))
        lines += fmt(o)
    lines.append(f"controls {'PASS' if c1 and c2 else 'FAIL'}; wall {time.time() - t0:.0f} s")
    text = "\n".join(lines) + "\n"; print(text, end=""); open(cm.out_path(root, "diagnose_failures.txt"), "w").write(text)
    return c1 and c2


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); a = ap.parse_args()
    cm.guard_network()
    sys.exit(0 if main(a.root) else 1)
