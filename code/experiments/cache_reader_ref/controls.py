"""Positive controls for task 0001-cache-reader-ref (pre-registered in docs/cache_reader_ref_prereg.md, section 4).
  (a) eligibility: the pairing code, run on the (TIC, sector, kind) of P.5's 12 references with sector windows from the
      header extract, pairs all 12 with P.5's CSVs, and finds none of their FITS in today's cache. Opens no FITS.
  (b) comparison: frame_equal on one of P.5's reference CSVs: equal to itself; not equal to a copy with one flux value
      changed in its last digit; not equal to a copy with one column dropped. Opens no FITS.
  (c) count: the cache listing's count of *.fits equals `find <CACHE> -name '*.fits' | wc -l`. Opens no FITS.
  (v) verbatim copy: p5_compare.py's block equals test_v22.py lines 25-39; a one-character mutation must be caught.
  (n) network guard: a loopback connection and a urlopen both raise NetworkDisabled.
Usage: python3 -I controls.py --root <ROOT> --which ab|abc --out <name in data/0001-cache-reader-ref/>"""
import argparse, io, os, re, sys, time, urllib.request
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm  # noqa: E402
from p5_compare import frame_equal  # noqa: E402


def control_verbatim(root):
    src = open(os.path.join(root, cm.INPUTS["test_v22.py"])).read().split("\n")[24:39]
    mine = open(os.path.join(cm.HERE, "p5_compare.py")).read().split("\n")
    i, j = mine.index("# BEGIN verbatim copy of test_v22.py lines 25-39"), mine.index("# END verbatim copy")
    block = mine[i + 1:j]
    equal = block == src
    mutated = [l.replace("0.0", "0.1", 1) for l in block]
    caught = mutated != src
    ok = equal and caught and len(src) == 15
    return ok, [f"(v) verbatim copy: {'PASS' if ok else 'FAIL'}: p5_compare.py block ({len(block)} lines) equals test_v22.py lines 25-39 "
                f"({len(src)} lines): {equal}; positive control (one '0.0' -> '0.1' in the copy) detected as different: {caught}"]


def control_network():
    out = []
    for name, fn in [("socket.connect 127.0.0.1:9", lambda: cm.socket.socket().connect(("127.0.0.1", 9))),
                     ("urlopen http://127.0.0.1:9/", lambda: urllib.request.urlopen("http://127.0.0.1:9/", timeout=1))]:
        try:
            fn(); out.append((name, False, "no exception: guard inactive"))
        except cm.NetworkDisabled:
            out.append((name, True, "raised NetworkDisabled"))
        except Exception as e:
            out.append((name, False, f"raised {type(e).__name__}, not NetworkDisabled: guard inactive"))
    ok = all(o for _, o, _ in out)
    return ok, [f"(n) network guard: {'PASS' if ok else 'FAIL'}: " + "; ".join(f"{n} {w}" for n, _, w in out)]


def first_cached_fits():
    for dp, _, fns in os.walk(cm.CACHE):
        for n in sorted(fns):
            if n.endswith(".fits"):
                return n
    return None


def control_a(root, C, pick):
    say = []
    tested = cm.p5_tested(root)
    same_set = sorted((int(t), int(s)) for t, s, _ in tested) == sorted(zip(pick.tic.astype(int), pick.sector.astype(int)))
    say.append(f"    P.5's selection (test_v22.py lines 99-102, n 8) re-run on diskplan_fits.csv + csv_inventory.csv: {len(pick)} references "
               f"({(pick.kind == '2min').sum()} x 2min, {(pick.kind == '20s').sum()} x 20s); same (TIC, sector) set as test_v22.txt's {len(tested)} "
               f"test (i) lines ({sum(o == 'ok' for _, _, o in tested)} ok): {same_set}")
    H = pd.read_csv(os.path.join(root, cm.INPUTS["lightkurve_header_extract.csv"])).set_index("fits")
    DL = pd.read_csv(os.path.join(root, cm.INPUTS["lightkurve_delete_list.csv"])).set_index("fits")
    rows = []; all_pair = all_gone = True
    for r in pick.itertuples():
        if r.fits not in H.index:
            rows.append(f"    TIC {r.tic} s{r.sector} {r.kind}: FITS not in the header extract -> FAIL"); all_pair = False; continue
        s0, s1 = float(H.at[r.fits, "h1_TSTART"]), float(H.at[r.fits, "h1_TSTOP"])
        cand = cm.overlapping(int(r.tic), r.kind, s0, s1, C); elig = cand[cand.single & cand.exists]
        paired = r.rel in set(elig.rel); extra = sorted(set(elig.rel) - {r.rel}); multi = sorted(set(cand.rel) - set(elig.rel))
        found = cm.glob_lookup(r.fits); all_pair &= paired; all_gone &= not found
        mb = DL.at[r.fits, "bytes"] / 1e6 if r.fits in DL.index else float("nan")
        rows.append(f"    TIC {r.tic} s{r.sector} {r.kind} {r.fits}: window {s0:.3f}-{s1:.3f}; paired with P.5's CSV {r.rel}: {paired}; "
                    f"other eligible CSVs {extra or 'none'}; overlapping but not eligible {multi or 'none'}; in today's cache: {len(found)} "
                    f"(P.5's glob); on the delete list: {r.fits in DL.index} ({mb:.2f} MB)")
    probe = first_cached_fits(); hits = cm.glob_lookup(probe) if probe else []
    lookup_ok = probe is not None and len(hits) == 1
    sizes = [DL.at[f, "bytes"] for f in pick.fits if f in DL.index]
    ok = same_set and len(pick) == 12 and all_pair and all_gone and lookup_ok
    say = [f"(a) eligibility: {'PASS' if ok else 'FAIL'}: all 12 paired with P.5's CSVs: {all_pair}; none of the 12 FITS in today's cache: {all_gone}; "
           f"lookup positive control (P.5's glob finds an existing cached FITS, {probe}): {len(hits)} hit(s)"] + say + rows
    say.append(f"    P.5's 12 FITS on the delete list: {len(sizes)}/12, {sum(sizes) / 1e6:.1f} MB ({sum(sizes)} bytes)")
    return ok, say


def control_b(root, pick):
    rel = pick.rel.iloc[0]; path = os.path.join(root, rel)
    x = pd.read_csv(path)
    e1 = frame_equal(x, pd.read_csv(path))
    # the last significant digit: the last mantissa digit (flux is written like 4.6800235e+06, or 1234.5678)
    lines = open(path).read().split("\n"); hdr = lines[0].split(","); fi = hdr.index("flux"); where = None
    for i in range(1, len(lines)):
        f = lines[i].split(",")
        m = re.fullmatch(r"(-?\d+\.\d*)(\d)(e[+-]\d+)?", f[fi]) if len(f) == len(hdr) else None
        if m:
            old = f[fi]; d = int(m.group(2))
            for nd in ((d + 1) % 10, (d - 1) % 10):
                new = m.group(1) + str(nd) + (m.group(3) or "")
                if float(new) != float(old):
                    break
            f[fi] = new; lines[i] = ",".join(f); where = (i, old, new); break
    y2 = pd.read_csv(io.StringIO("\n".join(lines)))
    ncell = int(((x != y2) & ~(x.isna() & y2.isna())).to_numpy().sum())
    e2 = frame_equal(x, y2)
    y3 = x.drop(columns=[x.columns[-1]])
    e3 = frame_equal(x, y3)
    # extra (informative): an in-memory buffer writes the same text as a file, and the round trip is lossless
    tmp = cm.out_path(root, "tmp/control_b_roundtrip.csv"); buf = io.StringIO()
    try:
        x.to_csv(tmp, index=False); x.to_csv(buf, index=False); same_text = open(tmp).read() == buf.getvalue()
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    buf.seek(0); e4 = frame_equal(pd.read_csv(buf), x)
    ok = e1 == (True, "equal") and e2[0] is False and e3[0] is False and where is not None and ncell == 1
    return ok, [f"(b) comparison: {'PASS' if ok else 'FAIL'} on P.5's reference CSV {rel} ({len(x)} rows, {len(x.columns)} columns)",
                f"    CSV against itself: {e1}",
                f"    one flux value changed in its last digit (data line {where[0] if where else None}: {where[1] if where else None} -> "
                f"{where[2] if where else None}; {ncell} cell differs after read_csv): {e2}",
                f"    one column dropped ({x.columns[-1]}): {e3}",
                f"    informative: to_csv to a buffer writes the same text as to a file: {same_text}; buffer round trip of the CSV frame: {e4}"]


def control_c(listing=None):
    listing = cm.cache_listing() if listing is None else listing
    n_find = cm.find_count(); ok = len(listing) == n_find
    return ok, [f"(c) count: {'PASS' if ok else 'FAIL'}: cache listing {len(listing)} entries named *.fits; "
                f"`find <CACHE> -name '*.fits' | wc -l` {n_find}"]


def run(root, which, listing=None, C=None):
    t0 = time.time(); lines = []; oks = {}
    for k, fn in [("v", lambda: control_verbatim(root)), ("n", control_network)]:
        oks[k], s = fn(); lines += s
    pick = cm.p5_references(root)
    if "a" in which:
        C = cm.load_csvs(root)[0] if C is None else C
        oks["a"], s = control_a(root, C, pick); lines += s
    if "b" in which:
        oks["b"], s = control_b(root, pick); lines += s
    if "c" in which:
        oks["c"], s = control_c(listing); lines += s
    allok = all(oks.values())
    lines.append(f"ALL CONTROLS {'PASS' if allok else 'FAIL'} ({', '.join(f'{k} {v}' for k, v in oks.items())}); {time.time() - t0:.0f} s")
    return allok, lines


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--which", default="ab"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); cm.guard_network()
    allok, lines = run(a.root, a.which)
    head = [f"task 0001-cache-reader-ref controls ({a.which}); {time.strftime('%Y-%m-%d %H:%M:%S')}",
            "inputs md5: " + "; ".join(f"{k} {v}" for k, v in cm.input_md5s(a.root).items())]
    text = "\n".join(head + lines) + "\n"; print(text, end="")
    open(cm.out_path(a.root, a.out), "w").write(text)
    sys.exit(0 if allok else 1)
