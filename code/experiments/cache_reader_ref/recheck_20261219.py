"""POST-HOC recheck for task 0001-cache-reader-ref, 2026-12-19; NOT pre-registered. It does not rerun the reader check and
does not change the verdict in reader_check.txt. The task stopped on 2026-11-29 after Part 3 and was finished three weeks
later, so this re-derives the counts that the memo, the register entry and the report cite, with code that does not use
common.py's pairing:
  1. the cache now, against cache_fits.csv (2026-11-29): names, sizes, counts by kind;
  2. the surviving pairs, re-derived (headers only), and the pairs added since 2026-11-29 (listed, not tested);
  3. the delete list, P.5's 12 references and their sizes;
  4. FITS whose size is not a multiple of 2880 bytes (a FITS file is made of 2880-byte blocks, so these are truncated);
  5. DEV-star FITS by kind, and the 12 files that option C's rule would pick (names and sizes only);
  6. whose light curve each failing CSV is: byte-identical CSVs, and for Kepler-108 the TIMECORR column (TIME and TIMECORR
     only, never flux) against its neighbour TIC 271164763.
Every scan has a positive control. Writes recheck_20261219.txt and recheck_option_c.csv to data/0001-cache-reader-ref/.
Usage: python3 -I recheck_20261219.py --root <ROOT>"""
import argparse, hashlib, os, re, sys, time
from collections import defaultdict
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm  # noqa: E402  (paths, guards, md5, RAWDIRS, find_count, host map only)

NAME = re.compile(r"^tess\d+-s(?P<s>\d{4})-(?P<t>\d{16})-\d{4}-(?P<k>s_lc|a_fast-lc|s_tp|a_fast-tp)\.fits$")
KIND = {"s_lc": "2min", "a_fast-lc": "20s", "s_tp": "tp", "a_fast-tp": "tp"}


def scan():
    """Cache listing by scandir (two levels deep, as the cache is laid out): name -> (path, size, mtime)."""
    out = {}
    for d in os.scandir(cm.CACHE):
        for f in (os.scandir(d.path) if d.is_dir() else [d]):
            if f.name.endswith(".fits"):
                st = f.stat(); out[f.name] = (f.path, st.st_size, st.st_mtime)
    return out


def ident(name):
    m = NAME.match(name)
    return (int(m["t"]), int(m["s"]), KIND[m["k"]]) if m else (None, None, "other")


def csv_kind(path):
    """2min / 20s / other from the median spacing of the first 60 rows' times, read with pandas."""
    try:
        t = pd.read_csv(path, usecols=["time"], nrows=60).time.dropna().to_numpy()
        cad = np.median(np.diff(t)) * 1440 if len(t) > 5 else np.nan
    except ValueError:
        cad = np.nan
    return "20s" if cad < 0.5 else ("2min" if cad < 2.5 else "other")


def pair(tic, kind, s0, s1, by_tic):
    return [r for r in by_tic.get(tic, []) if r.kind == kind and r.t0 <= s1 and r.t1 >= s0]


def main(root):
    t_start = time.time(); lines = []; ctl = {}
    say = lambda s="": (print(s, flush=True), lines.append(str(s)))
    from astropy.io import fits
    say(f"task 0001-cache-reader-ref POST-HOC recheck (not pre-registered; the verdict is unchanged); {time.strftime('%Y-%m-%d %H:%M:%S')}")
    say(f"recheck_20261219.py md5 {cm.md5(os.path.abspath(__file__))}")

    # inputs and scripts against the md5s in the pre-registration
    pre = open(os.path.join(cm.WORKTREE, "docs", "cache_reader_ref_prereg.md")).read()
    reg = dict(re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{32})` \|", pre, flags=re.M))
    now = {k: cm.md5(os.path.join(root, k) if "/" in k else os.path.join(cm.HERE, k)) for k in reg}
    bad = [k for k in reg if now[k] != reg[k]]
    ctl["md5"] = len(reg) == 14 and cm.md5(os.path.abspath(__file__)) not in reg.values()
    say(f"md5s in the pre-registration: {len(reg)} (9 inputs, 5 scripts); changed since: {bad or 'none'}; control (14 rows parsed, and this unregistered script is not among them): {ctl['md5']}")

    # 1. the cache, then and now
    S = scan(); old = pd.read_csv(os.path.join(cm.OUT, "cache_fits.csv")); o = dict(zip(old.fits, old.bytes))
    diff = lambda a: (sorted(set(S) - set(a)), sorted(set(a) - set(S)), sorted(n for n in set(S) & set(a) if S[n][1] != a[n]))
    new, gone, resized = diff(o)
    probe = dict(o); k0, k1 = sorted(o)[0], sorted(o)[1]; del probe[k0]; probe[k1] += 1; probe["not_there.fits"] = 1
    ctl["cache diff"] = [len(v) for v in diff(probe)] == [len(new) + 1, len(gone) + 1, len(resized) + 1]
    nf = cm.find_count(); ctl["count"] = nf == len(S) > 0
    kinds = pd.Series([ident(n)[2] for n in S]).value_counts().to_dict()
    gb = defaultdict(int)
    for n, v in S.items():
        gb[ident(n)[2]] += v[1]
    say(f"1. cached FITS: 2026-11-29 {len(o)}; now {len(S)} (find: {nf}); new {len(new)}, gone {len(gone)}, size changed {len(resized)}; newest mtime {time.strftime('%Y-%m-%d %H:%M', time.localtime(max(v[2] for v in S.values())))}")
    say(f"   by kind now: " + ", ".join(f"{k} {kinds[k]} ({gb[k] / 1e6:.0f} MB)" for k in sorted(kinds)) + f"; controls: count {ctl['count']}, planted differences found {ctl['cache diff']}")

    # 2. pairs, re-derived
    C = pd.read_csv(os.path.join(root, cm.INPUTS["csv_inventory.csv"])); C["rel"] = [f"{d}/{os.path.basename(c)}" for d, c in zip(C.dir, C.csv)]
    cut = os.path.getmtime(os.path.join(cm.OUT, "inventory.txt")); inv_m = os.path.getmtime(os.path.join(root, cm.INPUTS["csv_inventory.csv"]))
    disk = {f"{d}/{e.name}": e.stat().st_mtime for d in cm.RAWDIRS if os.path.isdir(os.path.join(root, d)) for e in os.scandir(os.path.join(root, d)) if ".csv" in e.name}
    added = sorted(set(disk) - set(C.rel)); missing = sorted(set(C.rel) - set(disk)); changed = sorted(r for r, m in disk.items() if m > inv_m)
    ctl["csv scan"] = len(disk) > 0 and cut > inv_m and "data/known_lightcurves/WASP-94_A.csv" in disk and "data/known_lightcurves/WASP-94_A.csv" not in changed
    say(f"2. raw CSVs: {len(disk)} now; csv_inventory {len(C)}; added {len(added)}, missing {len(missing)}, modified after csv_inventory {len(changed)} (the same files as added: {added == changed}; by folder {pd.Series([os.path.dirname(r) for r in added], dtype=object).value_counts().to_dict()}; "
        f"control (a July CSV is listed and not flagged): {ctl['csv scan']})")
    mp, _ = cm.host_tic_map(root); extra = []
    for r in added:  # CSVs written since: TIC from the name, span from the file (diskplan's span())
        t0, t1, _c = cm.csv_span(os.path.join(root, r)); extra.append(dict(rel=r, dir=os.path.dirname(r), tic=cm.tic_for_host(os.path.basename(r).split(".csv")[0], mp), t0=t0, t1=t1))
    C = pd.concat([C, pd.DataFrame(extra)], ignore_index=True)
    C["tic"] = pd.to_numeric(C.tic, errors="coerce"); C = C[C.tic.notna() & C.t0.notna() & C.t1.notna() & C.rel.isin(disk)].copy()
    lc_tics = {ident(n)[0] for n in S if ident(n)[2] in ("2min", "20s")}
    HX = pd.read_csv(os.path.join(root, cm.INPUTS["lightkurve_header_extract.csv"])).set_index("fits")
    sys.path.insert(0, cm.HERE); pick = cm.p5_references(root)
    C = C[C.tic.isin(lc_tics | set(pick.tic))].copy(); C["kind"] = [csv_kind(os.path.join(root, r)) for r in C.rel]; C["span"] = C.t1 - C.t0
    by_tic = defaultdict(list)
    for r in C.itertuples():
        by_tic[int(r.tic)].append(r)
    hits = [any(c.rel == r.rel and c.span < 30 for c in pair(int(r.tic), r.kind, HX.at[r.fits, "h1_TSTART"], HX.at[r.fits, "h1_TSTOP"], by_tic)) for r in pick.itertuples()]
    ctl["pairing"] = len(hits) == 12 and all(hits)
    P = []; nh = 0; err = 0
    for n, (p, size, _) in S.items():
        t, s, k = ident(n)
        if k not in ("2min", "20s") or not any(c.kind == k for c in by_tic.get(t, [])):
            continue
        try:
            h = fits.getheader(p, 1); nh += 1
        except Exception:
            err += 1; continue
        P += [dict(fits=n, tic=t, sector=s, kind=k, bytes=size, csv=c.rel, span=c.span) for c in pair(t, k, float(h["TSTART"]), float(h["TSTOP"]), by_tic)]
    P = pd.DataFrame(P).sort_values(["span", "tic"]); Q = pd.read_csv(os.path.join(cm.OUT, "pairs.csv"))
    P["added"] = P.csv.isin(set(added)) | P.fits.isin(set(new)); A = P[P.added]; P0 = P[~P.added]
    same_pairs = set(zip(P0.fits, P0.csv)) == set(zip(Q.fits, Q.csv)); one = P0[P0.span < 30]; A1 = A[A.span < 30]
    say(f"   headers read {nh}, errors {err}; pairs {len(P)}. Already there on 2026-11-29: {len(P0)} (same (FITS, CSV) set as pairs.csv: {same_pairs}); single-sector {len(one)} "
        f"({one.kind.value_counts().to_dict()}), multi-sector {len(P0) - len(one)}; 20-s pairs {int((P0.kind == '20s').sum())}; control (P.5's 12 references pair with P.5's CSVs): {sum(hits)}/12")
    sptic = {}
    for h_, pt, rw in zip(*(pd.read_csv(os.path.join(root, cm.INPUTS["split.csv"]))[c] for c in ("host", "part", "raw"))):
        sptic[rw] = pt
    allinv = pd.read_csv(os.path.join(root, cm.INPUTS["csv_inventory.csv"])); split_tics = {int(t) for c, t in zip(allinv.csv, pd.to_numeric(allinv.tic, errors="coerce")) if c in sptic and pd.notna(t)}
    say(f"   added since 2026-11-29 and NOT tested: {len(A)} pairs ({A.fits.nunique()} FITS, {A.csv.nunique()} CSVs), single-sector {len(A1)} ({A1.kind.value_counts().to_dict()}), {int(A1.bytes.sum())} bytes; "
        f"new FITS without a pair {sorted(set(new) - set(A.fits)) or 'none'}; new CSVs without a FITS {sorted(set(added) - set(A.csv)) or 'none'}; whole files {int(sum(b_ % 2880 == 0 for b_ in A.bytes))}/{len(A)}; "
        f"TICs in split.csv {len(set(A.tic) & split_tics)} (control: split TICs resolved {len(split_tics)}); CSV older than its FITS {sum(disk[r.csv] < S[r.fits][2] - 1 for r in A.itertuples())}")
    for r in A.itertuples():
        say(f"   NEW {r.kind} TIC {r.tic} s{r.sector} {r.fits}: {r.bytes} bytes, md5 {cm.md5(S[r.fits][0])}, mtime {time.strftime('%Y-%m-%d', time.localtime(S[r.fits][2]))}; CSV {r.csv}, span {r.span:.2f} d")
    P = P0
    for r in P.itertuples():
        say(f"   {r.kind} TIC {r.tic} s{r.sector} {r.fits}: {r.bytes} bytes, md5 {cm.md5(S[r.fits][0])}, mtime {time.strftime('%Y-%m-%d', time.localtime(S[r.fits][2]))}; CSV {r.csv}, span {r.span:.2f} d; "
            f"cleanup's verified_duplicate {HX.at[r.fits, 'verified_duplicate']}, protected {HX.at[r.fits, 'protected']}")

    # 3. the delete list and P.5's references
    DL = pd.read_csv(os.path.join(root, cm.INPUTS["lightkurve_delete_list.csv"])).set_index("fits"); LG = pd.read_csv(os.path.join(root, cm.INPUTS["lightkurve_deletion_log.csv"]))
    still = [f for f in DL.index if f in S]; ctl["absence"] = all(f in S for f in P.fits) and len(P) > 0
    say(f"3. delete list {len(DL)}, log 'deleted' {int((LG.status == 'deleted').sum())}, still cached {len(still)}; header extract {len(HX)}: verified_duplicate True {int(HX.verified_duplicate.sum())} "
        f"(of them deleted {int(HX.index[HX.verified_duplicate].isin(DL.index).sum())}), False {int((~HX.verified_duplicate).sum())}; control (the same lookup finds the survivors): {ctl['absence']}")
    b = [int(DL.at[f, "bytes"]) for f in pick.fits]
    say(f"   P.5's 12 references: on the delete list {sum(f in DL.index for f in pick.fits)}, cached now {sum(f in S for f in pick.fits)}; {sum(b)} bytes; " +
        ", ".join(f"{k} {len(g)} = {sum(int(DL.at[f, 'bytes']) for f in g.fits)} bytes" for k, g in pick.groupby("kind")))
    for r in pick.itertuples():
        say(f"   {r.kind} TIC {r.tic} s{r.sector} {r.fits}: {int(DL.at[r.fits, 'bytes'])} bytes, DATA_REL {HX.at[r.fits, 'h0_DATA_REL']}, PROCVER {HX.at[r.fits, 'h0_PROCVER']}; {r.rel}")

    # 4. truncated files
    whole = lambda size: size > 0 and size % 2880 == 0
    T = [n for n, v in S.items() if not whole(v[1])]; good = one.fits[one.bytes.map(whole)]
    ctl["truncation"] = len(good) > 0 and all(whole(x) for x in b) and not whole(b[0] - 1)
    say(f"4. cached FITS whose size is not a multiple of 2880 bytes: {len(T)} ({pd.Series([ident(n)[2] for n in T], dtype=object).value_counts().to_dict()}; sizes {pd.Series([S[n][1] for n in T], dtype=object).value_counts().head(5).to_dict()}); "
        f"among the surviving pairs: {[f'TIC {r.tic} s{r.sector}' for r in P.itertuples() if not whole(r.bytes)] or 'none'}; control (P.5's 12 sizes pass, one byte less fails): {ctl['truncation']}")

    # 5. DEV-star files and option C's rule
    sp = pd.read_csv(os.path.join(root, cm.INPUTS["split.csv"])); dev = sp[sp.part == "DEV"]
    inv = pd.read_csv(os.path.join(root, cm.INPUTS["csv_inventory.csv"])); tic = dict(zip(inv.csv, pd.to_numeric(inv.tic, errors="coerce"))); dt = {int(tic[r]) for r in dev.raw if pd.notna(tic.get(r, np.nan))}
    other = {int(tic[r]) for r in sp[sp.part != "DEV"].raw if pd.notna(tic.get(r, np.nan))}
    D = pd.DataFrame([dict(fits=n, tic=ident(n)[0], sector=ident(n)[1], kind=ident(n)[2], bytes=v[1], whole=whole(v[1])) for n, v in S.items() if ident(n)[0] in dt])
    OD = pd.read_csv(os.path.join(cm.OUT, "dev_fits.csv")); ctl["DEV"] = len(dt) > 0 and not (set(P.tic) & set(D.tic)) and set(P.tic) <= {ident(n)[0] for n in S}
    say(f"5. DEV stars {len(dev)}, TICs {len(dt)} (also the TIC of a non-DEV split row: {len(dt & other)}); DEV FITS {len(D)} (same files as dev_fits.csv: {set(D.fits) == set(OD.fits)}); " +
        ", ".join(f"{k} {len(g)} ({g.bytes.sum() / 1e6:.0f} MB, {g.tic.nunique()} stars, truncated {int((~g.whole).sum())})" for k, g in D.groupby("kind")) + f"; control (the surviving pairs' TICs are cached and not counted as DEV): {ctl['DEV']}")
    E = D[D.whole & D.kind.isin(["2min", "20s"]) & ~D.tic.isin(other)].copy(); E["h"] = [hashlib.md5(f"P7reader|{n}".encode()).hexdigest() for n in E.fits]
    E = E.sort_values("h"); used = set(); ch = []
    for k, m in (("2min", 8), ("20s", 4)):
        for r in E[E.kind == k].itertuples():
            if m and r.tic not in used:
                used.add(r.tic); ch.append(r); m -= 1
    ch = pd.DataFrame(ch)[["fits", "tic", "sector", "kind", "bytes"]]; ch["md5"] = [cm.md5(S[n][0]) for n in ch.fits]
    ch.to_csv(cm.out_path(root, "recheck_option_c.csv"), index=False)
    say(f"   option C rule (8 x 2min then 4 x 20s, in md5('P7reader|<file name>') order, one file per star, whole files, DEV only): {len(ch)} files, {ch.bytes.sum()} bytes; sectors {sorted(set(ch.sector))}")
    for r in ch.itertuples():
        say(f"   {r.kind} TIC {r.tic} s{r.sector} {r.fits}: {r.bytes} bytes, md5 {r.md5}")

    # 6. whose light curve each CSV is
    kl = os.path.join(root, "data", "known_lightcurves"); h = lambda n: cm.md5(os.path.join(kl, n))
    a, bb, k8 = h("WASP-94_A.csv"), h("WASP-94_B.csv"), h("Kepler-108.csv"); ctl["identity"] = a != k8
    tA, tB = (int(inv.set_index(inv.csv.map(os.path.basename)).tic[f"WASP-94_{x}.csv"]) for x in "AB")
    say(f"6. WASP-94_A.csv (TIC {tA}) md5 {a}; WASP-94_B.csv (TIC {tB}) md5 {bb}; byte-identical: {a == bb}; control (Kepler-108.csv differs): {ctl['identity']}; "
        f"cached s1 FITS of TIC {tA}: {[n for n in S if ident(n)[:2] == (tA, 1)] or 'none'}")
    own = one[one.tic == 271164755].fits.iloc[0]; nb = [n for n in S if ident(n) == (271164763, 74, "20s")]
    c = pd.read_csv(os.path.join(kl, "Kepler-108.csv"), usecols=["time", "timecorr"]).dropna()
    def tc(n):
        with fits.open(S[n][0], memmap=True) as f:
            t = np.asarray(f[1].data["TIME"], float); q = np.asarray(f[1].data["TIMECORR"], float)
        g = np.isfinite(t) & np.isfinite(q)
        return t[g], q[g], f
    ho = fits.getheader(S[own][0], 0); to, qo, _ = tc(own)
    med = lambda t, q: float(np.median(np.abs(np.interp(c.time, t, q) - c.timecorr)))
    if nb:
        hn = fits.getheader(S[nb[0]][0], 0); tn, qn, _ = tc(nb[0])
        sep = 3600 * np.hypot((ho["RA_OBJ"] - hn["RA_OBJ"]) * np.cos(np.radians(ho["DEC_OBJ"])), ho["DEC_OBJ"] - hn["DEC_OBJ"])
        ctl["timecorr"] = float(np.median(np.abs(np.interp(tn[1::2], tn[::2], qn[::2]) - qn[1::2]))) < 1e-9
        hm = [x for x in C.rel[C.tic == 271164763]]
        say(f"   Kepler-108.csv's timecorr, median |difference|: from its own FITS (TIC 271164755) {med(to, qo):.2e} d; from TIC 271164763's s74 20-s FITS ({nb[0]}) {med(tn, qn):.2e} d; "
            f"separation {sep:.2f} arcsec; TESSMAG {ho['TESSMAG']:.2f} and {hn['TESSMAG']:.2f}; raw CSVs of TIC 271164763: {hm or 'none'}; control (interpolation reproduces held-out TIMECORR to 1e-9 d): {ctl['timecorr']}")
    else:
        say("   TIC 271164763's s74 20-s FITS is not cached: not tested")

    say(f"CONTROLS {'PASS' if all(ctl.values()) else 'FAIL'} ({', '.join(f'{k} {v}' for k, v in ctl.items())}); wall {time.time() - t_start:.0f} s")
    open(cm.out_path(root, "recheck_20261219.txt"), "w").write("\n".join(lines) + "\n")
    return all(ctl.values())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); a_ = ap.parse_args()
    cm.guard_network()
    sys.exit(0 if main(a_.root) else 1)
