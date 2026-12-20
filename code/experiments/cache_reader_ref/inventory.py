"""Part 2 inventory for task 0001-cache-reader-ref (pre-registered in docs/cache_reader_ref_prereg.md, section 5).
  - cached FITS by kind (names and sizes; control (c));
  - surviving pairs: diskplan_fits.csv joined with today's cache, and an independent re-derivation (TIC, sector from the
    file name; window from TSTART/TSTOP of the FITS's own extension-1 header, headers only; CSV spans from
    csv_inventory.csv), with their agreement;
  - staleness: raw CSVs in diskplan.py's RAWDIRS newer than diskplan_fits.csv, paired by the same rule;
  - why each surviving FITS survived the 2026-11-29 cleanup, from the audit files;
  - cached FITS of P.3a DEV stars, by kind (names and sizes only; no flux is read).
Writes inventory.txt, pairs.csv, cache_fits.csv, headers.csv, stale_csvs.csv and dev_fits.csv to
data/0001-cache-reader-ref/. Usage: python3 -I inventory.py --root <ROOT>"""
import argparse, glob, os, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm  # noqa: E402
import controls  # noqa: E402


def count_by_tic(L, tics):
    """Cached FITS whose file-name TIC is in `tics` (TICs compared as Python ints)."""
    s = {int(t) for t in tics if pd.notna(t)}
    return L[[pd.notna(t) and int(t) in s for t in L.tic]]


def main(root):
    t_start = time.time(); lines = []; say = lambda s="": (print(s, flush=True), lines.append(str(s)))
    from astropy.io import fits
    say(f"task 0001-cache-reader-ref inventory; {time.strftime('%Y-%m-%d %H:%M:%S')}")
    say("inputs md5: " + "; ".join(f"{k} {v}" for k, v in cm.input_md5s(root).items()))
    say("scripts md5: " + "; ".join(f"{f} {cm.md5(os.path.join(cm.HERE, f))}" for f in sorted(os.listdir(cm.HERE)) if f.endswith(".py")))

    # ---- cached FITS by kind, with control (c)
    L = cm.cache_listing()
    ok_c, s = controls.control_c(L); [say(x) for x in s]
    say(f"cached FITS (by name): {len(L)}; " + ", ".join(f"{k} {len(g)} ({g.bytes.sum() / 1e6:.0f} MB)" for k, g in L.groupby("kind"))
        + f"; total {L.bytes.sum() / 2**30:.2f} GiB; not regular files {int((~L.is_file).sum())}; duplicate names {int(L.fits.duplicated().sum())}")
    L.drop(columns=["path"]).to_csv(cm.out_path(root, "cache_fits.csv"), index=False)
    names = set(L.fits); lc = L[L.kind.isin(["2min", "20s"]) & L.is_file]

    # ---- raw CSVs: csv_inventory (+ any CSV in RAWDIRS it lacks), and staleness against diskplan_fits.csv
    C, inv_mtime = cm.load_csvs(root)
    mp, map_md5 = cm.host_tic_map(root)
    say("host->TIC map files md5 (diskplan.py's): " + "; ".join(f"{k} {v}" for k, v in map_md5.items()))
    dp_path = os.path.join(root, cm.INPUTS["diskplan_fits.csv"]); dp_mtime = os.path.getmtime(dp_path)
    is_stale = lambda p: os.path.getmtime(p) > dp_mtime
    stale_ctl = is_stale(os.path.join(root, cm.INPUTS["csv_inventory.csv"])) and not is_stale(dp_path)
    allcsv = sorted(f for d in cm.RAWDIRS for f in glob.glob(f"{root}/{d}/*.csv*"))
    inv_rel = set(C.rel); new_rows = []; st_rows = []
    for f in allcsv:
        rel = cm.rel_to_root(f, root); stale = is_stale(f)
        if rel not in inv_rel:
            host = os.path.basename(f).split(".csv")[0]; t0, t1, cad = cm.csv_span(f)
            new_rows.append(dict(dir=os.path.dirname(rel), host=host, tic=cm.tic_for_host(host, mp), t0=t0, t1=t1, rel=rel, path=f, exists=True,
                                 mtime=os.path.getmtime(f), span_source="file (not in csv_inventory)", cad_min=cad, kind=cm.cadence_kind(cad)))
        if stale:
            st_rows.append(dict(rel=rel, in_csv_inventory=rel in inv_rel, mtime=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(os.path.getmtime(f)))))
    if new_rows:
        N = pd.DataFrame(new_rows); N["tic"] = pd.to_numeric(N.tic, errors="coerce").astype("Int64"); N["span"] = N.t1 - N.t0; N["single"] = N.span < cm.MAX_SPAN_D
        C = pd.concat([C, N], ignore_index=True)
    ST = pd.DataFrame(st_rows, columns=["rel", "in_csv_inventory", "mtime"])
    stale_set = set(ST.rel)
    say(f"raw CSVs in RAWDIRS now: {len(allcsv)}; csv_inventory rows {len(inv_rel)} (exist now {int(C.exists[C.rel.isin(inv_rel)].sum())}); "
        f"in RAWDIRS but not in csv_inventory: {len(new_rows)}; csv_inventory CSVs changed after csv_inventory.csv: "
        f"{int((C.span_source == 'file (newer than csv_inventory)').sum())}")
    say(f"staleness: CSVs in RAWDIRS with mtime later than diskplan_fits.csv's: {len(ST)} ({int(ST.in_csv_inventory.sum()) if len(ST) else 0} of them in csv_inventory); "
        f"rule positive control (csv_inventory.csv is newer, diskplan_fits.csv is not): {stale_ctl}")
    if len(ST):
        say("  stale CSVs by folder: " + ", ".join(f"{d} {n}" for d, n in ST.rel.map(os.path.dirname).value_counts().sort_index().items()))
    ST.merge(C[["rel", "tic", "kind", "t0", "t1", "span"]], on="rel", how="left").to_csv(cm.out_path(root, "stale_csvs.csv"), index=False)
    say(f"CSV cadence kinds: {C[C.exists].kind.value_counts().to_dict()}; TIC known for {int(C.tic.notna().sum())} of {len(C)}")

    # ---- headers of every light-curve FITS whose (TIC, kind) has a CSV
    keys = set(zip(C.tic.dropna().astype(int), C.kind[C.tic.notna()]))
    need = lc[[(int(t), k) in keys for t, k in zip(lc.tic, lc.kind)]]
    hrows = []
    for r in need.itertuples():
        try:
            h = fits.getheader(r.path, 1); hrows.append(dict(fits=r.fits, TSTART=float(h["TSTART"]), TSTOP=float(h["TSTOP"]), error=""))
        except Exception as e:
            hrows.append(dict(fits=r.fits, TSTART=np.nan, TSTOP=np.nan, error=f"{type(e).__name__}: {e}"))
    HD = pd.DataFrame(hrows, columns=["fits", "TSTART", "TSTOP", "error"]); HD.to_csv(cm.out_path(root, "headers.csv"), index=False)
    HX = pd.read_csv(os.path.join(root, cm.INPUTS["lightkurve_header_extract.csv"]))
    both = HD.merge(HX[["fits", "h1_TSTART", "h1_TSTOP"]], on="fits")
    dmax = float(np.nanmax(np.abs(np.r_[both.TSTART - both.h1_TSTART, both.TSTOP - both.h1_TSTOP]))) if len(both) else np.nan
    hdr_ctl = len(both) > 0 and dmax <= 1e-9
    say(f"headers read (extension 1 only, no flux): {len(HD)} light-curve FITS whose (TIC, kind) has a CSV; errors {int((HD.error != '').sum())}; "
        f"positive control (same TSTART/TSTOP as the audit header extract, to 1e-9 d, for the {len(both)} FITS in both): {hdr_ctl} (max |diff| {dmax:.3g} d)")

    # ---- independent pairing
    W = need.merge(HD, on="fits"); prow = []
    for r in W.itertuples():
        if not np.isfinite(r.TSTART):
            continue
        for c in cm.overlapping(int(r.tic), r.kind, r.TSTART, r.TSTOP, C).itertuples():
            prow.append(dict(fits=r.fits, tic=int(r.tic), sector=int(r.sector), kind=r.kind, csv=c.rel))
    I = pd.DataFrame(prow, columns=["fits", "tic", "sector", "kind", "csv"])

    # ---- diskplan_fits.csv joined with today's cache
    DP = pd.read_csv(dp_path).dropna(subset=["csv"]); DPj = DP[DP.fits.isin(names)].copy()
    DPj["csv"] = [cm.rel_to_root(c, root) for c in DPj.csv]
    say(f"diskplan_fits.csv: {len(DP)} paired FITS on 2026-11-27; still in today's cache: {len(DPj)} "
        f"({', '.join(f'{k} {n}' for k, n in DPj.kind.value_counts().items()) or 'none'})")

    # ---- union, eligibility, agreement
    key = lambda d: set(zip(d.fits, d.csv)); kI, kD = key(I), key(DPj)
    P = pd.concat([I, DPj[["fits", "tic", "sector", "kind", "csv"]]]).drop_duplicates(["fits", "csv"]).reset_index(drop=True)
    P["in_independent"] = [k in kI for k in zip(P.fits, P.csv)]; P["in_diskplan_join"] = [k in kD for k in zip(P.fits, P.csv)]
    Cu = C.drop_duplicates("rel")[["rel", "t0", "t1", "span", "span_source", "exists", "kind"]]
    P = P.merge(Cu.rename(columns={c: "csv_" + c for c in Cu.columns if c != "rel"}), left_on="csv", right_on="rel", how="left").drop(columns=["rel"])
    P["csv_exists"] = P.csv_exists.fillna(False).astype(bool)
    P["csv_stale"] = P.csv.isin(stale_set)
    P["single"] = P.csv_span < cm.MAX_SPAN_D
    P["multi"] = P.csv_span >= cm.MAX_SPAN_D
    P["eligible"] = P.single & P.csv_exists & (P.csv_kind == P.kind)
    P["tested"] = P.eligible | (P.in_diskplan_join & P.single & P.csv_exists)
    sp = pd.read_csv(os.path.join(root, cm.INPUTS["split.csv"])); sp["rel"] = [cm.rel_to_root(p, root) if isinstance(p, str) else "" for p in sp.raw]
    part = dict(zip(sp.rel, sp.part)); P["split_part"] = [part.get(c, "not in split") for c in P.csv]
    DL = pd.read_csv(os.path.join(root, cm.INPUTS["lightkurve_delete_list.csv"]))
    LG = pd.read_csv(os.path.join(root, cm.INPUTS["lightkurve_deletion_log.csv"])); LG["fits"] = LG.path.map(os.path.basename)
    say(f"audit duplicate names: delete list {int(DL.fits.duplicated().sum())}, deletion log {int(LG.fits.duplicated().sum())}, header extract {int(HX.fits.duplicated().sum())}")
    dl = DL.drop_duplicates("fits").set_index("fits"); lg = LG.drop_duplicates("fits").set_index("fits"); hx = HX.drop_duplicates("fits").set_index("fits")
    P["on_delete_list"] = P.fits.isin(dl.index)
    P["dl_ok"] = [dl.at[f, "ok"] if f in dl.index else "" for f in P.fits]; P["dl_protected"] = [dl.at[f, "protected"] if f in dl.index else "" for f in P.fits]
    P["log_status"] = [lg.at[f, "status"] if f in lg.index else "" for f in P.fits]
    P["in_header_extract"] = P.fits.isin(hx.index)
    P["hx_verified_duplicate"] = [hx.at[f, "verified_duplicate"] if f in hx.index else "" for f in P.fits]
    P["hx_protected"] = [hx.at[f, "protected"] if f in hx.index else "" for f in P.fits]
    P["hx_matched_csv"] = [hx.at[f, "matched_csv"] if f in hx.index else "" for f in P.fits]
    P = P.sort_values(["kind", "tic", "sector", "csv"]).reset_index(drop=True)
    P.to_csv(cm.out_path(root, "pairs.csv"), index=False)

    say(f"independent pairing: {len(I)} (FITS, CSV) overlaps over {I.fits.nunique()} FITS; diskplan join: {len(DPj)} pairs")
    say(f"agreement: pairs in both {len(key(I) & key(DPj))}; diskplan only {len(key(DPj) - key(I))}; independent only {len(key(I) - key(DPj))}; "
        f"FITS-level: diskplan FITS {DPj.fits.nunique()}, independent FITS {I.fits.nunique()}, both {len(set(I.fits) & set(DPj.fits))}")
    for (lab, d) in [("diskplan only", P[P.in_diskplan_join & ~P.in_independent]), ("independent only", P[~P.in_diskplan_join & P.in_independent])]:
        for r in d.itertuples():
            say(f"  {lab}: {r.fits} <-> {r.csv} (span {r.csv_span:.2f} d, CSV kind {r.csv_kind}, stale {r.csv_stale}, exists {r.csv_exists})")
    say(f"single-sector (span < {cm.MAX_SPAN_D:g} d) and eligible: {int(P.eligible.sum())} pairs "
        f"({', '.join(f'{k} {n}' for k, n in P[P.eligible].kind.value_counts().items()) or 'none'}); tested: {int(P.tested.sum())}; "
        f"multi-sector (span >= {cm.MAX_SPAN_D:g} d; listed, not tested): {int(P.multi.sum())}; neither (span unknown, CSV missing or kind differs): "
        f"{int((~P.tested & ~P.multi).sum())}")
    shown = P[P.tested | ~P.multi]; shown = pd.concat([shown, P[P.multi & ~P.tested].head(60)])
    say(f"  (listed below: every tested or non-multi pair, and the first {min(60, int((P.multi & ~P.tested).sum()))} of "
        f"{int((P.multi & ~P.tested).sum())} multi-sector pairs; all are in pairs.csv)")
    for r in shown.itertuples():
        say(f"  {'TEST ' if r.tested else 'multi' if r.multi else 'other'} {r.kind} TIC {r.tic} s{r.sector} {r.fits} <-> {r.csv} "
            f"(span {r.csv_span:.2f} d from {r.csv_span_source}; stale CSV {r.csv_stale}; split {r.split_part}; on delete list {r.on_delete_list}; "
            f"header extract {r.in_header_extract}: verified_duplicate {r.hx_verified_duplicate}, protected {r.hx_protected}, matched {r.hx_matched_csv or '-'})")
    say(f"stale-CSV pairs: {int(P.csv_stale.sum())} (eligible {int((P.csv_stale & P.eligible).sum())})")

    # ---- audit files: why the survivors survived
    say(f"audit: delete list {len(DL)} rows (ok {DL.ok.value_counts().to_dict()}, protected {DL.protected.value_counts().to_dict()}); "
        f"deletion log {len(LG)} rows, status {LG.status.value_counts().to_dict()}; header extract {len(HX)} rows "
        f"(verified_duplicate {HX.verified_duplicate.value_counts().to_dict()}, protected {HX.protected.value_counts().to_dict()})")
    nd = HX[~HX.fits.isin(DL.fits)]
    say(f"header-extract rows not on the delete list: {len(nd)}; of them in today's cache: {int(nd.fits.isin(names).sum())}")
    for r in nd.itertuples():
        say(f"  {r.fits}: kind {r.kind}, verified_duplicate {r.verified_duplicate}, protected {r.protected}, matched {r.matched_csv}, in cache {r.fits in names}")
    say(f"delete-list FITS still in today's cache: {int(DL.fits.isin(names).sum())} (expected 0); deletion-log 'deleted' FITS in cache: "
        f"{int(LG[LG.status == 'deleted'].fits.isin(names).sum())}")

    # ---- DEV-star FITS (names and sizes only)
    dev = sp[sp.part == "DEV"].copy(); invt = C.drop_duplicates("rel").set_index("rel").tic
    dev["tic"] = [invt.get(r, pd.NA) if pd.notna(invt.get(r, pd.NA)) else cm.tic_for_host(h, mp) for r, h in zip(dev.rel, dev.host)]
    tic_ctl_tic = I.tic.iloc[0] if len(I) else None
    tic_ctl = tic_ctl_tic is not None and len(count_by_tic(L, pd.Series([tic_ctl_tic], dtype="Int64"))) >= 1
    DF = count_by_tic(L, dev.tic).copy(); t2h = {}
    for t, h, g in zip(dev.tic, dev.host, dev.group):
        if pd.notna(t):
            t2h.setdefault(int(t), (h, g))
    DF["host"] = [t2h[int(t)][0] for t in DF.tic]; DF["group"] = [t2h[int(t)][1] for t in DF.tic]
    DF.drop(columns=["path"]).to_csv(cm.out_path(root, "dev_fits.csv"), index=False)
    say(f"DEV stars (split.csv part == DEV): {len(dev)} ({dev.group.value_counts().to_dict()}); TIC resolved {int(dev.tic.notna().sum())}; "
        f"positive control (TIC {tic_ctl_tic}, a cached FITS's TIC typed as csv_inventory's, is counted): {tic_ctl}")
    say(f"DEV-star cached FITS: {len(DF)} files ({DF.bytes.sum() / 1e6:.0f} MB) from {DF.tic.nunique()} stars; by kind "
        + ", ".join(f"{k} {len(g)} ({g.bytes.sum() / 1e6:.0f} MB, {g.tic.nunique()} stars)" for k, g in DF.groupby("kind"))
        + "; by group " + ", ".join(f"{k} {len(g)}" for k, g in DF.groupby("group")))
    for k, g in DF[DF.kind.isin(['2min', '20s'])].groupby(["kind", "group"]):
        say(f"  {k[0]} {k[1]}: {len(g)} files, {g.tic.nunique()} stars, {g.bytes.sum() / 1e6:.0f} MB")

    ok = ok_c and hdr_ctl and stale_ctl and tic_ctl
    say(f"INVENTORY CONTROLS {'PASS' if ok else 'FAIL'} (c {ok_c}, headers {hdr_ctl}, staleness rule {stale_ctl}, DEV TIC scan {tic_ctl}); "
        f"wall {time.time() - t_start:.0f} s")
    open(cm.out_path(root, "inventory.txt"), "w").write("\n".join(lines) + "\n")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); a = ap.parse_args()
    cm.guard_network()
    sys.exit(0 if main(a.root) else 1)
