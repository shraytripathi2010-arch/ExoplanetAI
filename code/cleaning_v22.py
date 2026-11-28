"""cleaning_v22.py -- light-curve cleaning v2.2 (register P.5). NOT used by the pipeline: 06 and 02 keep their own
cleaning; only the validation harness in data/cleaning_v2_validation/ calls this module.

v2.2 runs two tracks on the same raw light curve and keeps one; it modifies neither.
  06 track    06's own clean_light_curve, then 06's compute_all_features (TLS), from 06_download_unknown.py
  v2.1 track  cleaning_v21.clean with its frozen defaults (md5 V21_MD5; this module refuses any other), then the
              same compute_all_features
  choice      the v2.1 track, unless 06's TLS SDE beats v2.1's by at least M_SDE (06 SDE - v2.1 SDE >= M_SDE).
              A track that returns no features (a cleaning failure, or "required feature not computable") yields
              to the other; if neither returns features the star fails.
M_SDE = 1.75 was chosen on the P.3a DEV split from stored outputs (register P.5): the smallest margin, on a 0.25
grid, at which every DEV depth-kept bin has median >= 0.95.

process() returns the chosen track's feature row with both tracks' SDE, period, status and cleaned curve, so a
caller can record which track won per star."""
import hashlib
import importlib
import os

import numpy as np

import cleaning_v21 as c21

CLEANING_VERSION = "2.2"
# ---- frozen configuration (P.5) ----
M_SDE = 1.75
V21_MD5 = "3b684d36208cc37b32196bc80de22fcc"
TRACKS = ("06", "v2.1")

_HERE = os.path.dirname(os.path.abspath(__file__))
_got = hashlib.md5(open(c21.__file__, "rb").read()).hexdigest()
if _got != V21_MD5:
    raise ImportError(f"cleaning_v21.py md5 {_got} != frozen {V21_MD5}; refusing to build v2.2 on another v2.1")

_m06 = None


def m06():
    """06_download_unknown, imported from code/ (its module name starts with a digit)."""
    global _m06
    if _m06 is None:
        cwd = os.getcwd()
        os.chdir(_HERE)
        try:
            _m06 = importlib.import_module("06_download_unknown")
        finally:
            os.chdir(cwd)
    return _m06


def _sde(feats):
    if not feats:
        return np.nan
    try:
        v = float(feats.get("SDE"))
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def choose(sde_06, sde_v21, m=M_SDE):
    """The frozen choice rule on two SDEs (NaN = that track returned no features). Returns "06", "v2.1" or None."""
    ok06, ok21 = np.isfinite(sde_06), np.isfinite(sde_v21)
    if not ok06 and not ok21:
        return None
    if not ok21:
        return "06"
    if not ok06:
        return "v2.1"
    return "06" if sde_06 - sde_v21 >= m else "v2.1"


def run_track(name, raw_path, tag, r_star, m_star, features, tmpdir):
    """One track on a raw CSV path: cleaning, then 06's compute_all_features on the cleaned curve (written to a
    temporary gzipped CSV in tmpdir, removed afterwards). Returns dict(feats, status, info, curve)."""
    pp = os.path.join(tmpdir, f"{tag}_{name.replace('.', '')}_proc.csv.gz")
    try:
        if name == "06":
            clean, cst = m06().clean_light_curve(raw_path)
            info = {}
        else:
            clean, cst, info = c21.clean(raw_path)
        if clean is None:
            return dict(feats=None, status=f"clean: {cst}", info=info, curve=None)
        clean.to_csv(pp, index=False, compression="gzip")
        feats, st = m06().compute_all_features(pp, f"{tag}_{name}", r_star, m_star, features)
        return dict(feats=feats, status=st, info=info, curve=clean)
    finally:
        if os.path.exists(pp):
            os.remove(pp)


def process(raw, tag, r_star, m_star, features, tmpdir):
    """raw: path to a raw light-curve CSV (06/02 schema) or that DataFrame. Runs both tracks and applies the rule.
    Returns dict(track, feats, status, curve, sde_06, sde_v21, period_06, period_v21, status_06, status_v21,
    info_v21, tracks={name: run_track result})."""
    rp = None
    try:
        if isinstance(raw, str):
            path = raw
        else:
            rp = os.path.join(tmpdir, f"{tag}_raw.csv.gz")
            raw.to_csv(rp, index=False, compression="gzip")
            path = rp
        res = {n: run_track(n, path, tag, r_star, m_star, features, tmpdir) for n in TRACKS}
    finally:
        if rp and os.path.exists(rp):
            os.remove(rp)
    s06, s21 = _sde(res["06"]["feats"]), _sde(res["v2.1"]["feats"])
    pick = choose(s06, s21)
    per = lambda n: (res[n]["feats"] or {}).get("period")
    out = dict(cleaning_version=CLEANING_VERSION, m_sde=M_SDE, track=pick, sde_06=s06, sde_v21=s21,
               period_06=per("06"), period_v21=per("v2.1"), status_06=res["06"]["status"], status_v21=res["v2.1"]["status"],
               info_v21=res["v2.1"]["info"], tracks=res)
    if pick is None:
        out.update(feats=None, status=f"both tracks failed: 06 {res['06']['status']}; v2.1 {res['v2.1']['status']}", curve=None)
    else:
        out.update(feats=res[pick]["feats"], status=res[pick]["status"], curve=res[pick]["curve"])
    return out
