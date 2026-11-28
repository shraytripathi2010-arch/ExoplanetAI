"""cleaning_v21.py -- light-curve cleaning v2.1 (register P.3). NOT used by the pipeline: 06 and 02 keep their own
cleaning; only the validation harness in data/cleaning_v2_validation/ calls this module.

Built on cleaning_v2 (P.1/P.2, which failed C1-C3): same input handling, upward-only 5-MAD clip, Savitzky-Golay
polyorder 2 flatten, BLS search and +-1-duration masking (masked points interpolated for the trend only). v2.1 adds
three design axes, swept on the DEV split only (P.3b), whose frozen values are the module defaults below:
  gate     BLS SDE needed to mask a search peak (v2: 7)
  peaks    1 = mask the best peak; 2 = then search the masked, re-flattened curve with peak 1 excluded and also mask
           the second peak if it passes the gate (v2: 1)
  window   "F1d"  fixed 1.0 d (v2)
           "D3x"/"D6x"  duration-aware: clip(m x the first-pass search's best duration, 0.5 d, 2.0 d), m = 3 or 6;
                  the first pass is always the 1.0-d flatten (as v2), the final flatten uses the duration-aware window
           "DUAL" two first passes, 06's window in time (401 x 2 min = 0.557 d) and 2.0 d; each is searched and the
                  track with the higher SDE supplies both the peak and the final window
With gate=7, peaks=1, window="F1d" the output equals cleaning_v2.clean exactly (unit-tested)."""
import warnings

import numpy as np
import pandas as pd
from astropy.stats import sigma_clip

import cleaning_v2 as v2

CLEANING_VERSION = "2.1"
# ---- frozen configuration (P.3b) ----
GATE_SDE = 5.0
PEAKS = 1
WINDOW_MODE = "DUAL"
# ---- fixed design constants ----
FIRST_PASS_DAYS = 1.0
WINDOW_FLOOR_DAYS, WINDOW_CAP_DAYS = 0.5, 2.0
SHORT_TRACK_DAYS = 401 * 2.0 / 1440
LONG_TRACK_DAYS = 2.0
MODES = ("F1d", "D3x", "D6x", "DUAL")


def prepare(raw):
    """v2's front end: schema, flux choice, NaN drop, quality 0, stable sort, upward-only clip.
    Returns (t, f, e, source, info) or (None, status, info)."""
    info = {"cleaning_version": CLEANING_VERSION}
    try:
        df = pd.read_csv(raw) if isinstance(raw, str) else raw
    except Exception as e:
        return None, f"Read error: {e}", info
    missing = v2.REQUIRED_COLUMNS - set(df.columns)
    if missing:
        return None, f"Non-standard schema (missing columns: {sorted(missing)})", info
    if df["quality"].dtype == object:
        return None, "Non-standard schema (quality column is non-numeric)", info
    if len(df) == 0:
        return None, "Empty file (zero rows)", info
    flux, flux_err, source = v2._choose_flux(df)
    if flux is None:
        return None, source, info
    t, q = df["time"].to_numpy(), df["quality"].to_numpy()
    v = ~np.isnan(t) & ~np.isnan(flux) & ~np.isnan(flux_err)
    t, f, e, q = t[v], flux[v], flux_err[v], q[v]
    g = q == 0
    t, f, e = t[g], f[g], e[g]
    if len(f) < v2.MIN_POINTS_FOR_FLATTEN:
        return None, f"Only {len(f)} points survived quality filtering", info
    o = np.argsort(t, kind="stable")
    t, f, e = t[o], f[o], e[o]
    cad_days = float(np.median(np.diff(t)))
    baseline = float(t[-1] - t[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sigma_clip(f, sigma_lower=1e12, sigma_upper=v2.CLIP_SIGMA_UPPER, stdfunc="mad_std", maxiters=v2.CLIP_MAXITERS, masked=True).mask
    keep = ~np.asarray(m)
    n_q = len(keep)
    t, f, e = t[keep], f[keep], e[keep]
    info.update(n_after_quality=int(n_q), n_clipped_upward=int((~keep).sum()), cadence_min=cad_days * 1440, baseline_days=baseline)
    if len(f) < v2.MIN_POINTS_FOR_FLATTEN:
        return None, f"Only {len(f)} points survived outlier removal", info
    info["_n_pre_clip"] = n_q
    return t, f, e, source, info


class Pieces:
    """Memoised building blocks for one prepared curve; every configuration is assembled from these, so the sweep and
    the frozen module run identical arithmetic."""

    def __init__(self, t, f, cad_days, baseline, n_pre_clip):
        self.t, self.f, self.cad, self.base, self.n0 = t, f, cad_days, baseline, n_pre_clip
        self._flat, self._srch, self._mask = {}, {}, {}

    def wpts(self, days):
        # target computed on the pre-clip length, then capped at the post-clip length (exactly as v2)
        tgt = v2.window_points(self.n0, int(round(days / self.cad)))
        return v2.window_points(len(self.f), tgt) if tgt else None

    def mask(self, peaks):
        if not peaks:
            return None
        if peaks not in self._mask:
            m = np.zeros(len(self.t), bool)
            for p in peaks:
                m |= v2.in_transit(self.t, p[0], p[1], p[2], v2.MASK_HALF_WIDTH_DURATIONS)
            self._mask[peaks] = m
        return self._mask[peaks]

    def usable(self, peaks):
        m = self.mask(peaks)
        return m is not None and m.any() and (~m).sum() > 10

    def flat(self, days, peaks=()):
        k = (days, peaks if self.usable(peaks) else ())
        if k not in self._flat:
            w = self.wpts(days)
            self._flat[k] = None if w is None else v2._flatten(self.t, self.f, w, self.mask(k[1]) if k[1] else None) + (w,)
        return self._flat[k]

    def search(self, days, peaks=(), exclude=()):
        k = (days, peaks, exclude)
        if k not in self._srch:
            fl = self.flat(days, peaks)
            if fl is None:
                self._srch[k] = None
            else:
                x = fl[0]
                ex = self.mask(exclude) if exclude else None
                if ex is not None and ex.any() and (~ex).sum() > 50:
                    self._srch[k] = v2.search(self.t[~ex], x[~ex], self.base)
                else:
                    self._srch[k] = v2.search(self.t, x, self.base)
        return self._srch[k]


key = lambda s: (s["period"], s["t0"], s["duration_h"])


def plan(P, gate, peaks, mode):
    """Resolve one configuration on a Pieces object: returns (window_days, peaks_to_mask tuple, info dict)."""
    info = {"gate": gate, "peaks": peaks, "window_mode": mode}
    if mode == "DUAL":
        sS, sL = P.search(SHORT_TRACK_DAYS), P.search(LONG_TRACK_DAYS)
        info.update(track_short_sde=sS["sde"] if sS else None, track_long_sde=sL["sde"] if sL else None)
        if sS is None and sL is None:
            days, s1 = FIRST_PASS_DAYS, None
        elif sL is not None and (sS is None or sL["sde"] > sS["sde"]):
            days, s1 = LONG_TRACK_DAYS, sL
        else:
            days, s1 = SHORT_TRACK_DAYS, sS
        info["track"] = None if s1 is None else ("long" if days == LONG_TRACK_DAYS else "short")
    else:
        s1 = P.search(FIRST_PASS_DAYS)
        if mode == "F1d" or s1 is None:
            days = FIRST_PASS_DAYS
        else:
            m = {"D3x": 3.0, "D6x": 6.0}[mode]
            days = float(np.clip(m * s1["duration_h"] / 24, WINDOW_FLOOR_DAYS, WINDOW_CAP_DAYS))
    info["window_days"] = days
    if s1 is not None:
        info.update(search_period=s1["period"], search_t0=s1["t0"], search_duration_h=s1["duration_h"], search_sde=s1["sde"])
    use = ()
    if s1 is not None and s1["sde"] >= gate and P.usable((key(s1),)):
        use = (key(s1),)
        if peaks >= 2:
            s2 = P.search(days, use, use)
            if s2 is not None:
                info.update(search2_period=s2["period"], search2_t0=s2["t0"], search2_duration_h=s2["duration_h"], search2_sde=s2["sde"])
                if s2["sde"] >= gate and P.usable(use + (key(s2),)):
                    use = use + (key(s2),)
    info["masked"] = bool(use)
    info["n_peaks_masked"] = len(use)
    info["n_masked"] = int(P.mask(use).sum()) if use else 0
    return days, use, info


def clean(raw, gate=None, peaks=None, window=None):
    """raw: path to a raw light-curve CSV (06/02 schema) or that DataFrame.
    Returns (DataFrame(time, flux, flux_err, flux_source) or None, status, info dict)."""
    gate = GATE_SDE if gate is None else gate
    peaks = PEAKS if peaks is None else peaks
    window = WINDOW_MODE if window is None else window
    r = prepare(raw)
    if r[0] is None:
        return None, r[1], r[2]
    t, f, e, source, info = r
    n0 = info.pop("_n_pre_clip")
    P = Pieces(t, f, info["cadence_min"] / 1440, info["baseline_days"], n0)
    if P.wpts(FIRST_PASS_DAYS) is None:
        return None, f"{len(f)} points too few for a valid flatten window", info
    days, use, pi = plan(P, gate, peaks, window)
    info.update(pi)
    fl = P.flat(days, use)
    if fl is None:
        return None, f"{len(f)} points too few for a valid flatten window", info
    x, trend, med, w = fl
    info["window_points"] = int(w)
    if not np.all(np.isfinite(x)):
        return None, "Non-finite values in flattened flux (degenerate trend)", info
    out = pd.DataFrame({"time": t, "flux": x, "flux_err": e / trend / med})
    out["flux_source"] = source
    return out, ("Success" if source == "pdcsap_flux" else f"Success (flux source: {source})"), info


def clean_light_curve(csv_path):
    """Drop-in for 06's clean_light_curve(csv_path) -> (DataFrame or None, status)."""
    out, status, _ = clean(csv_path)
    return out, status
