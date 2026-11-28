"""cleaning_v2.py -- light-curve cleaning v2 (register section P). NOT used by the pipeline yet: 06 and 02 still use
their own cleaning; nothing calls this module except the validation harness in data/cleaning_v2_validation/.

Why a v2 (register O.4): 06/02 flatten with a Savitzky-Golay window of a fixed 401 POINTS (2.2 h at 20-s cadence,
13.4 h at 2 min) after a TWO-SIDED 5-MAD clip of the unflattened flux. On 885 detected planets the processed transit
keeps a median 0.64 of its depth (2 min 0.66, 20 s 0.00); the window is the main cause, the clip removes the cores of
deep transits.

What v2 does (parameters fixed by the pre-registration, P.1):
  1. input identical to 06/02: schema check; PDCSAP preferred (else `flux`); drop NaN time/flux/flux_err; quality 0;
     stable time sort.
  2. UPWARD-only clip: astropy sigma_clip, sigma_upper 5, mad_std, 5 iterations, no lower bound (dips never clipped).
  3. first-pass flatten: Savitzky-Golay, polyorder 2, window = 1.0 d expressed in points (the odd number <=
     round(1.0 d / median pre-clip cadence), capped at n - 1): 719 at 2 min, 4,319 at 20 s, 143 at 10 min, 47 at 30 min.
  4. one search-mask-reflatten pass: BLS (astropy, objective "snr") on the first-pass curve binned to ~10 min;
     6,000 log-spaced periods from 0.5 d to min(baseline/2, 30 d) (baseline = post-quality, pre-clip span); boxes
     1, 1.5, 2, 3, 4.5, 6, 8 h. If the BLS SDE ((max - mean) / std of the power) >= 7, every predicted transit of the
     best signal +-1.0 x its duration is masked: masked points stay in the curve but are replaced by linear
     interpolation for the trend fit only, and the whole curve is divided by the re-fitted trend.
  5. normalise by the median; flux_err divided by the same trend and median.
With the threshold at -inf / +inf it reproduces the O.4 in-memory prototypes P2 / P1 exactly (unit-tested)."""
import warnings

import numpy as np
import pandas as pd
from astropy.stats import sigma_clip
from astropy.timeseries import BoxLeastSquares
from scipy.signal import savgol_filter

CLEANING_VERSION = "2"
REQUIRED_COLUMNS = {"time", "flux", "flux_err", "quality"}
MIN_POINTS_FOR_FLATTEN = 50          # same floor as 06/02
CLIP_SIGMA_UPPER = 5.0
CLIP_MAXITERS = 5
POLYORDER = 2
WINDOW_DAYS = 1.0
SEARCH_BIN_MINUTES = 10.0
SEARCH_N_PERIODS = 6000
SEARCH_MIN_PERIOD_D = 0.5
SEARCH_MAX_PERIOD_D = 30.0
SEARCH_DURATIONS_H = (1, 1.5, 2, 3, 4.5, 6, 8)
MASK_SDE_THRESHOLD = 7.0
MASK_HALF_WIDTH_DURATIONS = 1.0


def _choose_flux(df):
    """06's choose_flux_columns: PDCSAP first, else the generic flux column."""
    if "pdcsap_flux" in df.columns and df["pdcsap_flux"].notna().any():
        return df["pdcsap_flux"].to_numpy(), df["pdcsap_flux_err"].to_numpy(), "pdcsap_flux"
    if df["flux"].notna().any():
        return df["flux"].to_numpy(), df["flux_err"].to_numpy(), "flux"
    return None, None, "No usable flux data"


def window_points(n_points, target_points):
    """Odd window <= target, capped at n - 1; None if below 5."""
    w = min(int(target_points), n_points - 1)
    w -= (w % 2 == 0)
    return w if w >= 5 else None


def in_transit(t, period, t0, duration_hours, half_width_durations=1.0):
    phase = ((t - t0) / period + 0.5) % 1 - 0.5
    return np.abs(phase * period * 24) < half_width_durations * duration_hours


def _flatten(t, f, window, mask=None):
    """Savitzky-Golay trend with masked points interpolated (trend only); returns (normalised flux, trend, median)."""
    g = f.copy()
    if mask is not None and mask.any() and (~mask).sum() > 10:
        g[mask] = np.interp(t[mask], t[~mask], f[~mask])
    trend = savgol_filter(g, window_length=window, polyorder=POLYORDER, mode="interp")
    x = f / trend
    med = np.median(x)
    return x / med, trend, med


def search(t, f, baseline):
    """BLS on the flattened curve binned to ~10 min. Returns dict(period, t0, duration_h, sde) or None."""
    cad = np.median(np.diff(t))
    b = max(1, int(round((SEARCH_BIN_MINUTES / 1440) / cad)))
    if b > 1:
        n = len(t) // b * b
        tb, fb = t[:n].reshape(-1, b).mean(1), f[:n].reshape(-1, b).mean(1)
    else:
        tb, fb = t, f
    pmax = min(baseline / 2, SEARCH_MAX_PERIOD_D)
    if pmax <= 0.6:
        return None
    periods = np.exp(np.linspace(np.log(SEARCH_MIN_PERIOD_D), np.log(pmax), SEARCH_N_PERIODS))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = BoxLeastSquares(tb, fb).power(periods, np.array(SEARCH_DURATIONS_H) / 24, objective="snr")
    p = np.asarray(r.power, float)
    i = int(np.nanargmax(p))
    sd = np.nanstd(p)
    sde = float((p[i] - np.nanmean(p)) / sd) if sd > 0 else 0.0
    return dict(period=float(r.period[i]), t0=float(r.transit_time[i]), duration_h=float(r.duration[i]) * 24, sde=sde)


def clean(raw, sde_threshold=MASK_SDE_THRESHOLD):
    """raw: path to a raw light-curve CSV (06/02 schema) or that DataFrame.
    Returns (DataFrame(time, flux, flux_err, flux_source) or None, status, info dict)."""
    info = {"cleaning_version": CLEANING_VERSION}
    try:
        df = pd.read_csv(raw) if isinstance(raw, str) else raw
    except Exception as e:
        return None, f"Read error: {e}", info
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        return None, f"Non-standard schema (missing columns: {sorted(missing)})", info
    if df["quality"].dtype == object:
        return None, "Non-standard schema (quality column is non-numeric)", info
    if len(df) == 0:
        return None, "Empty file (zero rows)", info
    flux, flux_err, source = _choose_flux(df)
    if flux is None:
        return None, source, info
    t, q = df["time"].to_numpy(), df["quality"].to_numpy()
    v = ~np.isnan(t) & ~np.isnan(flux) & ~np.isnan(flux_err)
    t, f, e, q = t[v], flux[v], flux_err[v], q[v]
    g = q == 0
    t, f, e = t[g], f[g], e[g]
    if len(f) < MIN_POINTS_FOR_FLATTEN:
        return None, f"Only {len(f)} points survived quality filtering", info
    o = np.argsort(t, kind="stable")
    t, f, e = t[o], f[o], e[o]
    cad_days = float(np.median(np.diff(t)))
    baseline = float(t[-1] - t[0])
    w_target = window_points(len(t), int(round(WINDOW_DAYS / cad_days)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sigma_clip(f, sigma_lower=1e12, sigma_upper=CLIP_SIGMA_UPPER, stdfunc="mad_std", maxiters=CLIP_MAXITERS, masked=True).mask
    keep = ~np.asarray(m)
    t, f, e = t[keep], f[keep], e[keep]
    info.update(n_after_quality=int(len(keep)), n_clipped_upward=int((~keep).sum()), cadence_min=cad_days * 1440, baseline_days=baseline)
    if len(f) < MIN_POINTS_FOR_FLATTEN:
        return None, f"Only {len(f)} points survived outlier removal", info
    w = window_points(len(f), w_target) if w_target else None
    if w is None:
        return None, f"{len(f)} points too few for a valid flatten window", info
    info["window_points"] = int(w)
    x1, trend, med = _flatten(t, f, w)
    s = search(t, x1, baseline)
    mask = None
    if s is not None:
        info.update(search_period=s["period"], search_t0=s["t0"], search_duration_h=s["duration_h"], search_sde=s["sde"])
        if s["sde"] >= sde_threshold:
            mask = in_transit(t, s["period"], s["t0"], s["duration_h"], MASK_HALF_WIDTH_DURATIONS)
    info["masked"] = bool(mask is not None and mask.any() and (~mask).sum() > 10)
    info["n_masked"] = int(mask.sum()) if mask is not None else 0
    x, trend, med = _flatten(t, f, w, mask) if info["masked"] else (x1, trend, med)
    if not np.all(np.isfinite(x)):
        return None, "Non-finite values in flattened flux (degenerate trend)", info
    out = pd.DataFrame({"time": t, "flux": x, "flux_err": e / trend / med})
    out["flux_source"] = source
    return out, ("Success" if source == "pdcsap_flux" else f"Success (flux source: {source})"), info


def clean_light_curve(csv_path):
    """Drop-in for 06's clean_light_curve(csv_path) -> (DataFrame or None, status)."""
    out, status, _ = clean(csv_path)
    return out, status
