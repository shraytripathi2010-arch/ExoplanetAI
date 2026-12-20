"""Fingerprints of a raw light curve, used to find training stars that hold the same curve (backlog B28).

A cadence key is (time rounded to 1e-5 d, flux rounded to 6 significant digits), for rows where both are finite.
The curve fingerprint is the md5 of the sorted keys, so it ignores row order, other columns and number formatting.
Nothing here reads training.csv or writes a file."""
import hashlib

import numpy as np
import pandas as pd


def cadence_keys(time, flux):
    """(time key, flux key) as int64 arrays, finite rows only, in input order."""
    t, f = np.asarray(time, float), np.asarray(flux, float)
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok]
    tkey = np.rint(t * 1e5).astype(np.int64)
    a, nz = np.abs(f), f != 0
    e = np.zeros(len(f), np.int64)
    e[nz] = np.floor(np.log10(a[nz])).astype(np.int64)
    m = np.rint(a / np.power(10.0, e) * 1e5).astype(np.int64)
    up = m >= 1_000_000                       # 9.999996 rounds up to the next decade
    m[up], e[up] = 100_000, e[up] + 1
    fkey = np.where(nz, np.sign(f).astype(np.int64) * (m * 1000 + np.clip(e + 500, 0, 999)), 0)
    return tkey, fkey


def curve_fingerprint(time, flux):
    """md5 of the sorted cadence keys; None if no row has finite time and flux."""
    tkey, fkey = cadence_keys(time, flux)
    if not len(tkey):
        return None
    o = np.lexsort((fkey, tkey))
    return hashlib.md5(np.stack([tkey[o], fkey[o]], 1).astype("<i8").tobytes()).hexdigest()


def fingerprint_file(path):
    """Fingerprint of a raw CSV (.csv or .csv.gz) with `time` and `flux` columns."""
    d = pd.read_csv(path, usecols=["time", "flux"])
    return curve_fingerprint(d.time, d.flux)
