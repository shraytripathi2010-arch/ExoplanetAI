"""Task 0002 Part 2: find training stars that hold the same raw light curve (rules D0-D3, docs/prereg/0002-...md).

  detect.py --selftest   the 5 known pairs and the synthetic copy only (allowed before the pre-registration)
  detect.py              every pinned host and every training_v2.csv host
Reads MAIN's raw folders; writes MAIN/data/leakage_0002/ only."""
import collections, gzip, hashlib, io, json, os, subprocess, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(f"{HERE}/../../.."); sys.path.insert(0, f"{REPO}/code")
from shared_curves import cadence_keys, curve_fingerprint
MAIN = os.path.dirname(subprocess.run(["git", "-C", REPO, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                      capture_output=True, text=True, check=True).stdout.strip())
OUT = f"{MAIN}/data/leakage_0002"; SELF = "--selftest" in sys.argv; TAG = "selftest_" if SELF else ""
SRC = [("known", "data/known_lightcurves", ".csv"), ("neg", "data/known_lightcurves_negative", ".csv"),
       ("retrain", "data/retrain_pipeline/raw", ".csv"), ("negbuild", "data/negbuild/raw", ".csv.gz"),
       ("negpilot", "data/negpilot/raw", ".csv.gz"), ("negpilot2", "data/negpilot/v2/raw", ".csv.gz"),
       ("negpilot", "data/negpilot/raw", ".csv"), ("negpilot2", "data/negpilot/v2/raw", ".csv")]
PAIRS = [("WASP-94_A", "WASP-94_B"), ("55_Cnc", "55_Cnc_B"), ("HD_41004_A", "HD_41004_B"),
         ("TIC_27244707", "TIC_666567477"), ("OGLE-2005-BLG-071L", "OGLE-2008-BLG-092L")]
SYN, SYNSRC = "CONTROL_SYNTH", "55_Cnc"


def mix(x):                                              # splitmix64
    x = np.asarray(x).astype(np.uint64)
    with np.errstate(over="ignore"):
        x = x + np.uint64(0x9E3779B97F4A7C15); x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB); return x ^ (x >> np.uint64(31))


def pairkeys(t, f):
    with np.errstate(over="ignore"):
        return np.unique(mix(mix(t) ^ (f.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15))))


def raw_bytes(p):
    b = open(p, "rb").read(); return gzip.decompress(b) if p.endswith(".gz") else b


def scan(job):
    host, src, path = job; b = raw_bytes(path); r = dict(host=host, src=src, d0=hashlib.md5(b).hexdigest())
    try:
        d = pd.read_csv(io.BytesIO(b), usecols=lambda c: c in ("time", "flux", "cadenceno"))
        t, f = cadence_keys(d.time, d.flux)
    except Exception as ex:
        return {**r, "err": f"{type(ex).__name__}: {ex}"[:120], "n": 0}, None
    c = d.cadenceno if "cadenceno" in d else pd.Series([np.nan]); s = mix(t) % np.uint64(50) == 0
    return {**r, "d1": curve_fingerprint(d.time, d.flux), "n": len(t), "n_rows": len(d), "cmin": c.min(), "cmax": c.max()}, pairkeys(t[s], f[s])


def full(path):
    d = pd.read_csv(io.BytesIO(raw_bytes(path)), usecols=["time", "flux"]); return pairkeys(*cadence_keys(d.time, d.flux))


def share(ab):
    a, b = full(ab[0]), full(ab[1]); return len(np.intersect1d(a, b, assume_unique=True)) / max(1, min(len(a), len(b)))


class UF(dict):
    def find(s, x):
        s.setdefault(x, x)
        while s[x] != x: x = s[x]
        return x
    def join(s, a, b): s[s.find(a)] = s.find(b)
    def groups(s):
        g = collections.defaultdict(set)
        for x in s: g[s.find(x)].add(x)
        return [sorted(v) for v in g.values() if len(v) > 1]


if __name__ == "__main__":
    t0 = time.time()
    P = pd.read_csv(f"{OUT}/training_575bc89e.csv", low_memory=False); V = pd.read_csv(f"{MAIN}/data/negbuild/training_v2.csv", low_memory=False)
    hosts = [h for p in PAIRS for h in p] if SELF else list(dict.fromkeys(list(P.host) + list(V.host)))
    listing = [(k, f"{MAIN}/{d}", e, set(os.listdir(f"{MAIN}/{d}"))) for k, d, e in SRC if os.path.isdir(f"{MAIN}/{d}")]
    jobs = [(h, k, f"{d}/{h}{e}") for h in hosts for k, d, e, ls in listing if h + e in ls]      # order of SRC = preference
    # synthetic copy: rows shuffled, numbers reformatted, 10% of rows dropped
    s = pd.read_csv(f"{MAIN}/data/known_lightcurves/{SYNSRC}.csv", usecols=["time", "flux", "cadenceno"])
    s.sample(frac=0.9, random_state=42)[["flux", "time", "cadenceno"]].to_csv(f"{OUT}/{SYN}.csv", index=False, float_format="%.10g")
    jobs.append((SYN, "control", f"{OUT}/{SYN}.csv"))
    with Pool(4) as pool:
        res = pool.map(scan, jobs, chunksize=8)
        M = pd.DataFrame([r for r, _ in res]); M["path"] = [j[2] for j in jobs]
        # D2 candidates from the ~2% index: at least 1 shared sampled cadence and at least 10% of the shorter sample
        keys = np.concatenate([k for _, k in res if k is not None]); ids = np.concatenate([np.full(len(k), i) for i, (_, k) in enumerate(res) if k is not None])
        ns = np.array([0 if k is None else len(k) for _, k in res]); o = np.argsort(keys, kind="stable"); keys, ids = keys[o], ids[o]
        cut = np.flatnonzero(np.diff(keys)) + 1; st = np.r_[0, cut]; en = np.r_[cut, len(keys)]; cnt = collections.Counter(); big = 0
        for a, b in zip(st[en - st > 1], en[en - st > 1]):
            u = sorted(ids[a:b]); big = max(big, len(u))
            for i in range(len(u)):
                for j in range(i + 1, len(u)): cnt[(u[i], u[j])] += 1
        host = M.host.to_numpy(); cand = [(i, j) for (i, j), c in cnt.items() if host[i] != host[j] and c >= 0.1 * min(ns[i], ns[j])]
        sh = pool.map(share, [(M.path[i], M.path[j]) for i, j in cand], chunksize=4)
        links = [(host[i], host[j], "D2", round(x, 4), f"{M.src[i]}|{M.src[j]}") for (i, j), x in zip(cand, sh) if x >= 0.5]
        for col, rule in (("d0", "D0"), ("d1", "D1")):
            for _, g in M[M[col].notna()].groupby(col):
                for q in g.index[1:]:
                    if host[g.index[0]] != host[q]: links.append((host[g.index[0]], host[q], rule, 1.0, f"{M.src[g.index[0]]}|{M.src[q]}"))
        # D3: same TIC from stored files (nasa_pscomppars_cache.csv holds no TIC column, so it cannot add one)
        T = pd.read_csv(f"{MAIN}/code/experiments/positive_class_tic_ids.csv"); tic = {h: int(x) for h, x in zip(T.host, T.tic_id) if x == x}
        stat = dict(zip(T.host, T.resolution_status)); by = collections.defaultdict(list)
        for h in hosts:
            x = int(h[4:]) if h.startswith("TIC_") and h[4:].isdigit() else tic.get(h)
            if x is not None: by[x].append(h)
        links += [(v[0], h, "D3", np.nan, f"TIC {x}; {stat.get(v[0], 'name')}|{stat.get(h, 'name')}") for x, v in by.items() for h in v[1:]]
        # control: different stars, same sector (same first and last cadence number); members of the 5 known pairs left out
        N = M[(M.src.isin(["neg", "retrain"]) if not SELF else M.src != "control") & (M.n > 500) & ~M.host.isin([h for p in PAIRS for h in p])].drop_duplicates("host").sort_values("host"); neg = []
        for _, g in N.groupby(["cmin", "cmax"]):
            x = list(g.index); neg += [(x[i], x[i + 1]) for i in range(0, len(x) - 1, 2)]
        neg = sorted(neg, key=lambda p: host[p[0]])[:20]; nsh = [] if SELF else pool.map(share, [(M.path[i], M.path[j]) for i, j in neg])
    rules = collections.defaultdict(set)
    for a, b, r, *_ in links: rules[frozenset((a, b))].add(r)
    d0 = dict(zip(M.host, M.d0)); same = lambda a, b, c: bool(set(M[M.host == a][c].dropna()) & set(M[M.host == b][c].dropna()))
    ctl = {"known_pairs_D0": {f"{a}/{b}": same(a, b, "d0") for a, b in PAIRS},
           "synthetic_D2_not_D0": "D2" in rules[frozenset((SYN, SYNSRC))] and not same(SYN, SYNSRC, "d0") and not same(SYN, SYNSRC, "d1"),
           "different_stars_same_sector": {f"{host[i]}/{host[j]}": round(x, 4) for (i, j), x in zip(neg, nsh)}}
    ctl["pass"] = all(ctl["known_pairs_D0"].values()) and ctl["synthetic_D2_not_D0"] and (SELF or (len(nsh) == 20 and max(nsh) < 0.5))
    L = pd.DataFrame(links, columns=["a", "b", "rule", "share", "detail"]); L = L[(L.a != SYN) & (L.b != SYN)]
    L.to_csv(f"{OUT}/{TAG}links.csv", index=False); M.drop(columns="path").to_csv(f"{OUT}/{TAG}curves.csv", index=False)
    hist = np.histogram([x for (i, j), x in zip(cand, sh) if SYN not in (host[i], host[j])], bins=[0, .1, .25, .5, .75, .9, 1.0001])[0].tolist()
    json.dump(ctl, open(f"{OUT}/{TAG}controls.json", "w"), indent=1)
    def comps(LL):
        u = UF()
        for a, b in zip(LL.a, LL.b): u.join(a, b)
        return sorted(u.groups())
    G = {"all": comps(L), "curve": comps(L[L.rule != "D3"])}; gid = {h: i for i, g in enumerate(G["all"]) for h in g}
    nf = M[M.src != "control"].groupby("host").size(); none = [h for h in hosts if h not in nf.index]; multi = nf[nf > 1].index.tolist()
    chosen = M.drop_duplicates("host"); alt = sorted({h for h in multi if M[M.host == h].d1.nunique() > 1})
    summ = {"hosts": len(hosts), "files": len(jobs) - 1, "no_file": none, "multi_file": len(multi), "multi_file_curves_differ": alt, "errors": int(M.get("err", pd.Series(dtype=str)).notna().sum()),
            "no_finite_rows": M[(M.n == 0)].host.tolist(), "n_under_500": int(((M.n > 0) & (M.n < 500)).sum()), "max_files_per_index_key": big, "candidates": len(cand), "share_hist_0_.1_.25_.5_.75_.9_1": hist,
            "links": L.rule.value_counts().to_dict(), "n_groups_all": len(G["all"]), "n_groups_curve": len(G["curve"]), "groups": G, "wall_s": round(time.time() - t0)}
    json.dump(summ, open(f"{OUT}/{TAG}groups.json", "w"), indent=1)
    print(json.dumps({k: (v if not isinstance(v, (list, dict)) or len(str(v)) < 300 else f"<{len(v)}>") for k, v in summ.items()}))
    print("CONTROLS", "PASS" if ctl["pass"] else "FAIL", "| max share, different stars:", max(nsh) if nsh else None)
    if SELF or not ctl["pass"]: print(json.dumps(ctl)[:1500])
    sys.exit(0 if ctl["pass"] else 1)
