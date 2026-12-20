"""Task 0002 Parts 3 and 4: does a shared raw curve across the split change v2's T1 or fe3fa82f's headline AUC?
Methods fixed in docs/prereg/0002-shared-curve-leakage.md. Reads the groups written by detect.py. Models are opened
read-only and never saved; results go to MAIN/data/leakage_0002/ only.   Usage: measure.py [--synthetic]"""
import hashlib, importlib, json, os, subprocess, sys, time, warnings
os.environ["OMP_NUM_THREADS"] = "1"; warnings.filterwarnings("ignore")
import joblib, numpy as np, pandas as pd, sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(f"{HERE}/../../.."); sys.path.insert(0, f"{REPO}/code")
from fast_auc import fast_auc
MAIN = os.path.dirname(subprocess.run(["git", "-C", REPO, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                      capture_output=True, text=True, check=True).stdout.strip())
OUT = f"{MAIN}/data/leakage_0002"; md5f = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
MAN = json.load(open(f"{REPO}/data/training_dataset/split_manifest.json")); MTE, MTR = set(MAN["test_hosts"]), set(MAN["train_hosts"])


def old_is_test(hosts):                        # split_by_host at 575bc89e, copied so Part 5 cannot move this measurement
    h5 = lambda h: int(hashlib.md5(str(h).encode()).hexdigest()[:8], 16) % 10000 < 5000
    return np.array([h in MTE or (h not in MTR and h5(h)) for h in hosts])


def paired_boot(yv, pa, pb, n=1500, seed=42):  # train_v2.py's routine
    rng = np.random.RandomState(seed); d = []
    for _ in range(n):
        i = rng.randint(0, len(yv), len(yv)); yi = yv[i]
        if yi.sum() in (0, len(yi)): continue
        d.append(fast_auc(yi, pb[i]) - fast_auc(yi, pa[i]))
    d = np.asarray(d); return [float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def fit_score(est, X, y, idx, ev):
    return CalibratedClassifierCV(clone(est), cv=5, method="sigmoid").fit(X.iloc[idx], y[idx]).predict_proba(X.iloc[ev])[:, 1]


def leaked(hosts, tr, te, gid):                # train rows in a group with a test row, and the reverse
    g = np.array([gid.get(h, -1) for h in hosts]); both = (set(g[tr]) & set(g[te])) - {-1}; inb = np.isin(g, list(both))
    return np.flatnonzero(tr & inb), np.flatnonzero(te & inb), g


def design(name, est, X, y, hosts, tr, ev, rm, g, posctl):
    """Refit control, refit without rm, 20 random removals of as many ungrouped rows with the same labels, positive control."""
    T = np.flatnonzero(tr); E = np.flatnonzero(ev); jobs = {"control": T}
    if len(rm):
        jobs["handled"] = np.setdiff1d(T, rm)
        for s in range(2000, 2020):
            r = np.random.RandomState(s); d = [r.choice(T[(g[T] == -1) & (y[T] == k)], int((y[rm] == k).sum()), replace=False) for k in (0, 1)]
            jobs[f"rand{s}"] = np.setdiff1d(T, np.concatenate(d))
    if posctl:
        pc = np.sort(np.random.RandomState(42).choice(E, 50, replace=False)); jobs["poscontrol"] = np.r_[T, pc]
    if len(jobs) == 1: return {"rows_removed": 0}
    P = dict(zip(jobs, joblib.Parallel(n_jobs=4)(joblib.delayed(fit_score)(est, X, y, i, E) for i in jobs.values())))
    pd.DataFrame({"host": hosts[E], "label": y[E], **P}).to_csv(f"{OUT}/fits_{name}.csv", index=False)
    ye = y[E]; a = {k: fast_auc(ye, p) for k, p in P.items()}; o = {"auc_refit_control": a["control"], "rows_removed": int(len(rm)), "n_fits": len(jobs)}
    if len(rm):
        D = a["handled"] - a["control"]; C = [a[k] - a["control"] for k in a if k.startswith("rand")]; b = paired_boot(ye, P["control"], P["handled"])
        o.update(auc_handled=a["handled"], delta=D, paired_boot=b, random_removal_deltas=C, random_range=[min(C), max(C)], random_sd=float(np.std(C, ddof=1)),
                 ci_excludes_0=bool(b[1] > 0 or b[2] < 0), outside_controls=bool(D < min(C) or D > max(C)))
        o["leak_changes_auc"] = o["ci_excludes_0"] and o["outside_controls"]
    if posctl:
        k = np.searchsorted(E, pc); b = paired_boot(ye[k], P["control"][k], P["poscontrol"][k])
        o["positive_control"] = {"auc_before": fast_auc(ye[k], P["control"][k]), "auc_after": fast_auc(ye[k], P["poscontrol"][k]), "paired_boot": b, "labels": [int((ye[k] == 0).sum()), int(ye[k].sum())], "sees_leak": bool(b[1] > 0)}
    return o


def synthetic():
    from sklearn.ensemble import HistGradientBoostingClassifier
    r = np.random.RandomState(0); X = pd.DataFrame(r.normal(size=(900, 5))); y = (X[0] + r.normal(size=900) > 0).astype(int).to_numpy(); hosts = np.array([f"S{i}" for i in range(900)])
    te = np.arange(900) >= 600; gid = {f"S{i}": i for i in range(100)}; gid.update({f"S{600 + i}": i for i in range(100)})
    for i in range(100): X.iloc[600 + i] = X.iloc[i]; y[600 + i] = y[i] = r.randint(2)         # copied rows with random labels: a strong leak
    rm, rt, g = leaked(hosts, ~te, te, gid); assert len(rm) == 100 and len(rt) == 100
    o = design("synthetic", HistGradientBoostingClassifier(max_iter=60), X, y, hosts, ~te, te, rm, g, True); print(json.dumps({k: v for k, v in o.items() if k != "random_removal_deltas"}))


def main():
    t0 = time.time(); G = json.load(open(f"{OUT}/groups.json"))["groups"]["all"]; gid = {h: i for i, g in enumerate(G) for h in g}; R = {}
    m05 = importlib.import_module("05_train_models"); F = json.load(open(f"{MAIN}/models/best_model_metadata.json"))["feature_columns"]
    ppath, vpath = f"{MAIN}/models/best_model.joblib", f"{MAIN}/models/v2_candidate/model.joblib"
    assert md5f(ppath) == "fe3fa82f36cc978396c68be07d6057f9" and md5f(vpath) == "f7c18661ef903f11ac999dc2fddd8448"
    prod, v2 = joblib.load(ppath), joblib.load(vpath); load = lambda p: pd.read_csv(p, low_memory=False)
    def mat(d): X, y = m05.build_feature_matrix(d); return X[F].reset_index(drop=True), np.asarray(y, int), d.host.to_numpy()
    C, N, V = load(f"{OUT}/training_cc8182c4.csv"), load(f"{OUT}/training_575bc89e.csv"), load(f"{MAIN}/data/negbuild/training_v2.csv")
    # Part 3
    X, y, h = mat(V); te = old_is_test(h); st = json.load(open(f"{MAIN}/data/negbuild/results/train_v2.json"))["main"]; S = load(f"{MAIN}/data/negbuild/results/scores_t1.csv")
    pv, pp = v2.predict_proba(X[te])[:, 1], prod.predict_proba(X[te])[:, 1]; yt = y[te]
    q = {"stored": st["auc_v2"], "from_scores": fast_auc(S.label.to_numpy(), S.p_v2.to_numpy()), "rescored": fast_auc(yt, pv), "hosts_equal": bool((S.host.to_numpy() == h[te]).all()), "n": [int((~te).sum()), int(te.sum())]}
    q["ok"] = abs(q["from_scores"] - st["auc_v2"]) < 1e-6 and abs(q["rescored"] - st["auc_v2"]) < 1e-6 and q["hosts_equal"]; R["T1"] = {"reproduce": q}
    if q["ok"]:
        rm, rt, g = leaked(h, ~te, te, gid); R["T1"]["M1"] = design("T1", prod.estimator, X, y, h, ~te, te, rm, g, False) | {"train_rows": h[rm].tolist(), "test_rows": h[rt].tolist()}
        tg = {gid[x] for x in N.host[~old_is_test(N.host)] if x in gid} | {gid[x] for x in h[~te] if x in gid}
        dr = np.array([gid.get(x, -1) in tg for x in h[te]]); k = ~dr; b = paired_boot(yt[k], pp[k], pv[k]); a = [fast_auc(yt[k], pv[k]), fast_auc(yt[k], pp[k])]
        R["T1"]["M2"] = {"dropped": h[te][dr].tolist(), "auc_v2": a[0], "auc_fe3fa82f": a[1], "paired_boot": b, "T1_auc_ge_0.80": bool(a[0] >= .8), "T1_ci_lo_gt_0": bool(b[1] > 0)}
    json.dump(R, open(f"{OUT}/measure.json", "w"), indent=1); print(json.dumps(R["T1"])[:1500], flush=True)
    # Part 4
    X, y, h = mat(C); te = np.isin(h, list(MTE)); tr = ~old_is_test(h); p = prod.predict_proba(X[te])[:, 1]; a = fast_auc(y[te], p); Xn, yn, hn = mat(N); tn = np.isin(hn, list(MTE))
    q = {"stored": 0.9454155993948381, "got": a, "n": [int(tr.sum()), int(te.sum())], "pinned_rows_auc": fast_auc(yn[tn], prod.predict_proba(Xn[tn])[:, 1]), "pinned_n": int(tn.sum())}; q["ok"] = abs(a - q["stored"]) < 1e-6
    R["headline"] = {"reproduce": q}
    if q["ok"]:
        rm, rt, g = leaked(h, tr, te, gid); k = ~np.isin(np.flatnonzero(te), rt)
        R["headline"]["stored_model_without_leaked_test_rows"] = {"auc": fast_auc(y[te][k], p[k]), "dropped": h[rt].tolist(), "their_p": p[~k].tolist()}
        R["headline"]["design"] = design("headline", prod.estimator, X, y, h, tr, te, rm, g, True) | {"train_rows": h[rm].tolist()}
    R["wall_s"] = round(time.time() - t0); R["sklearn"] = sklearn.__version__
    json.dump(R, open(f"{OUT}/measure.json", "w"), indent=1); print(json.dumps({k: v for k, v in R["headline"].items()})[:3000]); print("wall", R["wall_s"])


if __name__ == "__main__":
    synthetic() if "--synthetic" in sys.argv else main()
