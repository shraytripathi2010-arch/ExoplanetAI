#!/usr/bin/env python3
"""Task 0002: stars that hold the same raw light curve never sit on both sides of the split. Reads tracked files only.

The same leak checks also run on split_by_host as it was at 575bc89e (from git), where each must FAIL: that is the
positive control showing the checks can see the leak.   Usage: python3 tests/test_shared_curve_split.py"""
import contextlib, hashlib, importlib.util, io, json, os, subprocess, sys, tempfile
import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(REPO, "code"))
results = []
def check(name, ok, info=""):
    results.append(bool(ok)); print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}", flush=True)
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

new = load(os.path.join(REPO, "code", "05_train_models.py"), "m05_new")
S = tempfile.mkdtemp(prefix="claude-split-test-")
with open(os.path.join(S, "m05_old.py"), "w") as f:
    f.write(subprocess.run(["git", "-C", REPO, "show", "575bc89e:code/05_train_models.py"], capture_output=True, text=True, check=True).stdout)
old = load(os.path.join(S, "m05_old.py"), "m05_old"); old.SPLIT_MANIFEST_PATH = new.SPLIT_MANIFEST_PATH
REAL = new.SHARED_CURVES_PATH
man = json.load(open(new.SPLIT_MANIFEST_PATH)); MTR, MTE = man["train_hosts"], man["test_hosts"]
h_test = lambda h: int(hashlib.md5(h.encode()).hexdigest()[:8], 16) % 10000 < 5000
names = [f"NEW_{i}" for i in range(400)]; NT, NR = [n for n in names if h_test(n)], [n for n in names if not h_test(n)]

def run(fn, hosts, curves, **kw):
    """Sides of `hosts` under fn, with a scratch shared_curves.csv holding `curves` (None = no file)."""
    p = os.path.join(S, "curves.csv")
    if os.path.exists(p): os.remove(p)
    if curves is not None: pd.DataFrame(list(curves.items()), columns=["host", "curve"]).to_csv(p, index=False)
    new.SHARED_CURVES_PATH = p; buf = io.StringIO()
    with contextlib.redirect_stdout(buf): tr, te = fn(pd.DataFrame({"host": hosts}), **kw)
    assert not (tr & te).any()
    return ["train" if a else "test" if b else "neither" for a, b in zip(tr, te)], buf.getvalue()

# 1. Leak cases: (name, hosts in training.csv order, expected sides). All hosts of a case share one curve.
LEAK = [("new host joins a manifest-train host", [MTR[0], NT[0]], ["train", "train"]),
        ("new host joins a manifest-test host", [MTE[0], NR[0]], ["test", "test"]),
        ("new hosts only: first member's side (test)", [NT[1], NR[1]], ["test", "test"]),
        ("new hosts only: first member's side (train)", [NR[2], NT[2], NT[3]], ["train"] * 3),
        ("manifest hosts straddle: test stays, train in neither", [MTR[1], MTE[1]], ["neither", "test"]),
        ("manifest hosts straddle: new members in neither", [MTE[2], MTR[2], NR[3], NT[4]], ["test", "neither", "neither", "neither"])]
for name, hosts, want in LEAK:
    got, _ = run(new.split_by_host, hosts, {h: "c1" for h in hosts}); check(name, got == want, got)
    o, _ = run(old.split_by_host, hosts, None); check("   575bc89e fails this one (positive control)", o != want and {"train", "test"} <= set(o), o)

# 2. A later arrival never moves an earlier one, whether it comes from the file or from extra_curves
a, _ = run(new.split_by_host, [NR[5]], {NR[5]: "c"}); b, t = run(new.split_by_host, [NR[5], NT[5]], {NR[5]: "c"}, extra_curves={NT[5]: "c"})
check("extra_curves: the later star follows the earlier one", a == ["train"] and b == ["train", "train"] and "WARNING" not in t, b)
b, _ = run(new.split_by_host, [NT[6], NR[6]], {}, extra_curves={NR[6]: "c", NT[6]: "c"})
check("extra_curves: order is the rows' order, not the dict's", b == ["test", "test"], b)
b, _ = run(new.split_by_host, [NT[7], MTR[3]], {NT[7]: "x", MTR[3]: "c"}, extra_curves={NT[7]: "c"})
check("extra_curves never overrides the file", b == ["test", "train"], b)

# 3. Unshared curves: nothing moves
mix = MTR[:40] + MTE[:40] + names[:40]; g, t = run(new.split_by_host, mix, {h: f"c{i}" for i, h in enumerate(mix)}); o, _ = run(old.split_by_host, mix, None)
check("no shared curve: same sides as before, no warning", g == o and "WARNING" not in t)

# 4. Warnings
g, t = run(new.split_by_host, [MTR[0], NT[0]], {MTR[0]: "c"}); check("unknown host: warned by name", "WARNING" in t and NT[0] in t and "1 star(s)" in t)
g, t = run(new.split_by_host, [MTR[0], NT[0]], None); check("missing file: warned", "WARNING" in t and "missing" in t and g == ["train", "test"])

# 5. The committed file, the old-behaviour argument and the frozen test set, on every training.csv host
new.SHARED_CURVES_PATH = REAL; d = pd.read_csv(os.path.join(REPO, "data", "training_dataset", "training.csv"), usecols=["host"]); buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ntr, nte = new.split_by_host(d); ltr, lte = new.split_by_host(d, shared_curves=False); otr, ote = old.split_by_host(d)
check("shared_curves=False equals 575bc89e on every row", (ltr == otr).all() and (lte == ote).all(), f"{len(d)} rows")
check("frozen_test_mask unchanged", (new.frozen_test_mask(d) == old.frozen_test_mask(d)).all() and nte[new.frozen_test_mask(d)].all(), f"{int(new.frozen_test_mask(d).sum())} rows")
moved = d.host[(ntr != otr) | (nte != ote)].tolist(); check("real rows that change side: OGLE-2008-BLG-092L only, to neither", moved == ["OGLE-2008-BLG-092L"] and not (ntr | nte)[(d.host == moved[0]).to_numpy()].any(), moved)
c = d.host.map(new.load_shared_curves()); both = lambda tr, te: len(set(c[tr].dropna()) & set(c[te].dropna()))
check("no curve on both sides of the real split", both(ntr, nte) == 0 and c.notna().all()); check("   575bc89e had one (positive control)", both(otr, ote) == 1)

print(f"{sum(results)}/{len(results)} passed"); sys.exit(0 if all(results) else 1)
