#!/usr/bin/env python3
"""D1 test: the retrain tick is alert-only. Run against SCRATCH COPIES only; the live checkout is read, never written.

Cases:
  A  a challenger that clears the bar (bootstrap CI forced above zero) -> saved to models/challengers/<ts>/, queued as
     promote-challenger with the right md5; scratch production unchanged; DB attempt logged promoted=0 with an
     [ALERT-ONLY ...] reason; model_versions row is_live=0
  B  a challenger that does not clear the bar -> no challenger, no queue entry
  C  positive control: the PRE-D1 code (main's retrain_pipeline.py) under the same forced CI DOES replace scratch
     production; this proves the md5 check in A would catch a promotion
  D  lock: with chflags uchg on the scratch production copy, A's path still works (it never writes production) and
     the pre-D1 code fails with a permission error instead of promoting
Finally the live files' md5s, sizes and mtimes are compared with their values before the test.
Usage: python3 tests/test_retrain_alert_only.py   (prints PASS/FAIL per check; exit 1 on any FAIL)"""
import hashlib
import importlib.util
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
LIVE = os.path.dirname(subprocess.run(["git", "-C", REPO, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                      capture_output=True, text=True).stdout.strip())
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
results = []
def check(name, ok, info=""):
    results.append(ok); print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}", flush=True)

live = {k: os.path.join(LIVE, *v) for k, v in {"csv": ("data", "training_dataset", "training.csv"), "model": ("models", "best_model.joblib"),
                                                "meta": ("models", "best_model_metadata.json"), "db": ("web", "exoplanet_candidates.db")}.items()}
before = {k: (md5(p) if k != "db" else None, os.path.getsize(p), os.path.getmtime(p)) for k, p in live.items()}

S = tempfile.mkdtemp(prefix="claude-d1-test-", dir=os.environ.get("D1_SCRATCH", None))
os.makedirs(os.path.join(S, "models"), exist_ok=True); os.makedirs(os.path.join(S, "docs"), exist_ok=True)
shutil.copy2(live["csv"], os.path.join(S, "training.csv"))
shutil.copy2(live["model"], os.path.join(S, "models", "best_model.joblib"))
shutil.copy2(live["meta"], os.path.join(S, "models", "best_model_metadata.json"))
src = sqlite3.connect(f"file:{live['db']}?mode=ro", uri=True); dst = sqlite3.connect(os.path.join(S, "scratch.db"))
src.backup(dst); src.close(); dst.close()
os.environ["EXOPLANET_CONTROL_ROOT"] = S
print(f"scratch: {S}")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def patch(rp, ci):
    rp.TRAINING_CSV = os.path.join(S, "training.csv")
    rp.MODELS_DIR = os.path.join(S, "models")
    rp.MODEL_VERSIONS_DIR = os.path.join(S, "models", "versions"); os.makedirs(rp.MODEL_VERSIONS_DIR, exist_ok=True)
    rp.PRODUCTION_MODEL_PATH = os.path.join(S, "models", "best_model.joblib")
    rp.PRODUCTION_METADATA_PATH = os.path.join(S, "models", "best_model_metadata.json")
    if hasattr(rp, "CHALLENGERS_DIR"):
        rp.CHALLENGERS_DIR = os.path.join(S, "models", "challengers")
    rp.db.DB_PATH = os.path.join(S, "scratch.db")
    rp.db.count_processed_watch_labels_since = lambda since: 999
    rp._paired_bootstrap_auc_diff = lambda *a, **k: ci


sys.path.insert(0, os.path.join(REPO, "web")); sys.path.insert(0, os.path.join(REPO, "code"))
rp = load(os.path.join(REPO, "web", "retrain_pipeline.py"), "rp_d1")
assert rp.db.__file__.startswith(os.path.join(REPO, "web")), rp.db.__file__
prod = os.path.join(S, "models", "best_model.joblib"); prod0 = md5(prod); meta0 = md5(os.path.join(S, "models", "best_model_metadata.json"))
q = os.path.join(S, "docs", "approvals_pending.md")
sys.path.insert(0, os.path.join(REPO, "tools")); import approvals_queue as aq

# ---- A
patch(rp, (0.02, 0.005, 0.035))
out = rp.maybe_trigger_retrain(threshold=1)
ch = (out or {}).get("challenger") or {}
check("A returns promoted=False, cleared_bar=True", out and out["promoted"] is False and out["cleared_bar"] is True)
check("A challenger files saved", all(os.path.exists(os.path.join(ch.get("dir", "/nonexistent"), f)) for f in ("model.joblib", "metadata.json", "evaluation.json")), ch.get("dir", ""))
E = aq.entries(S)
check("A one queue entry, kind promote-challenger, md5 matches",
      len(E) == 1 and E[0].get("kind") == "promote-challenger" and any(d == f"model_md5: {md5(os.path.join(ch['dir'], 'model.joblib'))}" for d in E[0]["detail"]),
      E[0]["id"] if E else "")
check("A scratch production model and metadata unchanged", md5(prod) == prod0 and md5(os.path.join(S, "models", "best_model_metadata.json")) == meta0)
c = sqlite3.connect(os.path.join(S, "scratch.db"))
att = c.execute("select promoted, reasoning from retrain_attempts order by attempt_id desc limit 1").fetchone()
mv = c.execute("select is_live, model_path from model_versions order by version_id desc limit 1").fetchone()
live_rows = c.execute("select count(*) from model_versions where is_live = 1").fetchone()[0]
c.close()
check("A DB attempt promoted=0 with [ALERT-ONLY reason, no 'Promoted:' wording", att is not None and att[0] == 0 and att[1].startswith("[ALERT-ONLY") and "Promoted:" not in att[1], (att[1][:80] if att else ""))
check("A model_versions row is_live=0 and points at the challenger; live row count unchanged", mv is not None and mv[0] == 0 and "challengers" in mv[1], f"live rows {live_rows}")

# ---- B
n_ch = len(os.listdir(os.path.join(S, "models", "challengers")))
patch(rp, (0.0, -0.01, 0.01))
out = rp.maybe_trigger_retrain(threshold=1)
check("B not cleared: no new challenger, no new queue entry", out and out["cleared_bar"] is False and
      len(os.listdir(os.path.join(S, "models", "challengers"))) == n_ch and len(aq.entries(S)) == 1)

# ---- C positive control: the pre-D1 code promotes
old = load(os.path.join(LIVE, "web", "retrain_pipeline.py"), "rp_pre_d1")
patch(old, (0.02, 0.005, 0.035))
assert old.db.DB_PATH == os.path.join(S, "scratch.db")
old.maybe_trigger_retrain(threshold=1)
check("C positive control: the pre-D1 code replaces scratch production (the md5 check can see a promotion)", md5(prod) != prod0)
shutil.copy2(live["model"], prod); shutil.copy2(live["meta"], os.path.join(S, "models", "best_model_metadata.json"))

# ---- D lock
subprocess.run(["chflags", "uchg", prod], check=True)
patch(rp, (0.02, 0.005, 0.035))
out = rp.maybe_trigger_retrain(threshold=1)
check("D locked: alert-only path still saves and queues", out and out["cleared_bar"] and len(aq.entries(S)) == 2 and md5(prod) == prod0)
patch(old, (0.02, 0.005, 0.035))
try:
    old.maybe_trigger_retrain(threshold=1); blocked = False
except PermissionError:
    blocked = True
check("D locked: the pre-D1 code fails with PermissionError instead of promoting", blocked and md5(prod) == prod0)
subprocess.run(["chflags", "nouchg", prod], check=True)

# ---- live untouched
after = {k: (md5(p) if k != "db" else None, os.path.getsize(p), os.path.getmtime(p)) for k, p in live.items()}
for k in ("csv", "model", "meta"):
    check(f"live {k} unchanged (md5, size, mtime)", after[k] == before[k])
check("live DB not written by the test (size; mtime may move only if the service wrote it)", after["db"][1] >= before["db"][1],
      f"mtime {'unchanged' if after['db'][2] == before['db'][2] else 'changed (service activity; the test opened it read-only)'}")
print(f"\n{sum(results)}/{len(results)} checks passed; scratch kept at {S}")
sys.exit(0 if all(results) else 1)
