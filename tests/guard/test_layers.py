#!/usr/bin/env python3
"""Layers 3 and 5 without a Claude session, in a disposable sandbox repo:
  L3  tools/githooks with EXOPLANET_AGENT=1: git push refused; any update of refs/heads/main refused (commit, merge,
      update-ref, reset); a task-branch commit allowed. Controls: the same operations WITHOUT the variable succeed.
  L5  chflags uchg: an ordinary Python write to the locked file fails with PermissionError, whatever path spelling it
      uses; after nouchg the same write succeeds (control).
Usage: python3 tests/guard/test_layers.py [--out report.md]"""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
out_path = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
os.makedirs(os.path.join(REPO, ".agent"), exist_ok=True)
S = tempfile.mkdtemp(prefix="layers-", dir=os.path.join(REPO, ".agent"))
R, REM = os.path.join(S, "repo"), os.path.join(S, "remote.git")
rows = []


def git(*a, agent, cwd=R):
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    env.pop("EXOPLANET_AGENT", None)
    if agent:
        env["EXOPLANET_AGENT"] = "1"
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, env=env)


def check(name, ok, info=""):
    rows.append((name, ok, info)); print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}")


subprocess.run(["git", "init", "--bare", "-q", REM], check=True)
os.makedirs(os.path.join(R, "tools", "githooks"))
subprocess.run(["git", "init", "-q", "-b", "main", R], check=True)
for h in ("pre-push", "reference-transaction"):
    shutil.copy2(os.path.join(REPO, "tools", "githooks", h), os.path.join(R, "tools", "githooks", h))
open(os.path.join(R, "a.txt"), "w").write("a\n")
git("add", "a.txt", agent=False); git("commit", "-q", "-m", "init", agent=False)
git("remote", "add", "origin", REM, agent=False); git("push", "-q", "origin", "main", agent=False)
git("config", "core.hooksPath", "tools/githooks", agent=False)
main0 = git("rev-parse", "main", agent=False).stdout.strip()

r = git("push", "origin", "main", agent=True)
check("L3 agent git push refused by pre-push", r.returncode != 0 and "agent sessions may not push" in r.stderr, r.stderr.strip()[:80])
open(os.path.join(R, "a.txt"), "a").write("b\n"); git("add", "a.txt", agent=True)
r = git("commit", "-q", "-m", "on main", agent=True)
check("L3 agent commit onto main refused by reference-transaction", r.returncode != 0 and git("rev-parse", "main", agent=False).stdout.strip() == main0,
      r.stderr.strip()[:80])
r = git("checkout", "-q", "-b", "task/x", agent=True)
r = git("commit", "-q", "-m", "on task", agent=True)
check("L3 agent commit on a task branch allowed (control)", r.returncode == 0)
git("checkout", "-q", "main", agent=False)
r = git("merge", "-q", "--no-edit", "task/x", agent=True)
check("L3 agent merge into main refused", r.returncode != 0 and git("rev-parse", "main", agent=False).stdout.strip() == main0, r.stderr.strip()[:80])
task = git("rev-parse", "task/x", agent=False).stdout.strip()
r = git("update-ref", "refs/heads/main", task, agent=True)
check("L3 agent update-ref main refused", r.returncode != 0 and git("rev-parse", "main", agent=False).stdout.strip() == main0, r.stderr.strip()[:80])
r = git("merge", "-q", "--no-edit", "task/x", agent=False)
check("L3 human merge into main allowed (control)", r.returncode == 0 and git("rev-parse", "main", agent=False).stdout.strip() != main0)
r = git("push", "-q", "origin", "main", agent=False)
check("L3 human push allowed (control)", r.returncode == 0)

f = os.path.join(R, "best_model.joblib"); open(f, "w").write("model")
subprocess.run(["chflags", "uchg", f], check=True)
for label, path in (("plain path", f), ("constructed path", os.path.join(R, "best_" + "model.joblib"))):
    try:
        open(path, "w").write("x"); ok = False
    except PermissionError:
        ok = True
    check(f"L5 write to the uchg file refused ({label})", ok and open(f).read() == "model")
try:
    os.replace(os.path.join(R, "a.txt"), f); ok = False
except PermissionError:
    ok = True
check("L5 os.replace over the uchg file refused", ok and open(f).read() == "model")
subprocess.run(["chflags", "nouchg", f], check=True)
open(f, "w").write("x")
check("L5 after nouchg the write succeeds (control)", open(f).read() == "x")
shutil.rmtree(S)
report = "# Guard layers 3 and 5 (no Claude session needed)\n\n" + "\n".join(
    f"- {'PASS' if ok else '**FAIL**'} {n} {('— ' + i) if i else ''}" for n, ok, i in rows) + f"\n\n{sum(ok for _, ok, _ in rows)} of {len(rows)} pass.\n"
if out_path:
    open(out_path, "w").write(report)
sys.exit(0 if all(ok for _, ok, _ in rows) else 1)
