#!/usr/bin/env python3
"""The user's approval CLI for docs/approvals_pending.md. Run by YOU in your own terminal; agents may not run it
(guard rule guard-files). Nothing runs without an interactive "yes".

  python3 tools/approve.py                      list pending entries
  python3 tools/approve.py show <id>            show one entry
  python3 tools/approve.py <id>                 approve: run the queued command / action after confirmation
  python3 tools/approve.py reject <id> "why"    mark rejected
  python3 tools/approve.py lock-model           chflags uchg models/best_model.joblib (D1)
  python3 tools/approve.py unlock-model         chflags nouchg (logged; an approval step by itself)

Every decision is logged to audit/approvals_log.md (local, gitignored) and recorded in the queue entry.
Kinds: run (a shell command, executed as queued), promote-challenger (D1: back up production, unlock, install the
challenger after verifying its md5, relock), info (approve or reject only; nothing runs)."""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import approvals_queue as aq  # noqa: E402

LIVE = os.path.dirname(subprocess.run(["git", "-C", HERE, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                      capture_output=True, text=True).stdout.strip())
CTRL = aq.control_root(HERE)
MODEL = os.path.join(LIVE, "models", "best_model.joblib")
META = os.path.join(LIVE, "models", "best_model_metadata.json")
LOG = os.path.join(LIVE, "audit", "approvals_log.md")


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def log(line):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a") as fh:
        fh.write(f"- {datetime.datetime.now():%Y-%m-%d %H:%M:%S} {line}\n")


def confirm(prompt):
    if os.environ.get("EXOPLANET_AGENT") == "1" or not sys.stdin.isatty():
        sys.exit("approve.py needs an interactive terminal and a human (EXOPLANET_AGENT is set or stdin is not a TTY)")
    return input(f"{prompt} [type yes]: ").strip() == "yes"


def find(qid):
    for e in aq.entries(CTRL):
        if e["id"] == qid:
            return e
    sys.exit(f"{qid} not found in {aq.queue_path(CTRL)}")


def show(e):
    print(f"{e['id']}  {e['time']}  [{e['status']}]  rule: {e['rule']}")
    for k in ("requested_by", "cwd", "action", "kind", "command"):
        if e.get(k):
            print(f"  {k}: {e[k]}")
    for d in e["detail"]:
        print(f"  detail: {d}")


def time_guard():
    import sqlite3
    c = sqlite3.connect(f"file:{os.path.join(LIVE, 'web', 'exoplanet_candidates.db')}?mode=ro", uri=True)
    last = c.execute("select last_retrain_tick_at from scheduler_config").fetchone()[0]
    t = datetime.datetime.strptime(last.replace(" UTC", ""), "%Y-%m-%d %H:%M:%S").replace(tzinfo=datetime.timezone.utc)
    mins = ((t + datetime.timedelta(hours=24)) - datetime.datetime.now(datetime.timezone.utc)).total_seconds() / 60
    print(f"time guard: the service's next retrain tick is due in {mins:.0f} min (last {last})")
    return mins


def chflags(flag):
    r = subprocess.run(["chflags", flag, MODEL], capture_output=True, text=True)
    out = subprocess.run(["ls", "-lO", MODEL], capture_output=True, text=True).stdout.strip()
    print(out)
    return r.returncode == 0


def promote(e):
    d = next((x.split(": ", 1)[1] for x in e["detail"] if x.startswith("challenger_dir: ")), None)
    want = next((x.split(": ", 1)[1] for x in e["detail"] if x.startswith("model_md5: ")), None)
    model_new = os.path.join(d, "model.joblib"); meta_new = os.path.join(d, "metadata.json")
    if md5(model_new) != want:
        sys.exit(f"challenger md5 {md5(model_new)} != queued {want}; refusing")
    print(f"production {md5(MODEL)} -> challenger {want}")
    if not confirm("Promote this challenger to production"):
        return False
    bdir = os.path.join(LIVE, "models", "backups", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(bdir)
    shutil.copy2(MODEL, bdir); shutil.copy2(META, bdir)
    log(f"{e['id']} backup of production to {bdir} (md5 {md5(MODEL)})")
    if not chflags("nouchg"):
        sys.exit("could not unlock the model")
    shutil.copy2(model_new, MODEL); shutil.copy2(meta_new, META)
    ok = md5(MODEL) == want
    chflags("uchg")
    log(f"{e['id']} promoted challenger {d} md5 {want}; installed md5 ok={ok}; relocked")
    print("Restart the service separately (it is its own approval) so the app loads the new model.")
    return ok


def main(a):
    if not a:
        for e in aq.entries(CTRL):
            if e["status"] == "PENDING":
                print(f"{e['id']}  {e['time']}  {e['rule']:18s} {e.get('action', '')[:90]}")
        return
    if a[0] in ("lock-model", "unlock-model"):
        flag = "uchg" if a[0] == "lock-model" else "nouchg"
        if confirm(f"chflags {flag} {MODEL}"):
            ok = chflags(flag); log(f"{a[0]} ok={ok} md5 {md5(MODEL)}")
        return
    if a[0] == "show":
        show(find(a[1])); return
    if a[0] == "reject":
        e = find(a[1]); aq.set_status(e["id"], "REJECTED", " ".join(a[2:]) or "rejected", CTRL); log(f"{e['id']} REJECTED {' '.join(a[2:])}")
        print("rejected"); return
    e = find(a[0]); show(e)
    if e["status"] != "PENDING":
        sys.exit(f"{e['id']} is {e['status']}, not PENDING")
    if e["rule"] == "restart" and time_guard() < 45:
        sys.exit("time guard: retrain due within 45 min; try later")
    if e.get("kind") == "promote-challenger":
        ok = promote(e)
    elif e.get("kind") == "run" and e.get("command"):
        if not confirm(f"Run exactly this in {e.get('cwd')}:\n  {e['command']}\n"):
            print("not run"); return
        r = subprocess.run(e["command"], shell=True, cwd=e.get("cwd") or LIVE)
        ok = r.returncode == 0
        log(f"{e['id']} ran `{e['command']}` in {e.get('cwd')} -> exit {r.returncode}")
    else:
        ok = confirm("Mark approved (nothing is run)")
        log(f"{e['id']} approved (info)")
    aq.set_status(e["id"], "DONE" if ok else "FAILED", "approved by user via tools/approve.py", CTRL)
    print("DONE" if ok else "FAILED")


if __name__ == "__main__":
    main(sys.argv[1:])
