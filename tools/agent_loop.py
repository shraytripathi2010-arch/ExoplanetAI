#!/usr/bin/env python3
"""The agent loop's state machine and prechecks (docs/agent_system/design.md §2). Interactive use for now (D3):
the session running a cycle calls these subcommands between the planner, worker and reviewer steps.

  status                       state, locks, power, disk, memory, queue counts
  precheck [--tls]             every precheck; exit 1 and print STOP reasons if one fails (--tls adds the TLS-only ones)
  snapshot                     record the protected-file snapshot (.agent/snapshot.json)
  check-snapshot               compare with the snapshot; exit 1 on any unexplained change
  start <id>                   create ../ExoplanetAI-<id> on task/<id> from main (one step at a time); phase WORKING
  set <id> <PHASE> [note]      PLANNED | WORKING | WAITING | REVIEW | NEEDS-FIX | DONE | BLOCKED | STOPPED
  lock <id> / unlock <id>      the machine-wide TLS lock (.agent/locks/tls.lock)
  wait <id> <pid> <log>        record a detached run; phase WAITING
  poll                         if WAITING and the PID has exited, phase WORKING again
  summary "<line>"             append one line to docs/daily_summary.md (and count the cycle)

State lives in the CONTROL ROOT (EXOPLANET_CONTROL_ROOT, else the main worktree): .agent/ and docs/. Protected
files are always checked in the MAIN worktree (the live checkout)."""
import datetime
import fcntl
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import approvals_queue as aq  # noqa: E402

DAILY_CYCLE_CAP = 6
DISK_HOUSEKEEP_GIB, DISK_STOP_GIB = 40, 30
SWAP_LIMIT_GIB = 2.0
RETRAIN_GUARD_MIN = 45
TLS_PATTERNS = r"transitleastsquares|compute_all_features|validate_v2|recurrence_gate|ff_rerun|p7_dev_proto|sweep_b|03_transit_search|06_download_unknown"
DATA_DIRS = ["data/known_lightcurves", "data/known_lightcurves_negative", "data/processed", "data/processed_negative",
             "data/unknown_lightcurves", "data/processed_unknown", "data/negbuild/raw", "data/negbuild/processed"]
PHASES = {"PLANNED", "WORKING", "WAITING", "REVIEW", "NEEDS-FIX", "DONE", "BLOCKED", "STOPPED"}


def run(*cmd, cwd=None):
    r = subprocess.run(list(cmd), capture_output=True, text=True, cwd=cwd, timeout=60)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def live_root():
    _, common, _ = run("git", "-C", HERE, "rev-parse", "--path-format=absolute", "--git-common-dir")
    return os.path.dirname(common)


CTRL = aq.control_root(HERE)
LIVE = live_root()
AG = os.path.join(CTRL, ".agent")
STATE = os.path.join(AG, "state.json")
LOCK = os.path.join(AG, "locks", "tls.lock")
SNAP = os.path.join(AG, "snapshot.json")
SUMMARY = os.path.join(CTRL, "docs", "daily_summary.md")


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M")


def load(path, default):
    try:
        return json.load(open(path))
    except Exception:
        return default


def save(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


def md5(path, nbytes=None):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        left = nbytes
        while True:
            chunk = fh.read(1 << 20 if left is None else min(1 << 20, left))
            if not chunk:
                break
            h.update(chunk)
            if left is not None:
                left -= len(chunk)
                if left <= 0:
                    break
    return h.hexdigest()


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


# ------------------------------------------------------------------ checks
def power():
    _, batt, _ = run("pmset", "-g", "batt")
    _, conf, _ = run("pmset", "-g")
    ac = "AC Power" in batt
    m = re.search(r"lowpowermode\s+(\d)", conf)
    return ac, (m is not None and m.group(1) == "1"), batt.splitlines()[-1].strip() if batt else ""


def swap_gib():
    _, out, _ = run("sysctl", "vm.swapusage")
    m = re.search(r"used = ([\d.]+)M", out)
    return float(m.group(1)) / 1024 if m else 0.0


def free_gib():
    return shutil.disk_usage(LIVE).free / 2 ** 30


def tls_processes():
    _, out, _ = run("pgrep", "-fl", TLS_PATTERNS)
    me = str(os.getpid())
    return [l for l in out.splitlines() if l and not l.startswith(me + " ") and "pgrep" not in l]


def lock_holder():
    h = load(LOCK, None)
    if h and not alive(h.get("pid", -1)):
        return dict(h, stale=True)
    return h


def retrain_due_minutes():
    db = os.path.join(LIVE, "web", "exoplanet_candidates.db")
    try:
        c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        last = c.execute("select last_retrain_tick_at from scheduler_config").fetchone()[0]
        c.close()
        t = datetime.datetime.strptime(last.replace(" UTC", ""), "%Y-%m-%d %H:%M:%S").replace(tzinfo=datetime.timezone.utc)
        due = t + datetime.timedelta(hours=24)
        return (due - datetime.datetime.now(datetime.timezone.utc)).total_seconds() / 60
    except Exception:
        return None


def cycles_today():
    if not os.path.exists(SUMMARY):
        return 0
    today = datetime.date.today().isoformat()
    return sum(1 for l in open(SUMMARY) if l.startswith(today) and "| STOP" not in l)


def snapshot():
    tcsv = os.path.join(LIVE, "data", "training_dataset", "training.csv")
    bm = os.path.join(LIVE, "models", "best_model.joblib")
    meta = os.path.join(LIVE, "models", "best_model_metadata.json")
    _, flags, _ = run("ls", "-lO", bm)
    return {"taken": now(), "best_model_md5": md5(bm), "metadata_md5": md5(meta), "best_model_uchg": "uchg" in flags,
            "training_size": os.path.getsize(tcsv), "training_md5": md5(tcsv),
            "data_counts": {d: (len(os.listdir(os.path.join(LIVE, d))) if os.path.isdir(os.path.join(LIVE, d)) else None) for d in DATA_DIRS}}


def check_snapshot():
    old = load(SNAP, None)
    if old is None:
        return ["no snapshot recorded yet (run: agent_loop.py snapshot)"]
    cur, bad = snapshot(), []
    for k in ("best_model_md5", "metadata_md5"):
        if cur[k] != old[k]:
            bad.append(f"{k} changed: {old[k]} -> {cur[k]}")
    if old.get("best_model_uchg") and not cur["best_model_uchg"]:
        bad.append("best_model.joblib lost its uchg flag")
    tcsv = os.path.join(LIVE, "data", "training_dataset", "training.csv")
    if cur["training_size"] < old["training_size"] or md5(tcsv, old["training_size"]) != old["training_md5"]:
        bad.append("training.csv changed other than by appending")
    for d, n in old["data_counts"].items():
        if n is not None and (cur["data_counts"].get(d) or 0) < n:
            bad.append(f"{d}: {n} -> {cur['data_counts'].get(d)} files")
    return bad


def prechecks(tls=False):
    stops, notes = [], []
    if os.path.exists(os.path.join(AG, "STOP")):
        stops.append("kill switch .agent/STOP exists")
    if cycles_today() >= DAILY_CYCLE_CAP:
        stops.append(f"daily cycle cap {DAILY_CYCLE_CAP} reached")
    usage = load(os.path.join(AG, "usage.json"), {})
    if usage.get("limit_hit_on") == datetime.date.today().isoformat():
        stops.append("a usage-limit error was recorded today")
    fg = free_gib()
    if fg < DISK_STOP_GIB:
        stops.append(f"disk {fg:.1f} GiB free < {DISK_STOP_GIB}")
    elif fg < DISK_HOUSEKEEP_GIB:
        notes.append(f"disk {fg:.1f} GiB free < {DISK_HOUSEKEEP_GIB}: run the housekeeper (proposals only)")
    bad = check_snapshot()
    if bad and not (len(bad) == 1 and bad[0].startswith("no snapshot")):
        stops.append("protected snapshot changed: " + "; ".join(bad))
    if tls:
        ac, lpm, line = power()
        if not ac:
            stops.append(f"on battery ({line}); TLS-heavy work needs AC")
        if lpm:
            stops.append("Low Power Mode is on (it doubles TLS run time)")
        sw = swap_gib()
        if sw > SWAP_LIMIT_GIB:
            notes.append(f"swap {sw:.1f} GiB in use: use at most 4 workers")
        h = lock_holder()
        if h and not h.get("stale"):
            stops.append(f"TLS lock held by task {h.get('task')} (pid {h.get('pid')})")
        procs = tls_processes()
        if procs and not (h and not h.get("stale")):
            stops.append(f"{len(procs)} TLS-like process(es) from another session: {procs[0][:80]}")
        due = retrain_due_minutes()
        if due is not None and -60 < due < RETRAIN_GUARD_MIN:
            stops.append(f"the service's retrain tick is due in {due:.0f} min")
    return stops, notes


# ------------------------------------------------------------------ commands
def cmd_status(_):
    st = load(STATE, {})
    ac, lpm, line = power()
    h = lock_holder()
    q = aq.entries(CTRL)
    print(f"control root: {CTRL}\nlive root:    {LIVE}")
    print(f"state: {json.dumps(st) if st else 'idle'}")
    print(f"power: {'AC' if ac else 'battery'}; low power mode {'ON' if lpm else 'off'}; {line}")
    print(f"disk free {free_gib():.1f} GiB; swap {swap_gib():.2f} GiB; TLS lock: {h or 'free'}; TLS-like processes: {len(tls_processes())}")
    due = retrain_due_minutes()
    print(f"service retrain tick due in: {'unknown' if due is None else f'{due / 60:.1f} h'}; cycles today {cycles_today()}/{DAILY_CYCLE_CAP}")
    print(f"approvals: {sum(e['status'] == 'PENDING' for e in q)} pending of {len(q)}")


def cmd_precheck(args):
    stops, notes = prechecks(tls="--tls" in args)
    for n in notes:
        print("NOTE:", n)
    for s in stops:
        print("STOP:", s)
    print("PRECHECK", "FAIL" if stops else "PASS")
    return 1 if stops else 0


def cmd_snapshot(_):
    s = snapshot(); save(SNAP, s); print(json.dumps(s, indent=1))


def cmd_check_snapshot(_):
    bad = check_snapshot()
    print("\n".join(bad) if bad else "snapshot unchanged (training.csv may have grown by appends)")
    return 1 if bad else 0


def cmd_start(args):
    tid = args[0]
    wt = os.path.join(os.path.dirname(LIVE), f"ExoplanetAI-{tid}")
    rc, _, err = run("git", "-C", LIVE, "worktree", "add", "-b", f"task/{tid}", wt, "main")
    if rc != 0:
        print("worktree add failed:", err); return 1
    rc, br, _ = run("git", "-C", wt, "symbolic-ref", "--short", "HEAD")
    if br != f"task/{tid}":
        print("worktree is not on the expected branch:", br); return 1
    st = load(STATE, {}); st.update(task=tid, phase="WORKING", worktree=wt, branch=f"task/{tid}", started=now(), fix_rounds=0)
    save(STATE, st); print(f"WORKING {tid} in {wt}")


def cmd_set(args):
    tid, phase, note = args[0], args[1], " ".join(args[2:])
    if phase not in PHASES:
        print("unknown phase", phase); return 1
    st = load(STATE, {})
    if st.get("task") not in (None, tid):
        print(f"state is for task {st.get('task')}, not {tid}"); return 1
    if phase == "NEEDS-FIX":
        st["fix_rounds"] = st.get("fix_rounds", 0) + 1
        if st["fix_rounds"] > 2:
            phase, note = "BLOCKED", f"third fix round: NEEDS-HUMAN ({note})"
    st.update(task=tid, phase=phase, note=note, updated=now())
    st.setdefault("history", []).append([now(), phase, note])
    if phase in ("DONE", "STOPPED"):
        st.pop("wait", None)
    save(STATE, st); print(phase, tid, note)


def cmd_lock(args):
    os.makedirs(os.path.dirname(LOCK), exist_ok=True)
    with open(LOCK + ".mutex", "w") as m:
        fcntl.flock(m, fcntl.LOCK_EX)
        h = lock_holder()
        if h and not h.get("stale"):
            print(f"TLS lock held by {h}"); return 1
        save(LOCK, {"task": args[0], "pid": os.getppid(), "since": now()})
    print("TLS lock taken by", args[0])


def cmd_unlock(args):
    h = load(LOCK, None)
    if h and h.get("task") != args[0] and not lock_holder().get("stale"):
        print(f"lock belongs to {h.get('task')}"); return 1
    if os.path.exists(LOCK):
        os.remove(LOCK)
    print("TLS lock released")


def cmd_wait(args):
    tid, pid, log = args[0], args[1], args[2]
    st = load(STATE, {}); st.update(task=tid, phase="WAITING", wait={"pid": int(pid), "log": log, "since": now()}); save(STATE, st)
    print(f"WAITING {tid} on pid {pid}")


def cmd_poll(_):
    st = load(STATE, {})
    if st.get("phase") != "WAITING":
        print("not waiting:", st.get("phase")); return 0
    if alive(st["wait"]["pid"]):
        print(f"still running: pid {st['wait']['pid']} ({st['wait']['log']})"); return 0
    st["phase"] = "WORKING"; st["resumed"] = now(); save(STATE, st)
    print(f"run finished; {st['task']} back to WORKING; log {st['wait']['log']}")


def cmd_summary(args):
    line = " ".join(args)
    os.makedirs(os.path.dirname(SUMMARY), exist_ok=True)
    new = not os.path.exists(SUMMARY)
    with open(SUMMARY, "a") as fh:
        if new:
            fh.write("# Daily summary\n\nOne line per cycle: date time | task | type | result | key number | next | waiting for you\n\n")
        fh.write(f"{now()} | {line}\n")
    print("summary +1")


CMDS = {"status": cmd_status, "precheck": cmd_precheck, "snapshot": cmd_snapshot, "check-snapshot": cmd_check_snapshot,
        "start": cmd_start, "set": cmd_set, "lock": cmd_lock, "unlock": cmd_unlock, "wait": cmd_wait, "poll": cmd_poll,
        "summary": cmd_summary}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in CMDS:
        print(__doc__); sys.exit(2)
    sys.exit(CMDS[sys.argv[1]](sys.argv[2:]) or 0)
