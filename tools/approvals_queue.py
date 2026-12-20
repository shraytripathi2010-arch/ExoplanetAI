"""The approvals queue: docs/approvals_pending.md in the CONTROL ROOT (see control_root()).

Written only by code: the guard hook (.claude/hooks/guard.py), the service's alert-only promotion
(web/retrain_pipeline.py) and tools/approve.py. Agents may not edit it (guard rule "guard-files"). The file is
local and gitignored: entries carry local paths and change all the time, and the repo is public.

Entry format (parsed back by tools/approve.py):

    ### A-0007  2026-11-30 14:05 UTC  [PENDING]  rule: merge-into-main
    - requested by: <session or service>
    - cwd: <dir>
    - action: <one line>
    - kind: run | promote-challenger | info
    - command: `<exact command, single line>`          (kind run only)
    - detail: <free text, one line each>
"""
import datetime
import fcntl
import os
import re
import subprocess

QUEUE_REL = os.path.join("docs", "approvals_pending.md")
HEADER = ("# Approvals pending\n\n"
          "Written by the guard hook, the service and tools/approve.py; never edited by agents.\n"
          "Approve or reject with: `python3 tools/approve.py <id>` (you run it, not an agent).\n\n")
_ID = re.compile(r"^### (A-\d{4})\b", re.M)


def control_root(start=None):
    """Where the queue, backlog, daily summary and .agent/ state live.
    EXOPLANET_CONTROL_ROOT if set, else the MAIN worktree of the repository containing `start` (or the cwd),
    so every worktree of the project shares one queue."""
    env = os.environ.get("EXOPLANET_CONTROL_ROOT")
    if env:
        return os.path.abspath(env)
    here = os.path.abspath(start or os.getcwd())
    try:
        common = subprocess.run(["git", "-C", here, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
        if common:
            return os.path.dirname(common)
    except Exception:
        pass
    return here


def queue_path(root=None):
    return os.path.join(root or control_root(), QUEUE_REL)


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def append(rule, action, requested_by, cwd="", kind="info", command=None, details=(), root=None):
    """Append one PENDING entry under an exclusive lock; returns its id (A-0001, ...)."""
    path = queue_path(root)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.seek(0)
        text = fh.read()
        if not text:
            fh.write(HEADER)
        ids = [int(m[2:]) for m in _ID.findall(text)]
        qid = f"A-{(max(ids) + 1 if ids else 1):04d}"
        one = lambda s: " ".join(str(s).split())
        lines = [f"\n### {qid}  {now()}  [PENDING]  rule: {rule}",
                 f"- requested by: {one(requested_by)}", f"- cwd: {one(cwd)}", f"- action: {one(action)}", f"- kind: {kind}"]
        if command is not None:
            lines.append(f"- command: `{one(command)}`")
        lines += [f"- detail: {one(d)}" for d in details]
        fh.write("\n".join(lines) + "\n")
        fh.flush()
        fcntl.flock(fh, fcntl.LOCK_UN)
    return qid


def entries(root=None):
    """Parse the queue into a list of dicts (id, status, rule, fields...)."""
    path = queue_path(root)
    if not os.path.exists(path):
        return []
    out, cur = [], None
    for line in open(path):
        m = re.match(r"^### (A-\d{4})\s+(.*?)\s+\[(\w+)\]\s+rule: (.*)$", line.rstrip("\n"))
        if m:
            cur = dict(id=m.group(1), time=m.group(2), status=m.group(3), rule=m.group(4), detail=[])
            out.append(cur)
            continue
        if cur is not None and line.startswith("- "):
            k, _, v = line[2:].rstrip("\n").partition(": ")
            if k == "detail":
                cur["detail"].append(v)
            else:
                cur[k.replace(" ", "_")] = v.strip("`") if k == "command" else v
    return out


def set_status(qid, status, note, root=None):
    """Rewrite one entry's [STATUS] and add a note line. Used only by tools/approve.py."""
    path = queue_path(root)
    with open(path, "r+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        text = fh.read()
        pat = re.compile(rf"^(### {qid}\s+.*?)\[\w+\](\s+rule: .*)$", re.M)
        if not pat.search(text):
            raise KeyError(qid)
        text = pat.sub(lambda m: f"{m.group(1)}[{status}]{m.group(2)}", text, count=1)
        # the note goes after the entry's last line
        blocks = re.split(r"(?=^### A-\d{4})", text, flags=re.M)
        blocks = [b.rstrip("\n") + f"\n- {status.lower()}: {now()} {' '.join(note.split())}\n\n" if b.startswith(f"### {qid}") else b
                  for b in blocks]
        fh.seek(0); fh.truncate(); fh.write("".join(blocks))
        fcntl.flock(fh, fcntl.LOCK_UN)
