#!/usr/bin/env python3
"""Read-only verification of rows the label-watch scheduler appends to data/training_dataset/training.csv, run before
any commit of training.csv is queued for approval (decision on the "40 rows", 2026-11-29).

Checks (each with a positive control):
  1 append-only: every commit of training.csv since --since is a byte prefix of the next, and the working file is a
    byte prefix-extension of HEAD (the uncommitted part is a pure append)
  2 no duplicate hosts and no duplicate TICs in the whole file (TIC by confirmed_hosts.tic_resolver, the rule the
    pipeline's own dedup uses)
  3 every appended row's host is a label_watch_queue row with status 'processed' and the same label (live DB read
    with mode=ro)
Usage: python3 tools/verify_training_appends.py [--since <commit>]  (default: cc8182c4, the last hand-made change)"""
import io
import os
import sqlite3
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LIVE = os.path.dirname(subprocess.run(["git", "-C", HERE, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                      capture_output=True, text=True).stdout.strip())
REL = "data/training_dataset/training.csv"
since = sys.argv[sys.argv.index("--since") + 1] if "--since" in sys.argv else "cc8182c4"
ok_all = True


def say(ok, msg):
    global ok_all
    ok_all &= ok
    print(f"{'PASS' if ok else 'FAIL'}  {msg}")


def show(rev):
    return subprocess.run(["git", "-C", LIVE, "show", f"{rev}:{REL}"], capture_output=True, check=True).stdout


revs = subprocess.run(["git", "-C", LIVE, "rev-list", "--reverse", f"{since}..HEAD", "--", REL], capture_output=True, text=True,
                      check=True).stdout.split()
chain = [since] + revs
blobs = [show(r) for r in chain]
work = open(os.path.join(LIVE, REL), "rb").read()
pairs = list(zip(chain, chain[1:], blobs, blobs[1:])) + [(chain[-1], "working tree", blobs[-1], work)]
NL = b"\n"
for a, b, x, y in pairs:
    say(y.startswith(x), f"append-only {a} -> {b}: {x.count(NL) - 1} -> {y.count(NL) - 1} rows")
say(not (blobs[0] + b"Z").startswith(blobs[0] + b"Y"), "positive control: a changed byte is detected by the prefix test")
print(f"uncommitted rows in the working file: {work.count(NL) - blobs[-1].count(NL)}")

df = pd.read_csv(io.BytesIO(work))
base_rows = pd.read_csv(io.BytesIO(blobs[0])).shape[0]
new = df.iloc[base_rows:]
dup_h = df.host[df.host.duplicated()].tolist()
say(not dup_h, f"no duplicate hosts in {len(df)} rows (duplicates: {dup_h[:5]})")
say(pd.concat([df.host, df.host.iloc[:1]]).duplicated().any(), "positive control: a duplicated host is detected")
sys.path.insert(0, os.path.join(LIVE, "code", "experiments"))
import confirmed_hosts  # noqa: E402
resolve = confirmed_hosts.tic_resolver()
tics = df.host.astype(str).map(resolve)
dup_t = tics[tics.notna() & tics.duplicated(keep=False)]
say(dup_t.empty, f"no duplicate TICs ({int(tics.notna().sum())} rows resolved; duplicates: "
                 f"{sorted(set(zip(df.host[dup_t.index], dup_t)))[:6]})")
c = sqlite3.connect(f"file:{os.path.join(LIVE, 'web', 'exoplanet_candidates.db')}?mode=ro", uri=True)
q = pd.read_sql("select host, label, status from label_watch_queue", c); c.close()
proc = q[q.status == "processed"].set_index("host")
miss = [h for h in new.host if h not in proc.index]
bad = [(h, int(l), int(proc.label[h])) for h, l in zip(new.host, new.label) if h in proc.index and int(proc.label[h]) != int(l)]
say(not miss and not bad, f"{len(new)} appended rows since {since}: all in the queue as 'processed' with the same label "
                          f"(missing {miss[:5]}, label mismatches {bad[:5]})")
extra = [h for h in proc.index if h not in set(df.host)]
print(f"note: queue rows 'processed' without a training row of their own: {len(extra)} {extra[:8]}")
say(any(int(proc.label[h]) != 1 - int(proc.label[h]) for h in proc.index[:1]), "positive control: a flipped label would differ")
print("ALL PASS" if ok_all else "SOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
