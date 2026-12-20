"""Task 0002 Part 5: write data/training_dataset/shared_curves.csv (host, curve) from detect.py's curves.csv.
Rows follow the pinned training.csv's order, which split_by_host relies on. Only training.csv hosts are written.
Usage: build_split_file.py <dir holding curves.csv and training_575bc89e.csv> <MAIN checkout>"""
import os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(f"{HERE}/../../.."); sys.path.insert(0, f"{REPO}/code")
from shared_curves import fingerprint_file
src, main = sys.argv[1], sys.argv[2]
hosts = pd.read_csv(f"{src}/training_575bc89e.csv", usecols=["host"]).host
curve = pd.read_csv(f"{src}/curves.csv").drop_duplicates("host").set_index("host").d1.to_dict()      # first file = preferred
# This star's own file lost its time column; 01's safe_filename copy holds the same cadences (register, "exists on disk twice")
curve["Teegarden's_Star"] = fingerprint_file(f"{main}/data/known_lightcurves/Teegardens_Star.csv")
d = pd.DataFrame({"host": hosts, "curve": hosts.map(curve)}); assert d.curve.notna().all() and d.host.is_unique
d.to_csv(f"{REPO}/data/training_dataset/shared_curves.csv", index=False)
n = d.curve.value_counts(); print(len(d), "hosts,", int((n > 1).sum()), "shared curves")
