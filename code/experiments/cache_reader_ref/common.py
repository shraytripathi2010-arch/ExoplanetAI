"""Shared code for task 0001-cache-reader-ref (backlog B04): a new reference for P.7's cache-reader unit test.

Read-only on ROOT (the main checkout, passed as --root) and on CACHE (found with os.path.expanduser). Outputs go only to
this worktree's data/0001-cache-reader-ref/. No network: guard_network() is called before lightkurve is imported.
Pre-registered in docs/cache_reader_ref_prereg.md."""
import fnmatch, glob, gzip, hashlib, os, re, socket, subprocess
import numpy as np, pandas as pd

CACHE = os.path.expanduser("~/.cache/lightkurve/mastDownload/TESS")
HERE = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))  # code/experiments/cache_reader_ref -> repo root
OUT = os.path.join(WORKTREE, "data", "0001-cache-reader-ref")
MAX_SPAN_D = 30.0  # P.5's single-sector rule: CSV span t1 - t0 under 30 d

INPUTS = {  # name -> path relative to ROOT; md5s are recorded by every script
    "test_v22.py": "data/cleaning_v2_validation/code/test_v22.py",
    "test_v22.txt": "data/cleaning_v2_validation/results/test_v22.txt",
    "diskplan.py": "data/cleaning_v2_validation/code/diskplan.py",
    "diskplan_fits.csv": "data/cleaning_v2_validation/results/diskplan_fits.csv",
    "csv_inventory.csv": "data/cleaning_v2_validation/p5/csv_inventory.csv",
    "lightkurve_delete_list.csv": "audit/lightkurve_delete_list.csv",
    "lightkurve_deletion_log.csv": "audit/lightkurve_deletion_log.csv",
    "lightkurve_header_extract.csv": "audit/lightkurve_header_extract.csv",
    "split.csv": "data/cleaning_v2_validation/split/split.csv",
}
# diskplan.py's RAWDIRS, verbatim
RAWDIRS = ["data/known_lightcurves", "data/known_lightcurves_negative", "data/unknown_lightcurves", "data/unknown_lightcurves_widesector", "data/retrain_pipeline/raw",
           "data/negbuild/raw", "data/negpilot/raw", "data/negpilot/v2/raw", "data/raw_8sector", "code/kepler_pilot/raw", "code/k2_pilot/raw"]
# diskplan.py's host -> TIC map files (in ROOT/code/experiments), verbatim
MAP_FILES = [("dv_star_availability.csv", "tic"), ("exofop_imaging_star.csv", "tic"), ("positive_class_tic_ids.csv", "tic_id"), ("binary_composite_raw.csv", "tic"),
             ("training_centroid_results_multisector.csv", "tic_id"), ("stellar_density_raw.csv", "tic_id")]
FITS_RE = re.compile(r"^tess\d+-s(\d+)-(\d+)-\d+-(s|a_fast)[_-](lc|tp)\.fits$")


# ------------------------------------------------------------------ guards
class NetworkDisabled(RuntimeError):
    pass


def guard_network():
    """Block every socket connection and astropy download in this process."""
    def _blocked(*a, **k):
        raise NetworkDisabled("network is disabled in task 0001-cache-reader-ref")
    socket.socket.connect = _blocked
    socket.socket.connect_ex = _blocked
    socket.create_connection = _blocked
    socket.getaddrinfo = _blocked
    from astropy.utils import iers
    from astropy.utils.data import conf as data_conf
    iers.conf.auto_download = False
    data_conf.allow_internet = False


def out_path(root, name):
    """A path inside OUT; refuses anything outside OUT or inside ROOT."""
    p = os.path.realpath(os.path.join(OUT, name)); o = os.path.realpath(OUT); r = os.path.realpath(root)
    if not p.startswith(o + os.sep):
        raise RuntimeError(f"refusing to write outside the task's output folder: {name}")
    if p == r or p.startswith(r + os.sep):
        raise RuntimeError(f"refusing to write inside ROOT: {name}")
    return p


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def input_md5s(root):
    return {k: md5(os.path.join(root, v)) for k, v in INPUTS.items()}


def rel_to_root(p, root):
    """A ROOT-relative path for an absolute path recorded in an input file (never written out absolute)."""
    r = root.rstrip("/") + "/"
    if p.startswith(r):
        return p[len(r):]
    m = re.search(r"/((?:data|code)/.*)$", p)
    if not m:
        raise ValueError("cannot make a ROOT-relative path")
    return m.group(1)


# ------------------------------------------------------------------ cache
def parse_fits_name(name):
    """(tic, sector, kind) from a SPOC file name; kind is 2min (_lc), 20s (fast-lc), tp (target pixels) or other."""
    m = FITS_RE.match(name)
    if not m:
        return None, None, "other"
    kind = "tp" if m.group(4) == "tp" else ("20s" if m.group(3) == "a_fast" else "2min")
    return int(m.group(2)), int(m.group(1)), kind


def cache_listing():
    """Every entry named *.fits under CACHE (files and, like find, directories), by name only; no file is opened."""
    rows = []
    for dp, dns, fns in os.walk(CACHE):
        for n in fns + dns:
            if fnmatch.fnmatchcase(n, "*.fits"):
                p = os.path.join(dp, n); tic, sector, kind = parse_fits_name(n)
                rows.append(dict(fits=n, path=p, tic=tic, sector=sector, kind=kind, is_file=os.path.isfile(p),
                                 bytes=os.path.getsize(p) if os.path.isfile(p) else 0))
    return pd.DataFrame(rows, columns=["fits", "path", "tic", "sector", "kind", "is_file", "bytes"])


def find_count():
    """`find <CACHE> -name '*.fits' | wc -l`, run in bash with pipefail."""
    r = subprocess.run(["bash", "-c", 'set -o pipefail; find "$1" -name "*.fits" | wc -l', "_", CACHE], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"find failed: {r.stderr.strip()}")
    return int(r.stdout.strip())


def glob_lookup(fits_name):
    """P.5's own lookup (test_v22.py line 103): glob CACHE/*/<name>."""
    return glob.glob(f"{CACHE}/*/{fits_name}")


# ------------------------------------------------------------------ raw CSVs
def _first_times(fh, ti):
    first = []
    for _ in range(60):
        l = fh.readline()
        if not l:
            break
        v = l.split(",")[ti]
        if v:
            first.append(float(v))
    return first


def csv_cadence(path):
    """diskplan.py's cadence: median spacing, in minutes, of the first <= 60 non-empty time values."""
    try:
        with (gzip.open(path, "rt") if path.endswith(".gz") else open(path, "rt")) as fh:
            head = fh.readline().strip().split(",")
            if "time" not in head:
                return np.nan
            first = _first_times(fh, head.index("time"))
        return float(np.median(np.diff(first)) * 1440) if len(first) > 5 else np.nan
    except Exception:
        return np.nan


def csv_span(path):
    """diskplan.py's span: (first time of the first <= 60 data lines, time of the last line, cadence in minutes)."""
    try:
        with (gzip.open(path, "rt") if path.endswith(".gz") else open(path, "rt")) as fh:
            head = fh.readline().strip().split(",")
            if "time" not in head:
                return np.nan, np.nan, np.nan
            ti = head.index("time"); first = _first_times(fh, ti)
            if path.endswith(".gz"):
                last = None
                for l in fh:
                    last = l
        if not path.endswith(".gz"):
            with open(path, "rb") as fb:
                fb.seek(0, 2); end = fb.tell(); fb.seek(max(0, end - 4000)); last = fb.read().decode().strip().split("\n")[-1]
        tl = float(last.split(",")[ti]) if last and last.split(",")[ti] else np.nan
        cad = float(np.median(np.diff(first)) * 1440) if len(first) > 5 else np.nan
        return (first[0] if first else np.nan), tl, cad
    except Exception:
        return np.nan, np.nan, np.nan


def cadence_kind(cad):
    """diskplan.py's classes: 20s below 0.5 min, 2min below 2.5 min, else other (NaN -> other)."""
    return "20s" if cad < 0.5 else ("2min" if cad < 2.5 else "other")


def host_tic_map(root):
    """diskplan.py's host -> TIC map, built the same way from the same files in ROOT/code/experiments."""
    exp = os.path.join(root, "code", "experiments"); maps = []; used = {}
    for f, t in MAP_FILES:
        p = os.path.join(exp, f)
        if os.path.exists(p):
            maps.append(pd.read_csv(p, usecols=["host", t]).rename(columns={t: "tic"})); used[f] = md5(p)
    p = os.path.join(exp, "archive_all_confirmed_tic.csv"); used["archive_all_confirmed_tic.csv"] = md5(p)
    a = pd.read_csv(p, usecols=["hostname", "tic_id"]); a["host"] = a.hostname.str.replace(" ", "_")
    maps.insert(0, a.rename(columns={"tic_id": "tic"})[["host", "tic"]])
    mp = pd.concat(maps); mp["tic"] = pd.to_numeric(mp.tic.astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    return mp.dropna().drop_duplicates("host").set_index("host").tic, used


def tic_for_host(host, mp):
    """diskplan.py's rule: TIC_<n> file names give n; other hosts go through the map."""
    if re.match(r"^TIC_\d+$", host):
        return int(host[4:])
    v = mp.get(host, np.nan)
    return int(v) if pd.notna(v) else None


def load_csvs(root):
    """csv_inventory.csv with ROOT-relative paths, existence, mtime, cadence kind (from the file's first lines, as
    diskplan computed it) and span. The span is csv_inventory's (t1 - t0), except for a CSV whose mtime is later than
    csv_inventory.csv's: its span is recomputed from the file with diskplan's span()."""
    inv_path = os.path.join(root, INPUTS["csv_inventory.csv"]); inv_mtime = os.path.getmtime(inv_path)
    C = pd.read_csv(inv_path)
    C["rel"] = [f"{d}/{os.path.basename(c)}" for d, c in zip(C.dir, C.csv)]
    C["path"] = [os.path.join(root, r) for r in C.rel]
    C["exists"] = [os.path.isfile(p) for p in C.path]
    C["mtime"] = [os.path.getmtime(p) if e else np.nan for p, e in zip(C.path, C.exists)]
    C["span_source"] = "csv_inventory"
    for i in C.index[C.exists & (C.mtime > inv_mtime)]:
        t0, t1, _ = csv_span(C.at[i, "path"]); C.at[i, "t0"] = t0; C.at[i, "t1"] = t1; C.at[i, "span_source"] = "file (newer than csv_inventory)"
    C["cad_min"] = [csv_cadence(p) if e else np.nan for p, e in zip(C.path, C.exists)]
    C["kind"] = [cadence_kind(c) for c in C.cad_min]
    C["tic"] = pd.to_numeric(C.tic, errors="coerce").astype("Int64")
    C["span"] = C.t1 - C.t0
    C["single"] = C.span < MAX_SPAN_D
    return C.drop(columns=["csv"]), inv_mtime


def overlapping(tic, kind, s0, s1, C):
    """diskplan's pairing rule: CSVs of the same TIC and cadence kind whose span [t0, t1] overlaps [s0, s1]."""
    g = C[(C.tic == tic) & (C.kind == kind) & C.t0.notna() & C.t1.notna()]
    return g[(g.t0 <= s1) & (g.t1 >= s0)]


# ------------------------------------------------------------------ P.5's references
def p5_references(root, n=8):
    """test_v22.py lines 99-102 (reference selection), unchanged except `a.n` -> n (8, its default). Opens no FITS."""
    import warnings
    warnings.filterwarnings("ignore")  # test_v22.py line 17 does the same
    V2D = os.path.join(root, "data", "cleaning_v2_validation"); a = type("A", (), {"n": n})
    D = pd.read_csv(f"{V2D}/results/diskplan_fits.csv").dropna(subset=["csv"]); D = D[D.csv.str.contains("/known_lightcurves/") & D.kind.isin(["2min", "20s"])]
    Ci = pd.read_csv(f"{V2D}/p5/csv_inventory.csv").set_index("csv"); D = D[D.csv.isin(Ci.index)]
    D["span"] = [Ci.t1[c] - Ci.t0[c] for c in D.csv]; D = D[D.span < 30].sort_values(["kind", "csv"])
    pick = pd.concat([D[D.kind == "2min"].iloc[:: max(1, len(D[D.kind == "2min"]) // a.n)][: a.n], D[D.kind == "20s"].iloc[:: max(1, len(D[D.kind == "20s"]) // 4)][:4]])
    pick = pick.reset_index(drop=True)
    pick["rel"] = [rel_to_root(c, root) for c in pick.csv]
    return pick.drop(columns=["csv"])


def p5_tested(root):
    """(tic, sector) of the test (i) lines in test_v22.txt."""
    out = []
    for l in open(os.path.join(root, INPUTS["test_v22.txt"])):
        m = re.match(r"^\s+(ok |BAD) TIC (\d+) s(\d+):", l)
        if m:
            out.append((int(m.group(2)), int(m.group(3)), m.group(1).strip()))
    return out
