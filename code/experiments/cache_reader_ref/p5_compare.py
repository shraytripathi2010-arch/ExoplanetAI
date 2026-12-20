"""P.5's comparison, copied verbatim: test_v22.py lines 25-39 (`same` and `frame_equal`; test_v22.py md5
4e6959a0a0d3ffef3aacf53001ef3207). The block between the BEGIN and END markers must equal those lines byte for byte;
controls.py checks this at run time, and the report shows the diff."""
import numpy as np

# BEGIN verbatim copy of test_v22.py lines 25-39
def same(a, b, rtol=0.0):
    try:
        fa, fb = float(a), float(b)
        return (np.isnan(fa) and np.isnan(fb)) or fa == fb or (rtol > 0 and abs(fa - fb) <= rtol * max(abs(fa), abs(fb)))
    except (TypeError, ValueError):
        return str(a) == str(b)

def frame_equal(x, y):
    if list(x.columns) != list(y.columns) or len(x) != len(y): return False, f"columns/length differ: {list(x.columns)[:6]}.. n {len(x)} vs {list(y.columns)[:6]}.. n {len(y)}"
    for c in x.columns:
        a, b = x[c].to_numpy(), y[c].to_numpy()
        if a.dtype.kind in "fiu" and b.dtype.kind in "fiu":
            if not np.array_equal(a.astype(float), b.astype(float), equal_nan=True): return False, f"column {c} differs"
        elif not all(same(p, q) for p, q in zip(a, b)): return False, f"column {c} differs"
    return True, "equal"
# END verbatim copy
