"""Tests for the memory-safe audit helpers. Run: python test_audit.py (exit 1 on failure)."""
import sys, traceback
import numpy as np
from scipy.spatial import cKDTree
import audit_dataset as A
from phase3_common import load

D = load("test_fixture_dataset.npz"); RESULTS = []
def test(fn):
    try: RESULTS.append((fn.__name__, True, fn() or ""))
    except Exception as e: RESULTS.append((fn.__name__, False, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=2)}"))

@test
def chunked_knn_equals_brute_force():
    desc = A.radial_spectrum(D["v"]); kk = A.knn_cosine(desc, 5, chunk=37)
    dd = 2 - 2 * desc @ desc.T; np.fill_diagonal(dd, np.inf)
    ref = np.sort(dd, 1)[:, :5]; got = np.take_along_axis(dd, kk, 1)
    assert np.allclose(got, ref) and not np.any(kk == np.arange(len(desc))[:, None])
    return f"{len(desc)} fields: chunked top-5 distances equal brute force; self never returned"

@test
def chunked_residuals_equal_unchunked():
    sub = {k: D[k][:50] for k in ("u", "v", "F", "k")}
    a, b = A.residuals_chunked(sub, chunk=7)
    ref = A.stationarity_residual(sub["u"].astype(np.float64), sub["v"].astype(np.float64), sub["F"], sub["k"])
    assert np.allclose(a, ref, rtol=1e-12) and np.allclose(b, ref, rtol=1e-9)
    return "chunked residual == full computation; generator one-step update agrees to 1e-9"

@test
def kdtree_min_distance_equals_brute_force():
    P = A.param_points(D, np.arange(len(D["F"])), D["config"]["box"])
    full = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1]); np.fill_diagonal(full, np.inf)
    assert np.isclose(cKDTree(P).query(P, k=2)[0][:, 1].min(), full.min())
    return "KD-tree nearest-neighbour distance == brute-force minimum"

@test
def prefiltered_near_duplicates_find_symmetric_copies():
    rng = np.random.default_rng(1); v = D["v"][:150]
    cp = np.stack([np.rot90(np.roll(x, (int(rng.integers(64)), int(rng.integers(64))), (0, 1)), int(rng.integers(4))) for x in v])
    best, partner, mode = A.near_duplicate_pairs(np.concatenate([v, cp]), full_limit=10)
    assert "prefiltered" in mode and np.all(best[:150] >= 0.999)
    return "prefiltered search (used above 1500 fields) finds 150/150 shifted+rotated copies"

w = max(len(n) for n, _, _ in RESULTS)
for name, ok, msg in RESULTS: print(f"[{'PASS' if ok else 'FAIL'}] {name:<{w}}  {msg}")
n_fail = sum(not ok for _, ok, _ in RESULTS); print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} tests passed"); sys.exit(1 if n_fail else 0)
