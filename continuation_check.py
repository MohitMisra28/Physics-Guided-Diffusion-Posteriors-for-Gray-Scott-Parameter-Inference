"""Continuation check: run accepted samples 100k more steps and see if they stay put.
Run from phase2_audit:  python continuation_check.py
"""
import time
import numpy as np
import gray_scott as gs

PATH = "gs_output_v11_resid/gs_dataset.npz"
STEPS = 100_000
CHUNK = 10_000

d = gs.load_dataset(PATH)
rng = np.random.default_rng(0)
other = np.flatnonzero(d["label"] == gs.LABEL_ID["other"])
val = gs.split_indices(d, "val")
groups = {
    "other (lone spots)": rng.choice(other, min(50, len(other)), replace=False),
    "val (random)": rng.choice(val, min(100, len(val)), replace=False),
}
qc = gs.DEFAULT_CONFIG["qc"]

for name, idx in groups.items():
    idx = np.sort(idx)
    u0 = d["u"][idx].astype(np.float64); v0 = d["v"][idx].astype(np.float64)
    F, k = d["F"][idx], d["k"][idx]
    u, v = u0, v0; t0 = time.time()
    for s in range(0, STEPS, CHUNK):
        u, v = gs.integrate(u, v, F, k, CHUNK)
        print(f"\r  [{name}] {s + CHUNK}/{STEPS} steps ({time.time() - t0:.0f}s)", end="", flush=True)
    print()
    n = len(idx)
    rel = np.linalg.norm((v - v0).reshape(n, -1), axis=1) / (np.linalg.norm(v0.reshape(n, -1), axis=1) + 1e-12)
    res = gs.stationarity_residual(u, v, F, k)
    new = np.array([gs.LABEL_ID[gs.classify(gs.describe(x), qc)] for x in v])
    old = d["label"][idx]
    ext = v.reshape(n, -1).max(1) < qc["extinct_vmax"]
    print(f"== {name}: n={n}")
    print(f"  extinct after continuation : {int(ext.sum())}")
    print(f"  label changed              : {int((new != old).sum())}")
    print(f"  rel change in v  median {np.median(rel):.2e}  max {rel.max():.2e}  (>5%: {int((rel > 0.05).sum())})")
    print(f"  residual after   median {np.median(res):.2e}  max {res.max():.2e}  (>1e-3: {int((res >= 1e-3).sum())})")
    if (new != old).any():
        ch = [(gs.LABELS[a], gs.LABELS[b]) for a, b in zip(old, new) if a != b]
        print("  changes:", dict(zip(*np.unique([f"{a}->{b}" for a, b in ch], return_counts=True))))
