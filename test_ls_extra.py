"""Tests for smoothed LS, block-bootstrap LS and calibration metrics. Run: python test_ls_extra.py (exit 1 on failure)."""
import json, os, sys, traceback
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import norm
import inverse_task as it
from inverse_task import (observe, masked_smooth, sls_uv, sls_v, ls_uv_box, ls_v_box, boot_uv, boot_v, _block_ids,
                          _crps_samples, calibration, run_condition, steady_residual, in_box, BOX, DU, DV, V_THR, _v_rows)
from gray_scott import PATTERN_IDS

D = np.load("validation_fields.npz")
SEL = np.array([i for i in range(len(D["F"])) if np.isin(D["labB"][i], PATTERN_IDS)
                and steady_residual(D["uB"][i], D["vB"][i], D["F"][i], D["k"][i]) < 1e-3])
U, V, F, K = D["uB"][SEL], D["vB"][SEL], D["F"][SEL], D["k"][SEL]
RESULTS = []


def test(fn):
    try: RESULTS.append((fn.__name__, True, fn() or ""))
    except Exception as e: RESULTS.append((fn.__name__, False, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=2)}"))
    return fn


@test
def smoothing_identity_full_coverage_and_constants():
    x = np.random.default_rng(0).random((64, 64))
    assert masked_smooth(x, 0) is x
    assert np.allclose(masked_smooth(x, 1.5), gaussian_filter(x, 1.5, mode="wrap"))
    y = np.full((64, 64), 0.37); M = np.random.default_rng(1).random((64, 64)) < 0.05; y[~M] = np.nan
    s = masked_smooth(y, 3.0); ok = np.isfinite(s)
    assert np.allclose(s[ok], 0.37) and ok.mean() > 0.99
    xs = masked_smooth(np.roll(x, (5, 9), (0, 1)), 2.0); assert np.allclose(xs, np.roll(masked_smooth(x, 2.0), (5, 9), (0, 1)))
    return f"full coverage == periodic Gaussian; constant preserved from 5% coverage ({ok.mean():.3f} filled); shift-equivariant"


@test
def smoothing_lets_ls_run_when_sparse():
    yu, yv, _ = observe(U, V, SEL, 0.0, 0.1, obs_seed=4)
    raw = [ls_uv_box(yu[i], yv[i])["ok"] for i in range(len(F))]
    sm = [sls_uv(yu[i], yv[i], 2.0) for i in range(len(F))]
    assert not any(raw) and all(r["ok"] for r in sm) and all(in_box(r["F"], r["k"]) for r in sm)
    e = np.median([np.hypot((r["F"] - F[i]) / 0.015, (r["k"] - K[i]) / 0.02) for i, r in enumerate(sm)])
    return f"10% coverage: raw LS fails on 17/17, smoothed (sigma 2) runs on 17/17, median box err {e:.3f} (smoothing bias, noiseless)"


@test
def boot_uv_identity_draw_equals_point_estimate():
    yu, yv, _ = observe(U, V, SEL, 0.01, 0.7, obs_seed=2); worst = 0
    for i in range(6):
        for sg in (0.0, 1.0):
            nb = _block_ids((64, 64), 8)[1]
            b = boot_uv(yu[i], yv[i], sg, draws=[np.arange(nb)])[0]; r = sls_uv(yu[i], yv[i], sg)
            worst = max(worst, abs(b[0] - r["F"]) / 0.015, abs(b[1] - r["k"]) / 0.02)
    assert worst < 1e-8, worst
    return f"all-blocks-once replicate reproduces the bounded LS estimate (max diff {worst:.1e} box widths)"


@test
def boot_v_identity_draw_matches_point_estimate():
    yv = observe(U, V, SEL, 0.003, 1.0, obs_seed=2)[1]; worst = 0
    for i in range(6):
        sv = masked_smooth(yv[i], 0.0); nb = _block_ids((64, 64), 8)[1]
        rows = _v_rows(sv, DV, V_THR, 10)[0]
        b = boot_v(yv[i], 0.0, draws=[np.arange(nb)])[0]; r = sls_v(yv[i], 0.0)
        worst = max(worst, abs(b[0] - r["F"]) / 0.015, abs(b[1] - r["k"]) / 0.02)
    # boot_v uses a 1001-point S grid over the box (spacing 3.5e-5 in S = 0.0018 k box widths); the point estimate is exact
    assert worst < 5e-3, worst
    return f"all-blocks-once replicate matches the exact v-only estimate to {worst:.1e} box widths (grid resolution 1.8e-3)"


@test
def boot_samples_inside_box_and_reproducible():
    yu, yv, _ = observe(U, V, SEL, 0.03, 0.7, obs_seed=5)
    a = boot_uv(yu[0], yv[0], 1.0, seed=3); b = boot_uv(yu[0], yv[0], 1.0, seed=3)
    c = boot_v(yv[0], 1.0, seed=3)
    assert np.array_equal(a, b)
    for s in (a, c):
        s = s[np.isfinite(s).all(1)]
        assert all(in_box(f, k) for f, k in s), "bootstrap sample outside box"
    return f"same seed -> identical replicates; {len(a)} uv and {len(c)} v replicates, all inside the box"


@test
def crps_matches_closed_form_normal():
    rng = np.random.default_rng(0); s = rng.normal(0.3, 2.0, 20000)
    for y in (0.3, 1.5, -2.0):
        z = (y - 0.3) / 2.0; exact = 2.0 * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
        assert abs(_crps_samples(s, y) - exact) < 0.02, (y, _crps_samples(s, y), exact)
    return "sample CRPS within 0.02 of the closed-form normal CRPS at 3 test points"


@test
def calibration_nominal_on_calibrated_synthetic():
    rng = np.random.default_rng(0); n = 4000
    mu = rng.uniform(0.022, 0.033, n); sd = 0.001; t = mu + sd * rng.standard_normal(n)
    Q = mu[:, None] + sd * norm.ppf(np.array(it.QUANTILES))[None]
    out = dict(ok=np.ones(n, bool), qF=Q, qk=Q + 0.03, crpsF=np.zeros(n), crpsk=np.zeros(n))
    c = calibration(t, t + 0.03, out)
    assert abs(c["cov50_F"] - 0.5) < 0.03 and abs(c["cov90_F"] - 0.9) < 0.02, c
    return f"calibrated synthetic: cov50 {c['cov50_F']:.3f}, cov90 {c['cov90_F']:.3f}"


@test
def boot_methods_share_observations_and_report_quantiles():
    outs = run_condition(U[:5], V[:5], F[:5], K[:5], SEL[:5], ["sls_uv", "sls_uv_boot", "sls_v", "sls_v_boot", "ls_uv"], 0.01, 0.9,
                         obs_seed=1, sigma_table={"sls_uv|0.01|0.9": 1.0, "sls_v|0.01|0.9": 1.0})
    fps = {tuple(o["fingerprint"]) for o in outs.values()}; assert len(fps) == 1
    assert np.array_equal(outs["sls_uv"]["F_hat"], outs["sls_uv_boot"]["F_hat"], equal_nan=True)
    q = outs["sls_uv_boot"]["qF"]; assert np.all(np.diff(q[outs["sls_uv_boot"]["ok"]], axis=1) >= 0)
    return "identical fingerprints; *_boot point estimate == its point method; quantiles monotone"


@test
def sigma_table_must_come_from_val_of_same_dataset():
    import subprocess
    json.dump(dict(dataset_id="not-this-dataset", split="val", table={}), open("_bad_sigma.json", "w"))
    r = subprocess.run([sys.executable, "inverse_task.py", "--dataset", "test_fixture_dataset.npz", "--methods", "sls_uv",
                        "--sigma-table", "_bad_sigma.json", "--noise", "0", "--frac", "1"], capture_output=True, text=True)
    os.remove("_bad_sigma.json")
    assert r.returncode != 0 and "not tuned on this dataset" in (r.stderr + r.stdout), r.stderr[-300:]
    r2 = subprocess.run([sys.executable, "inverse_task.py", "--dataset", "test_fixture_dataset.npz", "--methods", "sls_uv",
                         "--noise", "0", "--frac", "1"], capture_output=True, text=True)
    assert r2.returncode != 0 and "need --sigma-table" in (r2.stderr + r2.stdout)
    return "foreign sigma table rejected; sls_* without a table rejected"


w = max(len(n) for n, _, _ in RESULTS)
for name, ok, msg in RESULTS: print(f"[{'PASS' if ok else 'FAIL'}] {name:<{w}}  {msg}")
n_fail = sum(not ok for _, ok, _ in RESULTS)
print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} tests passed"); sys.exit(1 if n_fail else 0)
