#!/usr/bin/env python3
"""Tests for run_shift.py (amendment 4). No dataset, checkpoint or GPU needed.  python test_shift.py

Then a real smoke run (all methods, 2 fields, separate folder):
    python run_shift.py eval --dataset gs_output_v12/gs_dataset.npz --max-fields 2 --results results/shift_smoke
    python run_shift.py compare --dataset gs_output_v12/gs_dataset.npz --results results/shift_smoke
"""
import inspect, json, os, shutil, sys, tempfile, traceback
import numpy as np

import run_shift as S
import phase3_common as pc

BOX = dict(F=[0.020, 0.035], k=[0.045, 0.065]); WF = 0.015
tests = []
def test(f): tests.append(f); return f


@test
def evaluate_method_calls_observe_as_assumed():
    """stride_observe relies on evaluate_method calling the module-level name `observe` with mask_kind positional."""
    if getattr(pc, "_STUB", False): print("    (stub phase3_common: source check skipped)"); return
    src = inspect.getsource(pc.evaluate_method)
    assert "observe(u, v, idx, nz, fr, mask_kind, obs_seed=s)" in src, "evaluate_method's observe call changed; update stride_observe"


@test
def stride_mask_is_a_regular_grid_with_exact_coverage_and_is_restored():
    rng = np.random.default_rng(0); u = rng.random((6, 64, 64)); v = rng.random((6, 64, 64)); idx = np.arange(100, 106)
    orig = pc.observe
    for s in (2, 4):
        with S.stride_observe(s):
            _, yv, M = pc.observe(u, v, idx, 0.01, S.coverage(s), "stride", obs_seed=0)
        assert pc.observe is orig, "observe not restored"
        for i in range(6):
            assert M[i].mean() == S.coverage(s), (s, M[i].mean())
            r, c = np.nonzero(M[i]); assert len(set(r % s)) == 1 and len(set(c % s)) == 1, "not a regular grid"
            assert np.isfinite(yv[i][M[i]]).all() and np.isnan(yv[i][~M[i]]).all()
        with S.stride_observe(s):
            _, _, Mr = pc.observe(u, v, idx, 0.01, S.coverage(s), "random", obs_seed=0)
        assert abs(Mr.mean() - S.coverage(s)) < 0.02 and not np.array_equal(Mr, M)       # random mask: same expected coverage
    try:
        with S.stride_observe(4): raise RuntimeError("boom")
    except RuntimeError: pass
    assert pc.observe is orig, "observe not restored after an exception"


@test
def mask_list_and_tags():
    assert [S.mask_tag(k, s) for k, s in S.MASKS] == ["stride2", "random2", "stride4", "random4"]
    assert S.coverage(2) == 0.25 and S.coverage(4) == 0.0625 and S.NOISE == 0.01
    assert S.REF in S.DEFAULT_METHODS.split(",") and "cnn_ens" in S.DEFAULT_METHODS


@test
def verdict_rule():
    assert S.shift_verdict([[0.001, 0.02], [0.003, 0.01]]).startswith("DDPM A1 is more robust")
    assert S.shift_verdict([[0.001, 0.02], [-0.003, 0.01]]).startswith("no consistent")
    assert S.shift_verdict([[-0.02, -0.001], [-0.03, -0.01]]).startswith("this method is more robust")


def write(r, m, split, tag, err, fp=None):
    n = len(err); idx = np.arange(500, 500 + n); F = np.full(n, 0.027); k = np.full(n, 0.055)
    np.savez_compressed(os.path.join(r, f"{m}_{split}_{tag}_per_sample.npz"), idx=idx, F=F, k=k, F_hat=F + np.asarray(err) * WF, k_hat=k,
                        ok=np.ones(n, bool), fingerprint=np.array(fp if fp is not None else [f"{tag}{i}" for i in range(n)]))


class A: pass


@test
def compare_differences_and_did():
    tmp = tempfile.mkdtemp()
    try:
        rng = np.random.default_rng(1); n = 60
        base = 0.02 + 0.002 * rng.random(n)
        for split in ("test_interp", "test_ood"):
            for s in (2, 4):
                write(tmp, "ddpm_A1", split, f"random{s}", base); write(tmp, "ddpm_A1", split, f"stride{s}", base + 0.001)      # D = +0.001
                write(tmp, "cnn_ens", split, f"random{s}", base); write(tmp, "cnn_ens", split, f"stride{s}", base + 0.010)      # D = +0.010
                write(tmp, "pinn", split, f"random{s}", base); write(tmp, "pinn", split, f"stride{s}", base - 0.005)            # D = -0.005
        a = A(); a.results = tmp; a.splits = "test_interp,test_ood"
        rep = S.cmd_compare(a, dict(config=dict(box=BOX)), lambda *x: None)
        r2 = rep["stride2"]["test_ood"]
        assert abs(r2["ddpm_A1"]["mean_D"] - 0.001) < 1e-9 and abs(r2["cnn_ens"]["mean_D"] - 0.010) < 1e-9
        assert abs(r2["DiD cnn_ens - ddpm_A1"]["mean"] - 0.009) < 1e-9 and abs(r2["DiD pinn - ddpm_A1"]["mean"] + 0.006) < 1e-9
        assert rep["stride2"]["verdict cnn_ens"].startswith("DDPM A1 is more robust")
        assert rep["stride4"]["verdict pinn"].startswith("this method is more robust")
        # under the grid itself: A1 - cnn = (base+0.001) - (base+0.010) = -0.009 (same fingerprints: stride tag + i)
        assert abs(r2["ddpm_A1 - cnn_ens (stride)"]["mean"] + 0.009) < 1e-9
        assert os.path.exists(os.path.join(tmp, "shift_compare.json"))
        # observations under the grid must match between methods
        write(tmp, "pinn", "test_ood", "stride2", base - 0.005, fp=["x"] * n)
        try: S.cmd_compare(a, dict(config=dict(box=BOX)), lambda *x: None); raise AssertionError("mismatch accepted")
        except SystemExit as e: assert "observation mismatch" in str(e)
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    n_ok = 0
    for f in tests:
        try:
            f(); n_ok += 1; print(f"[ok]   {f.__name__}", flush=True)
        except Exception:
            print(f"[FAIL] {f.__name__}"); traceback.print_exc()
    print(f"{n_ok}/{len(tests)} tests passed")
    sys.exit(0 if n_ok == len(tests) else 1)
