#!/usr/bin/env python3
"""Tests for phase7_checks.py. No dataset, checkpoint or GPU needed.   python test_phase7.py"""
import os, shutil, sys, tempfile, traceback
import numpy as np

import phase7_checks as P7
import inverse_task as it
import phase3_common as pc
import gray_scott as gs

BOX = dict(F=[0.020, 0.035], k=[0.045, 0.065])
NAMES = ["spots", "spot_array", "stripes", "labyrinth", "maze", "mixed", "holes", "other"]
tests = []
def test(f): tests.append(f); return f


class A: pass


def fake_dataset(n=400, seed=0):
    r = np.random.default_rng(seed); g = np.arange(64) * 2 * np.pi / 64
    v = np.stack([0.2 + 0.1 * np.sin((1 + i % 4) * g[:, None] - g[None, :]) for i in range(n)])
    return dict(F=r.uniform(*BOX["F"], n), k=r.uniform(*BOX["k"], n), label=r.integers(0, 8, n), split=r.choice([2, 3], n),
                u=1 - v, v=v, v_lo=0.0, v_hi=0.4, config=dict(box=BOX))


def patch_modules(d):
    """Frozen index = the split's fields in dataset order (as in inverse_task); stub modules get the helpers they lack."""
    saved = dict(idx=getattr(it, "load_or_build_index", None), ptu=getattr(pc, "params_to_unit", None), lab=getattr(gs, "LABELS", None))
    names = {"test_interp": 2, "test_ood": 3}
    it.load_or_build_index = lambda dd, split, r, f, *x: (np.flatnonzero(dd["split"] == names[split]), None, {}, "built")
    if saved["ptu"] is None:
        pc.params_to_unit = lambda F, k, box: np.stack([(F - box["F"][0]) / (box["F"][1] - box["F"][0]), (k - box["k"][0]) / (box["k"][1] - box["k"][0])], -1)
    if saved["lab"] is None: gs.LABELS = NAMES + ["uniform", "extinct", "invalid"]
    return saved


def unpatch(saved):
    if saved["idx"] is None: del it.load_or_build_index
    else: it.load_or_build_index = saved["idx"]
    if saved["ptu"] is None: del pc.params_to_unit
    if saved["lab"] is None: del gs.LABELS


@test
def finite_sample_ceiling_matches_theory():
    c = P7.finite_sample_ceiling(n=16, n_sim=200_000)
    assert abs(c["cov90"] - 0.808) < 0.005 and abs(c["cov50"] - 0.444) < 0.005, c
    # many samples -> nominal; min-max of 16 draws would be 15/17 (sanity check of the simulation itself)
    c2 = P7.finite_sample_ceiling(n=400, n_sim=50_000)
    assert abs(c2["cov90"] - 0.90) < 0.01 and abs(c2["cov50"] - 0.50) < 0.01, c2
    r = np.random.default_rng(1); s = r.standard_normal((200_000, 16)); y = r.standard_normal(200_000)
    assert abs(((y >= s.min(1)) & (y <= s.max(1))).mean() - 15 / 17) < 0.004


@test
def calibrated_mixture_hits_the_ceiling_with_16_and_nominal_with_200():
    r = np.random.default_rng(2); M, R = 5, 4000
    mu = r.normal(0.5, 0.05, (M, R, 2)); var = np.full((M, R, 2), 0.02 ** 2)
    comp = r.integers(0, M, R)                                     # truth drawn from the mixture itself -> perfectly calibrated
    truth = mu[comp, np.arange(R)] + 0.02 * r.standard_normal((R, 2))
    c16 = {k: v.mean() for k, v in P7.calib_rows(mu, var, truth, 16, 5, seed=0).items()}
    c200 = {k: v.mean() for k, v in P7.calib_rows(mu, var, truth, 200, 1, seed=0).items()}
    assert abs(c16["cov90_F"] - 0.808) < 0.02 and abs(c16["cov50_k"] - 0.444) < 0.02, c16
    assert abs(c200["cov90_F"] - 0.90) < 0.02 and abs(c200["cov50_F"] - 0.50) < 0.025, c200
    s = P7.mixture_samples(mu, var, 16, np.random.default_rng(0))
    assert s.shape == (R, 16, 2)


@test
def calib16_runs_on_paired_rows_with_a_stub_ensemble():
    d = fake_dataset(); saved = patch_modules(d)
    try:
        seen = []
        def stub_predict(X):
            seen.append(X.shape); n = X.shape[0]
            mu = np.full((5, n, 2), 0.5); var = np.full((5, n, 2), 10.0)          # very wide -> coverage 1
            return mu, var
        a = A(); a.index_dir = "x"; a.repeats = 2; a.out_dir = "x"; a.device = None
        rep = P7.cmd_calib16(d, a, lambda *x: None, predict_unit=stub_predict)
        assert len(seen) == 16 and all(s[0] == min(P7.N_FIELDS, int((d["split"] == 2).sum())) or s[0] == min(P7.N_FIELDS, int((d["split"] == 3).sum())) for s in seen)
        for split in P7.SPLITS:
            assert rep[split]["cnn_16"]["all"]["cov90_F"] == 1.0 and len(rep[split]["cnn_16"]["per_condition"]) == 8
        assert 0.80 < rep["ceiling_16"]["cov90"] < 0.82
    finally:
        unpatch(saved)


def write_diag(path, rows, u_err, v_err):
    nz, fr, sd, ix = (np.array(c) for c in zip(*rows))
    np.savez_compressed(path, idx=ix, noise_rel=nz.astype(float), observed_frac=fr.astype(float), obs_seed=sd,
                        recon_u_rel=np.asarray(u_err, float), recon_v_rel=np.asarray(v_err, float), residual=np.zeros(len(rows)))


@test
def uerr_pairs_rows_and_reports_differences():
    tmp = tempfile.mkdtemp()
    try:
        rows = [(n, f, 0, i) for n, f in P7.COND_ORDER for i in range(100, 130)]
        base = 0.05 + 0.01 * np.random.default_rng(3).random(len(rows))
        for split in P7.SPLITS:
            write_diag(f"{tmp}/ddpm_A0_{split}_diag.npz", rows, base, base)
            write_diag(f"{tmp}/ddpm_A3_{split}_diag.npz", rows, base, base)
            perm = np.random.default_rng(4).permutation(len(rows))                 # shuffled order must still pair correctly
            write_diag(f"{tmp}/ddpm_A1_{split}_diag.npz", [rows[j] for j in perm], (base - 0.004)[perm], (base - 0.001)[perm])
        a = A(); a.results = tmp
        rep = P7.cmd_uerr(None, a, lambda *x: None)
        r = rep["test_ood"]
        assert abs(r["A1 - A0 (u)"]["mean"] + 0.004) < 1e-12 and abs(r["A1 - A0 (v)"]["mean"] + 0.001) < 1e-12
        assert abs(r["A3 - A0 (u)"]["mean"]) < 1e-12 and r["A1 - A0 (u)"]["share_better"] == 1.0
        assert len(r["A1 - A0 (u)"]["per_condition"]) == 8 and r["n_rows"] == len(rows)
    finally:
        shutil.rmtree(tmp)


@test
def subset_compares_prefix_with_full_index():
    d = fake_dataset(); saved = patch_modules(d)
    try:
        a = A(); a.index_dir = "x"
        rep = P7.cmd_subset(d, a, lambda *x: None)
        for split, code in (("test_interp", 2), ("test_ood", 3)):
            r = rep[split]; idx = np.flatnonzero(d["split"] == code)
            assert r["n_full"] == len(idx) and r["n_prefix"] == min(150, len(idx))
            assert abs(sum(r["share_full"].values()) - 1) < 1e-9 and abs(sum(r["share_prefix"].values()) - 1) < 1e-9
            assert np.isclose(r["F_quartiles_prefix"][1], np.median(d["F"][idx[:150]]))
    finally:
        unpatch(saved)


if __name__ == "__main__":
    n_ok = 0
    for f in tests:
        try:
            f(); n_ok += 1; print(f"[ok]   {f.__name__}", flush=True)
        except Exception:
            print(f"[FAIL] {f.__name__}"); traceback.print_exc()
    print(f"{n_ok}/{len(tests)} tests passed")
    sys.exit(0 if n_ok == len(tests) else 1)
