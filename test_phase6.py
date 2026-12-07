#!/usr/bin/env python3
"""Tests for phase6_analysis.py on synthetic per-sample files (no dataset needed).  python test_phase6.py"""
import os, shutil, tempfile
import numpy as np
import phase6_analysis as P

BOX = dict(F=[0.020, 0.035], k=[0.045, 0.065]); WF, WK = 0.015, 0.02
CONDS = [(0.01, 1.0), (0.1, 0.1)]
N_FIELDS = 40
IDX = np.arange(100, 100 + N_FIELDS)
rng = np.random.default_rng(0)
F_TRUE = rng.uniform(*BOX["F"], 6258); K_TRUE = rng.uniform(*BOX["k"], 6258)
LABELS = np.zeros(6258, int); LABELS[IDX[:30]] = 1; LABELS[IDX[30:]] = 6        # 30 spot_array, 10 holes
NAMES = ["spots", "spot_array", "stripes", "labyrinth", "maze", "mixed", "holes", "other"]
D = dict(config=dict(box=BOX), label=LABELS)
results = []


def test(fn):
    try: fn(); results.append((fn.__name__, True, "")); print(f"PASS {fn.__name__}")
    except BaseException as e: results.append((fn.__name__, False, repr(e))); print(f"FAIL {fn.__name__}: {e!r}")
    return fn


def write(path, rows, dF=0.0, dk=0.0, half=None, quant=True, ok=None, fp_tweak=None):
    """rows: list of (noise, frac, seed, idx). Estimate = truth + dF*WF, k + dk*WK.
    Quantile interval [q05,q95] = estimate +- half*W (truth inside iff |dF| <= half)."""
    n = len(rows); nz, fr, sd, ix = (np.array(c) for c in zip(*rows))
    F, k = F_TRUE[ix], K_TRUE[ix]
    dF = np.broadcast_to(np.asarray(dF, float), (n,)); dk = np.broadcast_to(np.asarray(dk, float), (n,))
    Fh, kh = F + dF * WF, k + dk * WK
    if quant:
        h = np.broadcast_to(np.asarray(half if half is not None else 1.0, float), (n,))
        qF = np.stack([Fh - h * WF, Fh - h * WF / 2, Fh, Fh + h * WF / 2, Fh + h * WF], 1)
        qk = np.stack([kh - h * WK, kh - h * WK / 2, kh, kh + h * WK / 2, kh + h * WK], 1)
        crF, crk = np.abs(dF) * WF, np.abs(dk) * WK
    else:
        qF = qk = np.full((n, 5), np.nan); crF = crk = np.full(n, np.nan)
    fp = np.array([f"{a:g}_{b:g}_{c}_{i}" for a, b, c, i in rows])
    if fp_tweak is not None: fp[fp_tweak] = "xxx"
    np.savez_compressed(path, method=np.array(["m"] * n), noise_rel=nz, observed_frac=fr, obs_seed=sd, idx=ix, F=F, k=k,
                        F_hat=Fh, k_hat=kh, ok=np.ones(n, bool) if ok is None else ok, why=np.array([""] * n),
                        n_eq=np.zeros(n, int), residual=np.zeros(n), fingerprint=fp, qF=qF, qk=qk, crpsF=crF, crpsk=crk)


REF_ROWS = [(n, f, 0, i) for n, f in CONDS for i in IDX]


def setup(tmp, cnn_kwargs=None):
    r = os.path.join(tmp, "results"); os.makedirs(r, exist_ok=True)
    s = "test_ood"
    write(f"{r}/ddpm_A1_{s}_per_sample.npz", REF_ROWS, dF=0.1, half=0.2)                    # all covered
    write(f"{r}/ddpm_A0_{s}_per_sample.npz", REF_ROWS, dF=0.3, half=0.2)                    # none covered
    # CNN: full grid, 3 seeds, extra conditions, rows shuffled; 50% coverage, error 0.2
    extra = [(n, f, s_, i) for n, f in CONDS + [(0.03, 0.5)] for s_ in (0, 1, 2) for i in IDX]
    perm = np.random.default_rng(1).permutation(len(extra)); extra = [extra[j] for j in perm]
    dF = np.array([0.2] * len(extra)); half = np.array([0.3 if (row[3] % 2 == 0) else 0.1 for row in extra])
    write(f"{r}/cnn_ens_{s}_per_sample.npz", extra, dF=dF, half=half, **(cnn_kwargs or {}))
    write(f"{r}/pinn_{s}_per_sample.npz", REF_ROWS, dF=0.5, quant=False)
    return r


@test
def calibration_and_alignment():
    tmp = tempfile.mkdtemp()
    try:
        r = setup(tmp)
        rep = P.run(D, r, ["test_ood"], lambda *a: None, NAMES)["test_ood"]
        assert rep["n_rows"] == len(REF_ROWS) and rep["n_fields"] == N_FIELDS
        assert set(rep["methods"]) == {"ddpm_A1", "ddpm_A0", "cnn_ens", "pinn"}       # A2, cnn_pinn missing -> skipped
        cal = rep["calibration"]
        assert "pinn" not in cal["methods"]                                          # no quantiles -> no calibration
        a1, a0, cnn = (cal["per_method"][m]["all"] for m in ("ddpm_A1", "ddpm_A0", "cnn_ens"))
        assert a1["cov90_F"] == 1.0 and a0["cov90_F"] == 0.0 and abs(cnn["cov90_F"] - 0.5) < 1e-12, (a1, a0, cnn)
        assert a1["cov50_F"] == 1.0 and a0["cov50_F"] == 0.0                         # |0.1| <= 0.2/2 ; |0.3| > 0.1
        assert abs(a1["crps_F"] - 0.1) < 1e-9 and abs(cnn["crps_F"] - 0.2) < 1e-9 and abs(a1["width90_F"] - 0.4) < 1e-9
        pr = cal["paired"]["ddpm_A1 - cnn_ens"]["all"]
        assert abs(pr["cov90_F"]["mean"] - 0.5) < 1e-12 and pr["cov90_F"]["n"] == len(REF_ROWS)
        assert abs(pr["crps_F"]["mean"] + 0.1) < 1e-9 and pr["crps_F"]["ci"][0] <= -0.1 + 1e-9 <= pr["crps_F"]["ci"][1] + 2e-9
        assert cal["per_method"]["ddpm_A1"]["0.1|0.1"]["n"] == N_FIELDS
    finally:
        shutil.rmtree(tmp)


@test
def morphology_breakdown():
    tmp = tempfile.mkdtemp()
    try:
        r = setup(tmp)
        rep = P.run(D, r, ["test_ood"], lambda *a: None, NAMES)["test_ood"]["morphology"]
        g = rep["groups"]
        assert set(g) == {"spot_array", "holes"} and g["spot_array"]["n_fields"] == 30 and g["holes"]["n_fields"] == 10
        assert not g["holes"]["too_few"]
        assert abs(g["holes"]["median_box_err"]["ddpm_A1"] - 0.1) < 1e-9 and abs(g["holes"]["median_box_err"]["pinn"] - 0.5) < 1e-9
        d = rep["paired"]["ddpm_A1 - pinn"]["spot_array"]
        assert abs(d["mean"] + 0.4) < 1e-9 and d["n_fields"] == 30
    finally:
        shutil.rmtree(tmp)


@test
def failures_scored_as_box_centre():
    tmp = tempfile.mkdtemp()
    try:
        r = setup(tmp)
        ok = np.ones(len(REF_ROWS), bool); ok[0] = False
        write(f"{r}/ddpm_A0_test_ood_per_sample.npz", REF_ROWS, dF=0.3, half=0.2, ok=ok)
        al = P.align({m: P.load_method(f"{r}/{m}_test_ood_per_sample.npz", BOX) for m in ("ddpm_A1", "ddpm_A0")},
                     sorted(P.load_method(f"{r}/ddpm_A1_test_ood_per_sample.npz", BOX)["pos"]), lambda *a: None)
        j = list(zip(al["ddpm_A0"]["noise"], al["ddpm_A0"]["idx"])).index((0.01, IDX[0]))
        i0 = IDX[0]
        want = np.hypot((np.mean(BOX["F"]) - F_TRUE[i0]) / WF, (np.mean(BOX["k"]) - K_TRUE[i0]) / WK)
        assert abs(al["ddpm_A0"]["err"][j] - want) < 1e-12
        R = P.cal_rows(al["ddpm_A0"]); assert np.isnan(R["cov90_F"][j])          # failed rows excluded from calibration
    finally:
        shutil.rmtree(tmp)


@test
def fingerprint_mismatch_is_fatal():
    tmp = tempfile.mkdtemp()
    try:
        r = setup(tmp)
        write(f"{r}/ddpm_A0_test_ood_per_sample.npz", REF_ROWS, dF=0.3, half=0.2, fp_tweak=5)
        try:
            P.run(D, r, ["test_ood"], lambda *a: None, NAMES); raise AssertionError("mismatch not detected")
        except SystemExit as e:
            assert "observation mismatch" in str(e)
    finally:
        shutil.rmtree(tmp)


@test
def method_missing_rows_is_skipped():
    tmp = tempfile.mkdtemp()
    try:
        r = setup(tmp)
        write(f"{r}/pinn_test_ood_per_sample.npz", REF_ROWS[:-3], dF=0.5, quant=False)
        rep = P.run(D, r, ["test_ood"], lambda *a: None, NAMES)["test_ood"]
        assert "pinn" not in rep["methods"]
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    n_ok = sum(ok for _, ok, _ in results)
    print(f"\n{n_ok}/{len(results)} tests passed")
    raise SystemExit(0 if n_ok == len(results) else 1)
