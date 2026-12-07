#!/usr/bin/env python3
"""Tests for make_supplement.py and reproduce_table2.py. No dataset or GPU needed.   python test_supplement.py"""
import hashlib, os, shutil, sys, tempfile, traceback, zipfile
import numpy as np

import make_supplement as MS
import reproduce_table2 as RT

BOX = dict(F=[0.020, 0.035], k=[0.045, 0.065])
CONDS = ((0.01, 1.0), (0.01, 0.5), (0.01, 0.1), (0.01, 0.03), (0.03, 1.0), (0.03, 0.1), (0.1, 1.0), (0.1, 0.1))
tests = []
def test(f): tests.append(f); return f


class A: pass


def write_method(path, rows, err, ok=None, extra=None):
    nz, fr, sd, ix = (np.array(c) for c in zip(*rows))
    r = np.random.default_rng(ix.sum() % 1000)
    F = 0.02 + 0.015 * ((ix * 0.618) % 1); k = 0.045 + 0.02 * ((ix * 0.414) % 1)
    n = len(rows); err = np.asarray(err, float)
    z = dict(noise_rel=nz.astype(float), observed_frac=fr.astype(float), obs_seed=sd, idx=ix, F=F, k=k, F_hat=F + err * 0.015, k_hat=k,
             ok=np.ones(n, bool) if ok is None else ok, fingerprint=np.array([f"{a:g}_{b:g}_{c}_{i}" for a, b, c, i in rows]),
             qF=np.zeros((n, 5)), qk=np.zeros((n, 5)), crpsF=np.zeros(n), crpsk=np.zeros(n),
             method=np.array(["m"] * n), why=np.array([""] * n), residual=np.zeros(n))
    z.update(extra or {})
    np.savez_compressed(path, **z)


def setup(tmp, plan_text="# Plan\nwritten 25 Oct 2026\n"):
    res = os.path.join(tmp, "results"); idxd = os.path.join(tmp, "audit_out"); os.makedirs(res); os.makedirs(idxd)
    rng = np.random.default_rng(0)
    for s, split in enumerate(MS.SPLITS):
        fields = np.arange(1000 * (s + 1), 1000 * (s + 1) + 40)
        np.savez_compressed(os.path.join(idxd, f"eval_index_{split}_r0.001.npz"), idx=fields, res=np.zeros(len(fields)), info=np.array("{}"))
        rows = [(n, f, 0, int(i)) for n, f in CONDS for i in fields[:30]]
        base = 0.02 + 0.01 * rng.random(len(rows))
        shift = dict(ddpm_A0=0.0, ddpm_A1=-0.005 - 0.004 * rng.random(len(rows)), ddpm_A2=0.1, ddpm_A3=0.0003 * rng.standard_normal(len(rows)),
                     cnn_ens=-0.01, pinn=0.2, cnn_pinn=0.19)
        for m in MS.METHODS:
            rr = rows + ([(0.0, 1.0, 1, int(i)) for i in fields] if m in ("cnn_ens", "pinn") else [])   # extra rows: not paired
            e = np.concatenate([base + shift[m], np.full(len(rr) - len(rows), 0.5)])
            ok = np.ones(len(rr), bool)
            if m == "ddpm_A2": ok[::50] = False                                                           # failures -> box center
            write_method(os.path.join(res, f"{m}_{split}_per_sample.npz"), rr, e, ok)
    plan = os.path.join(tmp, "PHASE5_PLAN.md"); open(plan, "w").write(plan_text)
    a = A(); a.plan = plan; a.results = res; a.shift_results = os.path.join(res, "shift"); a.index_dir = idxd
    a.script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reproduce_table2.py"); a.out = os.path.join(tmp, "supplement"); a.forbid = None
    return a


@test
def reproduce_matches_the_run_phase5_computation_exactly():
    import run_phase5 as R5
    tmp = tempfile.mkdtemp()
    try:
        a = setup(tmp); MS.build(a, log=lambda *x: None)
        got = RT.table2(os.path.join(a.out, "per_field"))
        for split in MS.SPLITS:
            rows = {m: R5._rows(os.path.join(a.results, f"{m}_{split}_per_sample.npz"), BOX) for m in ("ddpm_A0", "ddpm_A1", "ddpm_A2", "ddpm_A3")}
            for x, y in RT.PAIRS:
                keys, dd = R5.paired(rows[x], rows[y]); g = np.array([k[3] for k in keys])
                ref = (float(dd.mean()), *R5._boot(dd, g, np.mean))
                r = got[(split, f"{x} - {y}")]
                assert r["n"] == len(keys) == 8 * 30 and r["n_fields"] == 30
                assert np.allclose((r["mean"], *r["ci"]), ref, rtol=0, atol=1e-15), (split, x, y)
    finally:
        shutil.rmtree(tmp)


@test
def supplement_has_trimmed_files_valid_manifest_and_zip():
    tmp = tempfile.mkdtemp()
    try:
        a = setup(tmp); z = MS.build(a, log=lambda *x: None)
        pf = os.path.join(a.out, "per_field")
        assert len([f for f in os.listdir(pf) if f.endswith(".npz")]) == len(MS.METHODS) * 2
        cols = set(np.load(os.path.join(pf, "ddpm_A1_test_ood_per_sample.npz")).files)
        assert cols == set(MS.KEEP) and "method" not in cols and "why" not in cols
        lines = open(os.path.join(a.out, "indices", "test_interp_fields.csv")).read().splitlines()
        assert lines[0] == "order,dataset_row" and lines[1] == "0,1000" and len(lines) == 41
        for line in open(os.path.join(a.out, "MANIFEST.sha256")):
            h, rel = line.rstrip("\n").split("  ", 1)
            assert hashlib.sha256(open(os.path.join(a.out, rel), "rb").read()).hexdigest() == h, rel
        names = zipfile.ZipFile(z).namelist()
        assert "supplement/reproduce_table2.py" in names and "supplement/MANIFEST.sha256" in names
        assert all(n.startswith("supplement/") and ":" not in n for n in names)
    finally:
        shutil.rmtree(tmp)


@test
def anonymity_check_blocks_names_and_paths():
    for bad in ("written by Mohit Misra", "see C:\\Users\\Hp\\OneDrive\\x", "NIT Rourkela", "init with unit limits Mohit"):
        tmp = tempfile.mkdtemp()
        try:
            a = setup(tmp, plan_text=f"# Plan\n{bad}\n")
            try: MS.build(a, log=lambda *x: None); raise AssertionError(f"not caught: {bad}")
            except SystemExit as e: assert "anonymity check failed" in str(e)
        finally:
            shutil.rmtree(tmp)
    tmp = tempfile.mkdtemp()
    try:
        a = setup(tmp); a.forbid = "Gauss"; open(a.plan, "a").write("Gaussian noise\n")
        try: MS.build(a, log=lambda *x: None); raise AssertionError("extra term not caught")
        except SystemExit as e: assert "Gauss" in str(e)
    finally:
        shutil.rmtree(tmp)


@test
def mismatched_observations_are_refused():
    tmp = tempfile.mkdtemp()
    try:
        a = setup(tmp); MS.build(a, log=lambda *x: None)
        p = os.path.join(a.out, "per_field", "ddpm_A0_test_ood_per_sample.npz"); z = dict(np.load(p)); z["fingerprint"][5] = "tampered"
        np.savez_compressed(p, **z)
        try: RT.table2(os.path.join(a.out, "per_field")); raise AssertionError("tampered row accepted")
        except SystemExit as e: assert "observation mismatch" in str(e)
    finally:
        shutil.rmtree(tmp)


@test
def reported_values_are_the_paper_table():
    assert RT.REPORTED[("test_interp", "ddpm_A1 - ddpm_A0")] == (-0.0086, -0.0123, -0.0052)
    assert RT.REPORTED[("test_ood", "ddpm_A1 - ddpm_A3")] == (-0.0098, -0.0112, -0.0084)
    assert len(RT.REPORTED) == 6


if __name__ == "__main__":
    n_ok = 0
    for f in tests:
        try:
            f(); n_ok += 1; print(f"[ok]   {f.__name__}", flush=True)
        except Exception:
            print(f"[FAIL] {f.__name__}"); traceback.print_exc()
    print(f"{n_ok}/{len(tests)} tests passed")
    sys.exit(0 if n_ok == len(tests) else 1)
