#!/usr/bin/env python3
"""Tests for phase6_figures.py. No dataset, checkpoint or GPU needed.

    python test_phase6_figures.py

Builds synthetic per-sample result files and compare/analysis JSONs, renders every figure into a temporary folder,
and checks the numbers behind them. Figure 6's sampler path runs with an analytic Gaussian prior instead of the DDPM.
"""
import json, os, shutil, sys, tempfile, traceback
import numpy as np

import phase6_figures as F6

BOX = dict(F=[0.020, 0.035], k=[0.045, 0.065]); WF, WK = 0.015, 0.02
N_FIELDS = 30
TRUE_MED = dict(ddpm_A1=0.010, ddpm_A0=0.012, ddpm_A3=0.012, cnn_ens=0.009, pinn=0.05, cnn_pinn=0.04)
tests = []
def test(f): tests.append(f); return f


def write_results(r, methods=tuple(TRUE_MED), splits=F6.SPLITS, shuffle_cnn=True):
    rng = np.random.default_rng(0)
    for split in splits:
        idx = np.arange(200, 200 + N_FIELDS); Ft = rng.uniform(*BOX["F"], N_FIELDS); kt = rng.uniform(*BOX["k"], N_FIELDS)
        for m in methods:
            rows = [(nz, fr, 0, i) for nz, fr in F6.COND_ORDER for i in range(N_FIELDS)]
            if m == "cnn_ens":                                     # extra seeds/conditions, shuffled: must still align
                rows += [(nz, fr, 1, i) for nz, fr in F6.COND_ORDER for i in range(N_FIELDS)] + [(0.0, 1.0, 0, i) for i in range(N_FIELDS)]
                if shuffle_cnn: rows = [rows[j] for j in np.random.default_rng(1).permutation(len(rows))]
            n = len(rows); nz, fr, sd, ii = (np.array(c) for c in zip(*rows))
            e = TRUE_MED[m] * (1 + 0.3 * np.sin(np.arange(n)))            # box error = TRUE_MED * factor, put on F only
            Fh = Ft[ii] + e * WF
            q = lambda c, h: np.stack([c - h, c - h / 2, c, c + h / 2, c + h], 1)
            np.savez_compressed(os.path.join(r, f"{m}_{split}_per_sample.npz"), noise_rel=nz.astype(float), observed_frac=fr.astype(float),
                                obs_seed=sd, idx=idx[ii], F=Ft[ii], k=kt[ii], F_hat=Fh, k_hat=kt[ii], ok=np.ones(n, bool),
                                fingerprint=np.array([f"{a:g}_{b:g}_{c}_{i}" for a, b, c, i in rows]),
                                qF=q(Fh, 0.02 * WF), qk=q(kt[ii], 0.02 * WK), crpsF=np.abs(e) * WF, crpsk=np.zeros(n))


def fake_compare(with_a3=True):
    rep = {}
    for s in F6.SPLITS:
        pc = lambda base: {F6.ckey(*c): dict(mean=base * (j + 1), ci_mean=[base * (j + 1) - 0.002, base * (j + 1) + 0.002]) for j, c in enumerate(F6.COND_ORDER)}
        rr = {"ddpm_A1 - ddpm_A0": dict(mean=-0.009, ci_mean=[-0.012, -0.005], per_condition=pc(-0.002)),
              "ddpm_A1 - ddpm_A2": dict(mean=-0.1, ci_mean=[-0.11, -0.09], per_condition=pc(-0.02))}
        if with_a3: rr["ddpm_A1 - ddpm_A3"] = dict(mean=-0.0091, ci_mean=[-0.012, -0.006], per_condition=pc(-0.0021))
        diag = {}
        for arm, base in (("A0", 0.025), ("A1", 0.021)) + ((("A3", 0.025),) if with_a3 else ()):
            for j, c in enumerate(F6.COND_ORDER): diag[f"{arm}|{F6.ckey(*c)}"] = dict(residual=base * (j + 1))
        rr["diagnostics"] = diag; rep[s] = rr
    return rep


def fake_analysis():
    out = {}
    for s in F6.SPLITS:
        pm = {m: {**{F6.ckey(*c): dict(cov90_F=0.8 + 0.01 * j, cov90_k=0.85) for j, c in enumerate(F6.COND_ORDER)},
                  "all": dict(cov50_F=0.5, cov90_F=0.8, cov90_k=0.85, crps_F=0.05, crps_k=0.01)} for m in ("ddpm_A1", "ddpm_A0", "cnn_ens")}
        groups = {"spot_array": dict(n_fields=95, median_box_err=dict(ddpm_A1=0.02, ddpm_A0=0.03, cnn_ens=0.02, pinn=0.25)),
                  "holes": dict(n_fields=20, median_box_err=dict(ddpm_A1=0.006, ddpm_A0=0.006, cnn_ens=0.02, pinn=0.024)),
                  "maze": dict(n_fields=2, median_box_err=dict(ddpm_A1=0.008, ddpm_A0=0.009, cnn_ens=0.02, pinn=0.03))}
        paired = {"ddpm_A1 - cnn_ens": {"holes": dict(mean=-0.018, ci=[-0.024, -0.013]), "spot_array": dict(mean=0.04, ci=[0.03, 0.05])}}
        out[s] = dict(calibration=dict(per_method=pm), morphology=dict(groups=groups, paired=paired))
    return out


@test
def method_medians_align_and_are_correct():
    tmp = tempfile.mkdtemp()
    try:
        write_results(tmp)
        meds = F6.method_medians(tmp, "test_ood", BOX, tuple(TRUE_MED), n_boot=50)
        assert set(meds) == set(TRUE_MED)
        for m, (med, lo, hi) in meds.items():
            assert len(med) == 8 and np.isfinite(med).all() and (lo <= med + 1e-12).all() and (med <= hi + 1e-12).all()
            # the factor 1 + 0.3 sin(...) has median close to 1 -> median error close to TRUE_MED (within 30%)
            assert np.all(np.abs(med / TRUE_MED[m] - 1) < 0.3), (m, med)
        # cnn_ens has extra seeds/conditions: only the A1 rows (seed 0, 8 conditions) may enter
        import phase6_analysis as P6
        z = P6.load_method(os.path.join(tmp, "cnn_ens_test_ood_per_sample.npz"), BOX)
        assert len(z["err"]) == 2 * 8 * N_FIELDS + N_FIELDS
    finally:
        shutil.rmtree(tmp)


@test
def method_medians_need_reference_and_check_fingerprints():
    tmp = tempfile.mkdtemp()
    try:
        write_results(tmp, methods=("ddpm_A0",))
        try: F6.method_medians(tmp, "test_ood", BOX, ("ddpm_A1", "ddpm_A0")); raise AssertionError("missing reference accepted")
        except SystemExit as e: assert "required" in str(e)
        write_results(tmp)
        p = os.path.join(tmp, "pinn_test_ood_per_sample.npz"); z = dict(np.load(p)); z["fingerprint"][3] = "tampered"; np.savez_compressed(p, **z)
        try: F6.method_medians(tmp, "test_ood", BOX, tuple(TRUE_MED)); raise AssertionError("tampered observation accepted")
        except SystemExit as e: assert "observation mismatch" in str(e)
    finally:
        shutil.rmtree(tmp)


@test
def per_condition_reads_compare_json_in_plan_order():
    rep = fake_compare()["test_ood"]
    m, lo, hi = F6.per_condition(rep, "ddpm_A1 - ddpm_A0")
    assert np.allclose(m, -0.002 * np.arange(1, 9)) and np.allclose(hi - lo, 0.004)
    m3, _, _ = F6.per_condition(rep, "ddpm_A1 - ddpm_A9")                 # absent comparison -> all nan, no crash
    assert np.isnan(m3).all()


@test
def all_figures_and_tables_render():
    tmp = tempfile.mkdtemp()
    try:
        write_results(tmp); out = os.path.join(tmp, "fig"); os.makedirs(out)
        plt = F6.setup_mpl(); cmp, ana = fake_compare(), fake_analysis()
        meds = {s: F6.method_medians(tmp, s, BOX, tuple(TRUE_MED), n_boot=50) for s in F6.SPLITS}
        files = [F6.fig_attribution(plt, cmp, out), F6.fig_residual(plt, cmp, out), F6.fig_methods(plt, meds, out),
                 F6.fig_morphology(plt, ana, out), F6.fig_calibration(plt, ana, out)]
        for f in files:
            for ext in (".pdf", ".png"):
                g = f[:-4] + ext; assert os.path.getsize(g) > 5000, g
        # without A3 the attribution and residual figures still render (A3 is optional)
        F6.fig_attribution(plt, fake_compare(with_a3=False), out); F6.fig_residual(plt, fake_compare(with_a3=False), out)
        t = F6.tables_md(cmp, ana, meds)
        assert "| test_ood | -0.0090 [-0.0120, -0.0050] |" in t.replace("+", "") or "-0.0090" in t
        assert "holes (20)" in t and "maze" not in t                       # groups below MIN_FIELDS are left out
        assert t.count("**") >= 2 * 8 * 2                                  # best method bolded in every condition row
    finally:
        shutil.rmtree(tmp)


@test
def figure6_sampler_reproduces_eval_and_renders():
    import torch
    import posterior as P
    from ddpm import Diffusion, to_model
    rng = np.random.default_rng(0); g = np.arange(64) * 2 * np.pi / 64
    u = 0.6 + 0.2 * np.cos(g[:, None] + 2 * g[None, :]); v = 0.2 + 0.1 * np.sin(3 * g[:, None] - g[None, :])
    norm = dict(u_lo=0.2, u_hi=1.0, v_lo=0.0, v_hi=0.45)
    diff = Diffusion(1000); mu = torch.as_tensor(to_model(u[None], v[None], norm)).float()

    class Oracle(torch.nn.Module):
        def __init__(s): super().__init__(); s.ab = torch.as_tensor(diff.alpha_bar)
        def forward(s, x, t):
            ab = s.ab[t].to(x.dtype).view(-1, 1, 1, 1); return (1 - ab).sqrt() * (x - ab.sqrt() * mu) / (ab * 0.05 ** 2 + 1 - ab)

    ck = dict(norm=norm, model_cfg=dict(size=64))
    cfg = dict(zeta=0.1, lam=0.01, base=dict(steps=8, n_samples=4, mode="x0", batch=64, seed=0, spacing="uniform", eta=1.0))
    cond = (0.01, 0.1); idx = 4321; dev = torch.device("cpu")
    post = F6.draw_posterior(Oracle(), diff, ck, cfg, u, v, idx, cond, dev)
    assert post["A0"]["v"].shape == (4, 64, 64) and post["A1"]["est"].shape == (4, 2) and post["M"].shape == (64, 64)
    # same seeds as the evaluation predict_fn -> identical samples (the eval path is the reference)
    real = P.readout
    P.readout = lambda uu, vv: np.stack([uu.mean((1, 2)), vv.mean((1, 2))], 1)
    try:
        post2 = F6.draw_posterior(Oracle(), diff, ck, cfg, u, v, idx, cond, dev)
        from inverse_task import observe
        _, yv, M = observe(u[None], v[None], np.array([idx]), cond[0], cond[1], obs_seed=0)
        d = dict(config=dict(box=BOX))
        for arm in ("A0", "A1"):
            c = P.arm_config(arm, cfg["zeta"], cfg["lam"], cfg["base"])
            ref = P.make_predict_fn(Oracle(), diff, ck, d, c, dev, log=lambda *a: None)(None, yv, M, dict(noise_rel=cond[0], observed_frac=cond[1], obs_seed=0, idx=np.array([idx])))
            assert np.allclose(np.sort(ref["samples"][0], 0), np.sort(post2[arm]["est"], 0), rtol=1e-5, atol=1e-8), arm
    finally:
        P.readout = real
    # reproduction check against a saved per-sample row
    tmp = tempfile.mkdtemp()
    try:
        est = np.array([[0.025, 0.055], [0.026, 0.056], [0.024, 0.054], [np.nan, np.nan]])
        np.savez_compressed(os.path.join(tmp, "ddpm_A1_test_ood_per_sample.npz"), idx=np.array([idx, 7]), noise_rel=np.array([0.01, 0.01]),
                            observed_frac=np.array([0.1, 0.1]), obs_seed=np.array([0, 0]), F_hat=np.array([0.025, 0.0]), k_hat=np.array([0.055, 0.0]))
        assert F6.check_against_eval(tmp, "test_ood", idx, cond, est, BOX, lambda *a: None) is True
        assert F6.check_against_eval(tmp, "test_ood", idx, cond, est + 0.001, BOX, lambda *a: None) is False
        assert F6.check_against_eval(tmp, "test_ood", 999, cond, est, BOX, lambda *a: None) is None
        plt = F6.setup_mpl()
        post["A0"]["est"] = np.array([[0.024, 0.054], [0.025, 0.056], [0.026, 0.055], [0.023, 0.057]])
        post["A1"]["est"] = np.array([[0.025, 0.055], [0.0251, 0.0552], [0.0249, 0.0549], [np.nan, np.nan]])
        f = F6.fig_samples(plt, [dict(title="holes, 1% noise, 3% cov.", v_true=v, u_true=u, F=0.025, k=0.055, post=post)] * 2, BOX, tmp)
        assert os.path.getsize(f) > 5000
    finally:
        shutil.rmtree(tmp)


def fake_dataset(n=600):
    rng = np.random.default_rng(3)
    F = rng.uniform(*BOX["F"], n); k = rng.uniform(*BOX["k"], n)
    names = ["spots", "spot_array", "stripes", "labyrinth", "maze", "mixed", "holes", "other"]
    lab = rng.integers(0, len(names), n); sp = rng.choice([0, 0, 0, 1, 2, 3, -1], n)
    g = np.arange(64) * 2 * np.pi / 64
    v = np.stack([0.2 + 0.1 * np.sin((1 + i % 5) * g[:, None] - g[None, :]) for i in range(n)]).astype(np.float32)
    return dict(F=F, k=k, label=lab, split=sp, v=v, config=dict(box=BOX)), names


@test
def dataset_examples_are_typical_training_fields_and_figure_renders():
    d, names = fake_dataset()
    ex = F6.dataset_examples(d, names)
    assert [e["name"] for e in ex] == [t for t in F6.EXAMPLE_TYPES if t in names]
    for e in ex:
        sel = np.flatnonzero((d["label"] == names.index(e["name"])) & (d["split"] == 0))
        assert e["i"] in sel and d["split"][e["i"]] == 0                  # a training field of that morphology
        mF, mk = np.median(d["F"][sel]), np.median(d["k"][sel])
        dist = np.hypot((d["F"][sel] - mF) / WF, (d["k"][sel] - mk) / WK)
        assert np.isclose(np.hypot((e["F"] - mF) / WF, (e["k"] - mk) / WK), dist.min())   # nearest to the median (F, k)
    d2 = dict(d); d2["label"] = np.where(d["label"] == names.index("maze"), names.index("mixed"), d["label"])
    assert "maze" not in [e["name"] for e in F6.dataset_examples(d2, names)]             # absent morphology skipped
    tmp = tempfile.mkdtemp()
    try:
        f = F6.fig_dataset(F6.setup_mpl(), d, names, tmp); assert os.path.getsize(f) > 5000 and os.path.getsize(f[:-4] + ".png") > 5000
    finally:
        shutil.rmtree(tmp)


@test
def shift_figure_reads_compare_json_and_renders():
    rep = {}
    for s in (2, 4):
        for split in F6.SPLITS:
            rep.setdefault(f"stride{s}", {})[split] = {m: dict(median_stride=0.01 * (j + 1) * s, ci_median_stride=[0.008 * (j + 1) * s, 0.012 * (j + 1) * s],
                                                         median_random=0.009 * (j + 1) * s, ci_median_random=[0.007 * (j + 1) * s, 0.011 * (j + 1) * s])
                                                        for j, m in enumerate(F6.SHIFT_METHODS)}
            rep[f"stride{s}"][split]["DiD cnn_ens - ddpm_A1"] = dict(mean=0.01, ci=[0.0, 0.02])     # non-method keys are ignored
    tmp = tempfile.mkdtemp()
    try:
        f = F6.fig_shift(F6.setup_mpl(), rep, tmp); assert os.path.getsize(f) > 5000
        del rep["stride4"]["test_ood"]["pinn"]                                                    # a missing entry is skipped, not a crash
        F6.fig_shift(F6.setup_mpl(), rep, tmp)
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
