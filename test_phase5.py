#!/usr/bin/env python3
"""Phase 5 tests. Analytic Gaussian 'oracle' priors stand in for the trained network where exact behaviour is needed.

    python test_phase5.py --dataset gs_output_v12/gs_dataset.npz [--ckpt models/ddpm/best_ema.pt]

Uses real dataset fields for the physics checks. The CLI integration test needs a DDPM checkpoint trained on this
dataset; without --ckpt (or if the file is missing) it is skipped, so the tests can run before Phase 4 training ends.
"""
import os, sys, json, shutil, subprocess, tempfile, traceback
import numpy as np
import torch

import posterior as P
from ddpm import Diffusion, to_model, from_model
from inverse_task import ls_uv, steady_residual
from phase3_common import load, stationary_split

torch.set_num_threads(max(1, os.cpu_count() or 1))
arg = lambda k, dflt=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else dflt
DATASET = arg("--dataset"); CKPT = arg("--ckpt", "models/ddpm/best_ema.pt")
if DATASET is None: raise SystemExit("usage: python test_phase5.py --dataset gs_output_v12/gs_dataset.npz [--ckpt ...]")
d = load(DATASET)
tr = stationary_split(d, "train")[:4]
NORM = dict(u_lo=float(d["norm"]["u_min"]), u_hi=float(d["norm"]["u_max"]), v_lo=float(d["norm"]["v_min"]), v_hi=float(d["norm"]["v_max"]))
U, V = d["u"][tr].astype(np.float64), d["v"][tr].astype(np.float64)
X = to_model(U, V, NORM).astype(np.float64)                     # real steady states, normalised
CPU = torch.device("cpu")
tests = []
def test(f): tests.append(f); return f


class Oracle(torch.nn.Module):
    """Exact eps-predictor for x0 ~ N(mu, s^2 I)."""
    def __init__(self, diff, mu, s):
        super().__init__(); self.ab = torch.as_tensor(diff.alpha_bar); self.mu = mu; self.s = s

    def forward(self, x, t):
        ab = self.ab[t].to(x.dtype).view(-1, 1, 1, 1)
        return (1 - ab).sqrt() * (x - ab.sqrt() * self.mu) / (ab * self.s ** 2 + 1 - ab)


@test
def physics_loss_equals_steady_residual_at_ls_uv():
    x = torch.as_tensor(X); L = P.physics_loss(x, NORM).numpy()
    for i in range(len(X)):
        u, v = from_model(X[i:i + 1], NORM); r = ls_uv(u[0], v[0])
        ref = steady_residual(u[0], v[0], r["F"], r["k"]) ** 2
        assert abs(L[i] - ref) <= 1e-8 * ref + 1e-20, (L[i], ref)


@test
def profiled_params_match_ls_uv_and_truth():
    u, v = P.to_phys(torch.as_tensor(X), NORM); F, k = P.profile_params(u, v)
    for i in range(len(X)):
        r = ls_uv(U[i], V[i])
        assert abs(F[i].item() - r["F"]) < 1e-10 and abs(k[i].item() - r["k"]) < 1e-10
        assert abs(F[i].item() - d["F"][tr[i]]) < 1e-3 and abs(k[i].item() - d["k"][tr[i]]) < 1e-3     # clean steady state -> truth


@test
def profile_gradient_equals_fixed_param_gradient():
    """Envelope theorem: profiling (F, k) does not change the gradient (the profile minimises the numerator)."""
    x = torch.as_tensor(X + 0.01 * np.random.default_rng(0).standard_normal(X.shape)).requires_grad_(True)
    g1 = torch.autograd.grad(P.physics_loss(x, NORM).sum(), x)[0]
    u, v = P.to_phys(x, NORM); F, k = (t.detach().view(-1, 1, 1) for t in P.profile_params(u, v))
    uvv = u * v * v; ru = P.DU * P.lap(u) - uvv + F * (1 - u); rv = P.DV * P.lap(v) + uvv - (F + k) * v
    L2 = ((ru ** 2 + rv ** 2).mean((1, 2)) / 2) / ((uvv ** 2).mean((1, 2)).detach() + 1e-30)
    g2 = torch.autograd.grad(L2.sum(), x)[0]
    assert torch.allclose(g1, g2, rtol=1e-7, atol=1e-12 * g2.abs().max().item())


def _oracle_run(zeta, lam_phys=0.0, lam_smooth=0.0, s=0.05, frac=0.3, steps=50, mode="net", trace=None):
    diff = Diffusion(1000); x_star = torch.as_tensor(X[:2]).float()
    model = Oracle(diff, x_star.repeat_interleave(4, 0), s)                     # prior centred on true steady states
    rng = np.random.default_rng(1); M = torch.as_tensor(rng.random((8, 64, 64)) < frac).float()
    y = x_star[:, 1].repeat_interleave(4, 0) * M
    xT = torch.cat([P.initial_noise(0, 0, i, 4, (2, 64, 64)) for i in range(2)])
    x = P.guided_sample(model, diff, xT, y, M, NORM, zeta, lam_phys, lam_smooth, steps, mode, trace=trace)
    return x, x_star.repeat_interleave(4, 0), M


@test
def observation_guidance_pulls_samples_to_the_data():
    x0, xs, M = _oracle_run(0.0); x1, _, _ = _oracle_run(0.3)
    e = lambda x: float((((x[:, 1] - xs[:, 1]) ** 2 * M).sum() / M.sum()).sqrt())
    assert e(x1) < 0.5 * e(x0), (e(x0), e(x1))
    assert x1.abs().max() <= 1.0 + 1e-6


@test
def physics_guidance_lowers_the_residual():
    xa, _, _ = _oracle_run(0.3); xp, _, _ = _oracle_run(0.3, lam_phys=0.3)
    ra, rp = P.physics_loss(xa.double(), NORM).sqrt(), P.physics_loss(xp.double(), NORM).sqrt()
    assert rp.median() < 0.5 * ra.median(), (float(ra.median()), float(rp.median()))


@test
def a1_and_a2_steps_have_identical_norms():
    t1, t2 = {}, {}
    _oracle_run(0.3, lam_phys=0.2, trace=t1); _oracle_run(0.3, lam_smooth=0.2, trace=t2)
    assert len(t1["phys"]) == len(t2["smooth"]) > 0
    for a, b in zip(t1["phys"], t2["smooth"]): assert np.allclose(a, b, rtol=1e-5), (a, b)
    for a, b in zip(t1["obs"], t2["obs"][:1]): assert np.allclose(a, b, rtol=1e-5)          # same obs schedule
    assert t1["phys"][-1].max() < 0.05 * max(a.max() for a in t1["phys"])                    # vanishes as sigma -> 0
    # (at t = T-1 the Tweedie estimate is fully clamped, so the first step carries no gradient: expected)


@test
def quad_spacing_guides_and_is_used():
    x0, xs, M = _oracle_run(0.0); t = {}
    diff = Diffusion(1000); x_star = torch.as_tensor(X[:2]).float(); model = Oracle(diff, x_star.repeat_interleave(4, 0), 0.05)
    Mq = torch.as_tensor(np.random.default_rng(1).random((8, 64, 64)) < 0.3).float(); y = x_star[:, 1].repeat_interleave(4, 0) * Mq
    xT = torch.cat([P.initial_noise(0, 0, i, 4, (2, 64, 64)) for i in range(2)])
    xq = P.guided_sample(model, diff, xT, y, Mq, NORM, 0.3, 0.0, 0.0, 50, "net", trace=t, spacing="quad")
    e = lambda x: float((((x[:, 1] - xs[:, 1]) ** 2 * M).sum() / M.sum()).sqrt())
    assert len(t["obs"]) == 49, len(t["obs"])            # no guidance at the final step (sigma = 0)
    assert e(xq) < 0.5 * e(x0), (e(xq), e(x0))


@test
def stochastic_guided_sampler_matches_phase4_sampler():
    """With no guidance, guided_sample(eta) must reproduce Diffusion.sample(ddim, eta) exactly when fed the same noise."""
    diff = Diffusion(1000); mu = torch.as_tensor(X[:1]).float(); model = Oracle(diff, mu, 0.3)
    y = torch.zeros(3, 64, 64); M = torch.zeros(3, 64, 64)
    for eta in (0.0, 0.5, 1.0):
        for sp in ("uniform", "quad"):
            ref = diff.sample(model, 3, (2, 64, 64), CPU, sampler="ddim", steps=20, eta=eta, clip=True, seed=4, spacing=sp)
            g = torch.Generator().manual_seed(4); xT = torch.randn((3, 2, 64, 64), generator=g)
            nz = (lambda i: torch.randn((3, 2, 64, 64), generator=g)) if eta > 0 else None
            x = P.guided_sample(model, diff, xT, y, M, NORM, 0.0, 0.0, 0.0, 20, "net", spacing=sp, eta=eta, noise=nz)
            err = float((x - ref).abs().max())
            assert err < 1e-4, f"eta {eta} {sp}: max diff {err:.2e}"
    try:
        P.guided_sample(model, diff, xT, y, M, NORM, 0.3, 0.0, 0.0, 5, "net", eta=1.0); raise AssertionError("eta>0 without noise accepted")
    except ValueError: pass


@test
def step_noise_is_paired_and_batch_invariant():
    a = P.StepNoise(0, 0, [3, 7], 2, (2, 8, 8)); b = P.StepNoise(0, 0, [7], 2, (2, 8, 8)); c = P.StepNoise(0, 1, [7], 2, (2, 8, 8))
    for i in range(3):
        za, zb, zc = a(i), b(i), c(i)
        assert za.shape == (4, 2, 8, 8) and torch.equal(za[2:], zb), "field noise depends on batch composition"
        assert not torch.equal(zb, zc), "obs_seed does not change the step noise"
    assert not torch.equal(P.StepNoise(0, 0, [7], 2, (2, 8, 8))(0), P.initial_noise(0, 0, 7, 2, (2, 8, 8))), "step noise reuses x_T stream"
    try:
        b(5); raise AssertionError("out-of-order draw accepted")
    except AssertionError as e:
        assert "once per step" in str(e)


@test
def x0_mode_also_guides():
    x0, xs, M = _oracle_run(0.0, mode="x0"); x1, _, _ = _oracle_run(0.3, mode="x0")
    e = lambda x: float((((x[:, 1] - xs[:, 1]) ** 2 * M).sum() / M.sum()).sqrt())
    assert e(x1) < 0.5 * e(x0)


@test
def initial_noise_is_a_function_of_seed_obs_seed_field():
    a = P.initial_noise(0, 0, 17, 4, (2, 8, 8)); b = P.initial_noise(0, 0, 17, 4, (2, 8, 8))
    assert torch.equal(a, b)
    assert not torch.equal(a, P.initial_noise(0, 1, 17, 4, (2, 8, 8))) and not torch.equal(a, P.initial_noise(0, 0, 18, 4, (2, 8, 8)))


@test
def readout_recovers_truth_on_clean_fields_and_flags_failures():
    est = P.readout(U, V)
    assert np.allclose(est[:, 0], d["F"][tr], atol=1e-3) and np.allclose(est[:, 1], d["k"][tr], atol=1e-3)
    bad = P.readout(np.ones((1, 64, 64)), np.zeros((1, 64, 64)))
    assert np.isnan(bad).all()


@test
def predict_fn_contract_and_batch_invariance():
    diff = Diffusion(1000); mu = torch.as_tensor(X.mean(0, keepdims=True)).float()
    model = Oracle(diff, mu, 0.5)
    ck = dict(norm=NORM, model_cfg=dict(size=64))
    idx = tr[:3]; rng = np.random.default_rng(0)
    M = rng.random((3, 64, 64)) < 0.5; yv = np.where(M, V[:3], np.nan)
    cfg = dict(steps=5, n_samples=4, zeta=0.3, batch=4)
    diag = []
    out_b = P.make_predict_fn(model, diff, ck, d, dict(cfg, batch=12), CPU, diag=diag, log=lambda *a: None)(None, yv, M, dict(noise_rel=0, observed_frac=0.5, obs_seed=0, idx=idx))
    out_1 = P.make_predict_fn(model, diff, ck, d, cfg, CPU, log=lambda *a: None)(None, yv, M, dict(noise_rel=0, observed_frac=0.5, obs_seed=0, idx=idx))
    assert out_b["samples"].shape == (3, 4, 2) and out_b["F_hat"].shape == (3,)
    ok = out_b["ok"]
    assert np.allclose(out_b["samples"][ok], out_1["samples"][ok], rtol=1e-4, atol=1e-7), "results depend on batch composition"
    # eta > 0: per-step noise must also be batch-invariant. The read-out is swapped for a raw-field summary here
    # (an oracle prior after 5 steps is no steady state, so ls_uv would fail and hide any difference).
    cond = dict(noise_rel=0, observed_frac=0.5, obs_seed=0, idx=idx); real = P.readout
    P.readout = lambda u, v: np.stack([u.mean((1, 2)) + u[:, 3, 5], v.mean((1, 2)) + v[:, 7, 2]], 1)
    try:
        run = lambda **k: P.make_predict_fn(model, diff, ck, d, dict(cfg, **k), CPU, log=lambda *a: None)(None, yv, M, cond)["samples"]
        s_b, s_1, s_0 = run(batch=12, eta=1.0), run(eta=1.0), run(eta=0.0)
    finally:
        P.readout = real
    assert np.allclose(s_b, s_1, rtol=1e-4, atol=1e-6), "eta>0 results depend on batch composition"
    assert np.abs(s_1 - s_0).max() > 1e-3, "eta>0 gave the eta=0 result"
    assert len(diag) == 3 and set(diag[0]) >= {"residual", "obs_rmse_rel", "recon_v_rel", "recon_u_rel", "raps_v", "readout_fail"}
    try:
        P.make_predict_fn(model, diff, ck, d, cfg, CPU)(V[:3], yv, M, dict(noise_rel=0, observed_frac=0.5, obs_seed=0, idx=idx))
        raise AssertionError("u was accepted")
    except AssertionError as e:
        assert "u must not be observed" in str(e)


@test
def preregistered_plan_conditions():
    import argparse, run_phase5 as R
    ns = lambda **k: argparse.Namespace(**{**dict(noise=None, frac=None, conds=None), **k})
    assert R.conds_arg(ns()) == R.EVAL_CONDS and len(R.EVAL_CONDS) == 8 and set(R.EVAL_CONDS) <= set(R.PINN_GRID)
    assert len(R.conds_arg(ns(conds="all16"))) == 16
    assert R.conds_arg(ns(conds="0.01:1,0.1:0.03")) == ((0.01, 1.0), (0.1, 0.03))
    assert R.conds_arg(ns(noise="0.01", frac="1.0,0.5")) == ((0.01, 1.0), (0.01, 0.5))
    assert set(R.TUNE_COND) <= set(R.PINN_GRID) and len(R.TUNE_COND) == 5


@test
def cli_pilot_tune_eval_compare_smoke():
    if not os.path.exists(CKPT):
        print(f"    (skipped: no checkpoint at {CKPT}; rerun after Phase 4 training)"); return
    here = os.path.dirname(os.path.abspath(__file__)); tmp = tempfile.mkdtemp()
    try:
        os.makedirs(os.path.join(tmp, "audit_out"))
        common = ["--dataset", os.path.abspath(DATASET), "--ckpt", os.path.abspath(CKPT), "--out-dir", os.path.join(tmp, "models"),
                  "--results", os.path.join(tmp, "results"), "--index-dir", os.path.join(tmp, "audit_out"), "--device", "cpu"]
        run = lambda *x: subprocess.run([sys.executable, os.path.join(here, "run_phase5.py"), *x, *common], check=True,
                                        capture_output=True, text=True, cwd=here)
        r = run("pilot", "--pilot-fields", "2", "--steps", "3", "--n-samples", "2", "--batch", "4")
        pil = json.load(open(os.path.join(tmp, "models", "phase5_pilot.json")))
        assert pil["recommended"] in ("net", "x0") and set(pil["runs"]) == {"A0_x0", "A1_x0", "A0_net", "A1_net"}
        tune = ["tune", "--tune-fields", "2", "--steps", "3", "--n-samples", "2", "--zetas", "0.1,0.3", "--lams", "0.1", "--spacing", "quad", "--eta", "1"]
        run(*tune, "--batch", "4")
        cfg = json.load(open(os.path.join(tmp, "models", "phase5_config.json")))
        assert cfg["split"] == "val" and cfg["zeta"] in (0.1, 0.3) and cfg["lam"] == 0.1 and cfg["base"]["spacing"] == "quad"
        assert cfg["base"]["eta"] == 1.0
        r = run(*tune, "--batch", "2")
        assert "(cached)" in r.stdout                                  # batch size does not invalidate the cache
        run("eval", "--splits", "test_interp", "--max-fields", "2", "--noise", "0.01", "--frac", "1.0,0.5", "--batch", "4")
        for arm in ("A0", "A1", "A2"):
            s = json.load(open(os.path.join(tmp, "results", f"ddpm_{arm}_test_interp_summary.json")))
            assert len(s["summary"]) == 2 and s["phase5_config"]["zeta"] == cfg["zeta"]
            z = np.load(os.path.join(tmp, "results", f"ddpm_{arm}_test_interp_per_sample.npz"))
            assert np.isfinite(z["qF"]).all() and len(z["idx"]) == 4
        r = run("compare", "--splits", "test_interp")
        rep = json.load(open(os.path.join(tmp, "results", "phase5_compare.json")))["test_interp"]
        assert rep["ddpm_A1 - ddpm_A0"]["n"] == 4 and "verdict" in rep
        # tampered observations must be refused
        p = os.path.join(tmp, "results", "ddpm_A2_test_interp_per_sample.npz"); z = dict(np.load(p))
        z["fingerprint"] = np.array(["x" * 12] * len(z["fingerprint"])); np.savez_compressed(p, **z)
        r = subprocess.run([sys.executable, os.path.join(here, "run_phase5.py"), "compare", "--splits", "test_interp", *common],
                           capture_output=True, text=True, cwd=here)
        assert r.returncode != 0 and "observation mismatch" in (r.stdout + r.stderr)
    except subprocess.CalledProcessError as e:
        raise AssertionError(f"CLI failed:\n{e.stdout[-3000:]}\n{e.stderr[-3000:]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    n_ok = 0
    for f in tests:
        try:
            f(); n_ok += 1; print(f"[ok]   {f.__name__}", flush=True)
        except Exception:
            print(f"[FAIL] {f.__name__}"); traceback.print_exc()
    print(f"{n_ok}/{len(tests)} tests passed")
    sys.exit(0 if n_ok == len(tests) else 1)
