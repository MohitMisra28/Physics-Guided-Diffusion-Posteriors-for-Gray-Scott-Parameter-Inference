#!/usr/bin/env python3
"""Tests for the A3 random-direction control (amendment 3). Analytic Gaussian 'oracle' priors replace the network.

    python test_a3.py                                             (synthetic fields; no dataset needed)
    python test_a3.py --dataset gs_output_v12/gs_dataset.npz      (real train steady states as the prior means)

Run test_phase5.py as well: A0, A1 and A2 must be unchanged (15/15).
"""
import argparse, json, os, shutil, sys, tempfile, traceback
import numpy as np
import torch

import posterior as P
import run_phase5 as R
from ddpm import Diffusion

CPU = torch.device("cpu")
BOX = dict(F=[0.020, 0.035], k=[0.045, 0.065])
tests = []
def test(f): tests.append(f); return f


def load_fields():
    a = argparse.ArgumentParser(); a.add_argument("--dataset"); dataset = a.parse_known_args()[0].dataset
    if dataset:
        from phase3_common import load, stationary_split
        from ddpm import to_model
        d = load(dataset); tr = stationary_split(d, "train")[:4]
        norm = dict(u_lo=float(d["norm"]["u_min"]), u_hi=float(d["norm"]["u_max"]), v_lo=float(d["norm"]["v_min"]), v_hi=float(d["norm"]["v_max"]))
        return to_model(d["u"][tr].astype(np.float64), d["v"][tr].astype(np.float64), norm).astype(np.float64), norm, "dataset"
    rng = np.random.default_rng(0); g = np.arange(64) * 2 * np.pi / 64
    X = np.zeros((4, 2, 64, 64))
    for i in range(4):                                       # smooth periodic fields in [-0.9, 0.9]
        for c in range(2):
            f = sum(rng.normal() * np.cos(a * g[:, None] + b * g[None, :] + rng.uniform(0, 6.3))
                    for a, b in ((1, 2), (3, 1), (2, 4), (5, 3)))
            X[i, c] = 0.9 * f / np.abs(f).max()
    return X, dict(u_lo=0.2, u_hi=1.0, v_lo=0.0, v_hi=0.45), "synthetic"


X, NORM, SOURCE = load_fields()


class Oracle(torch.nn.Module):
    """Exact eps-predictor for x0 ~ N(mu, s^2 I)."""
    def __init__(self, diff, mu, s):
        super().__init__(); self.ab = torch.as_tensor(diff.alpha_bar); self.mu = mu; self.s = s

    def forward(self, x, t):
        ab = self.ab[t].to(x.dtype).view(-1, 1, 1, 1)
        return (1 - ab).sqrt() * (x - ab.sqrt() * self.mu) / (ab * self.s ** 2 + 1 - ab)


def run(lam_phys=0.0, lam_smooth=0.0, lam_rand=0.0, mode="x0", eta=1.0, steps=30, trace=None, rd_tag=P.RAND_DIR_TAG, zeta=0.3):
    diff = Diffusion(1000); xs = torch.as_tensor(X[:2]).float().repeat_interleave(4, 0)
    model = Oracle(diff, xs, 0.05)
    M = torch.as_tensor(np.random.default_rng(1).random((8, 64, 64)) < 0.3).float(); y = xs[:, 1] * M
    xT = torch.cat([P.initial_noise(0, 0, i, 4, (2, 64, 64)) for i in range(2)])
    nz = P.StepNoise(0, 0, [0, 1], 4, (2, 64, 64)) if eta > 0 else None
    rd = P.StepNoise(0, 0, [0, 1], 4, (2, 64, 64), tag=rd_tag) if lam_rand > 0 else None
    return P.guided_sample(model, diff, xT, y, M, NORM, zeta, lam_phys, lam_smooth, steps, mode, trace=trace, eta=eta, noise=nz,
                           lam_rand=lam_rand, rand_dir=rd)


@test
def arm_configs():
    for arm, key in (("A1", "lam_phys"), ("A2", "lam_smooth"), ("A3", "lam_rand")):
        c = P.arm_config(arm, 0.1, 0.01, dict(lam_rand=5.0, lam_phys=5.0))   # base values must be overridden
        assert c[key] == 0.01 and all(c[k] == 0.0 for k in ("lam_phys", "lam_smooth", "lam_rand") if k != key), c
    c0 = P.arm_config("A0", 0.1, 0.01)
    assert c0["lam_phys"] == c0["lam_smooth"] == c0["lam_rand"] == 0.0 and c0["zeta"] == 0.1
    assert "A3" in P.ARMS and P.DEFAULTS["lam_rand"] == 0.0


@test
def a3_has_a1s_step_norms_in_both_modes():
    for mode in ("x0", "net"):
        t1, t3 = {}, {}
        run(lam_phys=0.05, mode=mode, trace=t1); run(lam_rand=0.05, mode=mode, trace=t3)
        assert len(t1["phys"]) == len(t3["rand"]) == 29, (len(t1["phys"]), len(t3["rand"]))
        for a, b in zip(t1["phys"], t3["rand"]): assert np.allclose(a, b, rtol=1e-5, atol=1e-9), (mode, a, b)
        assert max(a.max() for a in t3["rand"]) > 0 and t3["phys"] == [] and t3["smooth"] == []
        assert len(t3["obs"]) == len(t1["obs"])                                   # observation guidance still active


@test
def a3_direction_is_random_not_physics():
    diff = Diffusion(1000); x = torch.as_tensor(X[:2]).float().repeat_interleave(4, 0)
    leaf = (x + 0.05 * torch.randn(x.shape, generator=torch.Generator().manual_seed(3))).requires_grad_(True)
    gp = torch.autograd.grad(P.physics_loss(leaf, NORM).sum(), leaf)[0]
    r = P.StepNoise(0, 0, [0, 1], 4, (2, 64, 64), tag=P.RAND_DIR_TAG)(0)
    nrm = lambda a: a.pow(2).sum((1, 2, 3)).sqrt()
    cos = (gp * r).sum((1, 2, 3)) / (nrm(gp) * nrm(r))
    assert cos.abs().max() < 0.05, cos                                            # ~1/sqrt(8192) for random directions
    x0, x1, x3 = run(), run(lam_phys=0.05), run(lam_rand=0.05)
    assert (x3 - x0).abs().max() > 1e-4 and (x3 - x1).abs().max() > 1e-4


@test
def a3_requires_rand_dir_and_a0_never_draws_it():
    try:
        diff = Diffusion(1000); xs = torch.zeros(2, 2, 64, 64)
        P.guided_sample(Oracle(diff, xs, 0.3), diff, torch.randn(2, 2, 64, 64), xs[:, 1], xs[:, 1], NORM, 0.3, steps=3, lam_rand=0.1)
        raise AssertionError("lam_rand > 0 without rand_dir accepted")
    except ValueError as e:
        assert "rand_dir" in str(e)
    diff = Diffusion(1000); xs = torch.as_tensor(X[:2]).float().repeat_interleave(4, 0); model = Oracle(diff, xs, 0.05)
    M = torch.ones(8, 64, 64); xT = torch.cat([P.initial_noise(0, 0, i, 4, (2, 64, 64)) for i in range(2)])
    def boom(i): raise AssertionError("rand_dir called with lam_rand = 0")
    a = P.guided_sample(model, diff, xT, xs[:, 1], M, NORM, 0.3, 0.05, 0.0, 10, "x0")
    b = P.guided_sample(model, diff, xT, xs[:, 1], M, NORM, 0.3, 0.05, 0.0, 10, "x0", lam_rand=0.0, rand_dir=boom)
    assert torch.equal(a, b)


@test
def random_streams_are_paired_independent_and_batch_invariant():
    rd = lambda idxs, s=0: P.StepNoise(0, s, idxs, 2, (2, 8, 8), tag=P.RAND_DIR_TAG)
    a, b = rd([3, 7]), rd([7])
    for i in range(3): assert torch.equal(a(i)[2:], b(i)), "random direction depends on batch composition"
    assert not torch.equal(rd([7])(0), rd([7], s=1)(0)), "obs_seed does not change the random direction"
    assert not torch.equal(rd([7])(0), P.StepNoise(0, 0, [7], 2, (2, 8, 8))(0)), "A3 reuses the eta-noise stream"
    assert not torch.equal(rd([7])(0), P.initial_noise(0, 0, 7, 2, (2, 8, 8))), "A3 reuses the x_T stream"
    assert torch.equal(P.StepNoise(0, 0, [7], 2, (2, 8, 8))(0), P.StepNoise(0, 0, [7], 2, (2, 8, 8), tag=56)(0)), "eta-noise stream changed"
    g = torch.Generator().manual_seed(int(np.random.SeedSequence([0, 0, 7, 55]).generate_state(1)[0]))
    assert torch.equal(P.initial_noise(0, 0, 7, 2, (2, 8, 8)), torch.randn((2, 2, 8, 8), generator=g)), "x_T stream changed"
    x_a, x_b = run(lam_rand=0.05), run(lam_rand=0.05)
    assert torch.equal(x_a, x_b), "A3 is not deterministic"


@test
def predict_fn_a3_batch_invariance():
    diff = Diffusion(1000); mu = torch.as_tensor(X.mean(0, keepdims=True)).float(); model = Oracle(diff, mu, 0.5)
    ck = dict(norm=NORM, model_cfg=dict(size=64)); d = dict(config=dict(box=BOX))
    idx = np.array([11, 12, 13]); rng = np.random.default_rng(0)
    from ddpm import from_model
    _, V = from_model(X[:3], NORM); M = rng.random((3, 64, 64)) < 0.5; yv = np.where(M, V, np.nan)
    cond = dict(noise_rel=0, observed_frac=0.5, obs_seed=0, idx=idx); real = P.readout
    P.readout = lambda u, v: np.stack([u.mean((1, 2)) + u[:, 3, 5], v.mean((1, 2)) + v[:, 7, 2]], 1)
    try:
        go = lambda arm, **k: P.make_predict_fn(model, diff, ck, d, {**P.arm_config(arm, 0.3, 0.05, dict(steps=6, n_samples=4, mode="x0", eta=1.0, batch=4)), **k},
                                                CPU, log=lambda *a: None)(None, yv, M, cond)["samples"]
        s3b, s3, s1, s0 = go("A3", batch=12), go("A3"), go("A1"), go("A0")
    finally:
        P.readout = real
    assert np.allclose(s3b, s3, rtol=1e-5, atol=1e-7), "A3 results depend on batch composition"
    assert np.abs(s3 - s0).max() > 1e-4 and np.abs(s3 - s1).max() > 1e-4


def _fake_results(r, arms, split="test_interp"):
    rng = np.random.default_rng(5); n = 40; idx = np.repeat(np.arange(100, 120), 2); nz = np.tile([0.01, 0.1], 20)
    F = rng.uniform(*BOX["F"], n); k = rng.uniform(*BOX["k"], n)
    shift = dict(ddpm_A0=0.02, ddpm_A1=0.01, ddpm_A2=0.05, ddpm_A3=0.02)
    for m in arms:
        e = shift[m] + 0.002 * rng.standard_normal(n)
        np.savez_compressed(os.path.join(r, f"{m}_{split}_per_sample.npz"), noise_rel=nz, observed_frac=np.ones(n), obs_seed=np.zeros(n, int),
                            idx=idx, F=F, k=k, F_hat=F + e * 0.015, k_hat=k, ok=np.ones(n, bool), fingerprint=np.array([f"fp{i}" for i in range(n)]))


@test
def compare_reports_a3_without_touching_the_primary_verdict():
    tmp = tempfile.mkdtemp()
    try:
        ns = argparse.Namespace(splits="test_interp", results=tmp); d = dict(config=dict(box=BOX))
        _fake_results(tmp, ("ddpm_A0", "ddpm_A1", "ddpm_A2"))
        R.cmd_compare(ns, d, lambda *a: None)
        rep = json.load(open(os.path.join(tmp, "phase5_compare.json")))["test_interp"]
        assert rep["verdict"].startswith("physics guidance helps") and "verdict_A3" not in rep and "ddpm_A1 - ddpm_A3" not in rep
        _fake_results(tmp, ("ddpm_A3",))
        R.cmd_compare(ns, d, lambda *a: None)
        rep2 = json.load(open(os.path.join(tmp, "phase5_compare.json")))["test_interp"]
        assert rep2["verdict"] == rep["verdict"] and rep2["ddpm_A1 - ddpm_A0"] == rep["ddpm_A1 - ddpm_A0"]
        assert rep2["ddpm_A1 - ddpm_A3"]["n"] == 40 and abs(rep2["ddpm_A1 - ddpm_A3"]["mean"] + 0.01) < 0.003
        assert rep2["verdict_A3"].startswith("physics direction specific") and "ddpm_A3 - ddpm_A0" in rep2
    finally:
        shutil.rmtree(tmp)


@test
def a3_verdict_rule():
    assert R.a3_verdict([-0.02, -0.001]).startswith("physics direction specific")
    assert R.a3_verdict([-0.02, 0.001]).startswith("no evidence")
    assert R.a3_verdict([0.001, 0.02]).startswith("random direction")


if __name__ == "__main__":
    print(f"fields: {SOURCE}")
    n_ok = 0
    for f in tests:
        try:
            f(); n_ok += 1; print(f"[ok]   {f.__name__}", flush=True)
        except Exception:
            print(f"[FAIL] {f.__name__}"); traceback.print_exc()
    print(f"{n_ok}/{len(tests)} tests passed")
    sys.exit(0 if n_ok == len(tests) else 1)
