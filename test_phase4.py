#!/usr/bin/env python3
"""Phase 4 tests: augmentation, network symmetry, noise schedule, samplers (against analytic optimal denoisers),
normalisation, evaluation metrics, and a training/resume smoke test. Exit code 1 on any failure.

    python test_phase4.py                         # unit tests only (~1 min on CPU)
    python test_phase4.py --dataset gs_output_v12/gs_dataset.npz    # + training/resume smoke test on real data
"""
import os, sys, shutil, tempfile, traceback
import numpy as np
import torch

import ddpm
from ddpm import UNet, Diffusion, d4_shift, to_model, from_model
from ddpm_eval import nn_distance, radial_spectrum

torch.set_num_threads(max(1, os.cpu_count() or 1))
DATASET = sys.argv[sys.argv.index("--dataset") + 1] if "--dataset" in sys.argv else None
tests = []
def test(f): tests.append(f); return f


@test
def d4_shift_is_a_shared_pixel_permutation():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(16, 1, 12, 12); x2 = torch.cat([x, 3 * x + 1], 1)
    y = d4_shift(x2, g)
    assert torch.allclose(y[:, 1], 3 * y[:, 0] + 1), "u and v must get the same transform"
    for b in range(16):
        assert torch.equal(torch.sort(y[b, 0].flatten())[0], torch.sort(x[b, 0].flatten())[0]), "not a permutation"
        ok = any(torch.equal(torch.roll(torch.rot90(x[b, 0].T if t else x[b, 0], r), (i, j), (0, 1)), y[b, 0])
                 for t in (0, 1) for r in range(4) for i in range(12) for j in range(12))
        assert ok, "result is not a D4 symmetry + circular shift of the input"


@test
def unet_is_equivariant_to_periodic_shifts():
    torch.manual_seed(0); m = UNet(width=32, dropout=0.0, size=32).eval()
    with torch.no_grad():                                   # zero-initialised output layer would make this trivial
        for p in m.parameters(): p.add_(0.02 * torch.randn_like(p))
    x = torch.randn(2, 2, 32, 32); t = torch.tensor([10, 700])
    with torch.no_grad():
        a = torch.roll(m(x, t), (8, -16), (2, 3)); b = m(torch.roll(x, (8, -16), (2, 3)), t)
    assert a.abs().max() > 1e-3
    assert torch.allclose(a, b, atol=1e-4), f"max diff {float((a - b).abs().max()):.2e}: padding is not periodic somewhere"


@test
def cosine_schedule_and_inversion():
    D = Diffusion(1000); ab = D.alpha_bar
    assert np.all(np.diff(ab) < 0) and ab[0] > 0.999 and ab[-1] < 1e-4
    x0 = torch.randn(4, 2, 8, 8); eps = torch.randn_like(x0); t = torch.tensor([0, 10, 500, 900])          # x0_from_eps is ill-conditioned as alpha_bar -> 0
    assert torch.allclose(D.x0_from_eps(D.q_sample(x0, t, eps), t, eps), x0, atol=2e-3)


class Oracle(torch.nn.Module):
    """Exact epsilon-predictor for Gaussian data x0 ~ N(mu, s^2 I): eps* = sqrt(1-ab)(x_t - sqrt(ab) mu)/(ab s^2 + 1 - ab)."""
    def __init__(self, D, mu, s):
        super().__init__(); self.ab = torch.as_tensor(D.alpha_bar, dtype=torch.float64); self.mu, self.s = mu, s

    def forward(self, x, t):
        ab = self.ab[t].float().view(-1, 1, 1, 1)
        return (1 - ab).sqrt() * (x - ab.sqrt() * self.mu) / (ab * self.s ** 2 + 1 - ab)


@test
def samplers_recover_a_point_mass():
    D = Diffusion(1000); mu = torch.linspace(-0.9, 0.9, 2 * 8 * 8).view(1, 2, 8, 8)
    for kw in (dict(sampler="ddpm"), dict(sampler="ddim", steps=50, eta=0.0), dict(sampler="ddim", steps=50, eta=1.0),
               dict(sampler="ddim", steps=50, eta=0.0, spacing="quad")):
        x = D.sample(Oracle(D, mu, 0.0), 4, (2, 8, 8), torch.device("cpu"), clip=False, seed=1, **kw)
        assert torch.allclose(x, mu.expand_as(x), atol=1e-3), f"{kw}: max err {float((x - mu).abs().max()):.2e}"


@test
def samplers_reproduce_a_gaussian():
    D = Diffusion(1000); s = 0.3; mu = torch.zeros(1, 2, 16, 16)
    # DDIM with eta=1 under-disperses on coarse grids (std 0.285 at 100 steps, 0.297 at 500): use ddpm or eta=0 for evaluation
    for kw in (dict(sampler="ddpm"), dict(sampler="ddim", steps=100, eta=0.0), dict(sampler="ddim", steps=500, eta=1.0),
               dict(sampler="ddim", steps=100, eta=0.0, spacing="quad")):
        x = D.sample(Oracle(D, mu, s), 64, (2, 16, 16), torch.device("cpu"), clip=False, seed=2, **kw)
        assert abs(float(x.mean())) < 0.01 and abs(float(x.std()) - s) < 0.01, f"{kw}: mean {float(x.mean()):.4f} std {float(x.std()):.4f}"


@test
def ddim_timestep_spacings():
    D = Diffusion(1000)
    for sp in ("uniform", "quad"):
        t = D.timesteps(100, sp)
        assert len(t) == 100 and t[0] == 999 and t[-1] == 0 and np.all(np.diff(t) < 0), sp
    assert (D.timesteps(100, "quad") < 50).sum() > 3 * (D.timesteps(100, "uniform") < 50).sum()   # denser near t = 0


@test
def normalisation_roundtrip():
    rng = np.random.default_rng(0); u, v = rng.uniform(0.2, 1, (3, 8, 8)), rng.uniform(0, 0.5, (3, 8, 8))
    norm = dict(u_lo=0.2, u_hi=1.0, v_lo=0.0, v_hi=0.5); X = to_model(u, v, norm)
    assert X.shape == (3, 2, 8, 8) and X.min() >= -1 - 1e-6 and X.max() <= 1 + 1e-6
    u2, v2 = from_model(X, norm); assert np.allclose(u, u2, atol=1e-6) and np.allclose(v, v2, atol=1e-6)


@test
def nn_distance_is_shift_and_d4_invariant():
    rng = np.random.default_rng(0); B = rng.standard_normal((20, 2, 8, 8)).astype(np.float32)
    A = np.stack([np.roll(np.rot90(B[3], 1, (1, 2)).swapaxes(1, 2), (2, 5), (1, 2)), B[7] + 0.1]).astype(np.float32)
    d, arg = nn_distance(A, B, torch.device("cpu"), a_batch=1, b_batch=7)
    assert d[0] < 1e-3 and arg[0] == 3, (d, arg)
    assert abs(d[1] - 0.1) < 1e-3 and arg[1] == 7, (d, arg)
    # brute force on one random query
    q = rng.standard_normal((1, 2, 8, 8)).astype(np.float32); best = np.inf
    for b in B:
        for t in (0, 1):
            for r in range(4):
                s = np.rot90(q[0].swapaxes(1, 2) if t else q[0], r, (1, 2))
                for i in range(8):
                    for j in range(8): best = min(best, np.sqrt(np.mean((np.roll(s, (i, j), (1, 2)) - b) ** 2)))
    d, _ = nn_distance(q, B, torch.device("cpu")); assert abs(d[0] - best) < 1e-4, (d[0], best)


@test
def radial_spectrum_finds_the_mode():
    N = 32; x = np.arange(N); f = np.cos(2 * np.pi * 5 * x / N)[None, :, None] * np.ones((1, N, N))
    S = radial_spectrum(f); assert int(np.argmax(S[0])) == 5 and S[0, 0] < 1e-20 * S[0, 5]


@test
def train_resume_and_sample_smoke():
    if DATASET is None:
        print("    (skipped: pass --dataset to run the training smoke test)"); return
    from gray_scott import load_dataset
    d = load_dataset(DATASET); out = tempfile.mkdtemp()
    try:
        logs = []
        ddpm.train(d, out, steps=40, batch=8, width=32, eval_every=20, preview_every=0, device=torch.device("cpu"), log=logs.append)
        assert os.path.exists(os.path.join(out, "best_ema.pt")) and os.path.exists(os.path.join(out, "last.pt"))
        ddpm.train(d, out, steps=60, batch=8, width=32, eval_every=20, preview_every=0, device=torch.device("cpu"), log=logs.append)
        assert any("resumed from" in l and "step 40" in l for l in logs), logs
        m, D, ck = ddpm.load_model(os.path.join(out, "best_ema.pt"), torch.device("cpu"))
        x = D.sample(m, 2, (2, 64, 64), torch.device("cpu"), sampler="ddim", steps=5)
        assert x.shape == (2, 2, 64, 64) and torch.isfinite(x).all() and x.abs().max() <= 1.0 + 1e-5
        assert ck["dataset_id"] and ck["norm"]["u_hi"] > ck["norm"]["u_lo"]
    finally:
        shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    n_ok = 0
    for f in tests:
        try:
            f(); n_ok += 1; print(f"[ok]   {f.__name__}")
        except Exception:
            print(f"[FAIL] {f.__name__}"); traceback.print_exc()
    print(f"{n_ok}/{len(tests)} tests passed")
    sys.exit(0 if n_ok == len(tests) else 1)
