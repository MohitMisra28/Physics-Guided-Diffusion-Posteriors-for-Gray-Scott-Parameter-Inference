"""Phase 3 PINN and CNN->PINN hybrid for steady-state Gray-Scott parameter inference (one network per observed field,
many fields fitted in parallel on the GPU).

Per field:
  * representation: coordinate MLP on the 64x64 grid with fixed periodic Fourier features (exactly periodic, like the data)
    -> (u, v) in (0, 1) via sigmoid
  * unknowns: network weights and (F, k), bounded to the sampling box via a sigmoid (same prior knowledge as the bounded
    LS baselines and the CNN, which is trained on the box)
  * loss = data term on OBSERVED pixels only (v; plus u for the u,v reference variant)
           + lambda * physics term: relative steady-state residual with the SAME discrete operator as the generator
             (5-point periodic Laplacian, Du=0.16, Dv=0.08), i.e. inverse_task.steady_residual squared
  * schedule (3 phases): (1) data-only warm-up; (2) physics warm-up with (F, k) still frozen, so the unobserved u is learned
    from the physics before the parameters may move; (3) joint optimisation of network and (F, k).
    Without phase 2 the joint phase starts with u at its initial guess, and the wrong u drives F far from the truth
    (diagnosed on true steady states: started AT the true (F,k), the 2-phase schedule ended 0.063 box widths away).
  * hybrid: identical, except (F, k) are initialised from the CNN-ensemble mean instead of the box centre
Hyperparameters (lambda, steps, width) are chosen on the VAL split only (run_phase3.py tune-pinn).
"""
import math, time
import numpy as np
import torch
from phase3_common import params_to_unit, unit_to_params

DU, DV = 0.16, 0.08


def lap(a):
    """5-point periodic Laplacian on the last two dims (identical to gray_scott.laplacian, dx = 1)."""
    return torch.roll(a, 1, -1) + torch.roll(a, -1, -1) + torch.roll(a, 1, -2) + torch.roll(a, -1, -2) - 4 * a


def fourier_features(N, n_freq=128, max_freq=16, seed=0, device="cpu"):
    """Fixed integer 2-D frequencies (exactly periodic on the N x N torus), radius-stratified up to max_freq cycles/domain."""
    rng = np.random.default_rng(seed)
    r = np.sqrt(rng.uniform(0, 1, n_freq)) * max_freq; th = rng.uniform(0, 2 * np.pi, n_freq)
    K = np.unique(np.stack([np.rint(r * np.cos(th)), np.rint(r * np.sin(th))], 1).astype(int), axis=0)
    K = K[np.any(K != 0, 1)]
    x = np.arange(N); X, Y = np.meshgrid(x, x, indexing="ij")
    ph = 2 * np.pi * (np.outer(X.ravel(), K[:, 0]) + np.outer(Y.ravel(), K[:, 1])) / N
    return torch.as_tensor(np.concatenate([np.sin(ph), np.cos(ph)], 1), dtype=torch.float32, device=device)   # (N*N, 2|K|)


class BatchedField(torch.nn.Module):
    """B independent MLPs evaluated on the shared grid features Phi (P x D) -> (B, 2, N, N)."""
    def __init__(self, B, D, H, N, device, seed=0):
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(seed)
        init = lambda *s, fan: (torch.randn(*s, generator=g) / math.sqrt(fan)).to(device)
        self.W1 = torch.nn.Parameter(init(B, D, H, fan=D)); self.b1 = torch.nn.Parameter(torch.zeros(B, 1, H, device=device))
        self.W2 = torch.nn.Parameter(init(B, H, H, fan=H)); self.b2 = torch.nn.Parameter(torch.zeros(B, 1, H, device=device))
        self.W3 = torch.nn.Parameter(0.1 * init(B, H, 2, fan=H))
        self.b3 = torch.nn.Parameter(torch.tensor([1.5, -2.0], device=device).view(1, 1, 2).repeat(B, 1, 1))   # u~0.82, v~0.12
        self.N = N

    def forward(self, Phi):
        h = torch.tanh(torch.einsum("pd,bdh->bph", Phi, self.W1) + self.b1)
        h = torch.tanh(torch.bmm(h, self.W2) + self.b2)
        o = torch.sigmoid(torch.bmm(h, self.W3) + self.b3)                     # (B, P, 2)
        return o.permute(0, 2, 1).reshape(o.shape[0], 2, self.N, self.N)


def fit_batch(yv, M, box, yu=None, init_unit=None, lam=1.0, steps=4000, warmup=1000, phys_warmup=None, width=128, n_freq=128,
              lr=2e-3, lr_theta=2e-2, device=None, seed=0, v_scale=None):
    """yv, M: (B,N,N) numpy (NaN where unobserved). yu: same or None (v-only). init_unit: (B,2) in (0,1) or None (box centre).
    phys_warmup: steps of physics with (F,k) frozen after the data warm-up (None -> same as warmup).
    Returns dict(F_hat, k_hat, residual, data_rmse) as numpy arrays."""
    phys_warmup = warmup if phys_warmup is None else phys_warmup
    if warmup + phys_warmup >= steps: raise ValueError("warmup + phys_warmup must be < steps")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False       # full float32: the residual applies a discrete Laplacian to the output
    B, N, _ = yv.shape
    Phi = fourier_features(N, n_freq, seed=seed, device=device)
    net = BatchedField(B, Phi.shape[1], width, N, device, seed=seed)
    init = np.full((B, 2), 0.5) if init_unit is None else np.clip(init_unit, 0.02, 0.98)
    theta = torch.nn.Parameter(torch.as_tensor(np.log(init / (1 - init)), dtype=torch.float32, device=device))
    Mt = torch.as_tensor(M, device=device); yvt = torch.as_tensor(np.nan_to_num(yv), dtype=torch.float32, device=device)
    yut = None if yu is None else torch.as_tensor(np.nan_to_num(yu), dtype=torch.float32, device=device)
    scale = torch.as_tensor(v_scale if v_scale is not None else np.nanmax(yv, (1, 2)) - np.nanmin(yv, (1, 2)) + 1e-6,
                            dtype=torch.float32, device=device).view(B, 1, 1)
    nobs = Mt.sum((1, 2)).clamp(min=1)
    lo = torch.tensor([box["F"][0], box["k"][0]], device=device); wd = torch.tensor([box["F"][1] - box["F"][0], box["k"][1] - box["k"][0]], device=device)
    opt_net = torch.optim.Adam(net.parameters(), lr=lr); opt_th = torch.optim.Adam([theta], lr=lr_theta)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_net, steps, eta_min=lr * 0.05)

    def losses():
        f = net(Phi); u, v = f[:, 0], f[:, 1]
        dv = torch.where(Mt, (v - yvt) / scale, torch.zeros_like(v)); data = (dv ** 2).sum((1, 2)) / nobs
        if yut is not None:
            du = torch.where(Mt, (u - yut) / scale, torch.zeros_like(u)); data = data + (du ** 2).sum((1, 2)) / nobs
        p = lo + wd * torch.sigmoid(theta); Fp, kp = p[:, 0].view(B, 1, 1), p[:, 1].view(B, 1, 1)
        uvv = u * v * v
        ru = DU * lap(u) - uvv + Fp * (1 - u); rv = DV * lap(v) + uvv - (Fp + kp) * v
        rel = ((ru ** 2 + rv ** 2).mean((1, 2)) / 2) / ((uvv ** 2).mean((1, 2)).detach() + 1e-12)
        return data, rel, p

    for step in range(steps):
        data, rel, _ = losses()
        joint = step >= warmup
        loss = (data + (lam * rel if joint else 0.0)).sum()                    # sum over fields: fields are independent
        opt_net.zero_grad(set_to_none=True); opt_th.zero_grad(set_to_none=True); loss.backward()
        opt_net.step(); sched.step()
        if step >= warmup + phys_warmup: opt_th.step()
    with torch.no_grad():
        data, rel, p = losses()
    p = p.cpu().numpy()
    return dict(F_hat=p[:, 0], k_hat=p[:, 1], residual=np.sqrt(rel.cpu().numpy()), data_rmse=np.sqrt(data.cpu().numpy()))


def make_predict_fn(d, cfg, cnn_models=None, device=None, batch=64, log=print):
    """predict_fn for phase3_common.evaluate_method. cnn_models given -> hybrid (CNN-ensemble initialisation)."""
    import cnn as cnn_mod
    from inverse_task import model_input
    box = d["config"]["box"]; device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fn(yu, yv, M, cond):
        n = len(yv); F, k = np.empty(n), np.empty(n); res, drm = np.empty(n), np.empty(n); t0 = time.time()
        init = None
        if cnn_models is not None:
            mu, _ = cnn_mod.predict_unit(cnn_models, model_input(yv, M, d["v_lo"], d["v_hi"]), device)
            init = mu.mean(0)
        for s in range(0, n, batch):
            sl = slice(s, s + batch)
            r = fit_batch(yv[sl], M[sl], box, yu=None if yu is None else yu[sl], init_unit=None if init is None else init[sl],
                          device=device, seed=int(cond["obs_seed"]), **cfg)
            F[sl], k[sl], res[sl], drm[sl] = r["F_hat"], r["k_hat"], r["residual"], r["data_rmse"]
        log(f"    fitted {n} fields (noise {cond['noise_rel']:g}, frac {cond['observed_frac']:g}) in {time.time() - t0:.0f}s"
            f" | median residual {np.median(res):.2e}, data rmse {np.median(drm):.2e}")
        return dict(F_hat=F, k_hat=k, ok=np.ones(n, bool))
    return fn
