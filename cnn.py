"""Phase 3 CNN regressor: (observed v, mask) -> (F, k) with heteroscedastic Gaussian outputs; deep ensemble for uncertainty.

Design (all choices fixed a priori or selected on the VAL split only):
  * input  = inverse_task.model_input(): v normalised with TRAIN-split min/max, 0 where unobserved, + mask channel
  * output = mean and log-variance of (F, k) in unit-box coordinates; loss = beta-NLL (beta=0.5, Seitzer et al. 2022)
  * architecture = residual CNN with circular padding (periodic domain) and global average pooling (translation invariant)
  * training observations: fresh each step, same definition as observe() (relative noise x field range, Bernoulli mask),
    conditions from phase3_common.sample_training_condition, plus random D4 symmetries and circular shifts
    (exact symmetries of the periodic Gray-Scott problem)
  * model selection: best epoch by NLL on a FIXED val set (stationary val fields x conditions, obs_seed 500)
  * ensemble: M members differing only in seed; predictive = equal-weight Gaussian mixture
"""
import json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from inverse_task import observe, model_input, dataset_identity
from phase3_common import (stationary_split, params_to_unit, unit_to_params, sample_training_condition, VAL_SEED, TRAIN_SEED_BASE)

VAL_COND = [(nz, fr) for nz in (0.0, 0.003, 0.01, 0.03, 0.1) for fr in (1.0, 0.5, 0.1, 0.03)]


# ------------------------------------------------------------------ model
class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, padding_mode="circular"); self.n1 = nn.GroupNorm(8, c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, padding_mode="circular"); self.n2 = nn.GroupNorm(8, c)

    def forward(self, x):
        h = Fn.silu(self.n1(self.c1(x))); h = self.n2(self.c2(h))
        return Fn.silu(x + h)


class CNNRegressor(nn.Module):
    def __init__(self, width=32, depth=(2, 2, 2, 2)):
        super().__init__()
        ch = [width * 2 ** i for i in range(len(depth))]
        layers = [nn.Conv2d(2, ch[0], 3, padding=1, padding_mode="circular"), nn.GroupNorm(8, ch[0]), nn.SiLU()]
        for i, (c, n) in enumerate(zip(ch, depth)):
            if i > 0: layers += [nn.Conv2d(ch[i - 1], c, 3, stride=2, padding=1, padding_mode="circular"), nn.GroupNorm(8, c), nn.SiLU()]
            layers += [ResBlock(c) for _ in range(n)]
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(ch[-1], 128), nn.SiLU(), nn.Linear(128, 4))

    def forward(self, x):
        feat = self.body(x).mean((2, 3))
        # head always in float32: bfloat16 keeps ~2-3 significant digits, which would cap the precision of (F, k)
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = self.head(feat.float())
        return out[:, :2], out[:, 2:].clamp(-14.0, 4.0)        # mean, log-variance (unit-box coordinates)


def beta_nll(mu, logvar, y, beta=0.5):
    var = logvar.exp()
    nll = 0.5 * (logvar + (y - mu) ** 2 / var)
    return (nll * var.detach() ** beta).mean() if beta > 0 else nll.mean()


# ------------------------------------------------------------------ training observations (GPU, same definition as observe)
def d4_shift(x, g):
    """Random dihedral symmetry (8 elements) + random circular shift per sample, vectorised. x: (B,H,W), square.
    Implemented as one gather with per-sample index maps (exact permutation of pixels)."""
    B, N, _ = x.shape; dev = x.device
    t = torch.randint(0, 8, (B,), generator=g).to(dev)                 # 0-3 rotations, 4-7 rotation of the transpose
    sh = torch.randint(0, N, (B, 2), generator=g).to(dev)
    i = torch.arange(N, device=dev).view(1, N, 1).expand(B, N, N); j = torch.arange(N, device=dev).view(1, 1, N).expand(B, N, N)
    i = (i - sh[:, 0].view(B, 1, 1)) % N; j = (j - sh[:, 1].view(B, 1, 1)) % N   # roll by (sh0, sh1)
    r = (t % 4).view(B, 1, 1); tr = (t >= 4).view(B, 1, 1)
    # inverse of rot90 by r (counter-clockwise, dims (0,1)): out[i,j] = in[src]
    si = torch.where(r == 0, i, torch.where(r == 1, j, torch.where(r == 2, N - 1 - i, N - 1 - j)))
    sj = torch.where(r == 0, j, torch.where(r == 1, N - 1 - i, torch.where(r == 2, N - 1 - j, i)))
    si, sj = torch.where(tr, sj, si), torch.where(tr, si, sj)          # transpose applied before the rotation
    b = torch.arange(B, device=dev).view(B, 1, 1).expand(B, N, N)
    return x[b, si, sj]


def make_inputs_torch(v, noise_rel, frac, v_lo, v_hi, g):
    """v: (B,H,W) clean fields on device; noise_rel, frac: (B,) tensors. Returns (B,2,H,W) like inverse_task.model_input."""
    B = v.shape[0]
    M = torch.rand(v.shape, generator=g, device=v.device) < frac.view(B, 1, 1)
    ptp = (v.amax((1, 2)) - v.amin((1, 2))).view(B, 1, 1)
    yv = v + noise_rel.view(B, 1, 1) * ptp * torch.randn(v.shape, generator=g, device=v.device)
    x = torch.where(M, 2.0 * (yv - v_lo) / (v_hi - v_lo) - 1.0, torch.zeros_like(yv))
    return torch.stack([x, M.float()], 1)


def build_val_set(d, max_fields=300):
    """Fixed val inputs via the exact evaluation protocol (observe + model_input), obs_seed 500."""
    idx = stationary_split(d, "val")
    idx = np.sort(np.random.default_rng(7).permutation(idx)[:max_fields])
    X, Y = [], []
    for nz, fr in VAL_COND:
        _, yv, M = observe(d["v"][idx].astype(np.float64), d["v"][idx].astype(np.float64), idx, nz, fr, obs_seed=VAL_SEED)
        X.append(model_input(yv, M, d["v_lo"], d["v_hi"])); Y.append(params_to_unit(d["F"][idx], d["k"][idx], d["config"]["box"]))
    return np.concatenate(X), np.concatenate(Y).astype(np.float32), idx


@torch.no_grad()
def predict_unit(models, X, device, batch=512):
    """Returns per-member means and variances (unit coords): (M, N, 2) each."""
    mus, vars_ = [], []
    for m in models:
        m.eval(); mu_l, var_l = [], []
        for i in range(0, len(X), batch):
            xb = torch.as_tensor(X[i:i + batch], device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                mu, lv = m(xb)
            mu_l.append(mu.float().cpu().numpy()); var_l.append(lv.float().exp().cpu().numpy())
        mus.append(np.concatenate(mu_l)); vars_.append(np.concatenate(var_l))
    return np.stack(mus), np.stack(vars_)


def train_member(d, seed, out_path, epochs=60, batch=128, lr=2e-3, width=32, steps_per_epoch=None, val_fields=300,
                 device=None, log=print):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed); np.random.seed(seed)
    box = d["config"]["box"]
    tr = stationary_split(d, "train")
    v_tr = torch.as_tensor(d["v"][tr], dtype=torch.float32, device=device)
    y_tr = torch.as_tensor(params_to_unit(d["F"][tr], d["k"][tr], box), dtype=torch.float32, device=device)
    Xv, Yv, val_idx = build_val_set(d, val_fields)
    model = CNNRegressor(width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    spe = steps_per_epoch or max(1, len(tr) // batch); total = epochs * spe
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.05)
    g_cpu = torch.Generator().manual_seed(TRAIN_SEED_BASE + seed); g_dev = torch.Generator(device=device).manual_seed(TRAIN_SEED_BASE + seed)
    rng = np.random.default_rng(TRAIN_SEED_BASE + seed)
    best = (math.inf, None, -1); hist = []
    for ep in range(epochs):
        model.train(); t0 = time.time(); tl = 0.0
        for _ in range(spe):
            b = torch.randint(0, len(tr), (batch,), generator=g_cpu).to(device)
            vb = d4_shift(v_tr[b], g_cpu)
            nz, fr = sample_training_condition(rng, batch)
            x = make_inputs_torch(vb, torch.as_tensor(nz, dtype=torch.float32, device=device),
                                  torch.as_tensor(fr, dtype=torch.float32, device=device), d["v_lo"], d["v_hi"], g_dev)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                mu, lv = model(x)
            loss = beta_nll(mu.float(), lv.float(), y_tr[b])
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tl += loss.item()
        mu, var = predict_unit([model], Xv, device)
        val_nll = float(np.mean(0.5 * (np.log(var[0]) + (Yv - mu[0]) ** 2 / var[0])))
        val_err = float(np.median(np.hypot(*(mu[0] - Yv).T)))
        hist.append(dict(epoch=ep, train_loss=tl / spe, val_nll=val_nll, val_median_box_err=val_err, seconds=time.time() - t0))
        if val_nll < best[0]: best = (val_nll, {k_: v_.detach().cpu().clone() for k_, v_ in model.state_dict().items()}, ep)
        log(f"  member {seed} epoch {ep:3d}  train {tl / spe:+.4f}  val NLL {val_nll:+.4f}  val median box err {val_err:.4f}  ({time.time() - t0:.0f}s)")
    torch.save(dict(state=best[1], width=width, seed=seed, best_epoch=best[2], best_val_nll=best[0], history=hist,
                    dataset_id=dataset_identity(d), v_lo=d["v_lo"], v_hi=d["v_hi"], val_fields=val_idx.tolist(),
                    val_conditions=VAL_COND, epochs=epochs, batch=batch, lr=lr), out_path)
    log(f"  member {seed}: best epoch {best[2]} (val NLL {best[0]:+.4f}) -> {out_path}")


def load_ensemble(paths, d, device):
    models = []
    for p in paths:
        ck = torch.load(p, map_location=device, weights_only=False)
        if ck["dataset_id"] != dataset_identity(d): raise SystemExit(f"{p} was trained on a different dataset")
        m = CNNRegressor(ck["width"]).to(device); m.load_state_dict(ck["state"]); m.eval(); models.append(m)
    return models


def make_predict_fn(models, d, device, ensemble=True, n_samples=200, seed=0):
    """predict_fn for phase3_common.evaluate_method. ensemble=False -> member 0 point estimate only."""
    box = d["config"]["box"]

    def fn(yu, yv, M, cond):
        X = model_input(yv, M, d["v_lo"], d["v_hi"])
        mu, var = predict_unit(models if ensemble else models[:1], X, device)
        mean = mu.mean(0); F, k = unit_to_params(mean, box)
        out = dict(F_hat=F, k_hat=k, ok=np.ones(len(F), bool))
        if ensemble:
            rng = np.random.default_rng([seed, int(cond["obs_seed"]), int(round(cond["noise_rel"] * 1e4)), int(round(cond["observed_frac"] * 1e4))])
            Mm = mu.shape[0]; per = n_samples // Mm
            smp = mu[:, :, None, :] + np.sqrt(var)[:, :, None, :] * rng.standard_normal((Mm, mu.shape[1], per, 2))
            smp = smp.transpose(1, 0, 2, 3).reshape(mu.shape[1], Mm * per, 2)
            Fs, ks = unit_to_params(smp, box); out["samples"] = np.stack([Fs, ks], -1)
        return out
    return fn
