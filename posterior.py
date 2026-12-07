"""Phase 5: guided posterior sampling with the Phase 4 DDPM prior -> posterior over (F, k) from sparse/noisy v.

Arms (PHASE3_PROTOCOL.md section 5; identical except the stated factor)
    A0  observation guidance only                                      (lam_phys = 0, lam_smooth = 0, lam_rand = 0)
    A1  observation guidance + Gray-Scott physics guidance             (lam_phys = lam*)
    A2  observation guidance + non-physics smoothness control          (lam_smooth = lam*)
    A3  observation guidance + random-direction control                (lam_rand = lam*)   [amendment 3, exploratory]
Held fixed across arms: weights, schedule, DDIM steps, samples per observation, x_T per (obs_seed, field, sample),
observation weight zeta, read-out, evaluation code.

Sampler: DDIM with stochasticity eta (0 = deterministic, 1 = ancestral-like) and timestep spacing 'uniform' or 'quad'
(denser near t = 0), chosen from the Phase 4 unconditional sampler check, which uses no test data. Randomness enters only
through x_T and (eta > 0) the per-step noise, both deterministic functions of (sampler seed, obs_seed, field index) and
independent of batch composition, so the arms are exactly paired.

Guidance at reverse step t -> t' (DPS, Chung et al. 2023):
    x0_hat = Tweedie estimate (clamped to [-1, 1]) from the network at x_t
    x_t'   = DDIM update from x0_hat (plus eta-scaled fresh noise z_t, shared by all arms)
    for each active term L_j with weight w_j:
        g_j  = grad_{x_t} L_j(x0_hat)                     (backprop through the network; mode="x0" uses grad_{x0_hat})
        x_t' = x_t' - w_j * sigma_t' * g_j / rms(g_j)      (per sample; sigma_t' = sqrt(1 - alpha_bar_t'))
    Each step therefore moves every pixel by w_j * sigma_t' in RMS, whatever the term. Consequences:
      * one normalisation and schedule for every term (protocol requirement);
      * A2's smoothness steps have EXACTLY the same per-sample, per-step norm as A1's physics steps at the same
        weight (stronger than the protocol's "matched mean gradient norm"); only the direction differs;
      * guidance vanishes at the final step (sigma -> 0), so it adds no noise floor.
    A3 (random direction): the step direction is a fresh standard-normal field r_t instead of a gradient,
        x_t' = x_t' - w * sigma_t' * r_t / rms(r_t),
    applied exactly where A1's physics step would be non-zero (the physics gradient is computed only for that mask),
    so A3's per-sample, per-step norm is identical to A1's and only the direction differs. r_t is a deterministic
    function of (sampler seed, obs_seed, field index, step), drawn from its own stream (independent of x_T and the
    eta noise), so A3 stays exactly paired with the other arms.

Terms (all on x0_hat; v is channel 1, u channel 0; normalised -> physical with the checkpoint's train min/max)
    L_obs    = sum over observed pixels of (v_hat - y)^2           (y = observed v, normalised; never u)
    L_phys   = mean(r_u^2 + r_v^2) / 2 / mean((u v^2)^2)           (relative steady-state residual; denominator detached)
               r_u = Du lap u - u v^2 + F (1 - u),  r_v = Dv lap v + u v^2 - (F + k) v
               exactly the generator's discrete operator (5-point periodic Laplacian, dx = dt = 1).
               (F, k) are profiled with the closed-form ls_uv solution. r_u, r_v are exactly the ls_uv regression
               residuals, so the profiled (F, k) minimise the numerator and the gradient through the profile equals
               the gradient at fixed (F, k) (envelope theorem): the profile is exact, not an approximation.
    L_smooth = mean over both channels of |grad x0_hat|^2          (periodic forward differences)

The method never sees noise_rel, observed_frac or u: weights are global (one value for every condition, tuned on
VAL), like the amortised CNN.

Read-out (identical in all arms): inverse_task.ls_uv on each final sample (u_hat, v_hat). Samples where ls_uv fails
are dropped; the posterior is the set of per-sample (F, k), the point estimate its median.
"""
import math, time
import numpy as np
import torch

from inverse_task import ls_uv, steady_residual, model_input
from ddpm import from_model

DU, DV = 0.16, 0.08
DEFAULTS = dict(steps=100, n_samples=16, zeta=0.3, lam_phys=0.0, lam_smooth=0.0, lam_rand=0.0, mode="net", batch=64, seed=0,
                spacing="uniform", eta=0.0)
ARMS = ("A0", "A1", "A2", "A3")
X_T_TAG, ETA_NOISE_TAG, RAND_DIR_TAG = 55, 56, 57      # independent random streams per (seed, obs_seed, field)


# ======================================================================= losses (torch, dtype-agnostic)
def lap(a):
    return torch.roll(a, 1, -1) + torch.roll(a, -1, -1) + torch.roll(a, 1, -2) + torch.roll(a, -1, -2) - 4 * a


def to_phys(x0, norm):
    """(B,2,N,N) normalised -> physical u, v (differentiable)."""
    u = (x0[:, 0] + 1) / 2 * (norm["u_hi"] - norm["u_lo"]) + norm["u_lo"]
    v = (x0[:, 1] + 1) / 2 * (norm["v_hi"] - norm["v_lo"]) + norm["v_lo"]
    return u, v


def profile_params(u, v):
    """Closed-form ls_uv per sample: F = <a1,b1>/<a1,a1>, S = <a2,b2>/<a2,a2>, k = S - F."""
    uvv = u * v * v
    a1, b1 = 1 - u, uvv - DU * lap(u)
    a2, b2 = v, uvv + DV * lap(v)
    F = (a1 * b1).sum((1, 2)) / (a1 * a1).sum((1, 2)).clamp_min(1e-30)
    S = (a2 * b2).sum((1, 2)) / (a2 * a2).sum((1, 2)).clamp_min(1e-30)
    return F, S - F


def physics_loss(x0, norm, detach_scale=True):
    """Relative squared steady-state residual at profiled (F, k), per sample. Equals steady_residual(...)**2."""
    u, v = to_phys(x0, norm)
    F, k = profile_params(u, v)
    F, k = F.view(-1, 1, 1), k.view(-1, 1, 1)
    uvv = u * v * v
    ru = DU * lap(u) - uvv + F * (1 - u)
    rv = DV * lap(v) + uvv - (F + k) * v
    scale = (uvv ** 2).mean((1, 2))
    if detach_scale: scale = scale.detach()
    return ((ru ** 2 + rv ** 2).mean((1, 2)) / 2) / (scale + 1e-30)


def obs_loss(x0, y, M):
    """Squared error on observed v pixels only (normalised units), per sample. y, M: (B,N,N)."""
    return (((x0[:, 1] - y) ** 2) * M).sum((1, 2))


def smooth_loss(x0):
    dx = torch.roll(x0, -1, -1) - x0; dy = torch.roll(x0, -1, -2) - x0
    return (dx ** 2 + dy ** 2).mean((1, 2, 3))


# ======================================================================= guided DDIM
def guided_sample(model, diff, x_T, y, M, norm, zeta=0.3, lam_phys=0.0, lam_smooth=0.0, steps=100, mode="net",
                  trace=None, spacing="uniform", eta=0.0, noise=None, lam_rand=0.0, rand_dir=None):
    """x_T: (B,2,N,N) initial noise. y, M: (B,N,N) normalised observed v (0 where unobserved) and float mask.
    mode: "net" = DPS gradients w.r.t. x_t through the network (protocol); "x0" = gradients w.r.t. x0_hat (cheaper).
    eta: DDIM stochasticity; noise(i) -> (B,2,N,N) fresh noise for step i (required if eta > 0; never called if eta = 0).
    lam_rand: weight of the random-direction control (A3); rand_dir(i) -> (B,2,N,N) direction for step i (required if
    lam_rand > 0; called once per guided step, in order).
    trace: optional dict; receives per-step RMS step sizes of each term (tests / diagnostics)."""
    device = x_T.device
    if eta > 0 and noise is None: raise ValueError("eta > 0 needs a noise(i) callable (pairing across arms)")
    if lam_rand > 0 and rand_dir is None: raise ValueError("lam_rand > 0 needs a rand_dir(i) callable (pairing across arms)")
    ts = diff.timesteps(steps, spacing)
    terms = [(w, f) for w, f in ((zeta, lambda x0: obs_loss(x0, y, M)),
                                 (lam_phys, lambda x0: physics_loss(x0, norm)),
                                 (lam_smooth, smooth_loss)) if w > 0]
    if trace is not None: trace.update(obs=[], phys=[], smooth=[], rand=[])
    names = [n for n, w in (("obs", zeta), ("phys", lam_phys), ("smooth", lam_smooth)) if w > 0]
    x = x_T.clone()
    for i, t in enumerate(ts):
        ab = float(diff.alpha_bar[t]); abp = float(diff.alpha_bar[ts[i + 1]]) if i + 1 < len(ts) else 1.0
        sig = math.sqrt(1 - abp)
        tt = torch.full((len(x),), int(t), device=device, dtype=torch.long)
        need = (bool(terms) or lam_rand > 0) and sig > 0
        if need and mode == "net":
            leaf = x.detach().requires_grad_(True)
            eps = model(leaf, tt).float()
            x0 = ((leaf - math.sqrt(1 - ab) * eps) / math.sqrt(ab)).clamp(-1, 1)
        else:
            with torch.no_grad():
                eps = model(x, tt).float()
                x0 = ((x - math.sqrt(1 - ab) * eps) / math.sqrt(ab)).clamp(-1, 1)
            if need:
                leaf = x0.detach().requires_grad_(True); x0 = leaf
        with torch.no_grad():
            x0d = x0.detach()
            eps_c = (x.detach() - math.sqrt(ab) * x0d) / math.sqrt(1 - ab)             # consistent with clipped x0
            s_eta = eta * math.sqrt((1 - abp) / (1 - ab) * (1 - ab / abp))
            x_new = math.sqrt(abp) * x0d + math.sqrt(max(1 - abp - s_eta ** 2, 0.0)) * eps_c
            if s_eta > 0 and i + 1 < len(ts): x_new = x_new + s_eta * noise(i).to(device)
        if need:
            live = None
            if lam_rand > 0:              # A3 steps exactly where A1's physics step would be non-zero (same norm schedule)
                gp = torch.autograd.grad(physics_loss(x0, norm).sum(), leaf, retain_graph=bool(terms))[0]
                live = gp.pow(2).mean((1, 2, 3), keepdim=True) > 0
            for j, ((w, f), nm) in enumerate(zip(terms, names)):
                g = torch.autograd.grad(f(x0).sum(), leaf, retain_graph=j + 1 < len(terms))[0]
                rms = g.pow(2).mean((1, 2, 3), keepdim=True).sqrt()
                step = torch.where(rms > 0, w * sig * g / rms.clamp_min(1e-30), torch.zeros_like(g))
                x_new = x_new - step
                if trace is not None: trace[nm].append(step.pow(2).mean((1, 2, 3)).sqrt().detach().cpu().numpy())
            if lam_rand > 0:
                r = rand_dir(i).to(device=device, dtype=x_new.dtype)
                rr = r.pow(2).mean((1, 2, 3), keepdim=True).sqrt()
                step = torch.where(live, lam_rand * sig * r / rr.clamp_min(1e-30), torch.zeros_like(r))
                x_new = x_new - step
                if trace is not None: trace["rand"].append(step.pow(2).mean((1, 2, 3)).sqrt().detach().cpu().numpy())
        x = x_new.detach()
    return x


# ======================================================================= seeds, read-out, diagnostics
def initial_noise(seed, obs_seed, idx, S, shape):
    """x_T for one field: depends only on (sampler seed, obs_seed, field index) -> identical in every arm and batch."""
    g = torch.Generator().manual_seed(int(np.random.SeedSequence([int(seed), int(obs_seed), int(idx), X_T_TAG]).generate_state(1)[0]))
    return torch.randn((S, *shape), generator=g)


class StepNoise:
    """Per-step random fields for a batch of fields: field i's draws come from its own generator, seeded by
    (sampler seed, obs_seed, field index, tag) only, so they are identical in every arm and for any batch composition.
    tag 56 = DDIM eta noise, tag 57 = A3 random directions (separate streams)."""
    def __init__(self, seed, obs_seed, idxs, S, shape, tag=ETA_NOISE_TAG):
        self.S, self.shape = S, shape
        self.gens = [torch.Generator().manual_seed(int(np.random.SeedSequence([int(seed), int(obs_seed), int(i), int(tag)]).generate_state(1)[0]))
                     for i in idxs]
        self.calls = 0

    def __call__(self, step):
        assert step == self.calls, "step noise must be drawn once per step, in order"
        self.calls += 1
        return torch.cat([torch.randn((self.S, *self.shape), generator=g) for g in self.gens])


def readout(u, v):
    """ls_uv on each sample. Returns (S,2) estimates with NaN rows for failures."""
    out = np.full((len(u), 2), np.nan)
    for s in range(len(u)):
        r = ls_uv(u[s], v[s])
        if r["ok"]: out[s] = r["F"], r["k"]
    return out


def _raps(f):
    from ddpm_eval import radial_spectrum
    return radial_spectrum(f)[:, 1:]


def field_diagnostics(u_s, v_s, est, yv, M, u_true, v_true):
    """Per-field summaries over its S samples (truth is used for diagnostics only, never by the estimator)."""
    ok = np.isfinite(est).all(1)
    res = np.array([steady_residual(u_s[s], v_s[s], *est[s]) if ok[s] else np.nan for s in range(len(u_s))])
    ptp_v, ptp_u = np.ptp(v_true), np.ptp(u_true)
    obs_rmse = np.sqrt(np.mean((v_s[:, M] - yv[M][None]) ** 2, 1)) / ptp_v if M.any() else np.full(len(v_s), np.nan)
    rv = np.sqrt(np.mean((v_s - v_true[None]) ** 2, (1, 2))) / ptp_v
    ru = np.sqrt(np.mean((u_s - u_true[None]) ** 2, (1, 2))) / ptp_u
    Ss, St = _raps(v_s), _raps(v_true[None])
    raps = np.mean(np.abs(np.log10(Ss + 1e-30) - np.log10(St + 1e-30)), 1)
    med = lambda a: float(np.nanmedian(a)) if np.isfinite(a).any() else np.nan
    return dict(readout_fail=float(1 - ok.mean()), residual=med(res), obs_rmse_rel=med(obs_rmse), recon_v_rel=med(rv),
                recon_u_rel=med(ru), raps_v=med(raps), v_spread_rel=float(np.mean(v_s.std(0)) / ptp_v))


# ======================================================================= predict_fn for phase3_common.evaluate_method
def make_predict_fn(model, diff, ck, d, cfg, device, diag=None, log=print):
    """cfg: DEFAULTS-like dict. diag: list that receives one dict per (condition, field) with diagnostics."""
    cfg = {**DEFAULTS, **cfg}; norm = ck["norm"]; N = ck["model_cfg"]["size"]; S = cfg["n_samples"]
    box = d["config"]["box"]; Fc, kc = np.mean(box["F"]), np.mean(box["k"])
    per_batch = max(1, cfg["batch"] // S)

    def fn(yu, yv, M, cond):
        assert yu is None, "v-only method: u must not be observed"
        n = len(yv); t0 = time.time(); nfe = 0
        X = model_input(yv, M, norm["v_lo"], norm["v_hi"])                    # (n,2,N,N): normalised v (0 if unobserved), mask
        F_hat, k_hat, ok = np.full(n, Fc), np.full(n, kc), np.zeros(n, bool); samples = np.empty((n, S, 2))
        for a in range(0, n, per_batch):
            sl = range(a, min(a + per_batch, n)); B = len(sl) * S
            xT = torch.cat([initial_noise(cfg["seed"], cond["obs_seed"], cond["idx"][i], S, (2, N, N)) for i in sl]).to(device)
            y = torch.as_tensor(np.repeat(X[list(sl), 0], S, 0), device=device)
            m = torch.as_tensor(np.repeat(X[list(sl), 1], S, 0), device=device)
            fids = [cond["idx"][i] for i in sl]
            nz = StepNoise(cfg["seed"], cond["obs_seed"], fids, S, (2, N, N), tag=ETA_NOISE_TAG) if cfg["eta"] > 0 else None
            rd = StepNoise(cfg["seed"], cond["obs_seed"], fids, S, (2, N, N), tag=RAND_DIR_TAG) if cfg["lam_rand"] > 0 else None
            x = guided_sample(model, diff, xT, y, m, norm, cfg["zeta"], cfg["lam_phys"], cfg["lam_smooth"], cfg["steps"], cfg["mode"],
                              spacing=cfg["spacing"], eta=cfg["eta"], noise=nz, lam_rand=cfg["lam_rand"], rand_dir=rd)
            us, vs = from_model(x.cpu().numpy(), norm); nfe += cfg["steps"] * B
            for j, i in enumerate(sl):
                u_i, v_i = us[j * S:(j + 1) * S], vs[j * S:(j + 1) * S]
                est = readout(u_i, v_i); good = np.isfinite(est).all(1)
                if good.any():
                    ok[i] = True; F_hat[i], k_hat[i] = np.median(est[good], 0)
                    fill = est[good][np.random.default_rng(i).integers(0, good.sum(), S - good.sum())]   # keep S rows for quantiles
                    samples[i] = np.concatenate([est[good], fill])
                else:
                    samples[i] = (Fc, kc)
                if diag is not None:
                    g = int(cond["idx"][i])
                    dd = field_diagnostics(u_i, v_i, est, np.nan_to_num(yv[i]), M[i], d["u"][g].astype(np.float64), d["v"][g].astype(np.float64))
                    diag.append(dict(noise_rel=cond["noise_rel"], observed_frac=cond["observed_frac"], obs_seed=cond["obs_seed"], idx=g, **dd))
        sec = time.time() - t0
        log(f"    {n} fields x {S} samples (noise {cond['noise_rel']:g}, frac {cond['observed_frac']:g}) in {sec:.0f}s, "
            f"{nfe / n:.0f} network evals/field")
        return dict(F_hat=F_hat, k_hat=k_hat, ok=ok, samples=samples)
    return fn


def arm_config(arm, zeta, lam, base=None):
    """The protocol arms from the two tuned weights (A3: random-direction control at the same weight as A1)."""
    c = {**DEFAULTS, **(base or {}), "zeta": zeta, "lam_phys": 0.0, "lam_smooth": 0.0, "lam_rand": 0.0}
    if arm == "A1": c["lam_phys"] = lam
    elif arm == "A2": c["lam_smooth"] = lam
    elif arm == "A3": c["lam_rand"] = lam
    elif arm != "A0": raise ValueError(arm)
    return c
