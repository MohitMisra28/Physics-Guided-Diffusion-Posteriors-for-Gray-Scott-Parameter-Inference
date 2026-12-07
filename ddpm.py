"""Phase 4: unconditional DDPM prior over steady-state Gray-Scott fields x = (u, v).

Design (fixed a priori; anything tuned is tuned on the VAL split only):
  * data      : stationary, pattern-forming TRAIN fields (same filter as the frozen eval index: residual < 1e-3),
                2 channels (u, v), each mapped to [-1, 1] with TRAIN-split min/max (stored in the checkpoint).
                u is modelled jointly so that Phase 5 can evaluate the Gray-Scott residual on samples.
  * augment   : random D4 symmetry + circular shift, the same transform for u and v (exact symmetries of the
                periodic problem with the 5-point Laplacian).
  * process   : cosine noise schedule (Nichol & Dhariwal 2021), T = 1000, epsilon-prediction, MSE loss.
  * network   : U-Net, circular padding everywhere (periodic domain), GroupNorm, time scale-shift,
                self-attention at 16x16 and 8x8.
  * training  : AdamW, linear warm-up then constant LR, grad clip 1.0, EMA of weights, bf16 autocast on CUDA.
  * selection : checkpoint with the lowest EMA epsilon-loss on a FIXED val set (val fields x fixed timesteps x
                fixed noise). Test splits are never touched in Phase 4.
  * samplers  : ancestral DDPM (1000 steps) and DDIM (eta, any number of steps); fp32 by default.
"""
import json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from gray_scott import split_indices, PATTERN_IDS
from inverse_task import steady_residual, dataset_identity

MAX_RESIDUAL = 1e-3          # same threshold as the frozen Phase 2/3 eval indices
VAL_SEED = 4040              # fixed val-loss noise draw
VAL_T = (10, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 990)


# ======================================================================= data
def stationary_fields(d, split, max_residual=MAX_RESIDUAL):
    """Pattern-forming fields of `split` whose stationarity residual is below max_residual (eval-index filter)."""
    idx = split_indices(d, split)
    keep = [i for i in idx if d["label"][i] in PATTERN_IDS and
            steady_residual(d["u"][i].astype(np.float64), d["v"][i].astype(np.float64), d["F"][i], d["k"][i]) < max_residual]
    return np.asarray(keep, dtype=np.int64)


def field_norm(d, train_idx):
    u, v = d["u"][train_idx], d["v"][train_idx]
    return dict(u_lo=float(u.min()), u_hi=float(u.max()), v_lo=float(v.min()), v_hi=float(v.max()))


def to_model(u, v, norm):
    """Physical (n,N,N) u, v -> (n,2,N,N) float32 in [-1,1]."""
    a = 2.0 * (u - norm["u_lo"]) / (norm["u_hi"] - norm["u_lo"]) - 1.0
    b = 2.0 * (v - norm["v_lo"]) / (norm["v_hi"] - norm["v_lo"]) - 1.0
    return np.stack([a, b], 1).astype(np.float32)


def from_model(x, norm):
    """(n,2,N,N) normalised -> physical u, v (float64)."""
    x = np.asarray(x, np.float64)
    u = (x[:, 0] + 1.0) / 2.0 * (norm["u_hi"] - norm["u_lo"]) + norm["u_lo"]
    v = (x[:, 1] + 1.0) / 2.0 * (norm["v_hi"] - norm["v_lo"]) + norm["v_lo"]
    return u, v


def d4_shift(x, g):
    """Random dihedral symmetry + circular shift per sample, same for all channels. x: (B,C,N,N), square.
    One gather with per-sample index maps (exact pixel permutation)."""
    B, C, N, _ = x.shape; dev = x.device
    t = torch.randint(0, 8, (B,), generator=g).to(dev)
    sh = torch.randint(0, N, (B, 2), generator=g).to(dev)
    i = torch.arange(N, device=dev).view(1, N, 1).expand(B, N, N); j = torch.arange(N, device=dev).view(1, 1, N).expand(B, N, N)
    i = (i - sh[:, 0].view(B, 1, 1)) % N; j = (j - sh[:, 1].view(B, 1, 1)) % N
    r = (t % 4).view(B, 1, 1); tr = (t >= 4).view(B, 1, 1)
    si = torch.where(r == 0, i, torch.where(r == 1, j, torch.where(r == 2, N - 1 - i, N - 1 - j)))
    sj = torch.where(r == 0, j, torch.where(r == 1, N - 1 - i, torch.where(r == 2, N - 1 - j, i)))
    si, sj = torch.where(tr, sj, si), torch.where(tr, si, sj)
    flat = (si * N + sj).view(B, 1, N * N).expand(B, C, N * N)
    return torch.gather(x.reshape(B, C, N * N), 2, flat).view(B, C, N, N)


# ======================================================================= network
def timestep_embedding(t, dim, max_period=10000.0):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(a), torch.sin(a)], 1)


def conv3(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, 3, stride=stride, padding=1, padding_mode="circular")


class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim, dropout):
        super().__init__()
        self.n1 = nn.GroupNorm(32, cin); self.c1 = conv3(cin, cout)
        self.t = nn.Linear(tdim, 2 * cout)
        self.n2 = nn.GroupNorm(32, cout); self.drop = nn.Dropout(dropout); self.c2 = conv3(cout, cout)
        nn.init.zeros_(self.c2.weight); nn.init.zeros_(self.c2.bias)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(Fn.silu(self.n1(x)))
        scale, shift = self.t(Fn.silu(temb))[:, :, None, None].chunk(2, 1)
        h = self.n2(h) * (1 + scale) + shift
        h = self.c2(self.drop(Fn.silu(h)))
        return self.skip(x) + h


class Attention(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.heads = heads; self.norm = nn.GroupNorm(32, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1); self.proj = nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)

    def forward(self, x, temb=None):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, H * W).unbind(1)
        h = Fn.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return x + self.proj(h.transpose(-1, -2).reshape(B, C, H, W))


class UNet(nn.Module):
    def __init__(self, in_ch=2, width=64, mult=(1, 2, 2, 2), n_res=2, attn_res=(16, 8), dropout=0.1, size=64):
        super().__init__()
        self.cfg = dict(in_ch=in_ch, width=width, mult=list(mult), n_res=n_res, attn_res=list(attn_res), dropout=dropout, size=size)
        tdim = 4 * width
        self.temb = nn.Sequential(nn.Linear(width, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inp = conv3(in_ch, width)
        self.down = nn.ModuleList(); chans = [width]; c = width; res = size
        for li, m in enumerate(mult):
            for _ in range(n_res):
                blk = nn.ModuleList([ResBlock(c, width * m, tdim, dropout)]); c = width * m
                if res in attn_res: blk.append(Attention(c))
                self.down.append(blk); chans.append(c)
            if li < len(mult) - 1:
                self.down.append(nn.ModuleList([conv3(c, c, stride=2)])); chans.append(c); res //= 2
        self.mid = nn.ModuleList([ResBlock(c, c, tdim, dropout), Attention(c), ResBlock(c, c, tdim, dropout)])
        self.up = nn.ModuleList()
        for li, m in reversed(list(enumerate(mult))):
            for _ in range(n_res + 1):
                blk = nn.ModuleList([ResBlock(c + chans.pop(), width * m, tdim, dropout)]); c = width * m
                if res in attn_res: blk.append(Attention(c))
                self.up.append(blk)
            if li > 0:
                self.up.append(nn.ModuleList([nn.Upsample(scale_factor=2, mode="nearest"), conv3(c, c)])); res *= 2
        self.out = nn.Sequential(nn.GroupNorm(32, c), nn.SiLU(), conv3(c, in_ch))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, t):
        temb = self.temb(timestep_embedding(t, self.cfg["width"]))
        h = self.inp(x); hs = [h]
        for blk in self.down:
            if isinstance(blk[0], ResBlock):
                h = blk[0](h, temb)
                for a in blk[1:]: h = a(h)
            else:
                h = blk[0](h)
            hs.append(h)
        h = self.mid[0](h, temb); h = self.mid[1](h); h = self.mid[2](h, temb)
        for blk in self.up:
            if isinstance(blk[0], ResBlock):
                h = blk[0](torch.cat([h, hs.pop()], 1), temb)
                for a in blk[1:]: h = a(h)
            else:
                h = blk[1](blk[0](h))
        return self.out(h)


# ======================================================================= diffusion process
class Diffusion:
    """Discrete-time DDPM with a cosine schedule. All coefficients are kept in float64 and cast on use."""

    def __init__(self, T=1000, s=0.008):
        self.T = T
        f = lambda t: np.cos((t / T + s) / (1 + s) * np.pi / 2) ** 2
        ab = f(np.arange(T + 1)) / f(0)
        self.betas = np.clip(1 - ab[1:] / ab[:-1], 0, 0.999)
        self.alpha_bar = np.cumprod(1 - self.betas)                       # alpha_bar[t], t = 0..T-1
        self.alpha_bar_prev = np.r_[1.0, self.alpha_bar[:-1]]

    def _c(self, arr, t, x):
        return torch.as_tensor(arr, device=x.device, dtype=torch.float64)[t].float().view(-1, *([1] * (x.dim() - 1)))

    def q_sample(self, x0, t, eps):
        return self._c(np.sqrt(self.alpha_bar), t, x0) * x0 + self._c(np.sqrt(1 - self.alpha_bar), t, x0) * eps

    def x0_from_eps(self, xt, t, eps):
        return (xt - self._c(np.sqrt(1 - self.alpha_bar), t, xt) * eps) / self._c(np.sqrt(self.alpha_bar), t, xt)

    def loss(self, model, x0, g):
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), generator=g, device=x0.device)
        eps = torch.randn(x0.shape, generator=g, device=x0.device)
        with torch.autocast(device_type=x0.device.type, dtype=torch.bfloat16, enabled=x0.device.type == "cuda"):
            pred = model(self.q_sample(x0, t, eps), t)
        return Fn.mse_loss(pred.float(), eps)

    def timesteps(self, steps, spacing="uniform"):
        """Descending DDIM timesteps. 'uniform': evenly spaced over [0, T-1]; 'quad': t ~ i^2, i.e. denser near t = 0,
        where the coarse final jumps of uniform spacing leave fine-scale (high-wavenumber) error in the samples."""
        if spacing == "uniform":
            return np.unique(np.linspace(0, self.T - 1, steps).round().astype(int))[::-1]
        if spacing != "quad": raise ValueError(spacing)
        ts = (np.linspace(0, math.sqrt(self.T - 1), steps) ** 2).round().astype(int)
        for i in range(1, steps): ts[i] = max(ts[i], ts[i - 1] + 1)        # exactly `steps` distinct timesteps
        return ts[::-1]

    @torch.no_grad()
    def sample(self, model, n, shape, device, sampler="ddpm", steps=None, eta=1.0, clip=True, seed=0, amp=False,
               return_traj_x0=False, spacing="uniform"):
        """sampler='ddpm': ancestral sampling over all T steps (posterior variance beta_tilde).
        sampler='ddim': `steps` timesteps (spacing 'uniform' or 'quad'), stochasticity eta (eta=1 ~ DDPM, eta=0 deterministic).
        clip: clamp the Tweedie estimate x0_hat to [-1,1] (training data lie in [-1,1] by construction)."""
        g = torch.Generator(device=device).manual_seed(int(seed))
        x = torch.randn((n, *shape), generator=g, device=device)
        ts = np.arange(self.T)[::-1] if sampler == "ddpm" else self.timesteps(steps, spacing)
        for i, t in enumerate(ts):
            tt = torch.full((n,), int(t), device=device, dtype=torch.long)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                eps = model(x, tt).float()
            x0 = self.x0_from_eps(x, tt, eps)
            if clip: x0 = x0.clamp(-1, 1)
            ab = float(self.alpha_bar[t])
            if sampler == "ddpm":
                abp = float(self.alpha_bar_prev[t]); beta = float(self.betas[t])
                mean = (math.sqrt(abp) * beta / (1 - ab)) * x0 + (math.sqrt(1 - beta) * (1 - abp) / (1 - ab)) * x
                var = beta * (1 - abp) / (1 - ab)
                x = mean + (math.sqrt(var) * torch.randn(x.shape, generator=g, device=device) if t > 0 else 0)
            else:
                abp = float(self.alpha_bar[ts[i + 1]]) if i + 1 < len(ts) else 1.0
                eps = (x - math.sqrt(ab) * x0) / math.sqrt(1 - ab)                 # consistent with the clipped x0
                sig = eta * math.sqrt((1 - abp) / (1 - ab) * (1 - ab / abp))
                x = math.sqrt(abp) * x0 + math.sqrt(max(1 - abp - sig ** 2, 0.0)) * eps
                if sig > 0 and i + 1 < len(ts): x = x + sig * torch.randn(x.shape, generator=g, device=device)
        return x


# ======================================================================= EMA, val set, checkpoints
class EMA:
    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = {k: v.detach().float().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model, step):
        d = min(self.decay, (1 + step) / (10 + step))
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point: self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1 - d)
            else: self.shadow[k].copy_(v)

    def copy_to(self, model):
        model.load_state_dict(self.shadow)


def build_val_set(d, norm, max_fields=400):
    idx = stationary_fields(d, "val")
    idx = np.sort(np.random.default_rng(11).permutation(idx)[:max_fields])
    return to_model(d["u"][idx].astype(np.float64), d["v"][idx].astype(np.float64), norm), idx


@torch.no_grad()
def val_loss(model, diff, Xv, device, batch=256):
    """Mean epsilon-MSE over val fields x VAL_T with a fixed noise draw (identical for every evaluation)."""
    model.eval(); g = torch.Generator(device="cpu").manual_seed(VAL_SEED); per_t = []
    for t in VAL_T:
        tot = 0.0
        for i in range(0, len(Xv), batch):
            x0 = torch.as_tensor(Xv[i:i + batch], device=device)
            eps = torch.randn(x0.shape, generator=g).to(device)
            tt = torch.full((len(x0),), t, device=device, dtype=torch.long)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred = model(diff.q_sample(x0, tt, eps), tt)
            tot += Fn.mse_loss(pred.float(), eps, reduction="sum").item()
        per_t.append(tot / Xv.size)
    return float(np.mean(per_t)), dict(zip(map(str, VAL_T), per_t))


def save_grid(x, norm, path, title=""):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        return
    u, v = from_model(x, norm); n = min(8, len(v))
    fig, ax = plt.subplots(2, n, figsize=(1.6 * n, 3.4), squeeze=False)
    for j in range(n):
        ax[0, j].imshow(v[j], cmap="inferno"); ax[1, j].imshow(u[j], cmap="viridis")
        ax[0, j].axis("off"); ax[1, j].axis("off")
    ax[0, 0].set_title("v", fontsize=8, loc="left"); ax[1, 0].set_title("u", fontsize=8, loc="left")
    fig.suptitle(title, fontsize=9); plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = UNet(**ck["model_cfg"]).to(device); m.load_state_dict(ck["ema"]); m.eval()
    return m, Diffusion(ck["T"]), ck


# ======================================================================= training
def train(d, out_dir, steps=150_000, batch=64, lr=2e-4, warmup=1000, width=64, dropout=0.1, ema_decay=0.9999,
          eval_every=2500, preview_every=10_000, seed=0, resume=True, device=None, log=print):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)
    tr = stationary_fields(d, "train"); norm = field_norm(d, tr)
    X = torch.as_tensor(to_model(d["u"][tr].astype(np.float64), d["v"][tr].astype(np.float64), norm), device=device)
    Xv, val_idx = build_val_set(d, norm)
    N = X.shape[-1]
    torch.manual_seed(seed)
    model = UNet(width=width, dropout=dropout, size=N).to(device)
    diff = Diffusion(1000)
    ema = EMA(model, ema_decay)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    g_cpu = torch.Generator().manual_seed(1000 + seed); g_dev = torch.Generator(device=device).manual_seed(2000 + seed)
    meta = dict(dataset_id=dataset_identity(d), norm=norm, model_cfg=model.cfg, T=diff.T, train_fields=len(tr),
                val_fields=val_idx.tolist(), val_t=list(VAL_T), steps=steps, batch=batch, lr=lr, warmup=warmup,
                ema_decay=ema_decay, seed=seed)
    step, best, hist = 0, (math.inf, -1), []
    last = os.path.join(out_dir, "last.pt")
    if resume and os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=False)        # optimizer state is moved to the params' device
        if ck["dataset_id"] != meta["dataset_id"]: raise SystemExit(f"{last} was trained on a different dataset")
        if ck["model_cfg"] != model.cfg: raise SystemExit(f"{last} has a different architecture: {ck['model_cfg']}")
        model.load_state_dict(ck["model"]); ema.shadow = {k: v.to(device) for k, v in ck["ema"].items()}
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        g_cpu.set_state(ck["g_cpu"]); g_dev.set_state(ck["g_dev"])
        step, best, hist = ck["step"], tuple(ck["best"]), ck["hist"]
        log(f"resumed from {last} at step {step} (best val {best[0]:.5f} @ {best[1]})")
    n_par = sum(p.numel() for p in model.parameters())
    log(f"DDPM prior: {len(tr)} train fields (2ch, {N}x{N}), {len(val_idx)} val fields, {n_par / 1e6:.1f}M params, device {device}")
    ema_model = UNet(**model.cfg).to(device)
    t0, run = time.time(), 0.0
    while step < steps:
        model.train()
        b = torch.randint(0, len(X), (batch,), generator=g_cpu).to(device)
        loss = diff.loss(model, d4_shift(X[b], g_cpu), g_dev)
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); ema.update(model, step); step += 1
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if not math.isfinite(loss.item()): raise SystemExit(f"non-finite loss at step {step}")
        if step % eval_every == 0 or step == steps:
            ema.copy_to(ema_model)
            vl, vt = val_loss(ema_model, diff, Xv, device)
            hist.append(dict(step=step, train_loss=run, val_loss=vl, val_per_t=vt, grad_norm=float(gn), seconds=time.time() - t0))
            tag = ""
            if vl < best[0]:
                best = (vl, step); tag = "  *best*"
                torch.save(dict(meta, ema=ema.shadow, step=step, val_loss=vl), os.path.join(out_dir, "best_ema.pt"))
            log(f"step {step:7d}  train {run:.5f}  val(EMA) {vl:.5f}  [t=10: {vt['10']:.4f}, t=990: {vt['990']:.4f}]  "
                f"{(time.time() - t0) / 60:.1f} min{tag}")
            torch.save(dict(meta, model=model.state_dict(), ema=ema.shadow, opt=opt.state_dict(), sched=sched.state_dict(),
                            g_cpu=g_cpu.get_state(), g_dev=g_dev.get_state(), step=step, best=list(best), hist=hist), last)
            json.dump(dict(meta, best_val_loss=best[0], best_step=best[1], hist=hist), open(os.path.join(out_dir, "train_log.json"), "w"), indent=1)
        if preview_every and step % preview_every == 0:
            ema.copy_to(ema_model)
            xs = diff.sample(ema_model, 8, X.shape[1:], device, sampler="ddim", steps=100, eta=1.0, seed=123)
            save_grid(xs.cpu().numpy(), norm, os.path.join(out_dir, f"preview_{step:07d}.png"), f"EMA samples, step {step} (DDIM 100)")
    log(f"done: best EMA val loss {best[0]:.5f} at step {best[1]} -> {os.path.join(out_dir, 'best_ema.pt')}")
    return best
