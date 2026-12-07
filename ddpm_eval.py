"""Phase 4 evaluation: has the DDPM learned the distribution of steady-state Gray-Scott fields?

Reference = TRAIN fields (the distribution the prior was fit to). Every sample-vs-train metric is reported next to
the same metric for held-out VAL fields vs train ("real vs real"), which is what a perfect prior can achieve.
Test splits are never used here.

Metrics
  1. spectra      : radially averaged power spectra of u and v; mean |log10 ratio| of the set-mean spectra.
  2. values       : Wasserstein-1 between per-pixel value distributions (normalised units), u and v.
  3. morphology   : heuristic labels (gray_scott.describe/classify) -> total-variation distance between label
                    frequencies; W1 of k_peak, fg_frac and spectral order.
  4. physics      : (F, k) profiled from each sample with ls_uv, then the relative stationarity residual at those
                    parameters. Calibrated against real val fields with relative noise 1e-4, 1e-3, 1e-2 added
                    (same profiling), so "sample residual ~ real field + x% noise" is interpretable.
  5. (F, k) cover : profiled (F, k) of samples vs the true train (F, k): in-box fraction and 2-D energy distance.
  6. memorisation : nearest-train-neighbour RMS distance, minimised over all circular shifts and the 8 D4
                    symmetries (FFT cross-correlation); compared with val -> train.
"""
import json, os
import numpy as np
import torch
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import cdist

from gray_scott import describe, classify, LABELS, PATTERN_IDS
from inverse_task import ls_uv, steady_residual, in_box, dataset_identity
from ddpm import stationary_fields, to_model, from_model

NOISE_LADDER = (1e-4, 1e-3, 1e-2)
DESC_KEYS = ("k_peak", "fg_frac", "order")


# ----------------------------------------------------------------------- 1. spectra
def radial_spectrum(f):
    """(n,N,N) -> (n, N//2+1) ring-averaged power of the mean-removed field (k = 0 entry is 0)."""
    n, N, _ = f.shape
    kx = np.fft.fftfreq(N, 1.0 / N); K = np.rint(np.hypot(*np.meshgrid(kx, kx, indexing="ij"))).astype(int).ravel()
    nb = N // 2 + 1; sel = K < nb
    onehot = np.zeros((N * N, nb)); onehot[np.flatnonzero(sel), K[sel]] = 1.0
    P = np.abs(np.fft.fft2(f - f.mean((1, 2), keepdims=True))) ** 2
    return (P.reshape(n, -1) @ onehot) / onehot.sum(0)


def spectral_distance(Sa, Sb):
    """Mean over k = 1..N/2 of |log10(mean spectrum a / mean spectrum b)|."""
    a, b = Sa.mean(0)[1:], Sb.mean(0)[1:]
    return float(np.mean(np.abs(np.log10(a + 1e-30) - np.log10(b + 1e-30))))


# ----------------------------------------------------------------------- 2/3. values and morphology
def value_w1(Xa, Xb, ch, n_px=300_000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = Xa[:, ch].ravel(), Xb[:, ch].ravel()
    return float(wasserstein_distance(rng.choice(a, min(n_px, a.size), replace=False), rng.choice(b, min(n_px, b.size), replace=False)))


def morphology(v, qc):
    lab, desc = [], {k: [] for k in DESC_KEYS}
    for f in v:
        dd = describe(f); lab.append(classify(dd, qc))
        for k in DESC_KEYS: desc[k].append(dd[k])
    return np.array(lab), {k: np.array(x, float) for k, x in desc.items()}


def label_freq(lab):
    return {n: float(np.mean(lab == n)) for n in LABELS}


def tv(pa, pb):
    return float(0.5 * sum(abs(pa[k] - pb[k]) for k in pa))


def w1_finite(a, b):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    return float(wasserstein_distance(a, b)) if len(a) and len(b) else float("nan")


# ----------------------------------------------------------------------- 4/5. physics and (F, k)
def profile_and_residual(u, v):
    """ls_uv on each clean/generated (u, v); residual at the profiled parameters. NaN where ls_uv fails."""
    n = len(u); F, k, res = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan); ok = np.zeros(n, bool)
    for i in range(n):
        r = ls_uv(u[i], v[i])
        if r["ok"]:
            ok[i] = True; F[i], k[i] = r["F"], r["k"]; res[i] = steady_residual(u[i], v[i], F[i], k[i])
    return dict(F=F, k=k, ok=ok, residual=res)


def add_noise(f, rel, seed):
    rng = np.random.default_rng(seed)
    return f + rel * np.ptp(f, axis=(1, 2), keepdims=True) * rng.standard_normal(f.shape)


def to_unit(F, k, box):
    return np.stack([(F - box["F"][0]) / (box["F"][1] - box["F"][0]), (k - box["k"][0]) / (box["k"][1] - box["k"][0])], -1)


def energy_distance(A, B, max_n=2000, seed=0):
    rng = np.random.default_rng(seed)
    A = A[rng.permutation(len(A))[:max_n]]; B = B[rng.permutation(len(B))[:max_n]]
    return float(2 * cdist(A, B).mean() - cdist(A, A).mean() - cdist(B, B).mean())


def residual_stats(r):
    r = r[np.isfinite(r)]
    if not len(r): return dict(n=0)
    return dict(n=int(len(r)), median=float(np.median(r)), p10=float(np.percentile(r, 10)), p90=float(np.percentile(r, 90)))


# ----------------------------------------------------------------------- 6. memorisation
def _syms(x):
    out = []
    for t in (False, True):
        y = x.transpose(-1, -2) if t else x
        for r in range(4): out.append(torch.rot90(y, r, (-2, -1)))
    return out


@torch.no_grad()
def nn_distance(A, B, device, a_batch=16, b_batch=1024):
    """For every field in A: min over B, the 8 D4 symmetries and all N^2 circular shifts of the RMS difference.
    A, B: (n,C,N,N) normalised arrays. Returns (n,) RMS distances and the index of the nearest B field."""
    A = torch.as_tensor(A, dtype=torch.float32); B = torch.as_tensor(B, dtype=torch.float32, device=device)
    C, N = B.shape[1], B.shape[-1]
    nB = (B ** 2).sum((1, 2, 3)); FB = torch.fft.rfft2(B)
    best = torch.full((len(A),), float("inf")); arg = torch.zeros(len(A), dtype=torch.long)
    for i in range(0, len(A), a_batch):
        a = A[i:i + a_batch].to(device); na = (a ** 2).sum((1, 2, 3))
        bb = torch.full((len(a),), float("inf"), device=device); ba = torch.zeros(len(a), dtype=torch.long, device=device)
        for s in _syms(a):
            FA = torch.fft.rfft2(s)
            for j in range(0, len(B), b_batch):
                corr = torch.fft.irfft2(FA[:, None] * FB[None, j:j + b_batch].conj(), s=(N, N)).sum(2)   # (a, b, N, N)
                d2 = na[:, None] + nB[None, j:j + b_batch] - 2 * corr.flatten(2).amax(-1)
                m, am = d2.min(1)
                upd = m < bb; bb = torch.where(upd, m, bb); ba = torch.where(upd, am + j, ba)
        best[i:i + len(a)] = bb.clamp_min(0).cpu(); arg[i:i + len(a)] = ba.cpu()
    return torch.sqrt(best / (C * N * N)).numpy(), arg.numpy()


# ----------------------------------------------------------------------- main evaluation
def evaluate(d, samples_x, norm, out_prefix, device=None, max_ref=None, seed=0, log=print):
    """samples_x: (n,2,N,N) normalised samples. Writes <out_prefix>_summary.json and diagnostic PNGs."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    box, qc = d["config"]["box"], d["config"]["qc"]
    tr, va = stationary_fields(d, "train"), stationary_fields(d, "val")
    if max_ref: tr = np.sort(np.random.default_rng(seed).permutation(tr)[:max_ref])
    Xs = np.asarray(samples_x, np.float32)
    finite = np.isfinite(Xs).all((1, 2, 3))
    if not finite.all(): log(f"  WARNING: {int((~finite).sum())} non-finite samples dropped")
    Xs_all, Xs = Xs, Xs[finite]
    us, vs = from_model(Xs, norm)
    ut, vt = d["u"][tr].astype(np.float64), d["v"][tr].astype(np.float64)
    uv_, vv_ = d["u"][va].astype(np.float64), d["v"][va].astype(np.float64)
    Xt, Xv = to_model(ut, vt, norm), to_model(uv_, vv_, norm)
    out = dict(dataset_id=dataset_identity(d), n_samples=len(Xs), n_train_ref=len(tr), n_val=len(va),
               n_samples_total=len(Xs_all), finite_fraction=float(finite.mean()),
               out_of_range_fraction=float((np.abs(Xs) > 1.0 + 1e-6).any((1, 2, 3)).mean()))
    log(f"evaluating {len(Xs)} samples vs {len(tr)} train fields (real-vs-real baseline: {len(va)} val fields)")

    # 1. spectra
    sp = {}
    for name, (s_, t_, v_) in dict(u=(us, ut, uv_), v=(vs, vt, vv_)).items():
        Ss, St, Sv = radial_spectrum(s_), radial_spectrum(t_), radial_spectrum(v_)
        sp[name] = dict(samples=spectral_distance(Ss, St), val_baseline=spectral_distance(Sv, St),
                        mean_samples=Ss.mean(0).tolist(), mean_train=St.mean(0).tolist(), mean_val=Sv.mean(0).tolist())
    out["spectral_log10_dist"] = {k: dict(samples=v["samples"], val_baseline=v["val_baseline"]) for k, v in sp.items()}
    log(f"  spectra    |log10 ratio|  u {sp['u']['samples']:.3f} (val {sp['u']['val_baseline']:.3f})   v {sp['v']['samples']:.3f} (val {sp['v']['val_baseline']:.3f})")

    # 2. pixel values
    out["value_w1"] = {c: dict(samples=value_w1(Xs, Xt, i, seed=seed), val_baseline=value_w1(Xv, Xt, i, seed=seed)) for i, c in enumerate("uv")}
    log(f"  values     W1             u {out['value_w1']['u']['samples']:.4f} (val {out['value_w1']['u']['val_baseline']:.4f})   "
        f"v {out['value_w1']['v']['samples']:.4f} (val {out['value_w1']['v']['val_baseline']:.4f})")

    # 3. morphology
    ls, ds = morphology(vs, qc); lt, dt = morphology(vt, qc); lv, dv = morphology(vv_, qc)
    fs, ft, fv = label_freq(ls), label_freq(lt), label_freq(lv)
    out["morphology"] = dict(tv_samples=tv(fs, ft), tv_val_baseline=tv(fv, ft),
                             freq_samples={k: v for k, v in fs.items() if v}, freq_train={k: v for k, v in ft.items() if v},
                             freq_val={k: v for k, v in fv.items() if v},
                             non_pattern_fraction=float(np.mean(~np.isin(ls, [LABELS[i] for i in PATTERN_IDS]))),
                             desc_w1={k: dict(samples=w1_finite(ds[k], dt[k]), val_baseline=w1_finite(dv[k], dt[k])) for k in DESC_KEYS})
    log(f"  morphology TV             {out['morphology']['tv_samples']:.3f} (val {out['morphology']['tv_val_baseline']:.3f})   "
        f"non-pattern samples {out['morphology']['non_pattern_fraction']:.3f}")

    # 4/5. physics
    ps, pv = profile_and_residual(us, vs), profile_and_residual(uv_, vv_)
    true_res_val = np.array([steady_residual(uv_[i], vv_[i], d["F"][va[i]], d["k"][va[i]]) for i in range(len(va))])
    ladder_res = {rel: profile_and_residual(add_noise(uv_, rel, 10 + j), add_noise(vv_, rel, 20 + j))["residual"]
                  for j, rel in enumerate(NOISE_LADDER)}
    ladder = {f"{rel:g}": residual_stats(r) for rel, r in ladder_res.items()}
    err_val = np.hypot(*(to_unit(pv["F"], pv["k"], box) - to_unit(d["F"][va], d["k"][va], box)).T)
    inb = np.array([ps["ok"][i] and in_box(ps["F"][i], ps["k"][i], box) for i in range(len(Xs))])
    U_true = to_unit(d["F"][tr], d["k"][tr], box)
    out["physics"] = dict(ls_uv_fail_fraction=float(1 - ps["ok"].mean()), residual_samples=residual_stats(ps["residual"]),
                          residual_val_profiled=residual_stats(pv["residual"]), residual_val_true_params=residual_stats(true_res_val),
                          residual_val_plus_noise=ladder, val_profiled_param_err_median_box=float(np.nanmedian(err_val)))
    out["params"] = dict(in_box_fraction=float(inb.mean()),
                         energy_dist_samples=energy_distance(to_unit(ps["F"][inb], ps["k"][inb], box), U_true) if inb.sum() > 1 else float("nan"),
                         energy_dist_val_baseline=energy_distance(to_unit(d["F"][va], d["k"][va], box), U_true))
    rs = out["physics"]["residual_samples"]
    log(f"  physics    residual median {rs.get('median', float('nan')):.2e} (real val {out['physics']['residual_val_profiled']['median']:.2e}; "
        + ", ".join(f"+{k} noise {v['median']:.2e}" for k, v in ladder.items()) + ")")
    log(f"  (F,k)      in box {out['params']['in_box_fraction']:.3f}   energy dist {out['params']['energy_dist_samples']:.4f} "
        f"(val {out['params']['energy_dist_val_baseline']:.4f})")

    # 6. memorisation
    nn_s, arg_s = nn_distance(Xs, Xt, device); nn_v, _ = nn_distance(Xv, Xt, device)
    q01 = float(np.percentile(nn_v, 1))
    out["memorisation"] = dict(nn_rms_samples=dict(median=float(np.median(nn_s)), p5=float(np.percentile(nn_s, 5)), min=float(nn_s.min())),
                               nn_rms_val_baseline=dict(median=float(np.median(nn_v)), p1=q01, p5=float(np.percentile(nn_v, 5)), min=float(nn_v.min())),
                               frac_samples_below_val_p1=float(np.mean(nn_s < q01)),
                               n_unique_nearest_train=int(len(np.unique(arg_s))))
    m = out["memorisation"]
    log(f"  memorise   NN rms median {m['nn_rms_samples']['median']:.4f} (val {m['nn_rms_val_baseline']['median']:.4f}); "
        f"below val 1st pct: {m['frac_samples_below_val_p1']:.3f}; distinct nearest train fields {m['n_unique_nearest_train']}")

    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    json.dump(out, open(out_prefix + "_summary.json", "w"), indent=1)
    np.savez_compressed(out_prefix + "_per_sample.npz", F_prof=ps["F"], k_prof=ps["k"], ls_ok=ps["ok"], residual=ps["residual"],
                        label=ls.astype(str), nn_rms=nn_s, nn_train_idx=tr[arg_s])
    _plots(out_prefix, Xs, Xt, sp, ps, pv, ladder_res=ladder_res,
           U_true=U_true, Us=to_unit(ps["F"], ps["k"], box), nn_s=nn_s, nn_v=nn_v, norm=norm)
    log(f"saved {out_prefix}_summary.json, _per_sample.npz, _grid.png, _diagnostics.png")
    return out


def _plots(prefix, Xs, Xt, sp, ps, pv, ladder_res, U_true, Us, nn_s, nn_v, norm):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        return
    n = min(12, len(Xs), len(Xt)); rng = np.random.default_rng(0)
    pick_s, pick_t = rng.permutation(len(Xs))[:n], rng.permutation(len(Xt))[:n]
    fig, ax = plt.subplots(4, n, figsize=(1.3 * n, 5.6), squeeze=False)
    for row, (X, ch, nm) in enumerate(((Xs[pick_s], 1, "sample v"), (Xs[pick_s], 0, "sample u"), (Xt[pick_t], 1, "train v"), (Xt[pick_t], 0, "train u"))):
        for j in range(n):
            ax[row, j].imshow(X[j, ch], cmap="inferno" if ch else "viridis", vmin=-1, vmax=1); ax[row, j].axis("off")
        ax[row, 0].set_title(nm, fontsize=7, loc="left")
    plt.tight_layout(); plt.savefig(prefix + "_grid.png", dpi=120); plt.close()

    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    for a, c in zip(ax[0, :2], "uv"):
        k = np.arange(len(sp[c]["mean_train"]))[1:]
        for key, lab in (("mean_train", "train"), ("mean_val", "val"), ("mean_samples", "samples")):
            a.semilogy(k, np.array(sp[c][key])[1:], label=lab)
        a.set_xlabel("wavenumber (cycles/domain)"); a.set_title(f"mean radial power spectrum of {c}"); a.legend()
    a = ax[0, 2]; bins = np.linspace(-1, 1, 81)
    for X, lab in ((Xt, "train"), (Xs, "samples")): a.hist(X[:, 1].ravel(), bins, density=True, histtype="step", label=lab)
    a.set_yscale("log"); a.set_title("normalised v pixel values"); a.legend()
    a = ax[1, 0]; allr = np.concatenate([r[np.isfinite(r)] for r in [ps["residual"], pv["residual"]] + list(ladder_res.values())])
    bins = np.logspace(np.log10(max(allr.min(), 1e-12)), np.log10(allr.max()), 60) if len(allr) else 10
    a.hist(pv["residual"][np.isfinite(pv["residual"])], bins, histtype="step", label="val (clean)")
    for rel, r in ladder_res.items(): a.hist(r[np.isfinite(r)], bins, histtype="step", ls="--", label=f"val + {rel:g} noise")
    a.hist(ps["residual"][np.isfinite(ps["residual"])], bins, histtype="stepfilled", alpha=0.4, label="samples")
    a.set_xscale("log"); a.set_title("stationarity residual at profiled (F, k)"); a.legend(fontsize=7)
    a = ax[1, 1]; a.scatter(U_true[:, 1], U_true[:, 0], s=2, c="0.7", label="train truth")
    ok = np.isfinite(Us).all(1); a.scatter(Us[ok, 1], Us[ok, 0], s=4, c="C3", label="samples (profiled)")
    a.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False)); a.set_xlim(-0.3, 1.3); a.set_ylim(-0.3, 1.3)
    a.set_xlabel("k (unit box)"); a.set_ylabel("F (unit box)"); a.set_title("(F, k) profiled from samples"); a.legend(fontsize=7)
    a = ax[1, 2]; bins = np.linspace(0, max(nn_s.max(), nn_v.max()) * 1.05, 50)
    a.hist(nn_v, bins, density=True, histtype="step", label="val -> train"); a.hist(nn_s, bins, density=True, histtype="step", label="samples -> train")
    a.set_title("nearest-train-neighbour RMS (shift + D4 invariant)"); a.legend()
    plt.tight_layout(); plt.savefig(prefix + "_diagnostics.png", dpi=110); plt.close()
