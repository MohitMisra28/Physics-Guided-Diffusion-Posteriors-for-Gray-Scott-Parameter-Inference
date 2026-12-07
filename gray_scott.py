#!/usr/bin/env python3
"""Gray-Scott forward simulator + research-grade dataset-generation pipeline.

PDE (periodic BC, 5-point Laplacian, explicit Euler, Du=0.16, Dv=0.08, dt=dx=1):
    u_t = Du*lap(u) - u v^2 + F(1-u)
    v_t = Dv*lap(v) + u v^2 - (F+k) v

Pipeline stages (all deterministic given `master_seed` + config):
    1. verify    : numerical / reproducibility unit checks              (--verify)
    2. pilot     : dense (F,k) sweep -> morphology map, diagnostics      (--pilot)
    3. dataset   : morphology-aware stratified sampling, convergence-
                   checked simulation, QC, splits, metadata, plots       (--dataset)
    4. plot      : re-make diagnostics from a saved dataset              (--plot)

Initial condition (documented, seeded, configurable via cfg["init"]):
    u = 1, v = 0 background; n ~ U{4..12} square seeds (side ~ U{4..8} px, periodic
    placement) set to (u,v) = (0.5, 0.25); then N(0, 0.02^2) noise on both fields, clipped
    to [0,1]. Every simulation owns an integer seed -> np.random.default_rng(seed).

Convergence: every `check_every` steps compute rel = ||v - v_prev|| / (||v_prev|| + eps).
A sample is converged after `patience` consecutive checks with rel < tol (and t >= min_steps),
or when it is extinct (max v < extinct_tol). Capped at `max_steps`. Converged samples are
removed from the active batch (cheaper batches); non-converged ones are flagged, not hidden.

v1.1 (Phase-2 patch): tol=1e-2, patience=3, max_steps=40000; non-converged patterns are rejected;
an accepted sample must also satisfy the stationarity residual test
    residual = RMS(one explicit-Euler step update at the true (F,k)) / RMS(u v^2) < qc.max_residual
(reason code 6 'nonstationary' otherwise). The residual is stored per sample as q_residual.

Morphology labels are HEURISTIC METADATA computed from the simulated field. They are never
the inverse target; the ground truth is always the exact (F, k).
"""
import argparse, copy, hashlib, json, os, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

VERSION = "gs-dataset-v1.1"

# ----------------------------------------------------------------------------------------
# Labels / constants
# ----------------------------------------------------------------------------------------
LABELS = ["spots", "spot_array", "stripes", "labyrinth", "maze", "mixed", "holes", "other",
          "uniform", "extinct", "invalid"]
LABEL_ID = {n: i for i, n in enumerate(LABELS)}
PATTERN_IDS = list(range(8))                      # labels 0..7 are pattern-forming
REASONS = ["ok", "nonfinite", "out_of_bounds", "extinct", "uniform", "pattern_nonconverged", "nonstationary"]
SPLIT_NAMES = ["train", "val", "test_interp", "test_ood"]   # -1 = buffer (excluded)
DESC_NAMES = ["v_min", "v_max", "v_mean", "v_std", "thr", "fg_frac", "n_fg", "n_bg",
              "fg_largest", "fg_elong", "fg_compact", "bg_largest", "bg_elong", "bg_compact",
              "k_peak", "aniso", "order"]

# Heuristic classifier thresholds (metadata only; inspect contact sheet to validate!)
CLASSIFIER = dict(min_area=4, compact_E=1.3, holes_frac=0.5, spot_compact=0.75,
                  line_compact=0.25, spot_array_order=0.90, min_array_spots=12, stripe_aniso=0.55,
                  lab_largest=0.6, min_spots=3)

PATTERNS = {"spots": (0.030, 0.062), "stripes": (0.022, 0.051), "maze": (0.029, 0.057)}  # legacy presets (verify only)

DEFAULT_CONFIG = dict(
    version=VERSION,
    master_seed=20240607,
    solver=dict(N=64, Du=0.16, Dv=0.08, dt=1.0, dx=1.0),
    init=dict(n_seeds=[4, 12], seed_size=[4, 8], u_seed=0.5, v_seed=0.25, noise=0.02),
    convergence=dict(max_steps=40000, min_steps=2000, check_every=250, tol=1e-3, patience=3,
                     criterion="residual", extinct_tol=1e-5, eps=1e-12),
    box=dict(F=[0.020, 0.035], k=[0.045, 0.065]),
    pilot=dict(nF=32, nk=32, n_seeds=1),
    qc=dict(bounds_tol=1e-6, uniform_range=0.05, extinct_vmax=1e-3,
            accept_nonconverged=False,     # v1.1: non-converged patterns are rejected
            max_residual=1e-3,             # v1.1: stationarity residual threshold (see module docstring)
            nonpattern_keep_frac=0.0),     # fraction of dataset allowed to be uniform/extinct
    sampling=dict(n_samples=12000, coverage_frac=0.5, alpha=0.5, max_boost=6.0,
                  transition_boost=2.0, halo_weight=0.5, round_size_frac=0.25, max_rounds=60),
    split=dict(frac_val=0.15, frac_test_interp=0.075, frac_test_ood=0.075,
               fine_grid=24, ood_grid=8, ood_buffer=0.15),
    run=dict(workers=min(os.cpu_count() or 1, 8), batch_size=64, cache_rounds=True,
             out_dir="gs_output"),
)

LIMITATIONS = [
    "Covers only the explored (F,k) box and its pattern-forming cells; Du=0.16, Dv=0.08, N=64, periodic BC are fixed.",
    "Morphology labels are heuristic metadata (ambiguous near transitions; 'labyrinth' vs 'maze' is a connectivity heuristic).",
    "Pilot uses few seeds per cell, so region boundaries are approximate; some samples near boundaries are rejected (counted).",
    "Only samples that converged AND pass the stationarity residual test are kept; persistently dynamic regimes are therefore excluded by design.",
    "A low residual at the stopping time does not exclude very slow transients (e.g. late extinction); a 150k-step continuation check on validation fields found none.",
    "Sampling is deliberately NOT the natural area measure of parameter space: half is area-proportional, half is morphology-balanced.",
    "Initial conditions are seeded square perturbations + noise; other IC families are not represented.",
]


# ----------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------
def _json_default(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    raise TypeError(type(o))

def _hash(obj):
    return hashlib.md5(json.dumps(obj, sort_keys=True, default=_json_default).encode()).hexdigest()[:10]

def deep_update(d, u):
    for k_, v_ in u.items():
        if isinstance(v_, dict) and isinstance(d.get(k_), dict): deep_update(d[k_], v_)
        else: d[k_] = v_
    return d

def derive_seeds(master, stream, idx):
    """Deterministic per-simulation integer seeds: f(master_seed, stream, global index)."""
    return np.array([np.random.SeedSequence([int(master), int(stream), int(i)]).generate_state(1)[0]
                     for i in idx], dtype=np.int64)


# ----------------------------------------------------------------------------------------
# 1. Forward model
# ----------------------------------------------------------------------------------------
def laplacian_ref(a, dx=1.0):
    """Reference 5-point periodic Laplacian (np.roll)."""
    return (np.roll(a, 1, -1) + np.roll(a, -1, -1) + np.roll(a, 1, -2) + np.roll(a, -1, -2) - 4 * a) / dx**2

def laplacian(a, dx=1.0):
    """5-point periodic Laplacian on the last two axes (slice-based, ~2x faster than np.roll)."""
    out = -4.0 * a
    out[..., 1:, :] += a[..., :-1, :]; out[..., 0, :] += a[..., -1, :]
    out[..., :-1, :] += a[..., 1:, :]; out[..., -1, :] += a[..., 0, :]
    out[..., :, 1:] += a[..., :, :-1]; out[..., :, 0] += a[..., :, -1]
    out[..., :, :-1] += a[..., :, 1:]; out[..., :, -1] += a[..., :, 0]
    return out / dx**2 if dx != 1.0 else out

def check_stability(Du, Dv, dt, dx):
    """Explicit-Euler diffusion limit in 2D: max(D) dt / dx^2 <= 1/4."""
    r = max(Du, Dv) * dt / dx**2
    if r > 0.25:
        raise ValueError(f"Unstable: max(Du,Dv)*dt/dx^2 = {r:.3f} > 0.25")
    return r

def init_state(seeds, N=64, init=None):
    """Seeded initial conditions (see module docstring). Returns u,v of shape (B,N,N)."""
    c = {**DEFAULT_CONFIG["init"], **(init or {})}
    seeds = np.atleast_1d(np.asarray(seeds, dtype=np.int64)); B = len(seeds)
    u = np.ones((B, N, N)); v = np.zeros((B, N, N))
    for b, s in enumerate(seeds):
        rng = np.random.default_rng(int(s))
        for _ in range(int(rng.integers(c["n_seeds"][0], c["n_seeds"][1] + 1))):
            sz = int(rng.integers(c["seed_size"][0], c["seed_size"][1] + 1))
            x, y = rng.integers(0, N, 2)
            ix, iy = (x + np.arange(sz)) % N, (y + np.arange(sz)) % N      # periodic placement
            u[b][np.ix_(ix, iy)] = c["u_seed"]; v[b][np.ix_(ix, iy)] = c["v_seed"]
        u[b] += c["noise"] * rng.standard_normal((N, N)); v[b] += c["noise"] * rng.standard_normal((N, N))
    return np.clip(u, 0, 1), np.clip(v, 0, 1)

def _euler(u, v, F, k, n, Du, Dv, dt, dx):
    Fk = F + k
    with np.errstate(all="ignore"):
        for _ in range(n):
            uvv = u * v * v
            du = Du * laplacian(u, dx) - uvv + F * (1 - u)
            dv = Dv * laplacian(v, dx) + uvv - Fk * v
            u = u + dt * du; v = v + dt * dv
    return u, v

def integrate(u, v, F, k, steps, Du=0.16, Dv=0.08, dt=1.0, dx=1.0):
    """Fixed-step explicit Euler (no convergence logic). F,k scalar or (B,)."""
    check_stability(Du, Dv, dt, dx)
    B = u.shape[0]
    F = np.broadcast_to(np.asarray(F, float).reshape(-1), (B,))[:, None, None]
    k = np.broadcast_to(np.asarray(k, float).reshape(-1), (B,))[:, None, None]
    return _euler(u.copy(), v.copy(), F, k, steps, Du, Dv, dt, dx)

def simulate(F, k, N=64, Du=0.16, Dv=0.08, dt=1.0, dx=1.0, seeds=None, state=None, init=None, conv=None):
    """Batched simulation with per-sample convergence detection.
    Returns u, v (B,N,N) float64 and info dict(steps, converged, final_change, finite, extinct)."""
    F = np.atleast_1d(np.asarray(F, float)); k = np.atleast_1d(np.asarray(k, float))
    B = max(F.size, k.size); F = np.broadcast_to(F, (B,)).copy(); k = np.broadcast_to(k, (B,)).copy()
    check_stability(Du, Dv, dt, dx)
    c = {**DEFAULT_CONFIG["convergence"], **(conv or {})}
    if state is None:
        seeds = np.arange(B) if seeds is None else np.broadcast_to(np.asarray(seeds), (B,))
        u, v = init_state(seeds, N, init)
    else:
        u, v = (np.array(s, float) for s in state)
    outu, outv = u.copy(), v.copy()
    steps = np.zeros(B, np.int64); conv_f = np.zeros(B, bool); change = np.full(B, np.nan)
    finite = np.ones(B, bool); extinct = np.zeros(B, bool)
    idx = np.arange(B); vprev = v.copy(); streak = np.zeros(B, np.int64); t = 0
    while idx.size and t < c["max_steps"]:
        n = min(c["check_every"], c["max_steps"] - t)
        u, v = _euler(u, v, F[idx, None, None], k[idx, None, None], n, Du, Dv, dt, dx); t += n
        m = len(idx)
        fin = np.isfinite(u).all((1, 2)) & np.isfinite(v).all((1, 2))
        with np.errstate(all="ignore"):
            if c.get("criterion") == "residual":
                ch = stationarity_residual(u, v, F[idx], k[idx], Du, Dv, dx)
            else:
                ch = np.linalg.norm((v - vprev).reshape(m, -1), axis=1) / (np.linalg.norm(vprev.reshape(m, -1), axis=1) + c["eps"])
            vmax = v.reshape(m, -1).max(1)        
        
        ext = fin & (vmax < c["extinct_tol"])
        streak = np.where(fin & (ch < c["tol"]) & (t >= c["min_steps"]), streak + 1, 0)
        done = fin & (streak >= c["patience"])
        stop = ~fin | ext | done
        change[idx] = ch
        r = idx[stop]
        outu[r], outv[r], steps[r] = u[stop], v[stop], t
        finite[r] = fin[stop]; conv_f[r] = (ext | done)[stop]; extinct[r] = ext[stop]
        keep = ~stop
        idx, u, v, streak = idx[keep], u[keep], v[keep], streak[keep]; vprev = v.copy()
    if idx.size: outu[idx], outv[idx], steps[idx] = u, v, t
    return outu, outv, dict(steps=steps, converged=conv_f, final_change=change, finite=finite, extinct=extinct)

def stationarity_residual(u, v, F, k, Du=0.16, Dv=0.08, dx=1.0):
    """Per-sample relative stationarity residual, (B,). Equals RMS of the explicit-Euler update (dt=1)
    at the true (F,k), divided by RMS(u v^2). Same definition as inverse_task.steady_residual."""
    u = np.asarray(u, np.float64); v = np.asarray(v, np.float64)
    Fb = np.asarray(F, np.float64).reshape(-1)[:, None, None]; kb = np.asarray(k, np.float64).reshape(-1)[:, None, None]
    uvv = u * v * v
    ru = Du * laplacian(u, dx) - uvv + Fb * (1 - u)
    rv = Dv * laplacian(v, dx) + uvv - (Fb + kb) * v
    with np.errstate(all="ignore"):
        return np.sqrt(np.mean(ru ** 2 + rv ** 2, (1, 2)) / 2) / (np.sqrt(np.mean(uvv ** 2, (1, 2))) + 1e-30)


# ----------------------------------------------------------------------------------------
# 2. Pattern diagnostics / heuristic morphology
# ----------------------------------------------------------------------------------------
def otsu(x, bins=64):
    h, e = np.histogram(x.ravel(), bins=bins); c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h); w1 = w0[-1] - w0; s = np.cumsum(h * c)
    m0 = s / np.maximum(w0, 1); m1 = (s[-1] - s) / np.maximum(w1, 1)
    return e[np.argmax(w0 * w1 * (m0 - m1) ** 2) + 1]

def label_periodic(mask, conn):
    """Connected components on the torus (scipy label + union across wrap-around edges)."""
    from scipy import ndimage
    lab, n = ndimage.label(mask, structure=ndimage.generate_binary_structure(2, 1 if conn == 4 else 2))
    if n == 0: return lab, 0
    parent = np.arange(n + 1)
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for d in ((0,) if conn == 4 else (-1, 0, 1)):
        for a, b in ((lab[0, :], np.roll(lab[-1, :], d)), (lab[:, 0], np.roll(lab[:, -1], d))):
            sel = (a > 0) & (b > 0)
            for x, y in zip(a[sel], b[sel]):
                rx, ry = find(x), find(y)
                if rx != ry: parent[max(rx, ry)] = min(rx, ry)
    roots = np.array([find(i) for i in range(n + 1)])
    _, inv = np.unique(roots[lab], return_inverse=True)
    inv = inv.reshape(lab.shape)
    return inv, inv.max()

def comp_stats(mask, conn):
    """n components (area >= min_area), largest-component share, area-weighted elongation & compact share.
    Elongation E = boundary_pixels / (2 sqrt(pi A)): ~1 for discs, >>1 for worms/stripes."""
    lab, n = label_periodic(mask, conn)
    z = dict(n=0, largest=0.0, elong=0.0, compact=0.0)
    if n == 0: return z
    area = np.bincount(lab.ravel(), minlength=n + 1)[1:].astype(float)
    nb = ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
    per = np.bincount(lab[mask & nb], minlength=n + 1)[1:].astype(float)
    ok = area >= CLASSIFIER["min_area"]
    if not ok.any(): return z
    area, per = area[ok], per[ok]
    E = per / (2 * np.sqrt(np.pi * area))
    w = area / area.sum()
    return dict(n=int(ok.sum()), largest=float(area.max() / area.sum()), elong=float((w * E).sum()),
                compact=float(w[E < CLASSIFIER["compact_E"]].sum()))

@lru_cache(maxsize=4)
def _kgrid(N):
    kx = np.fft.fftfreq(N, 1.0 / N); KX, KY = np.meshgrid(kx, kx, indexing="ij")
    return np.hypot(KX, KY), np.arctan2(KY, KX)

def spectral_stats(v):
    """(k_peak [cycles/domain], aniso in [0,1], order in [0,1])."""
    N = v.shape[0]; K, TH = _kgrid(N)
    P = np.abs(np.fft.fft2(v - v.mean())) ** 2
    rad = np.bincount(np.rint(K).astype(int).ravel(), P.ravel())[: N // 2 + 1]; rad[0] = 0
    kp = int(np.argmax(rad))
    ring = (np.abs(K - kp) <= 1.5) & (K > 0); pr = P[ring]; s = pr.sum() + 1e-30
    return float((pr * K[ring]).sum() / s), float(np.abs((pr * np.exp(2j * TH[ring])).sum()) / s), float(s / (P.sum() + 1e-30))

def describe(v):
    """Quantitative pattern descriptors of one v field (NaN morphology descriptors if trivial)."""
    d = {n: np.nan for n in DESC_NAMES}
    d.update(v_min=float(v.min()), v_max=float(v.max()), v_mean=float(v.mean()), v_std=float(v.std()))
    if d["v_max"] - d["v_min"] < 1e-3: return d
    thr = otsu(v); m = v > thr
    fg, bg = comp_stats(m, 4), comp_stats(~m, 8)
    kp, an, od = spectral_stats(v)
    d.update(thr=float(thr), fg_frac=float(m.mean()), n_fg=fg["n"], n_bg=bg["n"], fg_largest=fg["largest"],
             fg_elong=fg["elong"], fg_compact=fg["compact"], bg_largest=bg["largest"], bg_elong=bg["elong"],
             bg_compact=bg["compact"], k_peak=kp, aniso=an, order=od)
    return d

def classify(d, qc):
    """Rule-based morphology METADATA from descriptors. Never used as an inverse target."""
    C = CLASSIFIER
    if d["v_max"] < qc["extinct_vmax"]: return "extinct"
    if d["v_max"] - d["v_min"] < qc["uniform_range"]: return "uniform"
    if d["fg_frac"] > C["holes_frac"] and d["n_bg"] >= 3 and d["bg_compact"] > 0.7: return "holes"
    if d["fg_compact"] >= C["spot_compact"]:
        if d["n_fg"] >= C["min_spots"]: return "spot_array" if (d["order"] > C["spot_array_order"] and d["n_fg"] >= C["min_array_spots"]) else "spots"
        return "other"
    if d["fg_compact"] <= C["line_compact"]:
        if d["aniso"] >= C["stripe_aniso"]: return "stripes"
        return "labyrinth" if d["fg_largest"] >= C["lab_largest"] else "maze"
    return "mixed"


# ----------------------------------------------------------------------------------------
# 3. Quality control + worker
# ----------------------------------------------------------------------------------------
def evaluate(u, v, info, cfg):
    """Per-sample QC reason code, descriptors and heuristic label."""
    qc = cfg["qc"]; B = len(v); tol = qc["bounds_tol"]
    desc = np.full((B, len(DESC_NAMES)), np.nan, np.float32)
    label = np.full(B, LABEL_ID["invalid"], np.int8); reason = np.zeros(B, np.int8)
    for b in range(B):
        if not info["finite"][b]: reason[b] = 1; continue
        oob = u[b].min() < -tol or u[b].max() > 1 + tol or v[b].min() < -tol or v[b].max() > 1 + tol
        d = describe(v[b]); desc[b] = [d[n] for n in DESC_NAMES]
        lab = classify(d, qc); label[b] = LABEL_ID[lab]
        reason[b] = 2 if oob else 3 if lab == "extinct" else 4 if lab == "uniform" else (0 if info["converged"][b] else 5)
    with np.errstate(all="ignore"):
        ext = {n: f(a.reshape(B, -1), axis=1).astype(np.float32) for n, f, a in
               (("umin", np.min, u), ("umax", np.max, u), ("vmin", np.min, v), ("vmax", np.max, v))}
    return dict(desc=desc, label=label, reason=reason, steps=info["steps"].astype(np.int32),
                converged=info["converged"], final_change=info["final_change"].astype(np.float32), **ext)

def _worker(task):
    F, k, seeds, cfg = task; s = cfg["solver"]
    u, v, info = simulate(F, k, s["N"], s["Du"], s["Dv"], s["dt"], s["dx"], seeds=seeds,
                          init=cfg["init"], conv=cfg["convergence"])
    out = evaluate(u, v, info, cfg)
    # v1.1: stationarity test on the float64 end state with the true (F,k) and the generator's own scheme
    res = stationarity_residual(u, v, F, k, s["Du"], s["Dv"], s["dx"])
    out["residual"] = res.astype(np.float32)
    out["reason"][(out["reason"] == 0) & ~(res < cfg["qc"].get("max_residual", np.inf))] = 6
    return dict(u=u.astype(np.float32), v=v.astype(np.float32), **out)

def run_simulations(F, k, seeds, cfg, tag="sim"):
    bs, w = cfg["run"]["batch_size"], cfg["run"]["workers"]
    tasks = [(F[i:i + bs], k[i:i + bs], seeds[i:i + bs], cfg) for i in range(0, len(F), bs)]
    outs = []; t0 = time.time()
    def prog(i): print(f"\r  [{tag}] {i}/{len(tasks)} batches  ({time.time()-t0:.0f}s)", end="", flush=True)
    if w <= 1 or len(tasks) == 1:
        for i, t in enumerate(tasks): outs.append(_worker(t)); prog(i + 1)
    else:
        with ProcessPoolExecutor(w) as ex:
            for i, o in enumerate(ex.map(_worker, tasks)): outs.append(o); prog(i + 1)
    print()
    return {key: np.concatenate([o[key] for o in outs]) for key in outs[0]}


# ----------------------------------------------------------------------------------------
# 4. Pilot sweep
# ----------------------------------------------------------------------------------------
def pilot_hash(cfg):
    keys = ("version", "master_seed", "solver", "init", "convergence", "box", "pilot", "qc")
    return _hash([{k_: cfg[k_] for k_ in keys}, CLASSIFIER])

def cell_geometry(cfg):
    (F0, F1), (k0, k1) = cfg["box"]["F"], cfg["box"]["k"]; nF, nk = cfg["pilot"]["nF"], cfg["pilot"]["nk"]
    dF, dk = (F1 - F0) / nF, (k1 - k0) / nk
    return F0 + dF * (np.arange(nF) + .5), k0 + dk * (np.arange(nk) + .5), dF, dk

def run_pilot(cfg, out_dir):
    Fc, kc, dF, dk = cell_geometry(cfg); nF, nk, ns = len(Fc), len(kc), cfg["pilot"]["n_seeds"]
    FF, KK = np.meshgrid(Fc, kc, indexing="ij")
    F = np.repeat(FF.ravel(), ns); k = np.repeat(KK.ravel(), ns)
    seeds = derive_seeds(cfg["master_seed"], 1, np.arange(len(F)))
    print(f"== Pilot sweep: {nF}x{nk} cells x {ns} seed(s) = {len(F)} simulations (N={cfg['solver']['N']}) ==")
    t0 = time.time(); res = run_simulations(F, k, seeds, cfg, "pilot")
    lab_all = res["label"].reshape(nF, nk, ns)
    cell_label = np.zeros((nF, nk), np.int8)
    for i in range(nF):
        for j in range(nk): cell_label[i, j] = np.bincount(lab_all[i, j], minlength=len(LABELS)).argmax()
    pilot = dict(hash=pilot_hash(cfg), Fc=Fc, kc=kc, dF=dF, dk=dk, F=F, k=k, seed=seeds, cell_label=cell_label,
                 label=res["label"], reason=res["reason"], desc=res["desc"], steps=res["steps"],
                 converged=res["converged"], final_change=res["final_change"], v=res["v"], runtime=time.time() - t0)
    np.savez_compressed(os.path.join(out_dir, "pilot_results.npz"), **pilot)
    report = pilot_report(pilot, cfg)
    with open(os.path.join(out_dir, "pilot_report.json"), "w") as f: json.dump(report, f, indent=2, default=_json_default)
    plot_pilot(pilot, cfg, out_dir)
    print_pilot_report(report)
    return pilot

def load_pilot(cfg, out_dir):
    p = os.path.join(out_dir, "pilot_results.npz")
    if not os.path.exists(p): return None
    d = {k_: v_ for k_, v_ in np.load(p).items()}
    if str(d["hash"]) != pilot_hash(cfg): print("  cached pilot has a different config hash -> re-running"); return None
    d["dF"], d["dk"] = float(d["dF"]), float(d["dk"]); return d

def pilot_report(p, cfg):
    cl = p["cell_label"]; pat = np.isin(cl, PATTERN_IDS); n_cells = cl.size
    r = dict(n_cells=int(n_cells), n_simulations=int(len(p["F"])),
             cells_by_label={LABELS[i]: int((cl == i).sum()) for i in range(len(LABELS)) if (cl == i).any()},
             pattern_cell_fraction=float(pat.mean()), pattern_converged_fraction=float(p["converged"][np.isin(p["label"], PATTERN_IDS)].mean()) if pat.any() else None,
             median_steps_pattern=float(np.median(p["steps"][np.isin(p["label"], PATTERN_IDS)])) if pat.any() else None,
             reasons={REASONS[i]: int((p["reason"] == i).sum()) for i in range(len(REASONS)) if (p["reason"] == i).any()},
             runtime_s=float(p["runtime"]))
    if pat.any():
        ii, jj = np.where(pat)
        r["pattern_bbox"] = dict(F=[float(p["Fc"][ii].min() - p["dF"] / 2), float(p["Fc"][ii].max() + p["dF"] / 2)],
                                 k=[float(p["kc"][jj].min() - p["dk"] / 2), float(p["kc"][jj].max() + p["dk"] / 2)])
        r["label_ranges"] = {LABELS[m]: dict(F=[float(p["Fc"][np.where(cl == m)[0]].min()), float(p["Fc"][np.where(cl == m)[0]].max())],
                                             k=[float(p["kc"][np.where(cl == m)[1]].min()), float(p["kc"][np.where(cl == m)[1]].max())])
                             for m in PATTERN_IDS if (cl == m).any()}
    return r

def print_pilot_report(r):
    print("\n-- Pilot report --")
    print(f"  simulations: {r['n_simulations']}   pattern-forming cells: {r['pattern_cell_fraction']*100:.1f}%   runtime {r['runtime_s']:.0f}s")
    for n, c in r["cells_by_label"].items(): print(f"    {n:11s} {c:5d} cells")
    if r.get("reasons"): print(f"  QC reasons: {r['reasons']}")
    if r.get("pattern_bbox"): print(f"  pattern bbox: F {r['pattern_bbox']['F']}  k {r['pattern_bbox']['k']}")
    if r["pattern_converged_fraction"] is not None:
        print(f"  pattern sims converged within max_steps: {r['pattern_converged_fraction']*100:.1f}%  (median steps {r['median_steps_pattern']:.0f})")


# ----------------------------------------------------------------------------------------
# 5. Parameter sampler (stratified, morphology-aware)
# ----------------------------------------------------------------------------------------
def _allocate(w, n, rng):
    """Largest-remainder stratified allocation of n draws over cells with weights w (flat)."""
    p = w.ravel() / w.sum(); e = n * p; c = np.floor(e).astype(int); rem = n - c.sum()
    if rem > 0:
        fr = e - c; nz = int((fr > 0).sum())
        c += np.bincount(rng.choice(p.size, rem, replace=nz < rem, p=fr / fr.sum()), minlength=p.size)
    return np.repeat(np.arange(p.size), c)

class ParamSampler:
    """Two streams over pilot cells.
    stream 0 'coverage': weight 1 per pattern cell  -> approximately area-proportional coverage.
    stream 1 'balanced': weight (n_m/n_max)^(alpha-1) per cell of morphology m (clipped to max_boost,
                         i.e. morphology share ~ n_m^alpha), x transition_boost for cells touching another regime.
    Non-pattern 'halo' cells adjacent to pattern cells get low weight so boundaries are probed."""
    def __init__(self, cell_label, Fc, kc, dF, dk, s):
        from scipy import ndimage
        lab = np.asarray(cell_label); self.lab, self.Fc, self.kc, self.dF, self.dk, self.s = lab, Fc, kc, dF, dk, s
        pat = np.isin(lab, PATTERN_IDS)
        if not pat.any(): raise RuntimeError("No pattern-forming cells in the pilot; check the (F,k) box / solver settings.")
        halo = ndimage.binary_dilation(pat, structure=np.ones((3, 3), bool)) & ~pat & (lab != LABEL_ID["invalid"])
        P = np.pad(lab, 1, constant_values=-2); trans = np.zeros(lab.shape, bool)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di or dj:
                    nb = P[1 + di:1 + di + lab.shape[0], 1 + dj:1 + dj + lab.shape[1]]; trans |= (nb != -2) & (nb != lab)
        trans &= pat
        cnt = np.bincount(lab[pat], minlength=len(LABELS)).astype(float); nmax = cnt.max()
        boost = np.ones(len(LABELS))
        for m in range(len(LABELS)):
            if cnt[m] > 0: boost[m] = np.clip((cnt[m] / nmax) ** (s["alpha"] - 1), 1.0, s["max_boost"])
        self.w_cov = pat * 1.0 + halo * s["halo_weight"]
        self.w_bal = pat * boost[lab] * np.where(trans, s["transition_boost"], 1.0) + halo * s["halo_weight"]

    def propose(self, n, rng):
        n_cov = int(round(n * self.s["coverage_frac"])); cells, stream = [], []
        for w, nn, sid in ((self.w_cov, n_cov, 0), (self.w_bal, n - n_cov, 1)):
            c = _allocate(w, nn, rng); cells.append(c); stream.append(np.full(len(c), sid, np.int8))
        cells, stream = np.concatenate(cells), np.concatenate(stream)
        iF, ik = np.unravel_index(cells, self.lab.shape)
        F = self.Fc[iF] + self.dF * (rng.random(n) - .5); k = self.kc[ik] + self.dk * (rng.random(n) - .5)
        p = rng.permutation(n); return F[p], k[p], stream[p], cells[p]


# ----------------------------------------------------------------------------------------
# 6. Dataset generation
# ----------------------------------------------------------------------------------------
def _run_or_load_round(r, F, k, seeds, cfg, out_dir):
    path = os.path.join(out_dir, "cache", f"round_{r:03d}_{_hash({k_: v_ for k_, v_ in cfg.items() if k_ != 'run'})}.npz")
    if cfg["run"]["cache_rounds"] and os.path.exists(path):
        d = np.load(path)
        if np.array_equal(d["seeds"], seeds) and np.allclose(d["F"], F, rtol=0, atol=1e-15):
            print(f"  [round {r}] loaded from cache"); return {k_: d[k_] for k_ in d.files if k_ not in ("seeds", "F", "k")}
    res = run_simulations(F, k, seeds, cfg, f"round {r}")
    if cfg["run"]["cache_rounds"]:
        os.makedirs(os.path.dirname(path), exist_ok=True); np.savez_compressed(path, seeds=seeds, F=F, k=k, **res)
    return res

def generate_dataset(cfg, pilot, out_dir):
    s, qc, n_target = cfg["sampling"], cfg["qc"], cfg["sampling"]["n_samples"]
    master = cfg["master_seed"]; t0 = time.time()
    lab_cnt = np.zeros((pilot["cell_label"].size, len(LABELS)), np.int64)      # votes per cell (pilot + realised)
    pl = pilot["label"].reshape(pilot["cell_label"].shape + (-1,)).reshape(pilot["cell_label"].size, -1)
    for c in range(pl.shape[0]): np.add.at(lab_cnt[c], pl[c], 1)
    cell_label = pilot["cell_label"].copy()
    acc = []; rej = Counter(); n_prop = 0; n_acc = 0; nonpat_kept = 0
    nonpat_budget = int(qc["nonpattern_keep_frac"] * n_target); round_size = max(int(np.ceil(s["round_size_frac"] * n_target)), 1)
    print(f"\n== Final dataset: target {n_target} accepted samples ==")
    for r in range(s["max_rounds"]):
        if n_acc >= n_target: break
        n = min(n_target - n_acc, round_size)
        sampler = ParamSampler(cell_label, pilot["Fc"], pilot["kc"], pilot["dF"], pilot["dk"], s)
        F, k, stream, cells = sampler.propose(n, np.random.default_rng(np.random.SeedSequence([master, 3, r])))
        seeds = derive_seeds(master, 2, n_prop + np.arange(n)); n_prop += n
        res = _run_or_load_round(r, F, k, seeds, cfg, out_dir)
        keep = np.zeros(n, bool)
        for i in range(n):
            rs = res["reason"][i]
            if rs == 0 or (rs == 5 and qc["accept_nonconverged"]): keep[i] = True
            elif rs in (3, 4) and nonpat_kept < nonpat_budget: keep[i] = True; nonpat_kept += 1
            else: rej[REASONS[rs] if not (rs == 5) else "pattern_nonconverged(rejected)"] += 1
        acc.append(dict(F=F[keep], k=k[keep], seed=seeds[keep], stream=stream[keep], cell=cells[keep],
                        round=np.full(keep.sum(), r, np.int16), **{kk: res[kk][keep] for kk in res}))
        n_acc += int(keep.sum())
        np.add.at(lab_cnt, (cells, res["label"].astype(int)), 1)                   # adaptive re-labelling of cells
        cell_label = lab_cnt.argmax(1).reshape(cell_label.shape).astype(np.int8)
        print(f"  round {r}: proposed {n}, accepted {int(keep.sum())}  (total {n_acc}/{n_target})")
    if n_acc < n_target: print(f"WARNING: only {n_acc}/{n_target} accepted after {s['max_rounds']} rounds")
    D = {k_: np.concatenate([a[k_] for a in acc]) for k_ in acc[0]}
    perm = np.random.default_rng(np.random.SeedSequence([master, 4])).permutation(len(D["F"]))
    D = {k_: v_[perm] for k_, v_ in D.items()}
    D["split"] = assign_splits(D["F"], D["k"], cfg, np.random.default_rng(np.random.SeedSequence([master, 5])))
    D["_n_proposed"], D["_rejects"], D["_runtime"] = n_prop, dict(rej), time.time() - t0
    return D

def assign_splits(F, k, cfg, rng):
    """Blocked splits in normalised (F,k) space.
    test_ood   : whole coarse blocks (non-adjacent) held out; a buffer ring around them is dropped (-1).
    test_interp/val/train : whole fine cells assigned together (neighbouring near-duplicates share a split).
    Codes: 0 train, 1 val, 2 test_interp, 3 test_ood, -1 buffer."""
    sp, box, n = cfg["split"], cfg["box"], len(F)
    x = np.clip((F - box["F"][0]) / (box["F"][1] - box["F"][0]), 0, 1 - 1e-12)
    y = np.clip((k - box["k"][0]) / (box["k"][1] - box["k"][0]), 0, 1 - 1e-12)
    g = sp["ood_grid"]; bi, bj = (x * g).astype(int), (y * g).astype(int); block = bi * g + bj
    counts = np.bincount(block, minlength=g * g); target = sp["frac_test_ood"] * n; chosen = []; tot = 0
    for b in rng.permutation(g * g):
        if counts[b] == 0 or tot + counts[b] > 1.3 * target: continue
        i, j = divmod(int(b), g)
        if any(max(abs(i - a), abs(j - c)) <= 1 for a, c in chosen): continue
        chosen.append((i, j)); tot += counts[b]
        if tot >= 0.8 * target: break
    split = np.full(n, -9, np.int8); ood = np.zeros(n, bool); buf = np.zeros(n, bool)
    for i, j in chosen:
        ood |= (bi == i) & (bj == j)
        dx = np.maximum.reduce([i / g - x, np.zeros(n), x - (i + 1) / g]); dy = np.maximum.reduce([j / g - y, np.zeros(n), y - (j + 1) / g])
        buf |= np.maximum(dx, dy) <= sp["ood_buffer"] / g
    split[ood] = 3; split[buf & ~ood] = -1
    G = sp["fine_grid"]; grp = (x * G).astype(int) * G + (y * G).astype(int)
    pool = split == -9; gids = rng.permutation(np.unique(grp[pool])); tgt = {2: sp["frac_test_interp"] * n, 1: sp["frac_val"] * n}; cur = {2: 0, 1: 0}
    for gid in gids:
        m = pool & (grp == gid); cnt = int(m.sum())
        side = 2 if cur[2] < tgt[2] else 1 if cur[1] < tgt[1] else 0
        split[m] = side
        if side: cur[side] += cnt
    return split


# ----------------------------------------------------------------------------------------
# 7. Saving, normalisation, loading, observations (clean data is never modified)
# ----------------------------------------------------------------------------------------
def compute_norm(D, cfg):
    tr = D["split"] == 0; b = cfg["box"]
    return dict(v_min=float(D["v"][tr].min()), v_max=float(D["v"][tr].max()), v_mean=float(D["v"][tr].mean()), v_std=float(D["v"][tr].std()),
                u_min=float(D["u"][tr].min()), u_max=float(D["u"][tr].max()), u_mean=float(D["u"][tr].mean()), u_std=float(D["u"][tr].std()),
                F_lo=b["F"][0], F_hi=b["F"][1], k_lo=b["k"][0], k_hi=b["k"][1],
                note="fields: x_norm = 2*(x-min)/(max-min)-1 (min/max from TRAIN split); params: (p-lo)/(hi-lo) in [0,1]")

def save_dataset(D, cfg, norm, summary, path):
    np.savez_compressed(
        path, u=D["u"], v=D["v"], F=D["F"].astype(np.float64), k=D["k"].astype(np.float64), seed=D["seed"].astype(np.int64),
        label=D["label"].astype(np.int8), label_names=np.array(LABELS), split=D["split"].astype(np.int8), split_names=np.array(SPLIT_NAMES),
        q_reason=D["reason"], reason_names=np.array(REASONS), q_converged=D["converged"], q_steps=D["steps"], q_final_change=D["final_change"],
        q_residual=D["residual"],
        q_umin=D["umin"], q_umax=D["umax"], q_vmin=D["vmin"], q_vmax=D["vmax"], desc=D["desc"], desc_names=np.array(DESC_NAMES),
        stream=D["stream"], pilot_cell=D["cell"].astype(np.int32), gen_round=D["round"],
        norm_json=np.array(json.dumps(norm)), config_json=np.array(json.dumps(cfg, default=_json_default)),
        summary_json=np.array(json.dumps(summary, default=_json_default)), master_seed=np.int64(cfg["master_seed"]), version=np.array(VERSION))

def load_dataset(path):
    d = np.load(path, allow_pickle=False); out = {k_: d[k_] for k_ in d.files}
    for key in ("norm_json", "config_json", "summary_json"): out[key[:-5]] = json.loads(str(out.pop(key)))
    return out

def split_indices(d, name):
    """name in train|val|test_interp|test_ood|test (=interp+ood)."""
    if name == "test": return np.flatnonzero((d["split"] == 2) | (d["split"] == 3))
    return np.flatnonzero(d["split"] == SPLIT_NAMES.index(name))

def normalize_field(x, lo, hi): return 2.0 * (x - lo) / (hi - lo) - 1.0
def denormalize_field(x, lo, hi): return (x + 1.0) / 2.0 * (hi - lo) + lo
def normalize_params(F, k, norm): return np.stack([(F - norm["F_lo"]) / (norm["F_hi"] - norm["F_lo"]), (k - norm["k_lo"]) / (norm["k_hi"] - norm["k_lo"])], -1)
def denormalize_params(y, norm): return y[..., 0] * (norm["F_hi"] - norm["F_lo"]) + norm["F_lo"], y[..., 1] * (norm["k_hi"] - norm["k_lo"]) + norm["k_lo"]

def make_observation(v, idx, noise_std=0.0, observed_frac=1.0, mask_kind="random", stride=2, obs_seed=0):
    """y = M * (v + noise), reproducible per sample (rng = f(obs_seed, global index)).
    v: (n,N,N) physical units; idx: global indices. mask_kind: 'random' (Bernoulli(observed_frac)) | 'stride'.
    Returns y (n,N,N) float32 [unobserved pixels = 0] and boolean mask.
    NOTE: for evaluation use inverse_task.observe() + model_input(); this legacy function uses absolute noise
    and a different RNG draw order, so its realisations do not match the Phase-2 protocol."""
    y = np.zeros(v.shape, np.float32); m = np.ones(v.shape, bool)
    for i, (vi, gi) in enumerate(zip(v, idx)):
        rng = np.random.default_rng(np.random.SeedSequence([int(obs_seed), int(gi)]))
        if mask_kind == "random": mi = rng.random(vi.shape) < observed_frac
        elif mask_kind == "stride":
            mi = np.zeros(vi.shape, bool); o = rng.integers(0, stride, 2); mi[o[0]::stride, o[1]::stride] = True
        else: raise ValueError(mask_kind)
        y[i] = np.where(mi, vi + noise_std * rng.standard_normal(vi.shape), 0.0); m[i] = mi
    return y, m

def make_cnn_arrays(d, split, noise_std=0.0, observed_frac=1.0, mask_kind="random", stride=2, obs_seed=0, with_mask_channel=True):
    """X: (n,C,N,N) normalised observed v (+ mask channel), y: (n,2) normalised (F,k)."""
    idx = split_indices(d, split); n = d["norm"]
    obs, m = make_observation(d["v"][idx], idx, noise_std, observed_frac, mask_kind, stride, obs_seed)
    X = np.where(m, normalize_field(obs, n["v_min"], n["v_max"]), 0.0)[:, None].astype(np.float32)
    if with_mask_channel: X = np.concatenate([X, m[:, None].astype(np.float32)], 1)
    return X, normalize_params(d["F"][idx], d["k"][idx], n).astype(np.float32), idx

def make_ddpm_array(d, split="train"):
    """Clean v fields normalised to [-1,1] using train-split stats, shape (n,1,N,N)."""
    idx = split_indices(d, split); n = d["norm"]
    return normalize_field(d["v"][idx], n["v_min"], n["v_max"])[:, None].astype(np.float32)


# ----------------------------------------------------------------------------------------
# 8. Summary
# ----------------------------------------------------------------------------------------
def summarize(D, cfg, pilot):
    n = len(D["F"]); lab = D["label"]; sp = D["split"]
    st = lambda a: dict(min=float(a.min()), max=float(a.max()), mean=float(a.mean()), std=float(a.std()))
    by_lab = {LABELS[i]: int((lab == i).sum()) for i in range(len(LABELS)) if (lab == i).any()}
    by_split = {**{SPLIT_NAMES[i]: int((sp == i).sum()) for i in range(4)}, "buffer_excluded": int((sp == -1).sum())}
    lab_by_split = {SPLIT_NAMES[i]: {LABELS[m]: int(((sp == i) & (lab == m)).sum()) for m in range(len(LABELS)) if ((sp == i) & (lab == m)).any()} for i in range(4)}
    warns = []
    for m in PATTERN_IDS:
        c = int((lab == m).sum())
        if c == 0: warns.append(f"morphology '{LABELS[m]}' not realised in final dataset (not forced)")
        elif c < 0.01 * n: warns.append(f"morphology '{LABELS[m]}' underrepresented ({c} samples, <1%)")
    nc = float((~D["converged"]).mean())
    if nc > 0: warns.append(f"{nc*100:.0f}% of accepted samples are flagged non-converged (q_converged)")
    if (sp == -1).any(): warns.append(f"{int((sp==-1).sum())} samples are 'buffer' (split=-1): excluded from train/val/test to avoid leakage around OOD blocks")
    n_rej = int(sum(D["_rejects"].values()))
    res = D["residual"].astype(np.float64)
    return dict(version=VERSION, master_seed=cfg["master_seed"], n_samples=n, n_target=cfg["sampling"]["n_samples"],
                n_simulated_final=int(D["_n_proposed"]), n_accepted=n, n_rejected=n_rej, rejected_by_reason=D["_rejects"],
                n_pilot_simulations=int(len(pilot["F"])), F=st(D["F"]), k=st(D["k"]), by_morphology=by_lab,
                n_uniform=int((lab == LABEL_ID["uniform"]).sum()), n_extinct=int((lab == LABEL_ID["extinct"]).sum()),
                n_converged=int(D["converged"].sum()), n_nonconverged=int((~D["converged"]).sum()),
                residual=dict(max=float(res.max()), median=float(np.median(res)), threshold=cfg["qc"]["max_residual"]),
                steps_mean=float(D["steps"].mean()), steps_median=float(np.median(D["steps"])),
                by_split=by_split, morphology_by_split=lab_by_split,
                by_stream={"coverage": int((D["stream"] == 0).sum()), "balanced": int((D["stream"] == 1).sum())},
                explored_box=cfg["box"], solver=cfg["solver"], init=cfg["init"], convergence=cfg["convergence"],
                sampling=cfg["sampling"], split_cfg=cfg["split"], runtime_s=float(D["_runtime"]),
                warnings=warns, limitations=LIMITATIONS)

def print_summary(S):
    print("\n================ DATASET REPORT ================")
    print(f"samples: {S['n_samples']} (target {S['n_target']})   simulated in final stage: {S['n_simulated_final']}   rejected: {S['n_rejected']}")
    print(f"rejections by reason: {S['rejected_by_reason']}")
    for kk in ("F", "k"): print(f"{kk}: min {S[kk]['min']:.5f} max {S[kk]['max']:.5f} mean {S[kk]['mean']:.5f} std {S[kk]['std']:.5f}")
    print("morphology (heuristic metadata):"); [print(f"   {a:11s} {b:6d}  ({100*b/S['n_samples']:.1f}%)") for a, b in S["by_morphology"].items()]
    print(f"uniform: {S['n_uniform']}  extinct: {S['n_extinct']}   converged: {S['n_converged']}  non-converged: {S['n_nonconverged']}")
    print(f"stationarity residual: median {S['residual']['median']:.1e}, max {S['residual']['max']:.1e} (threshold {S['residual']['threshold']:g})")
    print(f"steps used: mean {S['steps_mean']:.0f}, median {S['steps_median']:.0f}")
    print(f"splits: {S['by_split']}   streams: {S['by_stream']}   runtime {S['runtime_s']/60:.1f} min")
    for w in S["warnings"]: print("  WARNING:", w)
    print("Limitations:"); [print("  -", l) for l in S["limitations"]]


# ----------------------------------------------------------------------------------------
# 9. Plots
# ----------------------------------------------------------------------------------------
def _plt():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; return plt

def _lab_cmap():
    from matplotlib.colors import ListedColormap
    cols = ["#e41a1c", "#ff7f00", "#4daf4a", "#377eb8", "#984ea3", "#a65628", "#f781bf", "#999999", "#dddddd", "#222222", "#00ffff"]
    return ListedColormap(cols)

def plot_pilot(p, cfg, out_dir):
    plt = _plt(); cm = _lab_cmap(); box = cfg["box"]; ext = [box["k"][0], box["k"][1], box["F"][0], box["F"][1]]
    ns = cfg["pilot"]["n_seeds"]; shp = p["cell_label"].shape
    def avg(name):
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore"); return np.nanmean(p["desc"][:, DESC_NAMES.index(name)].reshape(*shp, ns), -1)
    fig, ax = plt.subplots(2, 3, figsize=(15, 9.5))
    im = ax[0, 0].imshow(p["cell_label"], origin="lower", extent=ext, aspect="auto", cmap=cm, vmin=-.5, vmax=len(LABELS) - .5, interpolation="nearest")
    ax[0, 0].set_title("pilot morphology (heuristic)")
    for i, n in enumerate(LABELS):
        if (p["cell_label"] == i).any(): ax[0, 0].plot([], [], "s", color=cm(i), label=n)
    ax[0, 0].legend(fontsize=7, loc="upper left", ncol=2)
    for a, (arr, t, c) in zip(ax.ravel()[1:], [(p["steps"].reshape(*shp, ns).mean(-1), "steps used", "viridis"), (avg("fg_frac"), "foreground fraction", "magma"),
                                           (avg("k_peak"), "spectral peak k (cycles/domain)", "viridis"), (avg("aniso"), "spectral anisotropy", "coolwarm"),
                                           (p["converged"].reshape(*shp, ns).mean(-1), "converged fraction", "gray")]):
        h = a.imshow(arr, origin="lower", extent=ext, aspect="auto", cmap=c, interpolation="nearest"); a.set_title(t); plt.colorbar(h, ax=a)
    for a in ax.ravel(): a.set_xlabel("k"); a.set_ylabel("F")
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "pilot_map.png"), dpi=130); plt.close()
    _gallery(os.path.join(out_dir, "pilot_gallery.png"), p["v"], p["F"], p["k"], p["label"], title="Pilot gallery (one row per heuristic morphology, F ascending)")

def _gallery(path, v, F, k, label, n_cols=8, title=""):
    plt = _plt(); rows = [l for l in range(len(LABELS) - 1) if (label == l).any()]
    if not rows: return
    fig, axs = plt.subplots(len(rows), n_cols, figsize=(1.7 * n_cols, 1.95 * len(rows)), squeeze=False)
    for r, l in enumerate(rows):
        idx = np.flatnonzero(label == l); idx = idx[np.argsort(F[idx])]
        pick = idx[np.linspace(0, len(idx) - 1, min(n_cols, len(idx))).round().astype(int)]
        for c in range(n_cols):
            ax = axs[r, c]; ax.axis("off")
            if c < len(pick):
                i = pick[c]; ax.imshow(v[i], cmap="inferno"); ax.set_title(("[%s]\n" % LABELS[l] if c == 0 else "\n") + f"F={F[i]:.4f} k={k[i]:.4f}", fontsize=6)
    fig.suptitle(title, fontsize=10); plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()

def plot_dataset(D, cfg, out_dir, pilot=None):
    plt = _plt(); cm = _lab_cmap(); box = cfg["box"]
    fig, ax = plt.subplots(2, 2, figsize=(13, 11))
    a = ax[0, 0]
    if pilot is not None:
        a.imshow(pilot["cell_label"], origin="lower", extent=[box["k"][0], box["k"][1], box["F"][0], box["F"][1]], aspect="auto", cmap=cm, vmin=-.5, vmax=len(LABELS) - .5, alpha=.25, interpolation="nearest")
    for i, n in enumerate(LABELS):
        m = D["label"] == i
        if m.any(): a.scatter(D["k"][m], D["F"][m], s=3, color=cm(i), label=f"{n} ({m.sum()})")
    a.set_title("final samples by realised morphology (background: pilot map)"); a.legend(fontsize=7, markerscale=3, ncol=2)
    a = ax[0, 1]
    for i, nme in enumerate(SPLIT_NAMES + ["buffer"]):
        m = D["split"] == (i if i < 4 else -1)
        if m.any(): a.scatter(D["k"][m], D["F"][m], s=3, label=f"{nme} ({m.sum()})")
    a.set_title("train / val / test splits"); a.legend(fontsize=7, markerscale=3)
    a = ax[1, 0]; h = a.hist2d(D["k"], D["F"], bins=40, cmap="viridis"); plt.colorbar(h[3], ax=a); a.set_title("sampling density")
    a = ax[1, 1]; names = [LABELS[i] for i in range(len(LABELS)) if (D["label"] == i).any()]
    a.bar(names, [(D["label"] == LABEL_ID[n]).sum() for n in names]); a.set_title("samples per heuristic morphology"); a.tick_params(axis="x", rotation=45)
    for q in ax[:, :].ravel()[:3]: q.set_xlabel("k"); q.set_ylabel("F")
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "coverage.png"), dpi=130); plt.close()
    _gallery(os.path.join(out_dir, "contact_sheet.png"), D["v"], D["F"], D["k"], D["label"], title="Final dataset contact sheet (v field; rows = heuristic morphology)")


# ----------------------------------------------------------------------------------------
# 10. Verification
# ----------------------------------------------------------------------------------------
def verify(N=64):
    print("== Verification ==")
    try: check_stability(0.16, 0.08, 2.0, 1.0); raise AssertionError("instability not caught")
    except ValueError: print("[ok] stability check rejects dt=2")
    o, z = np.ones((1, N, N)), np.zeros((1, N, N))
    u, v = integrate(o, z, 0.04, 0.06, 500); assert np.allclose(u, 1) and np.allclose(v, 0); print("[ok] trivial steady state u=1,v=0 preserved")
    rng = np.random.default_rng(0); u0 = rng.random((1, N, N)); u, _ = integrate(u0, z, 0.0, 0.0, 200)
    assert abs(u.sum() - u0.sum()) < 1e-8; print("[ok] pure diffusion conserves mass (periodic BC)")
    x = np.arange(N); w = 2 * np.pi / N; a = np.cos(w * x)[None, :, None] * np.ones((1, N, N))
    assert np.allclose(laplacian(a), (2 * np.cos(w) - 2) * a); assert np.allclose(laplacian(u0), laplacian_ref(u0)); print("[ok] Laplacian: analytic eigenvalue + matches np.roll reference")
    s0 = init_state([1], N); _, v1 = integrate(*s0, 0.03, 0.062, 200, dt=1.0); _, v2 = integrate(*s0, 0.03, 0.062, 400, dt=0.5)
    e = np.abs(v1 - v2).max(); assert e < 5e-2; print(f"[ok] dt convergence max|v(dt=1)-v(dt=.5)| = {e:.2e}")
    cv = dict(max_steps=300, min_steps=10**9)
    _, vb, _ = simulate([0.03] * 3, [0.062] * 3, N, seeds=[11, 12, 13], conv=cv); _, vs, _ = simulate(0.03, 0.062, N, seeds=[12], conv=cv)
    assert np.array_equal(vb[1], vs[0]) and not np.array_equal(vb[0], vb[1]); print("[ok] same seed => bit-identical result, independent of batch composition")
    assert np.array_equal(init_state([5], N)[1], init_state([5], N)[1]); print("[ok] init_state reproducible")
    vv = np.random.default_rng(1).random((2, N, N)); a1 = make_observation(vv, [3, 4], .05, .5, obs_seed=9); a2 = make_observation(vv[1:], [4], .05, .5, obs_seed=9)
    assert np.array_equal(a1[0][1], a2[0][0]) and np.array_equal(a1[1][1], a2[1][0]); print("[ok] observation noise/mask reproducible per sample index")
    us, vs_ = init_state([3], N); u1, v1 = integrate(us, vs_, 0.03, 0.062, 1)
    uvv = us * vs_ * vs_; step = np.sqrt(np.mean((u1 - us) ** 2 + (v1 - vs_) ** 2) / 2) / np.sqrt(np.mean(uvv ** 2))
    assert abs(stationarity_residual(us, vs_, [0.03], [0.062])[0] - step) < 1e-12 * step
    print("[ok] stationarity_residual equals the explicit-Euler one-step update (dt=1)")
    for name, (F, k) in list(PATTERNS.items()) + [("extinct-test", (0.020, 0.065))]:
        u, v, info = simulate(F, k, N, seeds=[2], conv=dict(max_steps=6000)); d = describe(v[0]); lab = classify(d, DEFAULT_CONFIG["qc"])
        assert np.isfinite(u).all() and np.isfinite(v).all() and u.min() > -1e-6 and u.max() < 1 + 1e-6 and v.min() > -1e-6 and v.max() < 1
        print(f"[ok] {name:12s} F={F} k={k}: bounded, v in [{v.min():.3f},{v.max():.3f}], steps={info['steps'][0]}, converged={bool(info['converged'][0])}, change={info['final_change'][0]:.1e}, heuristic={lab}")
    print("verification passed")


# ----------------------------------------------------------------------------------------
# 11. CLI
# ----------------------------------------------------------------------------------------
def build_config(a):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if a.config: deep_update(cfg, json.load(open(a.config)))
    if a.seed is not None: cfg["master_seed"] = a.seed
    if a.n_samples: cfg["sampling"]["n_samples"] = a.n_samples
    if a.pilot_n: cfg["pilot"]["nF"] = cfg["pilot"]["nk"] = a.pilot_n
    if a.max_steps: cfg["convergence"]["max_steps"] = a.max_steps
    if a.workers: cfg["run"]["workers"] = a.workers
    if a.out_dir: cfg["run"]["out_dir"] = a.out_dir
    if a.require_converged: cfg["qc"]["accept_nonconverged"] = False
    check_stability(cfg["solver"]["Du"], cfg["solver"]["Dv"], cfg["solver"]["dt"], cfg["solver"]["dx"])
    return cfg

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--verify", action="store_true"); p.add_argument("--pilot", action="store_true", help="run pilot sweep + diagnostics, then stop")
    p.add_argument("--dataset", action="store_true", help="generate final dataset (runs pilot first if no valid cache; then stops so you can inspect)")
    p.add_argument("--all", action="store_true", help="pilot + dataset without pausing"); p.add_argument("--plot", action="store_true")
    p.add_argument("--config"); p.add_argument("--seed", type=int); p.add_argument("--n-samples", type=int); p.add_argument("--pilot-n", type=int)
    p.add_argument("--max-steps", type=int); p.add_argument("--workers", type=int); p.add_argument("--out-dir"); p.add_argument("--require-converged", action="store_true")
    a = p.parse_args()
    if not any([a.verify, a.pilot, a.dataset, a.all, a.plot]): p.print_help(); return
    cfg = build_config(a); out = cfg["run"]["out_dir"]; os.makedirs(out, exist_ok=True)
    if a.verify: verify(cfg["solver"]["N"])
    pilot = None
    if a.pilot or a.dataset or a.all:
        pilot = load_pilot(cfg, out) if not a.pilot else None
        fresh = pilot is None
        if fresh: pilot = run_pilot(cfg, out)
        else: print("== Using cached pilot sweep =="); print_pilot_report(pilot_report(pilot, cfg))
        if a.pilot or (a.dataset and fresh and not a.all):
            print(f"\nPilot diagnostics written to {out}/ (pilot_map.png, pilot_gallery.png, pilot_report.json).\n"
                  f"Inspect them, then re-run the same command with --dataset to generate the final dataset.")
            return
    if a.dataset or a.all:
        D = generate_dataset(cfg, pilot, out); norm = compute_norm(D, cfg); S = summarize(D, cfg, pilot)
        path = os.path.join(out, "gs_dataset.npz"); save_dataset(D, cfg, norm, S, path)
        json.dump(S, open(os.path.join(out, "dataset_report.json"), "w"), indent=2, default=_json_default)
        json.dump(dict(config=cfg, norm=norm, classifier=CLASSIFIER, labels=LABELS, split_names=SPLIT_NAMES, reasons=REASONS), open(os.path.join(out, "dataset_meta.json"), "w"), indent=2, default=_json_default)
        print_summary(S); plot_dataset(D, cfg, out, pilot); print(f"\nSaved {path} ({os.path.getsize(path)/1e6:.0f} MB) + report/plots in {out}/")
    elif a.plot:
        d = load_dataset(os.path.join(out, "gs_dataset.npz")); pl = load_pilot(cfg, out)
        D = dict(F=d["F"], k=d["k"], label=d["label"], split=d["split"], v=d["v"]); plot_dataset(D, d["config"], out, pl); print("plots written to", out)

if __name__ == "__main__":
    main()
