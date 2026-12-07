#!/usr/bin/env python3
"""Phase 2: Gray-Scott inverse task + conventional least-squares (LS) baselines.

Inverse target: (F, k). Du=0.16, Dv=0.08 are known and fixed (same as the dataset).

Steady state of the discrete scheme. A fixed point of the generator's explicit Euler step satisfies
(verified to 1e-17 against gray_scott._euler; see test_audit.py and AUDIT_REPORT.md):
    eq_u:  F (1-u)   = u v^2 - Du lap(u)
    eq_v:  S v       = u v^2 + Dv lap(v)        with S = F + k

Methods (all return F, k, ok, why, n_eq; `ok=False` estimates are scored with the box-centre fallback)
    ls_uv      u,v observed. Unconstrained closed-form LS. eq_u -> F, eq_v -> S (decoupled).
               Non-physical results (F<=0 or k<=0) are flagged as failures, not silently kept.
    ls_uv_box  u,v observed. Same objective, bounded to the sampling box (scipy lsq_linear, exact).
    ls_v       v only (information-matched to the CNN/DDPM). u eliminated through eq_v:
                   u = (S v - Dv lap v) / v^2   on pixels with v > v_thr
               eq_u is then bilinear in (F,S): F is profiled out in closed form, S found by grid +
               bounded 1-D refinement. Residuals weighted by v^2 (unweighted is unstable at low thresholds).
    ls_v_box   v only, same objective, F and k constrained to the sampling box. For fixed S the cost is
               a convex quadratic in F, so clipping the profiled F to its feasible interval is exact.

Bounded variants use the sampling box, i.e. the same prior knowledge a CNN acquires by training on it.

Known limitations of these baselines (measured, not assumed; see PHASE2_NOTES.md):
    - Errors-in-variables: noise enters both sides of the regression, so ls_uv underestimates F with
      growing noise. This is a property of the estimator, not a bug.
    - Every equation needs a complete stencil (5 points for ls_uv, 13 for ls_v). A random mask with
      coverage q leaves ~N^2 q^5 usable rows for ls_uv; a stride-2 mask leaves none.
    - ls_v depends on v_thr and the weighting. Defaults were chosen on noiseless/low-noise
      validation fields, never on the test split. Its weakness is specific to this algebraic
      elimination and says nothing general about v-only methods.

Observation model (shared by ALL methods incl. Phase 3/5 models, via observe()):
    y = M * (field + noise); shared mask for u and v; independent noise per field;
    noise std = noise_rel * (max - min) of the clean field ("relative noise", as in Matas-Gil & Endres).
    RNG = f(obs_seed, global sample index) -> identical realisations for every method and batch order.
    Unobserved pixels are NaN for LS (no imputation; NaN invalidates stencils). model_input() converts the
    same realisation into the [-1,1]-normalised value channel + mask channel used by learned models.
"""
import hashlib, json
import numpy as np
from scipy.optimize import minimize_scalar, lsq_linear
from gray_scott import laplacian, DEFAULT_CONFIG

DU, DV = 0.16, 0.08
BOX = DEFAULT_CONFIG["box"]
S_RANGE = (0.03, 0.15)          # unconstrained search interval for S = F + k (box gives 0.065..0.10)
V_THR = 0.05                    # ls_v pixel threshold


# ------------------------------------------------------------------ observation operator
def observe(u, v, idx, noise_rel=0.0, observed_frac=1.0, mask_kind="random", stride=2, obs_seed=0):
    """u, v: (n,N,N) clean fields (physical units). idx: global sample indices (seeding).
    Returns yu, yv (float64, NaN = unobserved) and the boolean mask M."""
    n = len(u)
    yu, yv = np.full(u.shape, np.nan), np.full(v.shape, np.nan)
    M = np.zeros(u.shape, bool)
    for i in range(n):
        rng = np.random.default_rng(np.random.SeedSequence([int(obs_seed), int(idx[i])]))
        if mask_kind == "random":
            m = rng.random(u[i].shape) < observed_frac
        elif mask_kind == "stride":
            m = np.zeros(u[i].shape, bool); o = rng.integers(0, stride, 2); m[o[0]::stride, o[1]::stride] = True
        else:
            raise ValueError(mask_kind)
        eu = rng.standard_normal(u[i].shape); ev = rng.standard_normal(v[i].shape)   # fixed draw order
        yu[i] = np.where(m, u[i] + noise_rel * np.ptp(u[i]) * eu, np.nan)
        yv[i] = np.where(m, v[i] + noise_rel * np.ptp(v[i]) * ev, np.nan)
        M[i] = m
    return yu, yv, M


def model_input(yv, M, v_lo, v_hi):
    """Same observation realisation -> learned-model input (n,2,N,N): normalised v (0 where unobserved) + mask.
    v_lo, v_hi: TRAIN-split min/max (dataset norm). Use this in Phase 3/5 instead of gray_scott.make_observation,
    whose noise definition (absolute std, v only) and RNG draw order differ from observe()."""
    x = np.where(M, 2.0 * (yv - v_lo) / (v_hi - v_lo) - 1.0, 0.0)
    return np.stack([x, M.astype(float)], 1).astype(np.float32)


def fingerprint(yv):
    """Short hash of one observed field (NaN-safe) to prove methods saw identical data."""
    return hashlib.md5(np.nan_to_num(yv, nan=-9.0).astype(np.float64).tobytes()).hexdigest()[:12]


# ------------------------------------------------------------------ diagnostics
def steady_residual(u, v, F, k, Du=DU, Dv=DV):
    """Relative stationarity residual of a clean (u, v) pair at the true parameters.
    Equals the generator's one-step update (dt=1) divided by the RMS reaction term."""
    uvv = u * v * v
    ru = Du * laplacian(u) - uvv + F * (1 - u)
    rv = Dv * laplacian(v) + uvv - (F + k) * v
    scale = np.sqrt(np.mean(uvv ** 2)) + 1e-30
    return float(np.sqrt(np.mean(ru ** 2 + rv ** 2) / 2) / scale)


def in_box(F, k, box=BOX):
    return bool(np.isfinite(F) and np.isfinite(k) and box["F"][0] <= F <= box["F"][1] and box["k"][0] <= k <= box["k"][1])


# ------------------------------------------------------------------ estimators
def _out(F, k, n_eq, why=""):
    F, k = float(F), float(k)
    if not why and not (np.isfinite(F) and np.isfinite(k)): why = "non-finite estimate"
    if not why and (F <= 0 or k <= 0): why = "non-physical (F<=0 or k<=0)"
    return dict(F=F, k=k, ok=not why, why=why, n_eq=int(n_eq))


def _fail(n_eq, why):
    return dict(F=np.nan, k=np.nan, ok=False, why=why, n_eq=int(n_eq))


def _clip_to_box(F, k, box):
    """Bounded estimators only: snap floating-point rounding (|excess| <= 1e-12 of the box width) onto the bounds.
    Larger violations are left in place so tests would catch a real bug."""
    out = []
    for x, (lo, hi) in ((F, box["F"]), (k, box["k"])):
        tol = 1e-12 * (hi - lo)
        out.append(lo if lo - tol <= x < lo else hi if hi < x <= hi + tol else x)
    return float(out[0]), float(out[1])


def _uv_rows(yu, yv, Du, Dv, min_eq):
    lu, lv = laplacian(yu), laplacian(yv)
    uvv = yu * yv * yv
    a1, b1 = 1 - yu, uvv - Du * lu                 # a1 * F = b1
    a2, b2 = yv, uvv + Dv * lv                     # a2 * S = b2
    m1 = np.isfinite(a1) & np.isfinite(b1); m2 = np.isfinite(a2) & np.isfinite(b2)
    n_eq = int(m1.sum() + m2.sum())
    if m1.sum() < min_eq or m2.sum() < min_eq: return None, n_eq
    return (a1[m1], b1[m1], a2[m2], b2[m2]), n_eq


def ls_uv(yu, yv, Du=DU, Dv=DV, min_eq=10):
    rows, n_eq = _uv_rows(yu, yv, Du, Dv, min_eq)
    if rows is None: return _fail(n_eq, "too few complete stencils")
    a1, b1, a2, b2 = rows
    if a1 @ a1 <= 0 or a2 @ a2 <= 0: return _fail(n_eq, "degenerate design")
    F = (a1 @ b1) / (a1 @ a1); S = (a2 @ b2) / (a2 @ a2)
    return _out(F, S - F, n_eq)


def ls_uv_box(yu, yv, Du=DU, Dv=DV, min_eq=10, box=BOX):
    rows, n_eq = _uv_rows(yu, yv, Du, Dv, min_eq)
    if rows is None: return _fail(n_eq, "too few complete stencils")
    a1, b1, a2, b2 = rows
    A = np.concatenate([np.stack([a1, 0 * a1], 1), np.stack([a2, a2], 1)])   # columns: F, k
    b = np.concatenate([b1, b2])
    s = lsq_linear(A, b, bounds=([box["F"][0], box["k"][0]], [box["F"][1], box["k"][1]]), method="bvls")
    Fb, kb = _clip_to_box(s.x[0], s.x[1], box)          # removes 1-ulp solver rounding outside the bounds
    return _out(Fb, kb, n_eq, "" if s.success else "solver failed")


def _v_rows(yv, Dv, v_thr, min_eq):
    lv = laplacian(yv)
    with np.errstate(all="ignore"):
        ok_v = np.isfinite(yv) & np.isfinite(lv) & (yv > v_thr)
        inv_v = np.where(ok_v, 1.0 / yv, np.nan)
        c = np.where(ok_v, Dv * lv / yv ** 2, np.nan)        # u_hat = S * inv_v - c
        L_inv, L_c = laplacian(inv_v), laplacian(c)          # NaN unless all 4 neighbours valid (13-pt stencil)
    use = np.isfinite(L_inv) & np.isfinite(L_c) & ok_v
    n_eq = int(use.sum())
    if n_eq < min_eq: return None, n_eq
    return (inv_v[use], c[use], L_inv[use], L_c[use], yv[use], lv[use]), n_eq


def global_min_1d(cost, lo, hi, n_grid=241, xatol=1e-12):
    """Global 1-D minimisation on [lo, hi]. Candidates: both endpoints, every grid point, and a bounded
    refinement inside the bracket of EVERY grid local minimum (including minima adjacent to an endpoint).
    Returns (x*, cost(x*), n_grid_local_minima). The lowest-cost candidate wins."""
    g = np.linspace(lo, hi, n_grid)                      # endpoints lo, hi are grid[0], grid[-1]
    c = np.array([cost(x) for x in g])
    cand_x, cand_c = list(g), list(c)                    # all grid points incl. both endpoints
    left = np.r_[np.inf, c[:-1]]; right = np.r_[c[1:], np.inf]
    loc = np.flatnonzero((c <= left) & (c <= right))     # grid local minima (endpoints included)
    for j in loc:
        a, b = g[max(j - 1, 0)], g[min(j + 1, n_grid - 1)]
        r = minimize_scalar(cost, bounds=(a, b), method="bounded", options=dict(xatol=xatol))
        cand_x.append(float(r.x)); cand_c.append(float(cost(r.x)))
    i = int(np.argmin(cand_c))
    n_interior = int(((c[1:-1] <= c[:-2]) & (c[1:-1] <= c[2:])).sum())
    return float(cand_x[i]), float(cand_c[i]), n_interior


def feasible_F(S, F_bounds, k_bounds):
    """Feasible F for a given S = F + k under BOTH bounds: F in F_bounds and S - F in k_bounds."""
    return max(F_bounds[0], S - k_bounds[1]), min(F_bounds[1], S - k_bounds[0])


def _v_solve(rows, Du, Dv, S_lo, S_hi, F_bounds=None, k_bounds=None, n_grid=241):
    iv, cc, Li, Lc, vv, lvv = rows
    w = vv ** 2

    def profile(S):
        # eq_u with u_hat = S*iv - cc:  Du*(S*Li - Lc) - (S*vv - Dv*lvv) + F*(1 - S*iv + cc) = 0
        r0 = (Du * (S * Li - Lc) - (S * vv - Dv * lvv)) * w
        a = (1 - S * iv + cc) * w
        F = -(a @ r0) / (a @ a + 1e-300)
        if F_bounds is not None:                              # cost is a convex quadratic in F -> clipping is exact
            lo, hi = feasible_F(S, F_bounds, k_bounds)
            F = min(max(F, lo), hi)
        return F, float(np.sum((r0 + F * a) ** 2))

    S, _, n_local_min = global_min_1d(lambda S: profile(S)[1], S_lo, S_hi, n_grid)
    F, _ = profile(S)
    tol = 1e-9 * (S_hi - S_lo)
    return F, S, (S - S_lo < tol) or (S_hi - S < tol), n_local_min


def ls_v(yv, Du=DU, Dv=DV, v_thr=V_THR, min_eq=10):
    rows, n_eq = _v_rows(yv, Dv, v_thr, min_eq)
    if rows is None: return _fail(n_eq, "too few pixels with v > v_thr and complete 13-pt stencils")
    F, S, edge, _ = _v_solve(rows, Du, Dv, *S_RANGE)
    return _out(F, S - F, n_eq, "S at search boundary" if edge else "")


def ls_v_box(yv, Du=DU, Dv=DV, v_thr=V_THR, min_eq=10, box=BOX):
    rows, n_eq = _v_rows(yv, Dv, v_thr, min_eq)
    if rows is None: return _fail(n_eq, "too few pixels with v > v_thr and complete 13-pt stencils")
    F, S, _, _ = _v_solve(rows, Du, Dv, box["F"][0] + box["k"][0], box["F"][1] + box["k"][1],
                          F_bounds=box["F"], k_bounds=box["k"])   # boundary solutions are legitimate here
    Fb, kb = _clip_to_box(F, S - F, box)                  # k = S - F can round 1 ulp outside a bound
    return _out(Fb, kb, n_eq)


# ------------------------------------------------------------------ smoothed LS (conventional denoising + gap filling)
SIGMA_GRID = (0.0, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def masked_smooth(y, sigma, min_weight=1e-3):
    """Normalised-convolution Gaussian smoothing on the torus: smooth(y*M)/smooth(M), M = observed (finite) pixels.
    Fills gaps near observations; pixels with kernel weight <= min_weight stay NaN. sigma = 0 returns y unchanged."""
    if sigma <= 0: return y
    from scipy.ndimage import gaussian_filter
    M = np.isfinite(y)
    num = gaussian_filter(np.where(M, y, 0.0), sigma, mode="wrap")
    den = gaussian_filter(M.astype(float), sigma, mode="wrap")
    with np.errstate(all="ignore"):
        return np.where(den > min_weight, num / den, np.nan)


def sls_uv(yu, yv, sigma, box=BOX):
    """Smoothed, box-bounded LS on u and v."""
    return ls_uv_box(masked_smooth(yu, sigma), masked_smooth(yv, sigma), box=box)


def sls_v(yv, sigma, box=BOX):
    """Smoothed, box-bounded v-only LS."""
    return ls_v_box(masked_smooth(yv, sigma), box=box)


# ------------------------------------------------------------------ spatial block bootstrap (conventional uncertainty)
def _block_ids(shape, block):
    i, j = np.indices(shape)
    return (i // block) * (shape[1] // block) + (j // block), (shape[0] // block) * (shape[1] // block)


def _crps_samples(samples, y):
    """Empirical CRPS of a sample set against the truth (energy form)."""
    s = np.sort(samples); n = len(s)
    return float(np.mean(np.abs(s - y)) - np.sum((2 * np.arange(1, n + 1) - n - 1) * s) / n ** 2)


def boot_uv(yu, yv, sigma, B=200, block=8, seed=0, box=BOX, Du=DU, Dv=DV, draws=None):
    """Block bootstrap of the bounded smoothed u,v LS estimate. Equations are grouped into 8x8 spatial blocks
    (residuals are spatially correlated through the Laplacian and the smoothing); blocks are resampled with
    replacement. Uses per-block sufficient statistics, so each replicate is an exact 2-row bounded LS."""
    su, sv = masked_smooth(yu, sigma), masked_smooth(yv, sigma)
    lu, lv = laplacian(su), laplacian(sv); uvv = su * sv * sv
    a1, b1, a2, b2 = 1 - su, uvv - Du * lu, sv, uvv + Dv * lv
    m1 = np.isfinite(a1) & np.isfinite(b1); m2 = np.isfinite(a2) & np.isfinite(b2)
    bid, nb = _block_ids(su.shape, block)
    stat = np.zeros((nb, 4))
    for c, (x, m) in enumerate(((a1 * a1, m1), (a1 * b1, m1), (a2 * a2, m2), (a2 * b2, m2))):
        stat[:, c] = np.bincount(bid[m], x[m], minlength=nb)
    rng = np.random.default_rng(seed)
    draws = draws if draws is not None else [rng.integers(0, nb, nb) for _ in range(B)]   # draws: test hook
    out = np.full((len(draws), 2), np.nan)
    lo, hi = [box["F"][0], box["k"][0]], [box["F"][1], box["k"][1]]
    for b, dr in enumerate(draws):
        A, Bv, C, Dd = stat[dr].sum(0)
        if A <= 0 or C <= 0: continue
        # minimise A F^2 - 2 Bv F + C (F+k)^2 - 2 Dd (F+k)  ==  || [sqrtA 0; sqrtC sqrtC] x - [Bv/sqrtA; Dd/sqrtC] ||^2
        M_ = np.array([[np.sqrt(A), 0.0], [np.sqrt(C), np.sqrt(C)]]); r = np.array([Bv / np.sqrt(A), Dd / np.sqrt(C)])
        out[b] = lsq_linear(M_, r, bounds=(lo, hi), method="bvls").x
    return out


def boot_v(yv, sigma, B=200, block=8, seed=0, box=BOX, Du=DU, Dv=DV, n_S=1001, draws=None):
    """Block bootstrap of the bounded smoothed v-only LS. The profile cost for every S is a quadratic in S whose
    coefficients are sums over pixels, so per-block sums give each replicate's exact cost curve on a fine S grid."""
    sv = masked_smooth(yv, sigma)
    rows, _ = _v_rows(sv, Dv, V_THR, 10)
    if rows is None: return np.full((B if draws is None else len(draws), 2), np.nan)
    iv, cc, Li, Lc, vv, lvv = rows; w = vv ** 2
    p, q = (Du * Li - vv) * w, (Dv * lvv - Du * Lc) * w            # r0 = S p + q
    s_, t_ = -iv * w, (1 + cc) * w                                  # a  = S s + t
    lv_full = laplacian(sv)
    with np.errstate(all="ignore"):
        ok_v = np.isfinite(sv) & np.isfinite(lv_full) & (sv > V_THR)
        Lchk = laplacian(np.where(ok_v, 1.0 / sv, np.nan)) + laplacian(np.where(ok_v, Dv * lv_full / sv ** 2, np.nan))
    use = np.isfinite(Lchk) & ok_v                                   # same pixel set as _v_rows
    bid_full, nb = _block_ids(sv.shape, block); bid = bid_full[use]
    terms = (s_ * s_, s_ * t_, t_ * t_, s_ * p, s_ * q, t_ * p, t_ * q, p * p, p * q, q * q)
    stat = np.stack([np.bincount(bid, x, minlength=nb) for x in terms], 1)
    S = np.linspace(box["F"][0] + box["k"][0], box["F"][1] + box["k"][1], n_S)
    Flo = np.maximum(box["F"][0], S - box["k"][1]); Fhi = np.minimum(box["F"][1], S - box["k"][0])
    rng = np.random.default_rng(seed)
    draws = draws if draws is not None else [rng.integers(0, nb, nb) for _ in range(B)]   # draws: test hook
    out = np.full((len(draws), 2), np.nan)
    for b, dr in enumerate(draws):
        ss, st, tt, sp, sq, tp, tq, pp, pq, qq = stat[dr].sum(0)
        aa = S * S * ss + 2 * S * st + tt; ar = S * S * sp + S * (sq + tp) + tq; rr = S * S * pp + 2 * S * pq + qq
        Fs = np.clip(-ar / np.maximum(aa, 1e-300), Flo, Fhi); cost = rr + 2 * Fs * ar + Fs * Fs * aa
        j = int(np.argmin(cost)); out[b] = Fs[j], S[j] - Fs[j]
    return out


# ------------------------------------------------------------------ method registry
def _point(fn):
    return lambda yu, yv, ctx=None: fn(yu, yv)


def _with_boot(point_fn, boot_fn):
    def run(yu, yv, ctx=None):
        ctx = ctx or dict(noise_rel=0.0, observed_frac=1.0, sigma_table=None, boot_seed=0)
        r = point_fn(yu, yv, ctx)
        if not r["ok"]: return r
        smp = boot_fn(yu, yv, ctx)
        smp = smp[np.isfinite(smp).all(1)]
        if len(smp) < 20: return dict(r, ok=False, why="bootstrap failed")
        r["qF"] = np.quantile(smp[:, 0], QUANTILES); r["qk"] = np.quantile(smp[:, 1], QUANTILES)
        r["_samples"] = smp
        return r
    return run


def _sigma(ctx, method):
    """Smoothing width for this method and condition, from a val-tuned table (ctx['sigma_table']); default 0."""
    if not ctx: return 0.0
    tab = ctx.get("sigma_table") or {}
    return float(tab.get(f"{method}|{ctx['noise_rel']:g}|{ctx['observed_frac']:g}", 0.0))


METHODS = {
    "ls_uv": _point(lambda yu, yv: ls_uv(yu, yv)), "ls_uv_box": _point(lambda yu, yv: ls_uv_box(yu, yv)),
    "ls_v": _point(lambda yu, yv: ls_v(yv)), "ls_v_box": _point(lambda yu, yv: ls_v_box(yv)),
    "sls_uv": lambda yu, yv, ctx=None: sls_uv(yu, yv, _sigma(ctx, "sls_uv")),
    "sls_v": lambda yu, yv, ctx=None: sls_v(yv, _sigma(ctx, "sls_v")),
    "sls_uv_boot": _with_boot(lambda yu, yv, ctx: sls_uv(yu, yv, _sigma(ctx, "sls_uv")),
                              lambda yu, yv, ctx: boot_uv(yu, yv, _sigma(ctx, "sls_uv"), seed=ctx["boot_seed"])),
    "sls_v_boot": _with_boot(lambda yu, yv, ctx: sls_v(yv, _sigma(ctx, "sls_v")),
                             lambda yu, yv, ctx: boot_v(yv, _sigma(ctx, "sls_v"), seed=ctx["boot_seed"])),
}
USES = {"ls_uv": "u,v", "ls_uv_box": "u,v", "ls_v": "v", "ls_v_box": "v",
        "sls_uv": "u,v", "sls_v": "v", "sls_uv_boot": "u,v", "sls_v_boot": "v"}


# ------------------------------------------------------------------ evaluation harness
def run_condition(u, v, F, k, idx, methods, noise_rel=0.0, observed_frac=1.0, mask_kind="random", obs_seed=0,
                  sigma_table=None):
    """ONE observation realisation per condition, shared by every method (fair comparison by construction).
    Probabilistic methods additionally return quantiles qF, qk (QUANTILES) and CRPS per evaluation."""
    yu, yv, M = observe(u, v, idx, noise_rel, observed_frac, mask_kind, obs_seed=obs_seed)
    fp = np.array([fingerprint(yv[i]) for i in range(len(F))])
    outs = {}
    for m in methods:
        n = len(F); o = dict(F_hat=np.full(n, np.nan), k_hat=np.full(n, np.nan), ok=np.zeros(n, bool),
                             n_eq=np.zeros(n, int), why=np.empty(n, object))
        prob = m.endswith("_boot")
        if prob:
            o.update(qF=np.full((n, len(QUANTILES)), np.nan), qk=np.full((n, len(QUANTILES)), np.nan),
                     crpsF=np.full(n, np.nan), crpsk=np.full(n, np.nan))
        for i in range(n):
            ctx = dict(noise_rel=noise_rel, observed_frac=observed_frac, sigma_table=sigma_table,
                       boot_seed=int(np.random.SeedSequence([int(obs_seed), int(idx[i]), 7]).generate_state(1)[0]))
            r = METHODS[m](yu[i], yv[i], ctx)
            o["F_hat"][i], o["k_hat"][i], o["ok"][i], o["n_eq"][i], o["why"][i] = r["F"], r["k"], r["ok"], r["n_eq"], r["why"]
            if prob and r["ok"]:
                o["qF"][i], o["qk"][i] = r["qF"], r["qk"]
                o["crpsF"][i] = _crps_samples(r["_samples"][:, 0], F[i]); o["crpsk"][i] = _crps_samples(r["_samples"][:, 1], k[i])
        o["fingerprint"] = fp; o["obs_frac_real"] = float(M.mean())
        outs[m] = o
    return outs


def calibration(F, k, out, box=BOX):
    """Interval calibration for probabilistic methods (successful evaluations only; failures counted separately)."""
    if "qF" not in out: return {}
    ok = out["ok"] & np.isfinite(out["qF"]).all(1)
    if not ok.any(): return dict(cal_n=0)
    wF, wk = box["F"][1] - box["F"][0], box["k"][1] - box["k"][0]
    res = dict(cal_n=int(ok.sum()))
    for name, t, Q, crps, w in (("F", F, out["qF"], out["crpsF"], wF), ("k", k, out["qk"], out["crpsk"], wk)):
        t, Q = t[ok], Q[ok]
        res[f"cov50_{name}"] = float(np.mean((t >= Q[:, 1]) & (t <= Q[:, 3])))
        res[f"cov90_{name}"] = float(np.mean((t >= Q[:, 0]) & (t <= Q[:, 4])))
        res[f"width90_{name}"] = float(np.median((Q[:, 4] - Q[:, 0]) / w))
        res[f"crps_{name}"] = float(np.mean(crps[ok]) / w)
    return res


def cluster_bootstrap_median(err, groups, n_boot=2000, seed=0):
    """95% CI of the median, resampling unique field IDs with replacement and keeping ALL evaluations
    (e.g. every noise seed) of each selected field. Evaluations of one field are not independent."""
    ids, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(ids))]
    rng = np.random.default_rng(seed)
    meds = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        meds[b] = np.median(err[np.concatenate([members[p] for p in pick])])
    return [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))]


def summarize(F, k, out, box=BOX, groups=None, n_boot=2000, seed=0):
    """Failure-inclusive metrics: failed samples are scored with the box-centre prediction.
    groups: field ID of each evaluation (cluster bootstrap unit). None = every evaluation is its own field."""
    ok = out["ok"]; wF, wk = box["F"][1] - box["F"][0], box["k"][1] - box["k"][0]
    Fc, kc = np.mean(box["F"]), np.mean(box["k"])
    Fa = np.where(ok, out["F_hat"], Fc); ka = np.where(ok, out["k_hat"], kc)
    err_all = np.hypot((Fa - F) / wF, (ka - k) / wk)
    relF, relk = np.abs(out["F_hat"] - F) / F, np.abs(out["k_hat"] - k) / k
    q = lambda a, p: float(np.percentile(a[ok], p)) if ok.any() else float("nan")
    groups = np.arange(len(F)) if groups is None else np.asarray(groups)
    ci = cluster_bootstrap_median(err_all, groups, n_boot, seed)
    oob = np.array([ok[i] and not in_box(out["F_hat"][i], out["k_hat"][i], box) for i in range(len(F))])
    tolF, tolk = 1e-9 * wF, 1e-9 * wk                     # estimate sitting on a box face = prior-driven, not data-driven
    at_bound = ok & ((np.abs(out["F_hat"] - box["F"][0]) < tolF) | (np.abs(out["F_hat"] - box["F"][1]) < tolF) |
                     (np.abs(out["k_hat"] - box["k"][0]) < tolk) | (np.abs(out["k_hat"] - box["k"][1]) < tolk))
    return dict(n_fields=int(len(np.unique(groups))), n_evals=int(len(F)), n_failed=int((~ok).sum()),
                fail_rate=float(1 - ok.mean()), out_of_box_rate=float(oob.mean()), at_bound_rate=float(at_bound.mean()),
                median_n_eq=float(np.median(out["n_eq"])),
                med_box_err_all=float(np.median(err_all)), ci95_box_err_all=ci, ci_method="cluster bootstrap over field IDs",
                med_relF_ok=q(relF, 50), med_relk_ok=q(relk, 50), p90_relF_ok=q(relF, 90), p90_relk_ok=q(relk, 90),
                bias_F_ok=float(np.mean((out["F_hat"] - F)[ok]) / wF) if ok.any() else float("nan"),
                bias_k_ok=float(np.mean((out["k_hat"] - k)[ok]) / wk) if ok.any() else float("nan"),
                obs_frac_real=out["obs_frac_real"])


def fmt_header():
    return (f"{'method':12s} {'noise':>6s} {'frac':>5s} | {'fields':>6s} {'evals':>5s} | {'fail':>5s} {'oob':>5s} {'bound':>5s} | "
            f"{'boxErr(all)':>11s} {'95% CI (cluster)':>17s} | {'medRelF':>8s} {'medRelk':>8s} {'biasF':>7s}")


def fmt_row(m, nz, fr, s):
    ci = s["ci95_box_err_all"]
    return (f"{m:12s} {nz:6.3f} {fr:5.2f} | {s['n_fields']:6d} {s['n_evals']:5d} | {s['fail_rate']:5.2f} {s['out_of_box_rate']:5.2f} "
            f"{s['at_bound_rate']:5.2f} | {s['med_box_err_all']:11.3f} [{ci[0]:6.3f},{ci[1]:6.3f}]  | "
            f"{s['med_relF_ok']:8.1e} {s['med_relk_ok']:8.1e} {s['bias_F_ok']:+7.3f}")


# ------------------------------------------------------------------ CLI: run on the real dataset
INDEX_VERSION = 2


def dataset_identity(d):
    """Content hash of the arrays that define the evaluation (fields, targets, splits, labels)."""
    h = hashlib.sha256()
    for key in ("F", "k", "split", "label", "u", "v"):
        a = np.ascontiguousarray(d[key]); h.update(key.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()[:16]


def build_eval_index(d, split, max_residual):
    """Frozen evaluation protocol: pattern-forming samples of `split` with stationarity residual < max_residual."""
    from gray_scott import split_indices, PATTERN_IDS
    idx = split_indices(d, split)
    res = np.array([steady_residual(d["u"][i].astype(np.float64), d["v"][i].astype(np.float64), d["F"][i], d["k"][i]) for i in idx])
    keep = np.isin(d["label"][idx], PATTERN_IDS) & (res < max_residual)
    return idx[keep], res[keep], dict(index_version=INDEX_VERSION, dataset_id=dataset_identity(d), split=split,
                                      max_residual=float(max_residual), pattern_ids=list(PATTERN_IDS), n_split=int(len(idx)),
                                      n_kept=int(keep.sum()), residual_median_all=float(np.median(res)) if len(res) else float("nan"),
                                      frac_rejected=float(1 - keep.mean()) if len(keep) else float("nan"))


def load_or_build_index(d, split, max_residual, index_file, rebuild=False, allow_mismatch=False):
    """Reuse a frozen index only if dataset identity, split and residual threshold all match.
    Mismatch -> error, unless rebuild=True (overwrite with a new index) or allow_mismatch=True (explicit override, recorded)."""
    import os
    want = dict(index_version=INDEX_VERSION, dataset_id=dataset_identity(d), split=split, max_residual=float(max_residual))
    if os.path.exists(index_file) and not rebuild:
        z = np.load(index_file, allow_pickle=False); info = json.loads(str(z["info"]))
        diff = {key: (info.get(key), val) for key, val in want.items() if info.get(key) != val}
        if diff and not allow_mismatch:
            raise SystemExit(f"frozen index {index_file} does not match this run: {diff} (stored, requested). "
                             "Use a new --index-file, --rebuild-index to overwrite, or --allow-index-mismatch to override.")
        info["override_mismatch"] = diff if diff else None
        idx, res = z["idx"], z["residual"]
        if not allow_mismatch:                                   # extra safety: indices must belong to the split
            from gray_scott import split_indices
            assert np.isin(idx, split_indices(d, split)).all(), "index contains samples outside the split"
        return idx, res, info, "reused"
    idx, res, info = build_eval_index(d, split, max_residual)
    np.savez(index_file, idx=idx, residual=res, info=np.array(json.dumps(info)))
    return idx, res, info, "built"


def tune_smoothing(d, box, noise_levels, fracs, mask_kind, max_residual, index_file, max_fields=200,
                   obs_seeds=(100, 101), methods=("sls_uv", "sls_v"), grid=SIGMA_GRID, rebuild=False):
    """Choose the smoothing width per (method, noise, coverage) on the VAL split only (never test).
    Criterion: failure-inclusive median box error over a fixed random subset of val fields and obs seeds 100, 101
    (distinct from the test seeds). Ties go to the smaller sigma."""
    idx, _, info, how = load_or_build_index(d, "val", max_residual, index_file, rebuild)
    sub = np.sort(np.random.default_rng(12345).permutation(idx)[:max_fields])
    u, v, F, k = d["u"][sub].astype(np.float64), d["v"][sub].astype(np.float64), d["F"][sub], d["k"][sub]
    table, scores = {}, {}
    for m in methods:
        for nz in noise_levels:
            for fr in fracs:
                best = None
                for sg in grid:
                    key = f"{m}|{nz:g}|{fr:g}"; tab = {key: sg}; errs = []
                    for s in obs_seeds:
                        o = run_condition(u, v, F, k, sub, [m], nz, fr, mask_kind, obs_seed=s, sigma_table=tab)[m]
                        errs.append(o)
                    cat = {kk: np.concatenate([e[kk] for e in errs]) for kk in ("F_hat", "k_hat", "ok", "n_eq")}
                    cat["obs_frac_real"] = 0.0
                    sc = summarize(np.tile(F, len(obs_seeds)), np.tile(k, len(obs_seeds)), cat, box, n_boot=1)["med_box_err_all"]
                    scores[f"{key}|sigma={sg:g}"] = sc
                    if best is None or sc < best[1] - 1e-12: best = (sg, sc)
                table[f"{m}|{nz:g}|{fr:g}"] = best[0]
                print(f"  tuned {m:7s} noise {nz:<6g} frac {fr:<5g} -> sigma {best[0]:<4g} (val median box err {best[1]:.3f})")
    return dict(dataset_id=dataset_identity(d), split="val", n_fields=int(len(sub)), obs_seeds=list(obs_seeds),
                mask_kind=mask_kind, grid=list(grid), table=table, scores=scores, val_index=info)


def main():
    import argparse
    from gray_scott import load_dataset
    p = argparse.ArgumentParser(description="Phase 2 LS baselines on gs_dataset.npz")
    p.add_argument("--dataset", required=True); p.add_argument("--split", default="test_interp")
    p.add_argument("--methods", default="ls_uv,ls_uv_box,ls_v,ls_v_box,sls_uv,sls_v,sls_uv_boot,sls_v_boot")
    p.add_argument("--noise", default="0,0.001,0.003,0.01,0.03,0.1"); p.add_argument("--frac", default="1.0,0.9,0.7,0.5,0.3,0.1,0.03")
    p.add_argument("--mask-kind", default="random")
    p.add_argument("--max-residual", type=float, default=1e-3)
    p.add_argument("--index-file", help="frozen eval index (.npz). Created if missing, reused only if it matches.")
    p.add_argument("--rebuild-index", action="store_true", help="overwrite the index file with a newly built index")
    p.add_argument("--allow-index-mismatch", action="store_true", help="explicit override: reuse a non-matching index (recorded)")
    p.add_argument("--obs-seeds", default="0,1,2"); p.add_argument("--out", default="phase2_results")
    p.add_argument("--tune-smoothing", metavar="SIGMA_JSON", help="tune smoothing on the VAL split, write the table, and exit")
    p.add_argument("--tune-max-fields", type=int, default=200)
    p.add_argument("--sigma-table", help="val-tuned smoothing table (from --tune-smoothing); required for sls_* methods")
    a = p.parse_args()
    d = load_dataset(a.dataset); box = d["config"]["box"]
    noise_levels, fracs = [float(x) for x in a.noise.split(",")], [float(x) for x in a.frac.split(",")]
    if a.tune_smoothing:
        res = tune_smoothing(d, box, noise_levels, fracs, a.mask_kind, a.max_residual,
                             a.index_file or f"eval_index_val_r{a.max_residual:g}.npz", a.tune_max_fields, rebuild=a.rebuild_index)
        json.dump(res, open(a.tune_smoothing, "w"), indent=1); print(f"saved {a.tune_smoothing}"); return
    methods = a.methods.split(",")
    sigma_table = None
    if any(m.startswith("sls_") for m in methods):
        if not a.sigma_table: raise SystemExit("sls_* methods need --sigma-table (run --tune-smoothing on the val split first)")
        st = json.load(open(a.sigma_table))
        if st["dataset_id"] != dataset_identity(d) or st["split"] != "val":
            raise SystemExit(f"sigma table {a.sigma_table} was not tuned on this dataset's val split")
        missing = [f"{m}|{nz:g}|{fr:g}" for m in ("sls_uv", "sls_v") for nz in noise_levels for fr in fracs if f"{m}|{nz:g}|{fr:g}" not in st["table"]]
        if missing: raise SystemExit(f"sigma table lacks conditions: {missing[:5]}...")
        sigma_table = st["table"]
    index_file = a.index_file or f"eval_index_{a.split}_r{a.max_residual:g}.npz"
    idx, res, info, how = load_or_build_index(d, a.split, a.max_residual, index_file, a.rebuild_index, a.allow_index_mismatch)
    print(f"{how} frozen eval index {index_file}: {len(idx)} fields | {info}")
    if len(idx) == 0: raise SystemExit("no stationary samples: regenerate the dataset with the tighter convergence settings")
    u, v, F, k = d["u"][idx].astype(np.float64), d["v"][idx].astype(np.float64), d["F"][idx], d["k"][idx]
    nq = len(QUANTILES)
    per = {key: [] for key in ("method", "noise_rel", "observed_frac", "obs_seed", "idx", "F", "k", "F_hat", "k_hat", "ok", "why",
                               "n_eq", "residual", "fingerprint", "qF", "qk", "crpsF", "crpsk")}
    ref = summarize(F, k, dict(F_hat=np.full(len(F), np.nan), k_hat=np.full(len(F), np.nan), ok=np.zeros(len(F), bool),
                               n_eq=np.zeros(len(F), int), obs_frac_real=float("nan")), box, groups=idx)
    ref.update(method="box_centre", uses="none", noise_rel=None, observed_frac=None)
    summary = [ref]; print(fmt_header()); print(fmt_row("box_centre", 0.0, 0.0, ref) + "   <- reference: ignore data, predict box centre")
    for nz in noise_levels:
        for fr in fracs:
            pooled = {m: [] for m in methods}
            for s in map(int, a.obs_seeds.split(",")):
                outs = run_condition(u, v, F, k, idx, methods, nz, fr, a.mask_kind, obs_seed=s, sigma_table=sigma_table)
                for m, o in outs.items():
                    pooled[m].append(o); n = len(F)
                    for key, val in (("method", [m] * n), ("noise_rel", [nz] * n), ("observed_frac", [fr] * n),
                                     ("obs_seed", [s] * n), ("idx", idx), ("F", F), ("k", k), ("F_hat", o["F_hat"]),
                                     ("k_hat", o["k_hat"]), ("ok", o["ok"]), ("why", o["why"]), ("n_eq", o["n_eq"]),
                                     ("residual", res), ("fingerprint", o["fingerprint"]),
                                     ("qF", o.get("qF", np.full((n, nq), np.nan))), ("qk", o.get("qk", np.full((n, nq), np.nan))),
                                     ("crpsF", o.get("crpsF", np.full(n, np.nan))), ("crpsk", o.get("crpsk", np.full(n, np.nan)))):
                        per[key].extend(list(val))
            for m in methods:   # pool samples x obs seeds
                keys = ["F_hat", "k_hat", "ok", "n_eq"] + (["qF", "qk", "crpsF", "crpsk"] if "qF" in pooled[m][0] else [])
                cat = {key: np.concatenate([o[key] for o in pooled[m]]) for key in keys}
                cat["obs_frac_real"] = float(np.mean([o["obs_frac_real"] for o in pooled[m]]))
                Ft, kt = np.tile(F, len(pooled[m])), np.tile(k, len(pooled[m]))
                s_ = summarize(Ft, kt, cat, box, groups=np.tile(idx, len(pooled[m])))     # cluster = field ID across noise seeds
                s_.update(calibration(Ft, kt, cat, box))
                s_.update(method=m, uses=USES[m], noise_rel=nz, observed_frac=fr, mask_kind=a.mask_kind, n_obs_seeds=len(pooled[m]),
                          sigma=(sigma_table or {}).get(f"{m.replace('_boot', '')}|{nz:g}|{fr:g}") if m.startswith("sls_") else None)
                summary.append(s_)
                cal = f"   cov90 F {s_['cov90_F']:.2f} k {s_['cov90_k']:.2f}  crps F {s_['crps_F']:.3f} k {s_['crps_k']:.3f}" if s_.get("cal_n") else ""
                print(fmt_row(m, nz, fr, s_) + cal)
    np.savez_compressed(a.out + "_per_sample.npz", **{key: np.array(val, dtype=str if key in ("method", "why", "fingerprint") else None)
                                                      for key, val in per.items()})
    json.dump(dict(protocol=info, index_file=index_file, methods=methods, sigma_table=a.sigma_table, summary=summary),
              open(a.out + "_summary.json", "w"), indent=1)
    print(f"saved {a.out}_summary.json and {a.out}_per_sample.npz")


if __name__ == "__main__":
    main()
