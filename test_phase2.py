"""Phase 2 regression tests. Run: python test_phase2.py  (exit code 1 if any test fails)."""
import json, os, sys, traceback
import numpy as np
from scipy.optimize import minimize_scalar
import inverse_task as it
from inverse_task import (observe, model_input, steady_residual, ls_uv, ls_uv_box, ls_v, ls_v_box, METHODS, BOX, DU, DV,
                          V_THR, global_min_1d, feasible_F, run_condition, summarize, in_box, load_or_build_index, _v_rows)
from gray_scott import PATTERN_IDS, SPLIT_NAMES, DEFAULT_CONFIG

D = np.load("validation_fields.npz")
SEL = np.array([i for i in range(len(D["F"])) if np.isin(D["labB"][i], PATTERN_IDS)
                and steady_residual(D["uB"][i], D["vB"][i], D["F"][i], D["k"][i]) < 1e-3])
U, V, F, K = D["uB"][SEL], D["vB"][SEL], D["F"][SEL], D["k"][SEL]
RESULTS = []


def test(fn):
    try:
        msg = fn(); RESULTS.append((fn.__name__, True, msg or ""))
    except Exception as e:
        RESULTS.append((fn.__name__, False, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=2)}"))
    return fn


def old_search(cost, lo, hi, n_grid=241):
    """Previous implementation (refined only around the single best grid point) - kept to prove the fix."""
    g = np.linspace(lo, hi, n_grid); c = np.array([cost(x) for x in g]); j = int(np.argmin(c))
    r = minimize_scalar(cost, bounds=(g[max(j - 1, 0)], g[min(j + 1, n_grid - 1)]), method="bounded", options=dict(xatol=1e-12))
    return float(r.x)


def v_objective(rows, Fh, kh):
    iv, cc, Li, Lc, vv, lvv = rows; S = Fh + kh
    return float(np.sum(((DU * (S * Li - Lc) - (S * vv - DV * lvv) + Fh * (1 - S * iv + cc)) * vv ** 2) ** 2))


def brute_v(rows, box, n=401):
    Fg, kg = np.meshgrid(np.linspace(*box["F"], n), np.linspace(*box["k"], n), indexing="ij")
    vals = np.array([v_objective(rows, f, kk) for f, kk in zip(Fg.ravel(), kg.ravel())])
    j = int(vals.argmin()); return vals[j], Fg.ravel()[j], kg.ravel()[j]


# ---------------------------------------------------------------- 1. noiseless recovery
@test
def noiseless_recovery_all_methods():
    assert len(SEL) == 17, f"expected 17 verified-stationary fields, got {len(SEL)}"
    yu, yv, _ = observe(U, V, SEL)
    worst = {}
    for m, f in METHODS.items():
        r = [f(yu[i], yv[i]) for i in range(len(F))]
        assert all(x["ok"] for x in r), f"{m}: a noiseless estimate failed"
        worst[m] = max(max(abs(x["F"] - F[i]) / F[i], abs(x["k"] - K[i]) / K[i]) for i, x in enumerate(r))
        assert worst[m] < 1e-4, f"{m}: max rel err {worst[m]:.1e}"
    return ", ".join(f"{m} {e:.1e}" for m, e in worst.items())


@test
def exact_homogeneous_state():
    Fh, kh = 0.05, 0.01; S = Fh + kh; vs = (Fh + np.sqrt(Fh * Fh - 4 * Fh * S * S)) / (2 * S); us = S / vs
    r = ls_uv(np.full((64, 64), us), np.full((64, 64), vs))
    assert abs(r["F"] - Fh) < 1e-12 and abs(r["k"] - kh) < 1e-12
    return f"F err {abs(r['F']-Fh):.1e}, k err {abs(r['k']-kh):.1e}"


# ---------------------------------------------------------------- 2. bounded estimates stay in the box
@test
def bounded_estimates_inside_box():
    n = 0
    for nz in (0.003, 0.01, 0.03, 0.1):
        for fr in (1.0, 0.7):
            yu, yv, _ = observe(U, V, SEL, nz, fr, obs_seed=7)
            for i in range(len(F)):
                for f in (ls_uv_box, lambda a, b: ls_v_box(b)):
                    r = f(yu[i], yv[i])
                    if r["ok"]:
                        assert in_box(r["F"], r["k"]), f"out of box: {r}"; n += 1
    return f"{n} bounded estimates checked, all inside the box"


@test
def bounded_estimates_inside_box_all_sweep_seeds():
    """Regression: ls_uv_box returned k = 0.04499999999999999 (1 ulp below the bound) at noise 0.1, frac 0.7, seed 1."""
    n = 0
    for nz in (0.01, 0.03, 0.1):
        for fr in (1.0, 0.7, 0.5):
            for seed in (0, 1, 2):
                yu, yv, _ = observe(U, V, SEL, nz, fr, obs_seed=seed)
                for i in range(len(F)):
                    for name, f in (("ls_uv_box", ls_uv_box), ("ls_v_box", lambda a, b: ls_v_box(b))):
                        r = f(yu[i], yv[i])
                        if r["ok"]:
                            assert in_box(r["F"], r["k"]), f"{name} out of box at noise {nz} frac {fr} seed {seed} field {SEL[i]}: {r['F']!r}, {r['k']!r}"
                            n += 1
    j = int(np.flatnonzero(SEL == 5)[0]); yu, yv, _ = observe(U, V, SEL, 0.1, 0.7, obs_seed=1)
    r = ls_uv_box(yu[j], yv[j]); assert r["k"] == BOX["k"][0], f"regression case: k={r['k']!r}"
    return f"{n} bounded estimates over 9 conditions x 3 seeds all inside; regression case k={r['k']!r}"


@test
def feasible_interval_respects_F_and_k_bounds():
    rng = np.random.default_rng(0); n = 0
    S_lo, S_hi = BOX["F"][0] + BOX["k"][0], BOX["F"][1] + BOX["k"][1]
    for S in np.r_[S_lo, S_hi, rng.uniform(S_lo, S_hi, 2000)]:
        lo, hi = feasible_F(S, BOX["F"], BOX["k"])
        assert lo <= hi + 1e-15, f"empty feasible interval at S={S}"
        for Fh in (lo, hi):
            assert BOX["F"][0] - 1e-15 <= Fh <= BOX["F"][1] + 1e-15 and BOX["k"][0] - 1e-15 <= S - Fh <= BOX["k"][1] + 1e-15
        n += 1
    return f"{n} values of S: feasible F endpoints satisfy both F and k bounds"


# ---------------------------------------------------------------- 3. global search: endpoints + multiple minima
@test
def global_search_selects_endpoints():
    lo, hi = 0.0, 1.0
    cases = {"decreasing -> hi": (lambda x: -x, hi), "increasing -> lo": (lambda x: x, lo),
             "min beyond hi -> hi": (lambda x: (x - 1.3) ** 2, hi), "min beyond lo -> lo": (lambda x: (x + 0.2) ** 2, lo)}
    for name, (f, want) in cases.items():
        x, _, _ = global_min_1d(f, lo, hi)
        assert abs(x - want) < 1e-12, f"{name}: got {x}"
    return "4 endpoint cases selected exactly"


@test
def global_search_multiple_local_minima():
    h = 1 / 240; xA = 60 * h; xB = 168.5 * h               # A on a grid point, B exactly between grid points
    f = lambda x: min(-1 + 50 * (x - xA) ** 2, -2 + 1e6 * (x - xB) ** 2)
    x_new, c_new, nmin = global_min_1d(f, 0.0, 1.0)
    x_old = old_search(f, 0.0, 1.0)
    assert nmin >= 2, f"expected >=2 grid local minima, got {nmin}"
    assert abs(x_new - xB) < 1e-6 and abs(c_new + 2) < 1e-6, f"new search got x={x_new}, f={c_new}"
    assert abs(x_old - xA) < 1e-6, "old search was expected to fail on this case (sanity of the test)"
    return f"new -> deeper well x={x_new:.6f} f={c_new:.3f}; old -> shallower well x={x_old:.6f} f={f(x_old):.3f}"


@test
def ls_v_box_boundary_optimum_matches_brute_force():
    i = 0; tight = dict(F=[BOX["F"][0], F[i] - 0.002], k=BOX["k"])      # true F excluded -> optimum on F upper face
    yv = observe(U[i:i + 1], V[i:i + 1], SEL[i:i + 1])[1][0]
    rows = _v_rows(yv, DV, V_THR, 10)[0]
    r = ls_v_box(yv, box=tight); best, bF, bk = brute_v(rows, tight)
    obj = v_objective(rows, r["F"], r["k"])
    assert in_box(r["F"], r["k"], tight), "estimate outside the tightened box"
    assert abs(r["F"] - tight["F"][1]) < 1e-12, f"expected F on the upper bound {tight['F'][1]}, got {r['F']}"
    assert obj <= best * (1 + 1e-9), f"objective {obj} worse than brute force {best}"
    return f"F={r['F']:.6f} on bound, objective {obj:.4e} <= brute force {best:.4e}"


@test
def ls_v_box_noisy_matches_brute_force():
    yv = observe(U, V, SEL, 0.003, 1.0)[1]; out = []
    for i in range(5):
        rows = _v_rows(yv[i], DV, V_THR, 10)[0]; r = ls_v_box(yv[i]); best, _, _ = brute_v(rows, BOX, 301)
        obj = v_objective(rows, r["F"], r["k"]); assert obj <= best * (1 + 1e-9), f"sample {i}: {obj} > {best}"
        out.append(obj / best)
    return "objective / brute-force minimum: " + ", ".join(f"{x:.9f}" for x in out)


# ---------------------------------------------------------------- 4. shared observations
@test
def shared_observations_across_methods():
    outs = run_condition(U, V, F, K, SEL, list(METHODS), 0.01, 0.7, obs_seed=3)
    fps = [tuple(o["fingerprint"]) for o in outs.values()]
    assert all(fp == fps[0] for fp in fps), "methods saw different observations"
    yu, yv, M = observe(U, V, SEL, 0.01, 0.7, obs_seed=3)
    assert tuple(it.fingerprint(yv[i]) for i in range(len(F))) == fps[0]
    yu2, yv2, M2 = observe(U[::-1], V[::-1], SEL[::-1], 0.01, 0.7, obs_seed=3)
    assert np.array_equal(yv, yv2[::-1], equal_nan=True) and np.array_equal(M, M2[::-1])
    X = model_input(yv, M, 0.0, 0.5); assert np.array_equal(X[:, 1] > 0, M) and np.all(X[:, 0][~M] == 0)
    return f"{len(METHODS)} methods, identical fingerprints; batch-order independent; model_input uses the same mask"


# ---------------------------------------------------------------- 5. failure reporting
@test
def failure_rate_reporting():
    n = 10; Ft, kt = np.full(n, 0.03), np.full(n, 0.06)
    ok = np.ones(n, bool); ok[[1, 4, 7]] = False
    out = dict(F_hat=np.where(ok, Ft, np.nan), k_hat=np.where(ok, kt, np.nan), ok=ok, n_eq=np.ones(n, int), obs_frac_real=1.0)
    s = summarize(Ft, kt, out)
    centre_err = np.hypot((0.0275 - 0.03) / 0.015, (0.055 - 0.06) / 0.02)
    assert s["n_failed"] == 3 and abs(s["fail_rate"] - 0.3) < 1e-12 and s["n_evals"] == 10
    assert abs(s["med_box_err_all"] - np.median([0] * 7 + [centre_err] * 3)) < 1e-12
    o = run_condition(U, V, F, K, SEL, ["ls_v"], 0.0, 0.5)["ls_v"]           # ls_v cannot run at 50% coverage
    s2 = summarize(F, K, o)
    assert s2["fail_rate"] == 1.0 and all("too few" in w for w in o["why"])
    return f"synthetic: 3/10 failures reported and scored at box centre; real: ls_v at 50% coverage fail_rate={s2['fail_rate']:.2f} with reason recorded"


# ---------------------------------------------------------------- 6. cluster bootstrap
@test
def cluster_bootstrap_counts_fields_not_evaluations():
    rng = np.random.default_rng(1); n = 17; err = rng.exponential(0.1, n)
    out1 = dict(F_hat=0.0275 + err * 0.015, k_hat=np.full(n, 0.055), ok=np.ones(n, bool), n_eq=np.ones(n, int), obs_frac_real=1.0)
    Ft, kt = np.full(n, 0.0275), np.full(n, 0.055)
    s1 = summarize(Ft, kt, out1, groups=np.arange(n))
    out3 = {key: (np.tile(val, 3) if isinstance(val, np.ndarray) else val) for key, val in out1.items()}
    s3 = summarize(np.tile(Ft, 3), np.tile(kt, 3), out3, groups=np.tile(np.arange(n), 3))
    s3_naive = summarize(np.tile(Ft, 3), np.tile(kt, 3), out3)
    assert (s3["n_fields"], s3["n_evals"]) == (17, 51) and (s3_naive["n_fields"], s3_naive["n_evals"]) == (51, 51)
    assert np.allclose(s1["ci95_box_err_all"], s3["ci95_box_err_all"]), "triplicating evaluations changed the cluster CI"
    w1 = np.diff(s1["ci95_box_err_all"])[0]; wn = np.diff(s3_naive["ci95_box_err_all"])[0]
    assert wn < w1, "naive bootstrap should be (wrongly) narrower"
    return f"CI width: 17 fields {w1:.4f}; same fields x3 seeds (cluster) {np.diff(s3['ci95_box_err_all'])[0]:.4f}; naive {wn:.4f}"


# ---------------------------------------------------------------- 7. frozen index validation
@test
def frozen_index_validation():
    n = len(D["F"]); split = np.array([2] * 30 + [1] * 18, np.int8)
    base = dict(u=D["uB"].astype(np.float32), v=D["vB"].astype(np.float32), F=D["F"], k=D["k"], label=D["labB"].astype(np.int8), split=split)
    path = "_test_index.npz"
    if os.path.exists(path): os.remove(path)
    idx, _, info, how = load_or_build_index(base, "test_interp", 1e-3, path); assert how == "built"
    idx2, _, _, how2 = load_or_build_index(base, "test_interp", 1e-3, path); assert how2 == "reused" and np.array_equal(idx, idx2)
    errors = {}
    for name, (dd, sp, thr) in {"threshold": (base, "test_interp", 1e-2), "split": (base, "val", 1e-3),
                                "dataset": ({**base, "F": base["F"] * (1 + 1e-9)}, "test_interp", 1e-3)}.items():
        try:
            load_or_build_index(dd, sp, thr, path); errors[name] = "NOT rejected"
        except SystemExit as e:
            errors[name] = "rejected"
    assert all(v == "rejected" for v in errors.values()), errors
    _, _, info_o, how_o = load_or_build_index(base, "test_interp", 1e-2, path, allow_mismatch=True)
    assert how_o == "reused" and info_o["override_mismatch"] and "max_residual" in info_o["override_mismatch"]
    _, _, info_r, how_r = load_or_build_index(base, "test_interp", 1e-2, path, rebuild=True)
    assert how_r == "built" and info_r["max_residual"] == 1e-2
    os.remove(path)
    return f"reuse ok; mismatched {', '.join(errors)} rejected; explicit override recorded; rebuild writes a new index"


# ---------------------------------------------------------------- report
w = max(len(n) for n, _, _ in RESULTS)
for name, ok, msg in RESULTS:
    print(f"[{'PASS' if ok else 'FAIL'}] {name:<{w}}  {msg}")
n_fail = sum(not ok for _, ok, _ in RESULTS)
print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} tests passed")
sys.exit(1 if n_fail else 0)
