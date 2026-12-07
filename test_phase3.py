"""Phase 3 tests (CPU-sized, ~2 min). Run: python test_phase3.py  (exit 1 on failure).
Uses the small fixture dataset test_fixture_dataset.npz (400 samples from the v1.1 pipeline); writes only to _test_tmp/."""
import os, sys, traceback, glob
import numpy as np
import torch
from gray_scott import laplacian
import inverse_task as it
from inverse_task import observe, model_input, steady_residual, in_box
import phase3_common as pc
import cnn as C
import pinn as P

torch.manual_seed(0)
FIX = "test_fixture_dataset.npz"; TMP = "_test_tmp"; os.makedirs(TMP, exist_ok=True)
D = pc.load(FIX); BOXD = D["config"]["box"]
RESULTS = []


def test(fn):
    try: RESULTS.append((fn.__name__, True, fn() or ""))
    except Exception as e: RESULTS.append((fn.__name__, False, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"))
    return fn


@test
def training_inputs_match_eval_definition():
    idx = pc.stationary_split(D, "train")[:8]; v = D["v"][idx].astype(np.float32)
    g = torch.Generator().manual_seed(0)
    X = C.make_inputs_torch(torch.as_tensor(v), torch.zeros(8), torch.ones(8), D["v_lo"], D["v_hi"], g).numpy()
    ref = model_input(v.astype(np.float64), np.ones_like(v, bool), D["v_lo"], D["v_hi"])
    assert np.allclose(X, ref, atol=1e-6)
    nz, fr = 0.05, 0.3; big = torch.as_tensor(np.repeat(v, 16, 0))
    Xn = C.make_inputs_torch(big, torch.full((128,), nz), torch.full((128,), fr), D["v_lo"], D["v_hi"], g).numpy()
    M = Xn[:, 1] > 0; ptp = np.ptp(np.repeat(v, 16, 0), axis=(1, 2))[:, None, None]
    resid = ((Xn[:, 0] + 1) / 2 * (D["v_hi"] - D["v_lo"]) + D["v_lo"] - np.repeat(v, 16, 0)) / ptp
    assert abs(M.mean() - fr) < 0.01 and abs(resid[M].std() - nz) < 0.002 and np.all(Xn[:, 0][~M] == 0)
    return f"noiseless full coverage == model_input; coverage {M.mean():.3f} (0.3), relative noise std {resid[M].std():.4f} (0.05), 0 where unobserved"


@test
def augmentation_is_a_physical_symmetry():
    i = pc.stationary_split(D, "train")[0]; u, v = D["u"][i].astype(np.float64), D["v"][i].astype(np.float64)
    g = torch.Generator().manual_seed(1); r0 = steady_residual(u, v, D["F"][i], D["k"][i]); worst = 0
    for _ in range(8):
        st = torch.Generator().manual_seed(int(torch.randint(0, 10**6, (1,), generator=g)))
        st2 = torch.Generator(); st2.set_state(st.get_state())
        ua = C.d4_shift(torch.as_tensor(u[None]), st)[0].numpy(); va = C.d4_shift(torch.as_tensor(v[None]), st2)[0].numpy()
        worst = max(worst, abs(steady_residual(ua, va, D["F"][i], D["k"][i]) - r0) / r0)
    assert worst < 1e-9, worst
    return f"stationarity residual unchanged under 8 random D4+shift transforms (max rel change {worst:.1e})"


@test
def pinn_operator_matches_generator():
    a = np.random.default_rng(0).random((3, 64, 64))
    assert np.allclose(P.lap(torch.as_tensor(a)).numpy(), laplacian(a))
    Phi = P.fourier_features(64, device="cpu").numpy().reshape(64, 64, -1)
    assert np.allclose(Phi[0], np.roll(Phi, -1, 0)[-1]) and np.allclose(Phi[:, 0], np.roll(Phi, -1, 1)[:, -1])
    return "5-point periodic Laplacian identical to gray_scott.laplacian; Fourier features exactly periodic"


@test
def pinn_uv_noiseless_recovers_parameters_cpu():
    idx = pc.stationary_split(D, "test_interp")[:4]
    yu, yv, M = observe(D["u"][idx].astype(np.float64), D["v"][idx].astype(np.float64), idx, 0.0, 1.0)
    r = P.fit_batch(yv, M, BOXD, yu=yu, lam=1.0, steps=1500, warmup=300, device=torch.device("cpu"))
    e = np.hypot((r["F_hat"] - D["F"][idx]) / 0.015, (r["k_hat"] - D["k"][idx]) / 0.02)
    assert all(in_box(f, k, BOXD) for f, k in zip(r["F_hat"], r["k_hat"]))
    assert np.median(e) < 0.15, e
    return f"short CPU fit (1500 steps), u,v observed, noiseless: median box err {np.median(e):.3f} vs box-centre ~0.38; residual {np.median(r['residual']):.1e}"


@test
def pinn_vonly_schedule_keeps_true_parameters():
    """Regression test for the 2-phase schedule bug. True steady states (residual < 1e-6, polished from validation_fields),
    v only, noiseless, full coverage, (F,k) started AT the truth. With the physics warm-up the estimate must stay put;
    without it (phys_warmup=0) the unlearned u pushes F away."""
    z = np.load("steady_fields_small.npz"); sel = [0, 1]
    v = z["v"][sel]; M = np.ones_like(v, bool); F, k = z["F"][sel], z["k"][sel]
    assert max(steady_residual(z["u"][i], z["v"][i], z["F"][i], z["k"][i]) for i in sel) < 1e-6
    true_unit = np.stack([(F - BOXD["F"][0]) / 0.015, (k - BOXD["k"][0]) / 0.02], 1)
    err = lambda r: np.hypot((r["F_hat"] - F) / 0.015, (r["k_hat"] - k) / 0.02)
    kw = dict(init_unit=true_unit, lam=0.1, steps=2000, warmup=500, device=torch.device("cpu"))
    new = err(P.fit_batch(v, M, BOXD, phys_warmup=500, **kw)); old = err(P.fit_batch(v, M, BOXD, phys_warmup=0, **kw))
    assert np.median(new) < 0.06 and np.median(old) > 3 * np.median(new), (new, old)
    return f"started at the truth: 3-phase median box err {np.median(new):.4f}; old 2-phase {np.median(old):.4f}"


@test
def cnn_and_pinn_eval_share_ls_observations():
    os.makedirs(f"{TMP}/models", exist_ok=True); IDX = f"{TMP}/eval_index_test_interp.npz"
    C.train_member(D, 0, f"{TMP}/models/cnn_m0.pt", epochs=2, batch=32, width=8, steps_per_epoch=5, val_fields=40,
                   device=torch.device("cpu"), log=lambda *a: None)
    C.train_member(D, 1, f"{TMP}/models/cnn_m1.pt", epochs=2, batch=32, width=8, steps_per_epoch=5, val_fields=40,
                   device=torch.device("cpu"), log=lambda *a: None)
    models = C.load_ensemble(sorted(glob.glob(f"{TMP}/models/cnn_m*.pt")), D, torch.device("cpu"))
    pc.evaluate_method(D, C.make_predict_fn(models, D, torch.device("cpu"), ensemble=True), "cnn_ens", "test_interp",
                       f"{TMP}/cnn_ens_test_interp", noise_levels=(0.01,), fracs=(1.0, 0.5), obs_seeds=(0,),
                       index_file=IDX, log=lambda *a: None)
    seen = {}
    pc.evaluate_method(D, lambda yu, yv, M, c: (seen.setdefault("yu", yu), dict(F_hat=np.full(len(yv), 0.03), k_hat=np.full(len(yv), 0.06)))[1],
                       "probe", "test_interp", f"{TMP}/probe_test_interp", noise_levels=(0.01,), fracs=(1.0,), obs_seeds=(0,),
                       index_file=IDX, log=lambda *a: None)
    a = np.load(f"{TMP}/cnn_ens_test_interp_per_sample.npz"); idx = np.load(IDX)["idx"]
    n_cmp = 0
    for fr in (1.0, 0.5):                                   # the LS harness on the same frozen fields and seed
        ls = it.run_condition(D["u"][idx].astype(np.float64), D["v"][idx].astype(np.float64), D["F"][idx], D["k"][idx], idx,
                              ["ls_uv"], 0.01, fr, obs_seed=0)["ls_uv"]
        ma = (a["noise_rel"] == 0.01) & (a["observed_frac"] == fr) & (a["obs_seed"] == 0)
        fa = dict(zip(a["idx"][ma], a["fingerprint"][ma])); fb = dict(zip(idx, ls["fingerprint"]))
        assert fa.keys() == fb.keys() and all(fa[i] == fb[i] for i in fa); n_cmp += len(fa)
    q = a["qF"][~np.isnan(a["qF"]).any(1)]
    assert len(q) and np.all(np.diff(q, axis=1) >= 0) and seen["yu"] is None
    return f"{n_cmp} CNN observations byte-identical to the LS baselines' (same fields, seeds); quantiles monotone; v-only methods receive yu=None"


@test
def vectorised_augmentation_is_exact_d4_plus_shift():
    x = torch.randn(48, 12, 12); y = C.d4_shift(x, torch.Generator().manual_seed(3)); hits = 0
    for b in range(48):
        cands = [torch.roll(torch.rot90(T(x[b]), r, (0, 1)), (s0, s1), (0, 1))
                 for r in range(4) for T in (lambda a: a, lambda a: a.T) for s0 in range(12) for s1 in range(12)]
        hits += any(torch.equal(c, y[b]) for c in cands)
    assert hits == 48, hits
    return "48/48 augmented fields are exact rotations/reflections + circular shifts of their inputs"


@test
def cnn_head_stays_float32_under_mixed_precision():
    m = C.CNNRegressor(8); m.eval()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        mu, lv = m(torch.randn(2, 2, 64, 64))
    assert mu.dtype == torch.float32 and lv.dtype == torch.float32
    return "parameter head outputs float32 even inside a bfloat16 autocast region"


@test
def pinn_disables_tf32():
    torch.backends.cuda.matmul.allow_tf32 = True
    idx = pc.stationary_split(D, "test_interp")[:1]
    _, yv, M = observe(D["u"][idx].astype(np.float64), D["v"][idx].astype(np.float64), idx, 0.0, 1.0)
    P.fit_batch(yv, M, BOXD, steps=2, warmup=1, phys_warmup=0, device=torch.device("cpu"))
    assert torch.backends.cuda.matmul.allow_tf32 is False
    return "fit_batch switches TF32 off before optimising (full float32 for the discrete-Laplacian residual)"


@test
def checkpoint_refuses_other_dataset():
    other = dict(D); other["F"] = D["F"] * (1 + 1e-9)
    try:
        C.load_ensemble([f"{TMP}/models/cnn_m0.pt"], other, torch.device("cpu")); return "NOT rejected"
    except SystemExit:
        return "checkpoint bound to dataset hash: loading against a different dataset is refused"


w = max(len(n) for n, _, _ in RESULTS)
for name, ok, msg in RESULTS: print(f"[{'PASS' if ok and msg != 'NOT rejected' else 'FAIL'}] {name:<{w}}  {msg}")
n_fail = sum((not ok) or msg == "NOT rejected" for _, ok, msg in RESULTS)
print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} tests passed"); sys.exit(1 if n_fail else 0)
