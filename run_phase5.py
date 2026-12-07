#!/usr/bin/env python3
"""Phase 5 driver: DDPM posterior sampling for (F, k) from sparse/noisy v, with the A0/A1/A2 physics ablation.

  python run_phase5.py pilot   --dataset D                         (VAL only: guidance through the network vs fast x0 mode)
  python run_phase5.py tune    --dataset D [--mode net|x0]          (VAL only -> models/phase5_config.json)
  python run_phase5.py eval    --dataset D [--arms A0,A1,A2]        (test, frozen config; reduced pre-registered plan)
  python run_phase5.py eval    --dataset D --arms A3                (amendment 3: random-direction control, exploratory)
  python run_phase5.py compare --dataset D

Pre-registered reduced plan (PHASE5_PLAN.md), fixed before any test run:
  * method at full strength: 16 posterior samples, DDIM 100 uniform, eta = 1 (chosen by rule 0b on unconditional samples)
  * test: first 150 fields of each frozen index (a prefix of the PINN subset, so every row is paired with
    CNN / PINN / CNN->PINN on identical observations), obs seed 0, the 8 conditions in EVAL_CONDS, all three arms
  * tuning (val only): 32 fields x the 5 conditions in TUNE_COND
Tuning:
  stage 1: A0, sweep the observation weight zeta          -> zeta* = lowest val failure-inclusive median box error
  stage 2: A1 with zeta*, sweep the physics weight lam     -> lam*  = lowest val error among lam with at-bound rate <= A0's
  A2 uses lam* (its step norms then equal A1's exactly; see posterior.py). The whole sweep is saved and reported.
Amendment 3 (added after the primary results, exploratory): A3 = random-direction guidance at lam* with A1's exact
  per-step norms, frozen config, no tuning. Its rule is reported separately and never changes the primary verdict.
"""
import argparse, glob, json, os, time
import numpy as np
import torch


def log_to(path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    f = open(path, "a", encoding="utf-8")
    def log(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); f.write(s + "\n"); f.flush()
    return log


TUNE_COND = ((0.01, 1.0), (0.03, 0.5), (0.01, 0.1), (0.1, 0.1), (0.01, 0.03))
EVAL_CONDS = ((0.01, 1.0), (0.01, 0.5), (0.01, 0.1), (0.01, 0.03),          # dense/clean -> sparse
              (0.03, 1.0), (0.03, 0.1), (0.1, 1.0), (0.1, 0.1))             # moderate and heavy noise
PINN_GRID = tuple((n, f) for n in (0.0, 0.01, 0.03, 0.1) for f in (1.0, 0.5, 0.1, 0.03))   # supplementary (all 16)


def flist(s, dflt, typ=float):
    return tuple(typ(x) for x in s.split(",")) if s else dflt


def conds_arg(a):
    """--conds 'nz:fr,...' | 'plan' (EVAL_CONDS) | 'all16' (PINN grid); --noise/--frac give a grid (tests, ad hoc)."""
    if a.noise or a.frac:
        return tuple((n, f) for n in flist(a.noise, (0.01,)) for f in flist(a.frac, (1.0,)))
    if a.conds in (None, "plan"): return EVAL_CONDS
    if a.conds == "all16": return PINN_GRID
    return tuple(tuple(float(x) for x in c.split(":")) for c in a.conds.split(","))


# ----------------------------------------------------------------------- one configuration on val
def run_config(d, model, diff, ck, cfg, idx, device, log, conds=TUNE_COND):
    """One configuration on the val fields x conds. Returns score dict (failure-inclusive, like the test metric)."""
    import posterior as P
    from inverse_task import observe, summarize
    from phase3_common import VAL_SEED
    box = d["config"]["box"]; diag = []; outs = []; t0 = time.time()
    fn = P.make_predict_fn(model, diff, ck, d, cfg, device, diag=diag, log=lambda *a: None)
    for nz, fr in conds:
        _, yv, M = observe(d["u"][idx].astype(np.float64), d["v"][idx].astype(np.float64), idx, nz, fr, obs_seed=VAL_SEED)
        outs.append(fn(None, yv, M, dict(noise_rel=nz, observed_frac=fr, obs_seed=VAL_SEED, idx=idx)))
    n = len(idx); C = len(conds)
    cat = dict(F_hat=np.concatenate([o["F_hat"] for o in outs]), k_hat=np.concatenate([o["k_hat"] for o in outs]),
               ok=np.concatenate([o["ok"] for o in outs]), n_eq=np.zeros(n * C, int), obs_frac_real=float("nan"))
    s = summarize(np.tile(d["F"][idx], C), np.tile(d["k"][idx], C), cat, box, groups=np.tile(idx, C), n_boot=200)
    per_cond = []
    for c, (nz, fr) in enumerate(conds):
        o = outs[c]; Fa = np.where(o["ok"], o["F_hat"], np.mean(box["F"])); ka = np.where(o["ok"], o["k_hat"], np.mean(box["k"]))
        e = np.hypot((Fa - d["F"][idx]) / (box["F"][1] - box["F"][0]), (ka - d["k"][idx]) / (box["k"][1] - box["k"][0]))
        per_cond.append(dict(noise_rel=nz, observed_frac=fr, med_box_err=float(np.median(e))))
    med = lambda k: float(np.nanmedian([x[k] for x in diag]))
    return dict(cfg=cfg, score=s["med_box_err_all"], ci=s["ci95_box_err_all"], fail_rate=s["fail_rate"], at_bound_rate=s["at_bound_rate"],
                out_of_box_rate=s["out_of_box_rate"], per_condition=per_cond, residual=med("residual"), obs_rmse_rel=med("obs_rmse_rel"),
                recon_v_rel=med("recon_v_rel"), readout_fail=med("readout_fail"), seconds=time.time() - t0)


def _per_cond_str(r):
    return ", ".join(f"{c['noise_rel']:g}/{c['observed_frac']:g}: {c['med_box_err']:.3f}" for c in r["per_condition"])


def val_fields(d, n):
    from phase3_common import stationary_split
    idx = stationary_split(d, "val")
    return np.sort(np.random.default_rng(11).permutation(idx)[:n])


# ----------------------------------------------------------------------- pilot (val): net vs x0 guidance
def cmd_pilot(a, d, model, diff, ck, device, log):
    """Same fields, conditions, seeds and weights; only the guidance mode differs. Decision rule (fixed in advance):
    use x0 if, for both A0 and A1, its val error is no worse than net's by more than 10% (relative)."""
    import posterior as P
    idx = val_fields(d, a.pilot_fields)
    base = dict(steps=a.steps, n_samples=a.n_samples, batch=a.batch, seed=0, spacing=a.spacing, eta=a.eta)
    log(f"pilot on {len(idx)} val fields x {len(TUNE_COND)} conditions, {a.n_samples} samples, DDIM {a.steps}; "
        f"zeta {a.pilot_zeta:g}, lam {a.pilot_lam:g}")
    res = {}
    for mode in ("x0", "net"):
        for arm in ("A0", "A1"):
            r = run_config(d, model, diff, ck, P.arm_config(arm, a.pilot_zeta, a.pilot_lam, {**base, "mode": mode}), idx, device, log)
            res[f"{arm}_{mode}"] = r
            log(f"  {arm} mode {mode:3s}: val median box err {r['score']:.4f}  residual {r['residual']:.2e}  "
                f"({r['seconds'] / 60:.1f} min; {r['seconds'] / (len(idx) * len(TUNE_COND)):.1f} s/field)  [{_per_cond_str(r)}]")
    ok = all(res[f"{arm}_x0"]["score"] <= 1.10 * res[f"{arm}_net"]["score"] for arm in ("A0", "A1"))
    rec = "x0" if ok else "net"
    speed = res["A1_net"]["seconds"] / max(res["A1_x0"]["seconds"], 1e-9)
    log(f"  -> recommended guidance mode: {rec}  (x0 is {speed:.1f}x faster; rule: x0 within 10% of net for A0 and A1)")
    sec_field = res[f"A1_{rec}"]["seconds"] / (len(idx) * len(TUNE_COND))
    n_tune = 4 + 5
    log(f"  estimated cost with mode {rec}: tune ~{n_tune * a.tune_fields * len(TUNE_COND) * sec_field / 3600:.1f} h "
        f"({n_tune} configurations), eval ~{len(EVAL_CONDS) * a.max_fields * 2 * sec_field / 3600:.1f} h per arm "
        f"({len(EVAL_CONDS)} conditions x {a.max_fields} fields x 2 splits)")
    json.dump(dict(fields=idx.tolist(), conditions=TUNE_COND, base=base, zeta=a.pilot_zeta, lam=a.pilot_lam, runs=res, recommended=rec),
              open(os.path.join(a.out_dir, "phase5_pilot.json"), "w"), indent=1)


# ----------------------------------------------------------------------- tune (val)
def cmd_tune(a, d, model, diff, ck, device, log):
    import posterior as P
    from inverse_task import dataset_identity
    idx = val_fields(d, a.tune_fields)
    base = dict(steps=a.steps, n_samples=a.n_samples, mode=a.mode, batch=a.batch, seed=0, spacing=a.spacing, eta=a.eta)
    cache_path = os.path.join(a.out_dir, "phase5_tune_cache.json")
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    key0 = dict(dataset_id=dataset_identity(d), ckpt_step=int(ck["step"]), fields=idx.tolist(), conds=TUNE_COND,
                base={k: v for k, v in base.items() if k != "batch"})
    if cache.get("key") != json.loads(json.dumps(key0)): cache = dict(key=key0, runs={})

    def run(name, cfg):
        if name in cache["runs"]: r = cache["runs"][name]; log(f"  (cached) {name}: val median box err {r['score']:.4f}"); return r
        r = run_config(d, model, diff, ck, cfg, idx, device, log); cache["runs"][name] = r
        json.dump(cache, open(cache_path, "w"), indent=1)
        log(f"  {name}: val median box err {r['score']:.4f} [{r['ci'][0]:.3f},{r['ci'][1]:.3f}]  at-bound {r['at_bound_rate']:.3f}  "
            f"residual {r['residual']:.2e}  obs rmse {r['obs_rmse_rel']:.3f}  ({r['seconds'] / 60:.1f} min)  [{_per_cond_str(r)}]")
        return r

    log(f"tune on {len(idx)} val fields x {len(TUNE_COND)} conditions, {a.n_samples} samples, DDIM {a.steps}, mode {a.mode}")
    log("stage 1: A0, observation weight zeta")
    s1 = {z: run(f"A0_zeta{z:g}", P.arm_config("A0", z, 0.0, base)) for z in flist(a.zetas, (0.03, 0.1, 0.3, 1.0))}
    zeta = min(s1, key=lambda z: s1[z]["score"])
    log(f"  -> zeta* = {zeta:g}")
    log("stage 2: A1, physics weight lam (zeta fixed)")
    s2 = {l: run(f"A1_zeta{zeta:g}_lam{l:g}", P.arm_config("A1", zeta, l, base)) for l in flist(a.lams, (0.01, 0.03, 0.1, 0.3, 1.0))}
    ok_l = [l for l in s2 if s2[l]["at_bound_rate"] <= s1[zeta]["at_bound_rate"] + 1e-12] or list(s2)
    lam = min(ok_l, key=lambda l: s2[l]["score"])
    log(f"  -> lam* = {lam:g}   (A0 at zeta*: {s1[zeta]['score']:.4f}; A1 at lam*: {s2[lam]['score']:.4f})")
    s3 = {}
    if a.with_a2:
        log("report only: A2 at the same weights")
        s3 = {l: run(f"A2_zeta{zeta:g}_lam{l:g}", P.arm_config("A2", zeta, l, base)) for l in s2}
    for grid, nm, best in ((s1, "zeta", zeta), (s2, "lam", lam)):
        if len(grid) > 1 and best in (min(grid), max(grid)):
            log(f"  NOTE: best {nm} = {best:g} is at the edge of its grid; extend the grid (val only) before evaluating on test.")
    out = dict(dataset_id=dataset_identity(d), split="val", ckpt=a.ckpt, ckpt_step=int(ck["step"]), ckpt_val_loss=float(ck["val_loss"]),
               fields=idx.tolist(), conditions=TUNE_COND, base=base, zeta=zeta, lam=lam,
               sweep_zeta={f"{k:g}": v for k, v in s1.items()}, sweep_lam={f"{k:g}": v for k, v in s2.items()},
               sweep_lam_A2={f"{k:g}": v for k, v in s3.items()})
    path = os.path.join(a.out_dir, "phase5_config.json"); json.dump(out, open(path, "w"), indent=1)
    log(f"frozen config -> {path}")


# ----------------------------------------------------------------------- eval (test)
def cmd_eval(a, d, model, diff, ck, device, log):
    import posterior as P
    from phase3_common import evaluate_method
    from inverse_task import dataset_identity
    cpath = os.path.join(a.out_dir, "phase5_config.json")
    if not os.path.exists(cpath): raise SystemExit(f"{cpath} missing: run `tune` (val split) first")
    cfg = json.load(open(cpath))
    if cfg["dataset_id"] != dataset_identity(d) or cfg["split"] != "val": raise SystemExit(f"{cpath} was not tuned on this dataset's val split")
    if cfg["ckpt_step"] != int(ck["step"]): raise SystemExit(f"{cpath} was tuned with checkpoint step {cfg['ckpt_step']}, loaded step {ck['step']}")
    max_fields = None if a.max_fields == 0 else a.max_fields
    conds = conds_arg(a)
    for split in a.splits.split(","):
        for arm in a.arms.split(","):
            method = f"ddpm_{arm}"; prefix = os.path.join(a.results, f"{method}_{split}")
            if os.path.exists(prefix + "_summary.json") and not a.force:
                log(f"[{method}] {split}: results exist, skipping (use --force to recompute)"); continue
            c = P.arm_config(arm, cfg["zeta"], cfg["lam"], {**cfg["base"], "batch": a.batch})   # batch size only affects speed
            log(f"== {method} on {split}: {c}; {len(conds)} conditions, first {max_fields} fields")
            diag = []
            evaluate_method(d, P.make_predict_fn(model, diff, ck, d, c, device, diag=diag, log=log), method, split, prefix,
                            conditions=conds, obs_seeds=flist(a.obs_seeds, (0,), int),
                            index_file=os.path.join(a.index_dir, f"eval_index_{split}_r0.001.npz"), uses="v", max_fields=max_fields, log=log)
            keys = [k for k in diag[0] if k != "idx"]
            np.savez_compressed(prefix + "_diag.npz", idx=np.array([r["idx"] for r in diag]), **{k: np.array([r[k] for r in diag], float) for k in keys})
            sm = json.load(open(prefix + "_summary.json")); sm["phase5_config"] = c; sm["phase5_config_file"] = cpath
            json.dump(sm, open(prefix + "_summary.json", "w"), indent=1)


# ----------------------------------------------------------------------- compare (paired)
def _rows(path, box):
    z = np.load(path, allow_pickle=False)
    ok = z["ok"].astype(bool)
    Fa = np.where(ok, z["F_hat"], np.mean(box["F"])); ka = np.where(ok, z["k_hat"], np.mean(box["k"]))
    err = np.hypot((Fa - z["F"]) / (box["F"][1] - box["F"][0]), (ka - z["k"]) / (box["k"][1] - box["k"][0]))
    keys = [(round(float(n), 6), round(float(f), 6), int(s), int(i)) for n, f, s, i in zip(z["noise_rel"], z["observed_frac"], z["obs_seed"], z["idx"])]
    return {k: (e, fp) for k, e, fp in zip(keys, err, z["fingerprint"])}


def _boot(diff, groups, stat, n_boot=2000, seed=0):
    ids, inv = np.unique(groups, return_inverse=True); members = [np.flatnonzero(inv == g) for g in range(len(ids))]
    rng = np.random.default_rng(seed); out = np.empty(n_boot)
    for b in range(n_boot):
        out[b] = stat(diff[np.concatenate([members[p] for p in rng.integers(0, len(ids), len(ids))])])
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def paired(ra, rb):
    """Rows present in both methods; asserts identical observations (fingerprints)."""
    common = sorted(set(ra) & set(rb))
    bad = [k for k in common if ra[k][1] != rb[k][1]]
    if bad: raise SystemExit(f"observation mismatch in {len(bad)} paired rows, e.g. {bad[0]}: results are not comparable")
    return common, np.array([ra[k][0] - rb[k][0] for k in common])


def a3_verdict(ci):
    """Amendment 3 rule (exploratory) for A1 - A3 (mean paired difference, cluster CI)."""
    if ci[1] < 0: return "physics direction specific: A1 beats an equal-norm random direction (A3)"
    if ci[0] > 0: return "random direction (A3) beats physics guidance (A1)"
    return "no evidence that the physics direction beats an equal-norm random direction (A3)"


def cmd_compare(a, d, log):
    box = d["config"]["box"]; report = {}
    pairs = [("ddpm_A1", "ddpm_A0"), ("ddpm_A1", "ddpm_A2"), ("ddpm_A2", "ddpm_A0"),
             ("ddpm_A1", "cnn_ens"), ("ddpm_A1", "cnn_pinn"), ("ddpm_A1", "pinn"), ("ddpm_A0", "cnn_ens"),
             ("ddpm_A1", "ddpm_A3"), ("ddpm_A3", "ddpm_A0")]                                  # last two: amendment 3
    for split in a.splits.split(","):
        rows = {}
        for m in sorted({x for p in pairs for x in p}):
            path = os.path.join(a.results, f"{m}_{split}_per_sample.npz")
            if os.path.exists(path): rows[m] = _rows(path, box)
        log(f"\n===== {split}: paired differences in failure-inclusive box error (negative = first method better) =====")
        log(f"{'comparison':24s} {'n':>6s} {'mean diff':>10s} {'95% CI (cluster)':>20s} {'median diff':>12s} {'95% CI':>20s}")
        rep = {}
        for A, B in pairs:
            if A not in rows or B not in rows: continue
            keys, dd = paired(rows[A], rows[B])
            if not len(keys): continue
            g = np.array([k[3] for k in keys])
            r = dict(n=len(keys), mean=float(dd.mean()), ci_mean=_boot(dd, g, np.mean), median=float(np.median(dd)), ci_median=_boot(dd, g, np.median))
            per = {}
            for nz in sorted({k[0] for k in keys}):
                for fr in sorted({k[1] for k in keys}, reverse=True):
                    sel = np.array([k[0] == nz and k[1] == fr for k in keys])
                    if sel.any(): per[f"{nz:g}|{fr:g}"] = dict(mean=float(dd[sel].mean()), ci_mean=_boot(dd[sel], g[sel], np.mean, 500))
            r["per_condition"] = per; rep[f"{A} - {B}"] = r
            log(f"{A + ' - ' + B:24s} {r['n']:6d} {r['mean']:+10.4f} [{r['ci_mean'][0]:+8.4f},{r['ci_mean'][1]:+8.4f}] "
                f"{r['median']:+12.4f} [{r['ci_median'][0]:+8.4f},{r['ci_median'][1]:+8.4f}]")
        if "ddpm_A1 - ddpm_A0" in rep and "ddpm_A1 - ddpm_A2" in rep:
            h0, h2 = rep["ddpm_A1 - ddpm_A0"]["ci_mean"][1] < 0, rep["ddpm_A1 - ddpm_A2"]["ci_mean"][1] < 0
            verdict = ("physics guidance helps (A1 beats both A0 and A2)" if h0 and h2 else
                       "A1 beats A0 but not A2: gain attributable to extra regularisation, not physics" if h0 else
                       "no evidence that physics guidance improves parameter accuracy")
            log(f"verdict (protocol attribution rule, mean paired difference): {verdict}"); rep["verdict"] = verdict
        if "ddpm_A1 - ddpm_A3" in rep:
            v3 = a3_verdict(rep["ddpm_A1 - ddpm_A3"]["ci_mean"])
            log(f"amendment 3 (exploratory, added after the primary results; does not change the verdict above): {v3}")
            rep["verdict_A3"] = v3
        # per-arm diagnostics + calibration
        log(f"\n{'arm':8s} {'noise':>6s} {'frac':>5s} | {'boxErr':>7s} {'cov50F':>6s} {'cov90F':>6s} {'cov90k':>6s} {'crpsF':>6s} | "
            f"{'residual':>9s} {'obsRMSE':>8s} {'reconV':>7s} {'reconU':>7s} {'RAPS':>6s} {'rdFail':>6s} {'s/field':>7s}")
        diag_rep = {}
        for arm in ("A0", "A1", "A2", "A3"):
            sp, dp = (os.path.join(a.results, f"ddpm_{arm}_{split}_{x}") for x in ("summary.json", "diag.npz"))
            if not (os.path.exists(sp) and os.path.exists(dp)): continue
            S = json.load(open(sp))["summary"]; D = np.load(dp)
            for s in S:
                sel = (np.isclose(D["noise_rel"], s["noise_rel"])) & (np.isclose(D["observed_frac"], s["observed_frac"]))
                md = {k: float(np.nanmedian(D[k][sel])) for k in ("residual", "obs_rmse_rel", "recon_v_rel", "recon_u_rel", "raps_v", "readout_fail")}
                diag_rep[f"{arm}|{s['noise_rel']:g}|{s['observed_frac']:g}"] = dict(md, **{k: s.get(k) for k in ("med_box_err_all", "cov50_F", "cov90_F", "cov90_k", "crps_F", "width90_F", "seconds_per_field")})
                log(f"{arm:8s} {s['noise_rel']:6.3f} {s['observed_frac']:5.2f} | {s['med_box_err_all']:7.3f} {s.get('cov50_F', np.nan):6.2f} "
                    f"{s.get('cov90_F', np.nan):6.2f} {s.get('cov90_k', np.nan):6.2f} {s.get('crps_F', np.nan):6.3f} | {md['residual']:9.2e} "
                    f"{md['obs_rmse_rel']:8.4f} {md['recon_v_rel']:7.4f} {md['recon_u_rel']:7.4f} {md['raps_v']:6.3f} {md['readout_fail']:6.3f} "
                    f"{s['seconds_per_field']:7.2f}")
        rep["diagnostics"] = diag_rep; report[split] = rep
    path = os.path.join(a.results, "phase5_compare.json"); json.dump(report, open(path, "w"), indent=1); log(f"\nsaved {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["pilot", "tune", "eval", "compare"])
    p.add_argument("--dataset", required=True); p.add_argument("--ckpt", default="models/ddpm/best_ema.pt")
    p.add_argument("--out-dir", default="models"); p.add_argument("--results", default="results"); p.add_argument("--index-dir", default="audit_out")
    p.add_argument("--splits", default="test_interp,test_ood")
    p.add_argument("--arms", default="A0,A1,A2", help="comma list of A0, A1, A2 (pre-registered) and A3 (amendment 3)")
    p.add_argument("--steps", type=int, default=100); p.add_argument("--n-samples", type=int, default=16)
    p.add_argument("--spacing", choices=["uniform", "quad"], default="uniform", help="DDIM timestep spacing (from the Phase 4 sampler check)")
    p.add_argument("--eta", type=float, default=1.0, help="DDIM stochasticity (default = rule 0b choice: 1)")
    p.add_argument("--mode", choices=["net", "x0"], default="net", help="net: DPS gradients through the network (protocol); x0: ~3x cheaper")
    p.add_argument("--batch", type=int, default=64, help="samples per network call (lower it if the GPU runs out of memory)")
    p.add_argument("--tune-fields", type=int, default=32); p.add_argument("--zetas"); p.add_argument("--lams")
    p.add_argument("--with-a2", action="store_true", help="tune: also run A2 at every lam (report only)")
    p.add_argument("--pilot-fields", type=int, default=16); p.add_argument("--pilot-zeta", type=float, default=0.3)
    p.add_argument("--pilot-lam", type=float, default=0.1)
    p.add_argument("--conds", help="eval conditions: 'plan' (default, 8 pre-registered), 'all16', or 'nz:fr,nz:fr,...'")
    p.add_argument("--noise"); p.add_argument("--frac"); p.add_argument("--obs-seeds")
    p.add_argument("--max-fields", type=int, default=150, help="first N fields of each frozen index (0 = all)")
    p.add_argument("--force", action="store_true"); p.add_argument("--device")
    a = p.parse_args()

    from phase3_common import load
    from inverse_task import dataset_identity
    device = torch.device(a.device) if a.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False     # residual needs full fp32
    log = log_to(os.path.join(a.results, f"phase5-{a.cmd}.log"))
    d = load(a.dataset)
    log(f"== phase5 {a.cmd} | dataset {a.dataset} (id {dataset_identity(d)}) | device {device}")
    if a.cmd == "compare": return cmd_compare(a, d, log)
    import ddpm
    model, diff, ck = ddpm.load_model(a.ckpt, device)
    if ck["dataset_id"] != dataset_identity(d): raise SystemExit(f"{a.ckpt} was trained on a different dataset")
    for p_ in model.parameters(): p_.requires_grad_(False)
    log(f"prior {a.ckpt}: EMA step {ck['step']}, val loss {ck['val_loss']:.5f}")
    os.makedirs(a.out_dir, exist_ok=True)
    dict(pilot=cmd_pilot, tune=cmd_tune, eval=cmd_eval)[a.cmd](a, d, model, diff, ck, device, log)


if __name__ == "__main__":
    main()
