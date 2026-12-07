#!/usr/bin/env python3
"""Revision checks for the paper (no test-time tuning; nothing here changes a reported result).

    python phase7_checks.py --dataset gs_output_v12/gs_dataset.npz            # all three checks (CPU is fine, ~2 min)

1. calib16   Fair calibration comparison. The DDPM's intervals are quantiles of 16 posterior samples; the CNN ensemble's
             were quantiles of 200 samples. Even a perfect posterior covers less than nominal with 16 samples (np.quantile,
             linear interpolation: about 0.81 for the 90% interval and 0.44 for the 50% interval). Here the frozen CNN
             ensemble is re-scored on the same paired rows (first 150 fields, obs seed 0, 8 conditions) with intervals from
             16 independent mixture samples, averaged over 20 independent draws. The 200-sample coverage is recomputed alongside as a
             check against tables.md. The 16-sample ceiling is computed by simulation.
2. uerr      Reconstruction of the never-observed species u: paired differences in relative u error (A1 - A0, A3 - A0,
             A1 - A3) from results/ddpm_{arm}_{split}_diag.npz, cluster bootstrap over fields, overall and per condition.
3. subset    Is the first-150-field prefix representative of the full frozen test index? Pattern-type shares and (F, k)
             quartiles, prefix vs full index.

Outputs: results/phase7_checks.json and results/phase7-checks.log
"""
import argparse, glob, json, os
import numpy as np

COND_ORDER = ((0.01, 1.0), (0.01, 0.5), (0.01, 0.1), (0.01, 0.03), (0.03, 1.0), (0.03, 0.1), (0.1, 1.0), (0.1, 0.1))
SPLITS = ("test_interp", "test_ood")
N_FIELDS = 150
S_DDPM = 16
QLO = dict(cov90=(0.05, 0.95), cov50=(0.25, 0.75))


def log_to(path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    f = open(path, "a", encoding="utf-8")
    def log(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); f.write(s + "\n"); f.flush()
    return log


def cluster_ci(x, groups, stat=np.mean, n_boot=2000, seed=0):
    ids, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(ids))]
    rng = np.random.default_rng(seed); out = np.empty(n_boot)
    for b in range(n_boot):
        out[b] = stat(x[np.concatenate([members[p] for p in rng.integers(0, len(ids), len(ids))])])
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


# ----------------------------------------------------------------------------------- 1. calibration with 16 samples
def finite_sample_ceiling(n=S_DDPM, n_sim=400_000, seed=0):
    """Expected coverage of np.quantile intervals from n exchangeable draws, for a new draw from the same continuous
    distribution (= a perfectly calibrated posterior). Distribution-free, so a standard normal is enough."""
    r = np.random.default_rng(seed); s = r.standard_normal((n_sim, n)); y = r.standard_normal(n_sim)
    out = {}
    for name, (lo, hi) in QLO.items():
        q = np.quantile(s, [lo, hi], axis=1); out[name] = float(((y >= q[0]) & (y <= q[1])).mean())
    return out


def mixture_samples(mu, var, n, rng):
    """n independent samples per row from the equal-weight Gaussian mixture of M members (member drawn at random for
    each sample, like 16 independent DDPM draws). mu, var: (M, rows, 2) in unit-box coordinates. Returns (rows, n, 2)."""
    M, R, _ = mu.shape
    mem = rng.integers(0, M, (R, n)); rows = np.arange(R)[:, None]
    eps = rng.standard_normal((R, n, 2))
    return mu[mem, rows] + np.sqrt(var[mem, rows]) * eps


def coverage(samples, truth):
    """samples (rows, n, 2), truth (rows, 2) -> dict of per-row booleans for F (col 0) and k (col 1)."""
    out = {}
    for name, (lo, hi) in QLO.items():
        q = np.quantile(samples, [lo, hi], axis=1)                       # (2, rows, 2)
        inside = (truth >= q[0]) & (truth <= q[1])
        out[f"{name}_F"], out[f"{name}_k"] = inside[:, 0], inside[:, 1]
    return out


def calib_rows(mu, var, truth, n, repeats, seed):
    """Mean per-row coverage over `repeats` independent n-sample draws."""
    rng = np.random.default_rng(seed); acc = None
    for _ in range(repeats):
        c = coverage(mixture_samples(mu, var, n, rng), truth)
        acc = {k: v.astype(float) for k, v in c.items()} if acc is None else {k: acc[k] + v for k, v in c.items()}
    return {k: v / repeats for k, v in acc.items()}


def cmd_calib16(d, a, log, predict_unit=None):
    from phase3_common import params_to_unit
    from inverse_task import observe, model_input, load_or_build_index
    if predict_unit is None:
        import torch, cnn as C
        device = torch.device(a.device) if a.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        models = C.load_ensemble(sorted(glob.glob(os.path.join(a.out_dir, "cnn_m*.pt"))), d, device)
        if not models: raise SystemExit("no CNN checkpoints in --out-dir")
        predict_unit = lambda X: C.predict_unit(models, X, device)
    box = d["config"]["box"]; ceil = finite_sample_ceiling()
    log(f"16-sample ceiling for a perfectly calibrated posterior: cov90 {ceil['cov90']:.3f}, cov50 {ceil['cov50']:.3f}")
    rep = dict(ceiling_16=ceil, n_samples_ddpm=S_DDPM)
    for split in SPLITS:
        idx, _, _, _ = load_or_build_index(d, split, 1e-3, os.path.join(a.index_dir, f"eval_index_{split}_r0.001.npz"))
        idx = idx[:N_FIELDS]
        u, v = d["u"][idx].astype(np.float64), d["v"][idx].astype(np.float64)
        truth = params_to_unit(d["F"][idx], d["k"][idx], box)
        per16, per200, conds = [], [], []
        for c, (nz, fr) in enumerate(COND_ORDER):
            _, yv, M = observe(u, v, idx, nz, fr, "random", obs_seed=0)
            mu, var = predict_unit(model_input(yv, M, d["v_lo"], d["v_hi"]))
            mu, var = np.asarray(mu, float), np.asarray(var, float)
            per16.append(calib_rows(mu, var, truth, S_DDPM, a.repeats, seed=1000 + c))
            per200.append(calib_rows(mu, var, truth, 200, 1, seed=2000 + c))
            conds.append((nz, fr))
        out = {}
        for tag, per in (("cnn_16", per16), ("cnn_200", per200)):
            allc = {k: float(np.mean(np.concatenate([p[k] for p in per]))) for k in per[0]}
            byc = {f"{nz:g}|{fr:g}": {k: float(p[k].mean()) for k in p} for (nz, fr), p in zip(conds, per)}
            out[tag] = dict(all=allc, per_condition=byc)
        rep[split] = out
        log(f"\n[{split}] CNN ensemble coverage on the paired rows ({len(idx)} fields x 8 conditions, obs seed 0)")
        log(f"  {'':10s} {'cov50 F':>8s} {'cov90 F':>8s} {'cov90 k':>8s}")
        for tag in ("cnn_200", "cnn_16"):
            x = out[tag]["all"]; log(f"  {tag:10s} {x['cov50_F']:8.3f} {x['cov90_F']:8.3f} {x['cov90_k']:8.3f}")
        log("  per condition, cov90 F / k with 16 samples:")
        for key, x in out["cnn_16"]["per_condition"].items():
            log(f"    {key:10s} {x['cov90_F']:.3f} / {x['cov90_k']:.3f}")
    return rep


# ----------------------------------------------------------------------------------- 2. hidden-species reconstruction
def load_diag(path):
    z = np.load(path)
    key = [f"{n:g}|{f:g}|{s}|{i}" for n, f, s, i in zip(z["noise_rel"], z["observed_frac"], z["obs_seed"], z["idx"])]
    return dict(zip(key, zip(z["recon_u_rel"].astype(float), z["recon_v_rel"].astype(float), z["idx"].astype(int),
                             z["noise_rel"].astype(float), z["observed_frac"].astype(float))))


def cmd_uerr(d, a, log):
    rep = {}
    for split in SPLITS:
        arms = {arm: load_diag(p) for arm in ("A0", "A1", "A3")
                if os.path.exists(p := os.path.join(a.results, f"ddpm_{arm}_{split}_diag.npz"))}
        if "A0" not in arms or "A1" not in arms: log(f"[{split}] A0/A1 diag files missing; skipped"); continue
        common = sorted(set.intersection(*[set(x) for x in arms.values()]))
        log(f"\n[{split}] relative reconstruction error of u (never observed) and v; {len(common)} paired rows")
        R = {}
        for arm, D in arms.items():
            R[arm] = np.array([D[k] for k in common], float)                      # columns: u, v, idx, noise, frac
        g = R["A0"][:, 2]; nz, fr = R["A0"][:, 3], R["A0"][:, 4]
        out = dict(n_rows=len(common), median_u={arm: float(np.median(R[arm][:, 0])) for arm in R},
                   median_v={arm: float(np.median(R[arm][:, 1])) for arm in R})
        log("  median relative u error: " + ", ".join(f"{arm} {out['median_u'][arm]:.4f}" for arm in R))
        for pa, pb in (("A1", "A0"), ("A3", "A0"), ("A1", "A3")):
            if pa not in R or pb not in R: continue
            for col, name in ((0, "u"), (1, "v")):
                dd = R[pa][:, col] - R[pb][:, col]
                ci = cluster_ci(dd, g); cim = cluster_ci(dd, g, stat=np.median)
                per = {}
                for n_, f_ in COND_ORDER:
                    s = np.isclose(nz, n_) & np.isclose(fr, f_)
                    if s.any(): per[f"{n_:g}|{f_:g}"] = dict(mean=float(dd[s].mean()), ci=cluster_ci(dd[s], g[s]), share_better=float((dd[s] < 0).mean()))
                out[f"{pa} - {pb} ({name})"] = dict(mean=float(dd.mean()), ci=ci, median=float(np.median(dd)), ci_median=cim,
                                                   share_better=float((dd < 0).mean()), per_condition=per)
                log(f"  {pa} - {pb} ({name}): mean {dd.mean():+.5f} [{ci[0]:+.5f}, {ci[1]:+.5f}]  median {np.median(dd):+.5f}"
                    f"  ({100 * (dd < 0).mean():.0f}% of rows better)")
        log("  A1 - A0 (u) per condition: " + "; ".join(f"{k} {v['mean']:+.4f}" for k, v in out["A1 - A0 (u)"]["per_condition"].items()))
        rep[split] = out
    return rep


# ----------------------------------------------------------------------------------- 3. is the 150-field prefix representative?
def cmd_subset(d, a, log):
    from inverse_task import load_or_build_index
    from gray_scott import LABELS
    box = d["config"]["box"]; rep = {}
    for split in SPLITS:
        idx, _, _, _ = load_or_build_index(d, split, 1e-3, os.path.join(a.index_dir, f"eval_index_{split}_r0.001.npz"))
        sub = idx[:N_FIELDS]
        lab = np.asarray(d["label"]); F, k = np.asarray(d["F"]), np.asarray(d["k"])
        share = lambda ii: {LABELS[m]: float((lab[ii] == m).mean()) for m in np.unique(lab[idx])}
        q = lambda x: [float(v) for v in np.percentile(x, [25, 50, 75])]
        out = dict(n_full=int(len(idx)), n_prefix=int(len(sub)), share_full=share(idx), share_prefix=share(sub),
                   F_quartiles_full=q(F[idx]), F_quartiles_prefix=q(F[sub]), k_quartiles_full=q(k[idx]), k_quartiles_prefix=q(k[sub]))
        log(f"\n[{split}] first {len(sub)} of {len(idx)} frozen-index fields (index order = dataset order, shuffled at generation)")
        log(f"  {'pattern type':12s} {'full':>6s} {'prefix':>7s}")
        for m in out["share_full"]: log(f"  {m:12s} {out['share_full'][m]:6.1%} {out['share_prefix'][m]:7.1%}")
        log(f"  F quartiles full {out['F_quartiles_full']}  prefix {out['F_quartiles_prefix']}")
        log(f"  k quartiles full {out['k_quartiles_full']}  prefix {out['k_quartiles_prefix']}")
        rep[split] = out
    return rep


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True); p.add_argument("--results", default="results")
    p.add_argument("--out-dir", default="models"); p.add_argument("--index-dir", default="audit_out")
    p.add_argument("--checks", default="calib16,uerr,subset"); p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--device")
    a = p.parse_args()
    from phase3_common import load
    log = log_to(os.path.join(a.results, "phase7-checks.log"))
    d = load(a.dataset); rep = {}
    for c in a.checks.split(","):
        log(f"\n===== {c} =====")
        rep[c] = dict(calib16=cmd_calib16, uerr=cmd_uerr, subset=cmd_subset)[c](d, a, log)
    path = os.path.join(a.results, "phase7_checks.json"); json.dump(rep, open(path, "w"), indent=1); log(f"\nsaved {path}")


if __name__ == "__main__":
    main()
