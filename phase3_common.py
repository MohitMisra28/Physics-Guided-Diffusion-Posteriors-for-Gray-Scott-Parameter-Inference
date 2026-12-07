"""Phase 3 shared plumbing: identical evaluation protocol for learned methods and the Phase-2 LS baselines.

Every learned method is evaluated through `evaluate_method`, which
  * loads the frozen test index with the same validation as inverse_task (dataset hash, split, residual threshold),
  * draws each observation with inverse_task.observe(u, v, idx, noise_rel, frac, mask, obs_seed) -> byte-identical
    to what the LS baselines saw (checked by fingerprint in audit_dataset.py),
  * writes per-sample rows and a summary in the SAME format as inverse_task.py (same summarize / calibration code).
Training/tuning use only the train/val splits; test seeds are 0,1,2, val seeds >= 500, training seeds >= 10**6.
"""
import json, os, time
import numpy as np
import inverse_task as it
from inverse_task import observe, model_input, fingerprint, summarize, calibration, load_or_build_index, QUANTILES, BOX
from gray_scott import load_dataset, split_indices, PATTERN_IDS

TEST_SEEDS = (0, 1, 2)
VAL_SEED = 500
TRAIN_SEED_BASE = 10 ** 6
FULL_NOISE = (0.0, 0.001, 0.003, 0.01, 0.03, 0.1)
FULL_FRAC = (1.0, 0.9, 0.7, 0.5, 0.3, 0.1, 0.03)


def load(path):
    d = load_dataset(path)
    d["v_lo"], d["v_hi"] = d["norm"]["v_min"], d["norm"]["v_max"]
    return d


def stationary_split(d, split, max_residual=1e-3):
    """Pattern-forming, stationary samples of a split (same rule as the frozen evaluation index)."""
    idx = split_indices(d, split)
    res = np.array([it.steady_residual(d["u"][i].astype(np.float64), d["v"][i].astype(np.float64), d["F"][i], d["k"][i]) for i in idx])
    return idx[np.isin(d["label"][idx], PATTERN_IDS) & (res < max_residual)]


def params_to_unit(F, k, box=BOX):
    return np.stack([(F - box["F"][0]) / (box["F"][1] - box["F"][0]), (k - box["k"][0]) / (box["k"][1] - box["k"][0])], -1)


def unit_to_params(y, box=BOX):
    return y[..., 0] * (box["F"][1] - box["F"][0]) + box["F"][0], y[..., 1] * (box["k"][1] - box["k"][0]) + box["k"][0]


def sample_training_condition(rng, n):
    """Training observation distribution (amortised over the whole test grid, never tuned on test):
    noise_rel = 0 w.p. 0.15, else log-uniform [1e-3, 0.15]; coverage = 1 w.p. 0.2, else log-uniform [0.02, 1]."""
    nz = np.where(rng.random(n) < 0.15, 0.0, np.exp(rng.uniform(np.log(1e-3), np.log(0.15), n)))
    fr = np.where(rng.random(n) < 0.2, 1.0, np.exp(rng.uniform(np.log(0.02), np.log(1.0), n)))
    return nz, fr


def evaluate_method(d, predict_fn, method, split, out_prefix, noise_levels=FULL_NOISE, fracs=FULL_FRAC, obs_seeds=TEST_SEEDS,
                    mask_kind="random", max_residual=1e-3, index_file=None, uses="v", max_fields=None, conditions=None, log=print):
    """predict_fn(yu, yv, M, cond) -> dict(F_hat, k_hat, ok[, qF, qk, samples]) for a batch of observations.
    conditions: optional explicit list of (noise_rel, observed_frac); default = full noise_levels x fracs grid.
    yu is passed for u,v methods only (None for v-only methods, so a v-only method cannot see u by construction)."""
    box = d["config"]["box"]
    index_file = index_file or f"eval_index_{split}_r{max_residual:g}.npz"
    idx, res, info, how = load_or_build_index(d, split, max_residual, index_file)
    if max_fields: idx, res = idx[:max_fields], res[:max_fields]     # documented subset (fixed order of the frozen index)
    u, v, F, k = d["u"][idx].astype(np.float64), d["v"][idx].astype(np.float64), d["F"][idx], d["k"][idx]
    nq = len(QUANTILES); per = {key: [] for key in ("method", "noise_rel", "observed_frac", "obs_seed", "idx", "F", "k", "F_hat",
                                                    "k_hat", "ok", "why", "n_eq", "residual", "fingerprint", "qF", "qk", "crpsF", "crpsk")}
    summary = []
    log(f"[{method}] {how} frozen index {index_file}: {len(idx)} fields" + (f" (first {max_fields})" if max_fields else ""))
    log(it.fmt_header())
    conds = list(conditions) if conditions else [(nz, fr) for nz in noise_levels for fr in fracs]   # explicit list, or the full grid
    for nz, fr in conds:
        pooled = []
        for s in obs_seeds:
            yu, yv, M = observe(u, v, idx, nz, fr, mask_kind, obs_seed=s)
            t0 = time.time()
            r = predict_fn(yu if uses == "u,v" else None, yv, M, dict(noise_rel=nz, observed_frac=fr, obs_seed=s, idx=idx))
            n = len(F)
            o = dict(F_hat=np.asarray(r["F_hat"], float), k_hat=np.asarray(r["k_hat"], float),
                     ok=np.asarray(r.get("ok", np.ones(n, bool)), bool), n_eq=np.zeros(n, int),
                     why=np.array([""] * n, object), fingerprint=np.array([fingerprint(yv[i]) for i in range(n)]),
                     obs_frac_real=float(M.mean()), seconds=time.time() - t0)
            if "samples" in r:                                       # (n, S, 2) posterior / ensemble samples
                smp = np.asarray(r["samples"], float)
                o["qF"] = np.quantile(smp[..., 0], QUANTILES, axis=1).T; o["qk"] = np.quantile(smp[..., 1], QUANTILES, axis=1).T
                o["crpsF"] = np.array([it._crps_samples(smp[i, :, 0], F[i]) for i in range(n)])
                o["crpsk"] = np.array([it._crps_samples(smp[i, :, 1], k[i]) for i in range(n)])
            pooled.append(o)
            for key, val in (("method", [method] * n), ("noise_rel", [nz] * n), ("observed_frac", [fr] * n), ("obs_seed", [s] * n),
                             ("idx", idx), ("F", F), ("k", k), ("F_hat", o["F_hat"]), ("k_hat", o["k_hat"]), ("ok", o["ok"]),
                             ("why", o["why"]), ("n_eq", o["n_eq"]), ("residual", res), ("fingerprint", o["fingerprint"]),
                             ("qF", o.get("qF", np.full((n, nq), np.nan))), ("qk", o.get("qk", np.full((n, nq), np.nan))),
                             ("crpsF", o.get("crpsF", np.full(n, np.nan))), ("crpsk", o.get("crpsk", np.full(n, np.nan)))):
                per[key].extend(list(val))
        keys = ["F_hat", "k_hat", "ok", "n_eq"] + (["qF", "qk", "crpsF", "crpsk"] if "qF" in pooled[0] else [])
        cat = {key: np.concatenate([o[key] for o in pooled]) for key in keys}
        cat["obs_frac_real"] = float(np.mean([o["obs_frac_real"] for o in pooled]))
        Ft, kt = np.tile(F, len(pooled)), np.tile(k, len(pooled))
        s_ = summarize(Ft, kt, cat, box, groups=np.tile(idx, len(pooled))); s_.update(calibration(Ft, kt, cat, box))
        s_.update(method=method, uses=uses, noise_rel=nz, observed_frac=fr, mask_kind=mask_kind, n_obs_seeds=len(pooled),
                  seconds_per_field=float(np.sum([o["seconds"] for o in pooled]) / (len(pooled) * len(F))))
        summary.append(s_)
        cal = f"   cov90 F {s_['cov90_F']:.2f} k {s_['cov90_k']:.2f}  crps F {s_['crps_F']:.3f} k {s_['crps_k']:.3f}" if s_.get("cal_n") else ""
        log(it.fmt_row(method, nz, fr, s_) + cal)
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    np.savez_compressed(out_prefix + "_per_sample.npz", **{key: np.array(val, dtype=str if key in ("method", "why", "fingerprint") else None)
                                                           for key, val in per.items()})
    json.dump(dict(protocol=info, index_file=index_file, method=method, uses=uses, max_fields=max_fields, summary=summary),
              open(out_prefix + "_summary.json", "w"), indent=1)
    log(f"saved {out_prefix}_summary.json and {out_prefix}_per_sample.npz")
    return summary
