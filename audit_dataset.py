#!/usr/bin/env python3
"""Methodological audit of a gs_dataset.npz (v1.1) and of Phase-2 evaluation outputs.

    python audit_dataset.py --dataset gs_output/gs_dataset.npz --out audit_report.json \
        [--per-sample phase2_test_interp_per_sample.npz ...] [--index-file eval_index_test_interp_r0.001.npz]

Sections
  1 dataset validity      counts, stationarity recomputed with the generator's own Euler step, duplicates
  2 split integrity       disjoint sample IDs/seeds/fields, parameter coverage, cross-split near-duplicates
  3 identifiability       per-parameter errors/bias vs box-centre, by parameter range and morphology,
                          descriptor-ambiguity proxy (fields that look alike but have distant (F,k))
  4 fair evaluation       shared observations across methods, v-only vs u,v grouping, frozen index consistency
Nothing here tunes anything; test-split numbers are reported, never used for selection.
"""
import argparse, hashlib, json, os, sys
import numpy as np
from gray_scott import (load_dataset, _euler, stationarity_residual, LABELS, PATTERN_IDS, SPLIT_NAMES, REASONS, _kgrid)

D4 = [lambda a: a, lambda a: np.rot90(a, 1), lambda a: np.rot90(a, 2), lambda a: np.rot90(a, 3),
      lambda a: a.T, lambda a: np.rot90(a.T, 1), lambda a: np.rot90(a.T, 2), lambda a: np.rot90(a.T, 3)]


# ------------------------------------------------------------------ helpers
def radial_spectrum(v):
    """Shift- and (approximately) rotation-invariant descriptor: normalised radially averaged power spectrum."""
    N = v.shape[-1]; K, _ = _kgrid(N); kb = np.rint(K).astype(int).ravel(); nb = N // 2 + 1
    out = []
    for x in v:
        P = np.abs(np.fft.fft2(x - x.mean())) ** 2
        r = np.bincount(kb, P.ravel(), minlength=nb)[:nb] / np.maximum(np.bincount(kb, minlength=nb)[:nb], 1)
        r[0] = 0; out.append(r / (np.linalg.norm(r) + 1e-30))
    return np.array(out)


def max_xcorr(a, b):
    """Max normalised circular cross-correlation over all shifts and the 8 symmetries of the square (periodic grid)."""
    a = a - a.mean(); na = np.linalg.norm(a)
    best = -1.0; Fa = np.fft.fft2(a)
    for T in D4:
        bb = T(b); bb = bb - bb.mean(); nb = np.linalg.norm(bb)
        if na < 1e-12 or nb < 1e-12: continue
        c = np.fft.ifft2(Fa * np.conj(np.fft.fft2(bb))).real.max() / (na * nb)
        best = max(best, float(c))
    return best


def near_duplicate_pairs(v, k_cand=8, full_limit=1500):
    """Max symmetry-aware correlation of every field with its best match. Exhaustive for n <= full_limit,
    otherwise candidates = k_cand nearest neighbours in radial-spectrum space (shift/rotation invariant)."""
    n = len(v); desc = radial_spectrum(v)
    if n <= full_limit:
        cand = [np.arange(i + 1, n) for i in range(n)]; mode = "exhaustive"
    else:
        cand = list(knn_cosine(desc, k_cand)); mode = f"prefiltered ({k_cand} nearest in radial-spectrum space)"
    best = np.full(n, -1.0); partner = np.full(n, -1)
    for i in range(n):
        for j in cand[i]:
            c = max_xcorr(v[i], v[j])
            if c > best[i]: best[i], partner[i] = c, j
            if c > best[j]: best[j], partner[j] = c, i
    return best, partner, mode


def pct(a, q): return float(np.percentile(a, q)) if len(a) else float("nan")


def knn_cosine(desc, k, chunk=1024):
    """k nearest neighbours (excluding self) of unit-norm rows by Euclidean distance, in chunks (O(chunk*n) memory)."""
    n = len(desc); out = np.empty((n, k), np.int64)
    for s0 in range(0, n, chunk):
        dd = 2 - 2 * desc[s0:s0 + chunk] @ desc.T
        dd[np.arange(len(dd)), np.arange(s0, s0 + len(dd))] = np.inf
        part = np.argpartition(dd, k, axis=1)[:, :k]
        order = np.take_along_axis(dd, part, 1).argsort(1)
        out[s0:s0 + len(dd)] = np.take_along_axis(part, order, 1)
    return out


def param_points(d, idx, box):
    return np.stack([(d["F"][idx] - box["F"][0]) / (box["F"][1] - box["F"][0]), (d["k"][idx] - box["k"][0]) / (box["k"][1] - box["k"][0])], 1)


def residuals_chunked(d, chunk=512):
    """Stationarity residual (recomputed from stored fields) and the generator's one-step update norm, in chunks."""
    n = len(d["F"]); res_re = np.empty(n); res_step = np.empty(n)
    for s0 in range(0, n, chunk):
        sl = slice(s0, s0 + chunk)
        u64, v64 = d["u"][sl].astype(np.float64), d["v"][sl].astype(np.float64)
        res_re[sl] = stationarity_residual(u64, v64, d["F"][sl], d["k"][sl])
        u1, v1 = _euler(u64, v64, d["F"][sl][:, None, None], d["k"][sl][:, None, None], 1, 0.16, 0.08, 1.0, 1.0)
        uvv = u64 * v64 * v64
        res_step[sl] = np.sqrt(np.mean((u1 - u64) ** 2 + (v1 - v64) ** 2, (1, 2)) / 2) / np.sqrt(np.mean(uvv ** 2, (1, 2)))
    return res_re, res_step


# ------------------------------------------------------------------ 1. dataset validity
def section_dataset(d):
    S = d["summary"]; cfg = d["config"]; thr = cfg["qc"]["max_residual"]; n = len(d["F"])
    res_stored = d["q_residual"].astype(np.float64)
    res_re, res_step = residuals_chunked(d)          # res_step: independent check with the generator's own Euler step
    pattern = np.isin(d["label"], PATTERN_IDS)
    stationary_pattern = pattern & (res_re < thr)
    vhash = [hashlib.sha1(x.tobytes()).hexdigest() for x in d["v"]]
    triples = list(zip(np.round(d["F"], 15), np.round(d["k"], 15), d["seed"]))
    best, partner, mode = near_duplicate_pairs(d["v"])
    from scipy.spatial import cKDTree
    P = param_points(d, np.arange(n), cfg["box"]); min_pdist = float(cKDTree(P).query(P, k=2)[0][:, 1].min())
    return dict(
        n_samples=n, n_target=S["n_target"], n_simulated_final_stage=S["n_simulated_final"], n_pilot_simulations=S["n_pilot_simulations"],
        rejected_by_reason=S["rejected_by_reason"],
        accepted_reason_codes={REASONS[i]: int((d["q_reason"] == i).sum()) for i in np.unique(d["q_reason"])},
        n_pattern_forming=int(pattern.sum()), n_stationary_pattern_forming=int(stationary_pattern.sum()),
        n_extinct_in_dataset=int((d["label"] == LABELS.index("extinct")).sum()), n_uniform_in_dataset=int((d["label"] == LABELS.index("uniform")).sum()),
        n_nonconverged_in_dataset=int((~d["q_converged"]).sum()),
        by_morphology={LABELS[i]: int((d["label"] == i).sum()) for i in range(len(LABELS)) if (d["label"] == i).any()},
        residual_threshold=thr,
        residual_recomputed=dict(median=pct(res_re, 50), max=float(res_re.max()), n_above_threshold=int((res_re >= thr).sum())),
        residual_stored_vs_recomputed_max_rel_diff=float(np.max(np.abs(res_stored - res_re) / np.maximum(res_re, 1e-30))),
        residual_vs_generator_step_max_rel_diff=float(np.max(np.abs(res_step - res_re) / np.maximum(res_re, 1e-30))),
        exact_duplicate_fields=n - len(set(vhash)), duplicate_seeds=n - len(set(d["seed"].tolist())),
        duplicate_F_k_seed=n - len(set(triples)),
        near_duplicates=dict(method=f"max normalised circular cross-correlation over shifts + 8 square symmetries, {mode}",
                             best_match_corr_median=pct(best, 50), best_match_corr_max=float(best.max()),
                             n_fields_with_match_ge_0_99=int((best >= 0.99).sum()), n_fields_with_match_ge_0_95=int((best >= 0.95).sum())),
        min_parameter_distance_box_units=min_pdist,
    ), dict(best=best, partner=partner, res=res_re)


# ------------------------------------------------------------------ 2. split integrity
def section_splits(d, nd):
    sp = d["split"]; cfg = d["config"]; wF, wk = np.diff(cfg["box"]["F"])[0], np.diff(cfg["box"]["k"])[0]
    ids = np.arange(len(sp)); out = dict(counts={**{SPLIT_NAMES[i]: int((sp == i).sum()) for i in range(4)}, "buffer(-1)": int((sp == -1).sum())})
    groups = {name: ids[sp == i] for i, name in enumerate(SPLIT_NAMES)}
    inter = {f"{a}&{b}": int(len(np.intersect1d(groups[a], groups[b]))) for ai, a in enumerate(SPLIT_NAMES) for b in SPLIT_NAMES[ai + 1:]}
    out["sample_id_overlap"] = inter
    seeds = {name: set(d["seed"][g].tolist()) for name, g in groups.items()}
    out["seed_overlap"] = {f"{a}&{b}": len(seeds[a] & seeds[b]) for ai, a in enumerate(SPLIT_NAMES) for b in SPLIT_NAMES[ai + 1:]}
    h = np.array([hashlib.sha1(x.tobytes()).hexdigest() for x in d["v"]])
    hs = {name: set(h[g]) for name, g in groups.items()}
    out["identical_field_overlap"] = {f"{a}&{b}": len(hs[a] & hs[b]) for ai, a in enumerate(SPLIT_NAMES) for b in SPLIT_NAMES[ai + 1:]}
    best, partner = nd["best"], nd["partner"]
    cross = [(int(i), int(partner[i]), float(best[i])) for i in ids if partner[i] >= 0 and sp[i] != sp[partner[i]] and sp[i] >= 0 and sp[partner[i]] >= 0]
    out["cross_split_best_match_corr"] = dict(n_pairs_ge_0_99=sum(c >= 0.99 for _, _, c in cross), n_pairs_ge_0_95=sum(c >= 0.95 for _, _, c in cross),
                                              max=max([c for _, _, c in cross], default=float("nan")))
    cov = {}
    from scipy.spatial import cKDTree
    tree = cKDTree(param_points(d, groups["train"], cfg["box"]))
    for name, g in groups.items():
        if not len(g): cov[name] = None; continue
        dist = tree.query(param_points(d, g, cfg["box"]), k=2 if name == "train" else 1)[0]
        nn = dist[:, 1] if name == "train" else dist                  # train: exclude the point itself
        cov[name] = dict(F=[float(d["F"][g].min()), float(d["F"][g].max())], k=[float(d["k"][g].min()), float(d["k"][g].max())],
                         nearest_train_param_dist_median=pct(nn, 50), nearest_train_param_dist_max=float(nn.max()),
                         morphology={LABELS[m]: int((d["label"][g] == m).sum()) for m in PATTERN_IDS if (d["label"][g] == m).any()})
    out["coverage"] = cov
    out["noisy_realisations"] = ("observe() seeds each realisation with SeedSequence([obs_seed, global sample index]); a realisation "
                                 "therefore belongs to exactly one sample and inherits that sample's split. Checked below on per-sample outputs.")
    return out


# ------------------------------------------------------------------ 3. identifiability
def section_identifiability(d, per_files, box):
    wF, wk = np.diff(box["F"])[0], np.diff(box["k"])[0]; Fc, kc = np.mean(box["F"]), np.mean(box["k"])
    rep = {}
    # 3a descriptor-ambiguity proxy (v-only, model-free): do near-identical-looking fields have distant parameters?
    pat = np.flatnonzero(np.isin(d["label"], PATTERN_IDS)); desc = radial_spectrum(d["v"][pat])
    nn = knn_cosine(desc, 5)
    spread = np.array([np.max(np.hypot((d["F"][pat][nn[i]] - d["F"][pat][i]) / wF, (d["k"][pat][nn[i]] - d["k"][pat][i]) / wk)) for i in range(len(pat))])
    rep["descriptor_ambiguity"] = dict(
        note="For each field: max (F,k) distance (box units) among its 5 nearest neighbours in radial-spectrum space. Large = similar-looking spectra, distant parameters.",
        median=pct(spread, 50), p90=pct(spread, 90), frac_gt_0_25=float(np.mean(spread > 0.25)),
        by_morphology={LABELS[m]: dict(n=int((d["label"][pat] == m).sum()), median=pct(spread[d["label"][pat] == m], 50))
                       for m in PATTERN_IDS if (d["label"][pat] == m).any()})
    # 3b LS errors per parameter, by range and morphology (from per-sample outputs)
    for path in per_files:
        z = np.load(path); key = os.path.basename(path); rows = {}
        for m in sorted(set(z["method"].tolist())):
            for nz in sorted(set(z["noise_rel"].tolist())):
                for fr in sorted(set(z["observed_frac"].tolist())):
                    s = (z["method"] == m) & (z["noise_rel"] == nz) & (z["observed_frac"] == fr)
                    ok = z["ok"][s]; F, k = z["F"][s], z["k"][s]
                    Fh = np.where(ok, z["F_hat"][s], Fc); kh = np.where(ok, z["k_hat"][s], kc)
                    eF, ek = (Fh - F) / wF, (kh - k) / wk
                    lab = d["label"][z["idx"][s]]
                    tF = np.digitize(F, np.quantile(d["F"], [1 / 3, 2 / 3])); tk = np.digitize(k, np.quantile(d["k"], [1 / 3, 2 / 3]))
                    rows[f"{m}|noise={nz:g}|frac={fr:g}"] = dict(
                        n_evals=int(s.sum()), n_fields=int(len(np.unique(z["idx"][s]))), fail_rate=float(1 - ok.mean()),
                        med_abs_err_F=pct(np.abs(eF), 50), med_abs_err_k=pct(np.abs(ek), 50),
                        bias_F=float(np.mean(eF)), bias_k=float(np.mean(ek)),
                        box_centre_med_abs_err_F=pct(np.abs((Fc - F) / wF), 50), box_centre_med_abs_err_k=pct(np.abs((kc - k) / wk), 50),
                        by_F_tercile=[pct(np.abs(eF[tF == t]), 50) for t in range(3)], by_k_tercile=[pct(np.abs(ek[tk == t]), 50) for t in range(3)],
                        by_morphology={LABELS[q]: dict(n=int((lab == q).sum()), med_abs_err_F=pct(np.abs(eF[lab == q]), 50), med_abs_err_k=pct(np.abs(ek[lab == q]), 50))
                                       for q in PATTERN_IDS if (lab == q).any()})
        rep[key] = rows
    return rep


# ------------------------------------------------------------------ 4. fair evaluation
def _uses(method):
    """Input group of a method: LS registry first, then the naming rule for learned methods (*_uv = u observed)."""
    import inverse_task
    return inverse_task.USES.get(method) or ("u,v" if method.endswith("_uv") else "v")


def section_fairness(d, per_files, index_file):
    out = {}
    if index_file:
        z = np.load(index_file); info = json.loads(str(z["info"]))
        from inverse_task import dataset_identity
        out["index"] = dict(file=index_file, info=info, matches_dataset=info.get("dataset_id") == dataset_identity(d),
                            all_in_split=bool(np.isin(z["idx"], np.flatnonzero(d["split"] == SPLIT_NAMES.index(info["split"]))).all()))
    allfp = {}                                                        # cross-file: same (cond, seed, field) -> same observation
    for path in per_files:
        z = np.load(path)
        for c, f in zip(zip(z["noise_rel"], z["observed_frac"], z["obs_seed"], z["idx"]), z["fingerprint"]):
            allfp.setdefault(tuple(float(x) for x in c), set()).add(str(f))
    shared = {c: f for c, f in allfp.items()}
    out["across_files"] = dict(n_files=len(per_files), n_condition_field_cells=len(shared),
                               n_cells_with_differing_observations=int(sum(len(f) > 1 for f in shared.values())))
    for path in per_files:
        z = np.load(path); key = os.path.basename(path)
        cond = list(zip(z["noise_rel"], z["observed_frac"], z["obs_seed"], z["idx"]))
        fp = {}
        for c, m, f in zip(cond, z["method"], z["fingerprint"]): fp.setdefault(c, {})[m] = f
        mismatched = sum(len(set(v.values())) > 1 for v in fp.values())
        idx_sets = {m: set(z["idx"][z["method"] == m].tolist()) for m in set(z["method"].tolist())}
        out[key] = dict(n_conditions_x_fields=len(fp), n_with_differing_observations_across_methods=mismatched,
                        same_fields_for_all_methods=len({frozenset(s) for s in idx_sets.values()}) == 1,
                        test_ids_in_train_split=int(np.isin(np.array(sorted(set(z["idx"].tolist()))), np.flatnonzero(d["split"] == 0)).sum()),
                        methods_by_input={"v-only": sorted(m for m in idx_sets if _uses(m) == "v"), "u,v": sorted(m for m in idx_sets if _uses(m) == "u,v")})
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument("--dataset", required=True); p.add_argument("--out", default="audit_report.json")
    p.add_argument("--per-sample", nargs="*", default=[]); p.add_argument("--index-file")
    a = p.parse_args()
    d = load_dataset(a.dataset)
    rep = {"dataset": a.dataset, "version": str(d.get("version"))}
    rep["1_dataset_validity"], nd = section_dataset(d)
    rep["2_split_integrity"] = section_splits(d, nd)
    rep["3_identifiability"] = section_identifiability(d, a.per_sample, d["config"]["box"])
    rep["4_fair_evaluation"] = section_fairness(d, a.per_sample, a.index_file)
    json.dump(rep, open(a.out, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps({k: v for k, v in rep.items() if k != "3_identifiability"}, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("\n[3] descriptor ambiguity:", json.dumps(rep["3_identifiability"]["descriptor_ambiguity"], indent=1))
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
