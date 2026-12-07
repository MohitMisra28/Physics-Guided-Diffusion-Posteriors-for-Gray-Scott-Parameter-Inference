#!/usr/bin/env python3
"""Phase 6 analysis (no new sampling): paired calibration vs the CNN ensemble, and a per-morphology breakdown.

    python phase6_analysis.py --dataset gs_output_v12/gs_dataset.npz

Reads results/{method}_{split}_per_sample.npz for ddpm_A0, ddpm_A1, ddpm_A2, ddpm_A3, cnn_ens, pinn, cnn_pinn (missing files are
skipped). Every method is restricted to exactly the rows ddpm_A1 was evaluated on (150 fields x 8 conditions, obs seed 0),
and the observation fingerprints are checked, so all numbers are paired on identical observations.

Writes results/phase6_analysis.json and appends to results/phase6-analysis.log.

Definitions (same as inverse_task.py):
  box error   failure-inclusive: failed estimates are scored as the box centre; sqrt of squared box-normalised errors
  cov50/cov90 truth inside the [q25, q75] / [q05, q95] interval (rows with ok and finite quantiles)
  width90     median (q95 - q05) / box width
  crps        mean sample CRPS / box width
CIs: cluster bootstrap over fields (2000 resamples pooled, 500 per condition or per morphology).
"""
import argparse, json, os
import numpy as np

METHODS = ("ddpm_A1", "ddpm_A0", "ddpm_A2", "ddpm_A3", "cnn_ens", "pinn", "cnn_pinn")      # A3: amendment 3 (if present)
REF = "ddpm_A1"
CAL_PAIRS = (("ddpm_A1", "cnn_ens"), ("ddpm_A0", "cnn_ens"), ("ddpm_A1", "ddpm_A0"), ("ddpm_A1", "ddpm_A3"))
ERR_PAIRS = (("ddpm_A1", "ddpm_A0"), ("ddpm_A1", "ddpm_A3"), ("ddpm_A1", "cnn_ens"), ("ddpm_A1", "pinn"), ("ddpm_A1", "cnn_pinn"))
MIN_FIELDS = 10                       # fewer fields in a morphology group: reported, flagged as too few for inference


def log_to(path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    f = open(path, "a", encoding="utf-8")
    def log(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); f.write(s + "\n"); f.flush()
    return log


def row_key(n, f, s, i):
    return (round(float(n), 6), round(float(f), 6), int(s), int(i))


def load_method(path, box):
    """Per-row arrays of one method plus a key -> row-position map."""
    z = np.load(path, allow_pickle=False)
    wF, wk = box["F"][1] - box["F"][0], box["k"][1] - box["k"][0]
    ok = z["ok"].astype(bool)
    Fa = np.where(ok, z["F_hat"], np.mean(box["F"])); ka = np.where(ok, z["k_hat"], np.mean(box["k"]))
    out = dict(err=np.hypot((Fa - z["F"]) / wF, (ka - z["k"]) / wk), ok=ok, F=z["F"].astype(float), k=z["k"].astype(float),
               qF=z["qF"].astype(float), qk=z["qk"].astype(float), crpsF=z["crpsF"].astype(float) / wF,
               crpsk=z["crpsk"].astype(float) / wk, fp=z["fingerprint"].astype(str), idx=z["idx"].astype(int),
               noise=z["noise_rel"].astype(float), frac=z["observed_frac"].astype(float))
    keys = [row_key(n, f, s, i) for n, f, s, i in zip(z["noise_rel"], z["observed_frac"], z["obs_seed"], z["idx"])]
    if len(set(keys)) != len(keys): raise SystemExit(f"{path}: duplicate rows (same condition, seed and field)")
    out["pos"] = {k: j for j, k in enumerate(keys)}
    return out


def align(data, ref_keys, log):
    """Restrict every method to the reference rows; drop methods missing any row; check fingerprints."""
    aligned = {}
    for m, D in data.items():
        missing = [k for k in ref_keys if k not in D["pos"]]
        if missing:
            log(f"  {m}: {len(missing)} of {len(ref_keys)} reference rows missing (e.g. {missing[0]}) -> skipped"); continue
        sel = np.array([D["pos"][k] for k in ref_keys])
        A = {k: v[sel] for k, v in D.items() if k != "pos"}
        aligned[m] = A
    ref = aligned[REF]
    for m, A in aligned.items():
        bad = np.flatnonzero(A["fp"] != ref["fp"])
        if len(bad): raise SystemExit(f"observation mismatch between {m} and {REF} in {len(bad)} rows (e.g. row {bad[0]})")
        for key in ("F", "k", "idx"):
            if not np.array_equal(A[key], ref[key]): raise SystemExit(f"{m}: ground truth / field order differs from {REF}")
    return aligned


def cluster_ci(x, groups, stat=np.mean, n_boot=2000, seed=0):
    ids, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(ids))]
    rng = np.random.default_rng(seed); out = np.empty(n_boot)
    for b in range(n_boot):
        out[b] = stat(x[np.concatenate([members[p] for p in rng.integers(0, len(ids), len(ids))])])
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def has_quantiles(A):
    return bool(np.isfinite(A["qF"]).all(1).any())


def cal_rows(A):
    """Per-row calibration quantities (NaN where the row has no valid interval)."""
    v = A["ok"] & np.isfinite(A["qF"]).all(1) & np.isfinite(A["qk"]).all(1)
    nan = np.full(len(v), np.nan)
    r = {}
    for nm, t, Q, crps in (("F", A["F"], A["qF"], A["crpsF"]), ("k", A["k"], A["qk"], A["crpsk"])):
        r[f"cov50_{nm}"] = np.where(v, ((t >= Q[:, 1]) & (t <= Q[:, 3])).astype(float), nan)
        r[f"cov90_{nm}"] = np.where(v, ((t >= Q[:, 0]) & (t <= Q[:, 4])).astype(float), nan)
        r[f"crps_{nm}"] = np.where(v & np.isfinite(crps), crps, nan)
    return r


def cal_summary(A, R, sel, box):
    wF, wk = box["F"][1] - box["F"][0], box["k"][1] - box["k"][0]
    v = sel & np.isfinite(R["cov90_F"])
    if not v.any(): return dict(n=0)
    s = dict(n=int(v.sum()))
    for key in ("cov50_F", "cov90_F", "cov50_k", "cov90_k", "crps_F", "crps_k"):
        x = R[key][v]; s[key] = float(np.nanmean(x)) if np.isfinite(x).any() else None
    s["width90_F"] = float(np.median((A["qF"][v, 4] - A["qF"][v, 0]) / wF))
    s["width90_k"] = float(np.median((A["qk"][v, 4] - A["qk"][v, 0]) / wk))
    return s


def conditions(ref):
    return sorted({(n, f) for n, f in zip(ref["noise"], ref["frac"])}, key=lambda c: (c[0], -c[1]))


def calibration_report(al, box, log):
    ref = al[REF]; conds = conditions(ref); g = ref["idx"]
    cal_methods = [m for m in al if has_quantiles(al[m])]
    R = {m: cal_rows(al[m]) for m in cal_methods}
    rep = dict(methods=cal_methods, per_method={}, paired={})
    log(f"\n  calibration (paired rows; nominal cov50 = 0.50, cov90 = 0.90; crps and width in box widths)")
    log(f"  {'method':9s} {'noise':>6s} {'frac':>5s} {'n':>4s} | {'cov50F':>6s} {'cov90F':>6s} {'cov50k':>6s} {'cov90k':>6s} | "
        f"{'crpsF':>6s} {'crpsk':>6s} | {'w90F':>6s} {'w90k':>6s}")
    for m in cal_methods:
        pm = {}
        for c in conds + [("all", "all")]:
            sel = np.ones(len(g), bool) if c[0] == "all" else (ref["noise"] == c[0]) & (ref["frac"] == c[1])
            s = cal_summary(al[m], R[m], sel, box); pm["all" if c[0] == "all" else f"{c[0]:g}|{c[1]:g}"] = s
            if s["n"]:
                f_ = lambda x, w=6, p=2: f"{x:{w}.{p}f}" if x is not None else f"{'n/a':>{w}s}"
                lab = f"{'all':>6s} {'':>5s}" if c[0] == "all" else f"{c[0]:6.3f} {c[1]:5.2f}"
                log(f"  {m:9s} {lab} {s['n']:4d} | {f_(s['cov50_F'])} {f_(s['cov90_F'])} {f_(s['cov50_k'])} {f_(s['cov90_k'])} | "
                    f"{f_(s['crps_F'], p=3)} {f_(s['crps_k'], p=3)} | {f_(s['width90_F'], p=3)} {f_(s['width90_k'], p=3)}")
        rep["per_method"][m] = pm
    log(f"\n  paired calibration differences (first - second; cov90: closer to 0.90 is better, crps: lower is better)")
    log(f"  {'comparison':22s} {'condition':>11s} {'n':>5s} | {'d cov90F':>9s} {'95% CI':>17s} | {'d cov90k':>9s} {'95% CI':>17s} | "
        f"{'d crpsF':>8s} {'95% CI':>17s} | {'d crpsk':>8s} {'95% CI':>17s}")
    for A_, B_ in CAL_PAIRS:
        if A_ not in R or B_ not in R: continue
        out = {}
        for c in [("all", "all")] + conds:
            sel = np.ones(len(g), bool) if c[0] == "all" else (ref["noise"] == c[0]) & (ref["frac"] == c[1])
            nb = 2000 if c[0] == "all" else 500
            row = {}
            for key in ("cov90_F", "cov90_k", "crps_F", "crps_k"):
                v = sel & np.isfinite(R[A_][key]) & np.isfinite(R[B_][key])
                if not v.any(): row[key] = None; continue
                d = R[A_][key][v] - R[B_][key][v]
                row[key] = dict(n=int(v.sum()), mean=float(d.mean()), ci=cluster_ci(d, g[v], n_boot=nb))
            name = "all" if c[0] == "all" else f"{c[0]:g}|{c[1]:g}"; out[name] = row
            fmt = lambda r: f"{r['mean']:+9.3f} [{r['ci'][0]:+7.3f},{r['ci'][1]:+7.3f}]" if r else f"{'n/a':>9s} {'':17s}"
            n_ = next((r["n"] for r in row.values() if r), 0)
            log(f"  {A_ + ' - ' + B_:22s} {name:>11s} {n_:5d} | {fmt(row['cov90_F'])} | {fmt(row['cov90_k'])} | "
                f"{fmt(row['crps_F'])} | {fmt(row['crps_k'])}")
        rep["paired"][f"{A_} - {B_}"] = out
    return rep


def morphology_report(al, labels, label_names, log):
    ref = al[REF]; g = ref["idx"]; lab = labels[g]
    rep = dict(groups={}, paired={})
    present = [l for l in np.unique(lab)]
    log(f"\n  per morphology: failure-inclusive median box error, pooled over the 8 conditions")
    log(f"  {'morphology':12s} {'fields':>6s} | " + " ".join(f"{m:>9s}" for m in al))
    for l in present:
        sel = lab == l; nf = len(np.unique(g[sel])); name = label_names[l] if l < len(label_names) else str(l)
        med = {m: float(np.median(al[m]["err"][sel])) for m in al}
        rep["groups"][name] = dict(n_fields=nf, n_rows=int(sel.sum()), median_box_err=med, too_few=nf < MIN_FIELDS)
        log(f"  {name:12s} {nf:6d} | " + " ".join(f"{med[m]:9.4f}" for m in al) + ("   (too few fields)" if nf < MIN_FIELDS else ""))
    log(f"\n  per morphology: mean paired difference in box error (negative = first method better), cluster CI")
    for A_, B_ in ERR_PAIRS:
        if A_ not in al or B_ not in al: continue
        d = al[A_]["err"] - al[B_]["err"]; out = {}
        for l in present:
            sel = lab == l; name = label_names[l] if l < len(label_names) else str(l); nf = len(np.unique(g[sel]))
            r = dict(n_fields=nf, mean=float(d[sel].mean()), ci=cluster_ci(d[sel], g[sel], n_boot=500), too_few=nf < MIN_FIELDS)
            out[name] = r
            log(f"  {A_ + ' - ' + B_:22s} {name:12s} {nf:4d} fields  {r['mean']:+8.4f} [{r['ci'][0]:+8.4f},{r['ci'][1]:+8.4f}]"
                + ("   (too few fields)" if r["too_few"] else ""))
        rep["paired"][f"{A_} - {B_}"] = out
    return rep


def run(d, results, splits, log, label_names):
    box = d["config"]["box"]; report = {}
    for split in splits:
        log(f"\n===== {split} =====")
        data = {}
        for m in METHODS:
            p = os.path.join(results, f"{m}_{split}_per_sample.npz")
            if os.path.exists(p): data[m] = load_method(p, box)
            else: log(f"  {m}: {p} not found -> skipped")
        if REF not in data: raise SystemExit(f"{REF} results for {split} are required")
        ref_keys = sorted(data[REF]["pos"])
        al = align(data, ref_keys, log)
        nf = len(np.unique(al[REF]["idx"]))
        log(f"  paired rows: {len(ref_keys)} ({nf} fields x {len(conditions(al[REF]))} conditions); methods: {', '.join(al)}")
        report[split] = dict(n_rows=len(ref_keys), n_fields=nf, methods=list(al),
                             calibration=calibration_report(al, box, log),
                             morphology=morphology_report(al, np.asarray(d["label"]), label_names, log))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True); p.add_argument("--results", default="results")
    p.add_argument("--splits", default="test_interp,test_ood")
    a = p.parse_args()
    from phase3_common import load
    from inverse_task import dataset_identity
    from gray_scott import LABELS
    log = log_to(os.path.join(a.results, "phase6-analysis.log"))
    d = load(a.dataset)
    log(f"== phase6 analysis | dataset {a.dataset} (id {dataset_identity(d)})")
    report = run(d, a.results, a.splits.split(","), log, LABELS)
    path = os.path.join(a.results, "phase6_analysis.json"); json.dump(report, open(path, "w"), indent=1)
    log(f"\nsaved {path}")


if __name__ == "__main__":
    main()
