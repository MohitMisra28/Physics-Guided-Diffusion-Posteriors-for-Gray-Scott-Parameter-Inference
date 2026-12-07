#!/usr/bin/env python3
"""Reproduce Table 2 (primary endpoints) from the per-field results alone. Needs only numpy; no dataset, model or GPU.

    python reproduce_table2.py                 # reads per_field/ next to this script

For each split it computes the mean paired difference in failure-inclusive box error, A1 - A0, A1 - A2 and A1 - A3,
with a 95% cluster-bootstrap CI over fields (2,000 resamples, seed 0). This is the same computation as
run_phase5.py compare: rows are paired by (noise, coverage, observation seed, field index), every pair must have the
same observation fingerprint, a failed estimate is scored as the box center, and errors are in box widths.
The script then prints the values reported in the paper next to the recomputed ones.
"""
import argparse, os, sys
import numpy as np

BOX = dict(F=(0.020, 0.035), k=(0.045, 0.065))
SPLITS = ("test_interp", "test_ood")
PAIRS = (("ddpm_A1", "ddpm_A0"), ("ddpm_A1", "ddpm_A2"), ("ddpm_A1", "ddpm_A3"))
REPORTED = {   # Table 2 of the paper: mean [95% CI]
    ("test_interp", "ddpm_A1 - ddpm_A0"): (-0.0086, -0.0123, -0.0052),
    ("test_interp", "ddpm_A1 - ddpm_A2"): (-0.0965, -0.1040, -0.0884),
    ("test_interp", "ddpm_A1 - ddpm_A3"): (-0.0087, -0.0124, -0.0054),
    ("test_ood", "ddpm_A1 - ddpm_A0"): (-0.0095, -0.0109, -0.0082),
    ("test_ood", "ddpm_A1 - ddpm_A2"): (-0.1363, -0.1472, -0.1249),
    ("test_ood", "ddpm_A1 - ddpm_A3"): (-0.0098, -0.0112, -0.0084),
}


def rows(path):
    """{(noise, coverage, obs_seed, field): (box error, observation fingerprint)} for one method and split."""
    z = np.load(path, allow_pickle=False)
    ok = z["ok"].astype(bool)
    Fa = np.where(ok, z["F_hat"], np.mean(BOX["F"])); ka = np.where(ok, z["k_hat"], np.mean(BOX["k"]))
    err = np.hypot((Fa - z["F"]) / (BOX["F"][1] - BOX["F"][0]), (ka - z["k"]) / (BOX["k"][1] - BOX["k"][0]))
    keys = [(round(float(n), 6), round(float(f), 6), int(s), int(i)) for n, f, s, i in zip(z["noise_rel"], z["observed_frac"], z["obs_seed"], z["idx"])]
    return {k: (e, fp) for k, e, fp in zip(keys, err, z["fingerprint"])}


def cluster_ci(diff, groups, stat=np.mean, n_boot=2000, seed=0):
    """Resample whole fields with replacement (all rows of a field together)."""
    ids, inv = np.unique(groups, return_inverse=True); members = [np.flatnonzero(inv == g) for g in range(len(ids))]
    rng = np.random.default_rng(seed); out = np.empty(n_boot)
    for b in range(n_boot):
        out[b] = stat(diff[np.concatenate([members[p] for p in rng.integers(0, len(ids), len(ids))])])
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def paired(ra, rb):
    common = sorted(set(ra) & set(rb))
    bad = [k for k in common if ra[k][1] != rb[k][1]]
    if bad: raise SystemExit(f"observation mismatch in {len(bad)} paired rows, e.g. {bad[0]}")
    return common, np.array([ra[k][0] - rb[k][0] for k in common])


def table2(folder):
    out = {}
    for split in SPLITS:
        R = {}
        for m in sorted({x for p in PAIRS for x in p}):
            p = os.path.join(folder, f"{m}_{split}_per_sample.npz")
            if os.path.exists(p): R[m] = rows(p)
        for a, b in PAIRS:
            if a not in R or b not in R: continue
            keys, dd = paired(R[a], R[b])
            g = np.array([k[3] for k in keys])
            out[(split, f"{a} - {b}")] = dict(n=len(keys), n_fields=len(set(g.tolist())), mean=float(dd.mean()), ci=cluster_ci(dd, g))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-field", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "per_field"))
    a = p.parse_args()
    res = table2(a.per_field)
    if not res: sys.exit(f"no per-field files found in {a.per_field}")
    print(f"{'split':12s} {'comparison':20s} {'rows':>5s} {'fields':>6s}   {'recomputed mean [95% CI]':>32s}   {'reported in paper':>32s}  match")
    n_ok = 0
    for key, r in res.items():
        rep = REPORTED.get(key)
        got = (r["mean"], *r["ci"])
        match = rep is not None and all(abs(x - y) <= 0.00005 + 1e-12 for x, y in zip(got, rep))
        n_ok += match
        fmt = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"
        print(f"{key[0]:12s} {key[1].replace('ddpm_', ''):20s} {r['n']:5d} {r['n_fields']:6d}   {fmt(got):>32s}   "
              f"{fmt(rep) if rep else 'n/a':>32s}  {'yes' if match else 'NO'}")
    print(f"\n{n_ok}/{len(res)} entries match the paper to 4 decimals")
    sys.exit(0 if n_ok == len(res) else 1)


if __name__ == "__main__":
    main()
