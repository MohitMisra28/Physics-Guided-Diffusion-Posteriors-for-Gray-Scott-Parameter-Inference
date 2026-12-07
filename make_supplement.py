#!/usr/bin/env python3
"""Build the anonymous reviewer supplement (a zip) that lets a reviewer recompute Table 2 without training anything.

    python make_supplement.py --plan PHASE5_PLAN.md            # writes supplement/ and supplement.zip

Contents
  plan/ANALYSIS_PLAN.md          the dated analysis plan with its amendments (copied after an anonymity check)
  indices/<split>_fields.csv     the frozen test-field order (dataset row indices); the first 150 rows are evaluated
  per_field/<method>_<split>_per_sample.npz
                                 one row per (condition, observation seed, field): true F, k, the estimate, success
                                 flag, observation fingerprint, and (probabilistic methods) quantiles and CRPS.
                                 Methods: ddpm_A0..A3, cnn_ens, pinn, cnn_pinn. Only these columns are copied.
  per_field/shift/...            the same for the sensor-grid experiment (amendment 4), if present
  reproduce_table2.py            numpy-only script; prints recomputed vs reported Table 2 and exits 0 if all match
  README.md, MANIFEST.sha256     description and checksums

Anonymity: every text file is scanned for the author's name, affiliation, e-mail and local paths, and the build
stops if any is found (add terms with --forbid). Binary files carry no names (only numbers and fingerprints).
"""
import argparse, glob, hashlib, json, os, re, shutil, sys, zipfile
import numpy as np

SPLITS = ("test_interp", "test_ood")
METHODS = ("ddpm_A0", "ddpm_A1", "ddpm_A2", "ddpm_A3", "cnn_ens", "pinn", "cnn_pinn")
KEEP = ("noise_rel", "observed_frac", "obs_seed", "idx", "F", "k", "F_hat", "k_hat", "ok", "fingerprint", "qF", "qk", "crpsF", "crpsk")
FORBID = ("Mohit", "Misra", "Rourkela", "mohitmisra", "@gmail", "C:\\Users", "C:/Users", "OneDrive", "\\Hp\\", "/Hp/")

README = """# Anonymous supplement: physics-guided diffusion posteriors for Gray-Scott parameter inference

This supplement lets a reviewer recompute the paper's primary result (Table 2) from the per-field results,
without the dataset, any trained model or a GPU.

    python reproduce_table2.py

needs only Python 3 and numpy. It pairs rows of two arms by (noise, coverage, observation seed, field), checks that
both saw the identical observation (fingerprint), scores failures as the box center, and computes the mean paired
difference in box error with a 95% cluster bootstrap over fields (2,000 resamples, seed 0). It prints the recomputed
and reported values side by side.

## Files
- `plan/ANALYSIS_PLAN.md`: the analysis plan, dated, with amendments 1-4 and the dates they were added.
- `indices/<split>_fields.csv`: frozen test-field order (row indices into the dataset). The evaluation uses the
  first 150 fields of each list.
- `per_field/<method>_<split>_per_sample.npz`: one row per (condition, observation seed, field). Columns:
  `noise_rel`, `observed_frac`, `obs_seed`, `idx`, true `F`, `k`, estimates `F_hat`, `k_hat`, success flag `ok`,
  observation `fingerprint`, and for probabilistic methods the 5/25/50/75/95% quantiles `qF`, `qk` and `crpsF`,
  `crpsk`. Methods: `ddpm_A0` (observation guidance), `ddpm_A1` (+ physics), `ddpm_A2` (+ smoothness),
  `ddpm_A3` (+ random direction), `cnn_ens`, `pinn`, `cnn_pinn`. The CNN and PINN files cover more fields,
  seeds and conditions than the paired subset; pairing selects the common rows.
- `per_field/shift/`: per-field results of the sensor-grid experiment (amendment 4).
- `MANIFEST.sha256`: SHA-256 of every file.

The parameter box is F in [0.020, 0.035], k in [0.045, 0.065]; box error is the Euclidean distance after dividing
the F and k errors by 0.015 and 0.02.
"""


def check_text(text, name, forbid):
    hits = [t for t in forbid if t.lower() in text.lower()]
    if hits: raise SystemExit(f"anonymity check failed: {name} contains {hits}; edit it (or remove the term) and rerun")


def trim_npz(src, dst):
    z = np.load(src, allow_pickle=False)
    missing = [k for k in KEEP[:10] if k not in z.files]
    if missing: raise SystemExit(f"{src} lacks columns {missing}")
    np.savez_compressed(dst, **{k: z[k] for k in KEEP if k in z.files})


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def build(a, log=print):
    forbid = FORBID + tuple(t for t in (a.forbid or "").split(",") if t)
    out = a.out
    if os.path.exists(out): shutil.rmtree(out)
    for sub in ("plan", "indices", "per_field"): os.makedirs(os.path.join(out, sub))
    # plan
    plan = open(a.plan, encoding="utf-8").read(); check_text(plan, a.plan, forbid)
    open(os.path.join(out, "plan", "ANALYSIS_PLAN.md"), "w", encoding="utf-8").write(plan)
    # frozen indices
    for split in SPLITS:
        p = os.path.join(a.index_dir, f"eval_index_{split}_r0.001.npz")
        if not os.path.exists(p): raise SystemExit(f"missing {p}")
        idx = np.load(p, allow_pickle=False)["idx"].astype(int)
        with open(os.path.join(out, "indices", f"{split}_fields.csv"), "w") as f:
            f.write("order,dataset_row\n" + "".join(f"{i},{v}\n" for i, v in enumerate(idx)))
    # per-field results
    n = 0
    for m in METHODS:
        for split in SPLITS:
            p = os.path.join(a.results, f"{m}_{split}_per_sample.npz")
            if not os.path.exists(p): raise SystemExit(f"missing {p}")
            trim_npz(p, os.path.join(out, "per_field", f"{m}_{split}_per_sample.npz")); n += 1
    shift = sorted(glob.glob(os.path.join(a.shift_results, "*_per_sample.npz")))
    if shift:
        os.makedirs(os.path.join(out, "per_field", "shift"))
        for p in shift: trim_npz(p, os.path.join(out, "per_field", "shift", os.path.basename(p)))
    # script + readme
    script = open(a.script, encoding="utf-8").read(); check_text(script, a.script, forbid)
    open(os.path.join(out, "reproduce_table2.py"), "w", encoding="utf-8").write(script)
    check_text(README, "README", forbid)
    open(os.path.join(out, "README.md"), "w", encoding="utf-8").write(README)
    # manifest
    files = sorted(os.path.relpath(os.path.join(r, f), out).replace(os.sep, "/") for r, _, fs in os.walk(out) for f in fs)
    with open(os.path.join(out, "MANIFEST.sha256"), "w") as f:
        for rel in files: f.write(f"{sha256(os.path.join(out, rel))}  {rel}\n")
    # zip (no absolute paths, no timestamps from the user's machine beyond file mtimes)
    zpath = out.rstrip("/\\") + ".zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in files + ["MANIFEST.sha256"]: z.write(os.path.join(out, rel), arcname=f"supplement/{rel}")
    log(f"wrote {zpath}: plan, 2 index files, {n} per-field files" + (f" + {len(shift)} shift files" if shift else "") +
        f", reproduce_table2.py ({os.path.getsize(zpath) / 1e6:.1f} MB)")
    return zpath


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", default="PHASE5_PLAN.md"); p.add_argument("--results", default="results")
    p.add_argument("--shift-results", default="results/shift"); p.add_argument("--index-dir", default="audit_out")
    p.add_argument("--script", default="reproduce_table2.py"); p.add_argument("--out", default="supplement")
    p.add_argument("--forbid", help="extra comma-separated terms that must not appear in text files")
    build(p.parse_args())


if __name__ == "__main__":
    main()
