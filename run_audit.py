#!/usr/bin/env python3
"""Phase 2 closing run + audit (cross-platform replacement for run_audit.sh).

    python run_audit.py --dataset gs_output_v11/gs_dataset.npz --out audit_out

Steps (each logged to <out>/run_audit.log):
  1. tune the smoothing width of sls_uv / sls_v on the VAL split (never test)          -> <out>/sigma_table.json
  2. evaluate all 8 LS baselines on test_interp and test_ood (in parallel processes)  -> <out>/phase2_<split>_*
     using frozen indices <out>/eval_index_<split>_r0.001.npz (Phase 3 reuses the same files)
  3. run audit_dataset.py on the dataset + both per-sample files                      -> <out>/audit_report.json
"""
import argparse, os, subprocess, sys, time


def run(cmd, log, out_txt=None):
    log.write(f"\n$ {' '.join(cmd)}\n"); log.flush(); print("$", " ".join(cmd), flush=True)
    with open(out_txt, "w") if out_txt else open(os.devnull, "w") as f:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        f.write(p.stdout); log.write(p.stdout); log.flush()
    if p.returncode != 0:
        print(p.stdout[-3000:]); raise SystemExit(f"step failed (exit {p.returncode}): {' '.join(cmd)}")
    return p.stdout


def main():
    a = argparse.ArgumentParser(); a.add_argument("--dataset", required=True); a.add_argument("--out", default="audit_out")
    a.add_argument("--skip-tuning", action="store_true"); a = a.parse_args()
    os.makedirs(a.out, exist_ok=True); py = sys.executable; t0 = time.time()
    log = open(os.path.join(a.out, "run_audit.log"), "a")
    sig = os.path.join(a.out, "sigma_table.json")
    if not (a.skip_tuning and os.path.exists(sig)):
        print("[1/3] tuning smoothing on the val split ...", flush=True)
        run([py, "inverse_task.py", "--dataset", a.dataset, "--tune-smoothing", sig,
             "--index-file", os.path.join(a.out, "eval_index_val_r0.001.npz")], log, os.path.join(a.out, "tune_smoothing.txt"))
    print("[2/3] evaluating LS baselines on test_interp and test_ood (parallel) ...", flush=True)
    procs = []
    for split in ("test_interp", "test_ood"):
        cmd = [py, "inverse_task.py", "--dataset", a.dataset, "--split", split, "--sigma-table", sig,
               "--index-file", os.path.join(a.out, f"eval_index_{split}_r0.001.npz"), "--out", os.path.join(a.out, f"phase2_{split}")]
        print("$", " ".join(cmd), flush=True); log.write(f"\n$ {' '.join(cmd)}\n"); log.flush()
        procs.append((split, subprocess.Popen(cmd, stdout=open(os.path.join(a.out, f"phase2_{split}_table.txt"), "w"), stderr=subprocess.STDOUT)))
    for split, p in procs:
        if p.wait() != 0: raise SystemExit(f"evaluation of {split} failed; see {a.out}/phase2_{split}_table.txt")
    print("[3/3] auditing dataset and evaluation outputs ...", flush=True)
    run([py, "audit_dataset.py", "--dataset", a.dataset, "--out", os.path.join(a.out, "audit_report.json"),
         "--per-sample", os.path.join(a.out, "phase2_test_interp_per_sample.npz"), os.path.join(a.out, "phase2_test_ood_per_sample.npz"),
         "--index-file", os.path.join(a.out, "eval_index_test_interp_r0.001.npz")], log, os.path.join(a.out, "audit_stdout.txt"))
    print(f"done in {(time.time() - t0) / 60:.0f} min. Send: {a.out}/audit_report.json, {a.out}/phase2_test_interp_table.txt, "
          f"{a.out}/phase2_test_ood_table.txt, {a.out}/tune_smoothing.txt")


if __name__ == "__main__":
    main()
