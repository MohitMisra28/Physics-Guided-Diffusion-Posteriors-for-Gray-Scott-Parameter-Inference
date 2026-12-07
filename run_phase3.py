#!/usr/bin/env python3
"""Phase 3 driver. All selection uses the VAL split; test splits are only evaluated with frozen settings.

  python run_phase3.py train-cnn   --dataset D --out-dir models [--members 5 --epochs 60]
  python run_phase3.py eval-cnn    --dataset D --out-dir models --results results
  python run_phase3.py tune-pinn   --dataset D --out-dir models [--hybrid]          (val only; writes models/pinn_config*.json)
  python run_phase3.py eval-pinn   --dataset D --out-dir models --results results [--hybrid] [--uv] [--max-fields 300]
"""
import argparse, glob, itertools, json, os, sys, time
import numpy as np


PINN_SCHEDULE = 2          # 2 = data warm-up -> physics warm-up with (F,k) frozen -> joint (see pinn.py)


def log_to(path):
    f = open(path, "a")
    def log(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); f.write(s + "\n"); f.flush()
    return log


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["train-cnn", "eval-cnn", "tune-pinn", "eval-pinn"])
    p.add_argument("--dataset", required=True); p.add_argument("--out-dir", default="models"); p.add_argument("--results", default="results")
    p.add_argument("--members", type=int, default=5); p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=128); p.add_argument("--width", type=int, default=32)
    p.add_argument("--steps-per-epoch", type=int); p.add_argument("--val-fields", type=int, default=300)
    p.add_argument("--splits", default="test_interp,test_ood")
    p.add_argument("--noise"); p.add_argument("--frac"); p.add_argument("--obs-seeds")
    p.add_argument("--hybrid", action="store_true", help="CNN->PINN: initialise (F,k) from the CNN ensemble")
    p.add_argument("--uv", action="store_true", help="u,v reference PINN (u observed too)")
    p.add_argument("--max-fields", type=int, help="evaluate the first N fields of each frozen test index (PINN cost)")
    p.add_argument("--pinn-batch", type=int, default=64); p.add_argument("--tune-fields", type=int, default=64)
    p.add_argument("--tune-lams", default="0.1,1,10"); p.add_argument("--tune-steps", default="4000,8000")
    p.add_argument("--index-dir", default="audit_out", help="folder with the frozen eval indices written by run_audit.py")
    p.add_argument("--device")
    a = p.parse_args()

    import torch
    from phase3_common import load, evaluate_method, FULL_NOISE, FULL_FRAC, TEST_SEEDS, VAL_SEED, stationary_split
    from inverse_task import dataset_identity, observe
    device = torch.device(a.device) if a.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # TF32 speeds up the CNN; the PINN needs full float32 (its loss differentiates the network output on the grid)
    tf32 = a.cmd in ("train-cnn", "eval-cnn")
    torch.backends.cuda.matmul.allow_tf32 = tf32; torch.backends.cudnn.allow_tf32 = tf32
    os.makedirs(a.out_dir, exist_ok=True); os.makedirs(a.results, exist_ok=True)
    log = log_to(os.path.join(a.results, f"{a.cmd}.log"))
    d = load(a.dataset); box = d["config"]["box"]
    log(f"== {a.cmd} | dataset {a.dataset} (id {dataset_identity(d)}) | device {device}")
    flist = lambda s, dflt: tuple(float(x) for x in s.split(",")) if s else dflt
    seeds = tuple(int(x) for x in a.obs_seeds.split(",")) if a.obs_seeds else None
    import cnn as C

    if a.cmd == "train-cnn":
        for m in range(a.members):
            C.train_member(d, m, os.path.join(a.out_dir, f"cnn_m{m}.pt"), epochs=a.epochs, batch=a.batch, width=a.width,
                           steps_per_epoch=a.steps_per_epoch, val_fields=a.val_fields, device=device, log=log)

    elif a.cmd == "eval-cnn":
        paths = sorted(glob.glob(os.path.join(a.out_dir, "cnn_m*.pt")))
        if not paths: raise SystemExit("no CNN checkpoints; run train-cnn first")
        models = C.load_ensemble(paths, d, device); log(f"loaded {len(models)} ensemble members")
        for split in a.splits.split(","):
            for name, ens in (("cnn", False), ("cnn_ens", True)):
                evaluate_method(d, C.make_predict_fn(models, d, device, ensemble=ens), name, split, os.path.join(a.results, f"{name}_{split}"),
                                noise_levels=flist(a.noise, FULL_NOISE), fracs=flist(a.frac, FULL_FRAC), obs_seeds=seeds or TEST_SEEDS,
                                index_file=os.path.join(a.index_dir, f"eval_index_{split}_r0.001.npz"), max_fields=a.max_fields, log=log)

    elif a.cmd == "tune-pinn":
        import pinn as P
        models = C.load_ensemble(sorted(glob.glob(os.path.join(a.out_dir, "cnn_m*.pt"))), d, device) if a.hybrid else None
        idx = stationary_split(d, "val"); idx = np.sort(np.random.default_rng(11).permutation(idx)[:a.tune_fields])
        conds = [(0.01, 1.0), (0.03, 0.5), (0.01, 0.1)]
        grid = [dict(lam=l, steps=s, warmup=s // 4, phys_warmup=s // 4) for l, s in itertools.product([float(x) for x in a.tune_lams.split(",")],
                                                                                   [int(x) for x in a.tune_steps.split(",")])]
        scores = []
        for cfg in grid:
            errs = []
            for nz, fr in conds:
                yu, yv, M = observe(d["u"][idx].astype(np.float64), d["v"][idx].astype(np.float64), idx, nz, fr, obs_seed=VAL_SEED)
                r = P.make_predict_fn(d, cfg, models, device, a.pinn_batch, log)(yu if a.uv else None, yv, M,
                                                                              dict(noise_rel=nz, observed_frac=fr, obs_seed=VAL_SEED))
                errs.append(np.hypot((r["F_hat"] - d["F"][idx]) / (box["F"][1] - box["F"][0]), (r["k_hat"] - d["k"][idx]) / (box["k"][1] - box["k"][0])))
            sc = float(np.median(np.concatenate(errs))); scores.append(sc)
            per = ", ".join(f"noise {nz:g}/frac {fr:g}: {np.median(e):.4f}" for (nz, fr), e in zip(conds, errs))
            log(f"  val {cfg} -> median box err {sc:.4f}  ({per})")
        best = grid[int(np.argmin(scores))]
        name = "pinn_config" + ("_hybrid" if a.hybrid else "") + ("_uv" if a.uv else "") + ".json"
        json.dump(dict(dataset_id=dataset_identity(d), split="val", schedule=PINN_SCHEDULE, fields=idx.tolist(), conditions=conds, grid=grid, scores=scores, best=best),
                  open(os.path.join(a.out_dir, name), "w"), indent=1)
        log(f"best {best} -> {os.path.join(a.out_dir, name)}")
        lams = sorted({g["lam"] for g in grid}); stp = sorted({g["steps"] for g in grid})
        if len(lams) > 1 and best["lam"] in (lams[0], lams[-1]):
            log("WARNING: best physics weight is on the edge of the grid; extend --tune-lams (val only)")
        if len(stp) > 1 and best["steps"] == stp[-1]:
            prev = [sc for g, sc in zip(grid, scores) if g["lam"] == best["lam"] and g["steps"] == stp[-2]][0]
            gain = 1 - min(scores) / prev
            log(f"  longest training gained {100 * gain:.0f}% over {stp[-2]} steps" +
                ("; WARNING: still improving a lot, consider adding more steps to --tune-steps" if gain > 0.2 else ""))

    elif a.cmd == "eval-pinn":
        import pinn as P
        name = "pinn_config" + ("_hybrid" if a.hybrid else "") + ("_uv" if a.uv else "") + ".json"
        cpath = os.path.join(a.out_dir, name)
        if not os.path.exists(cpath): raise SystemExit(f"{cpath} missing: run tune-pinn (val split) first")
        cfg = json.load(open(cpath))
        if cfg["dataset_id"] != dataset_identity(d) or cfg["split"] != "val": raise SystemExit(f"{cpath} not tuned on this dataset's val split")
        if cfg.get("schedule") != PINN_SCHEDULE: raise SystemExit(f"{cpath} was tuned with the old 2-phase PINN schedule: rerun tune-pinn")
        models = C.load_ensemble(sorted(glob.glob(os.path.join(a.out_dir, "cnn_m*.pt"))), d, device) if a.hybrid else None
        method = ("cnn_pinn" if a.hybrid else "pinn") + ("_uv" if a.uv else "")
        for split in a.splits.split(","):
            evaluate_method(d, P.make_predict_fn(d, cfg["best"], models, device, a.pinn_batch, log), method, split,
                            os.path.join(a.results, f"{method}_{split}"),
                            noise_levels=flist(a.noise, (0.0, 0.01, 0.03, 0.1)), fracs=flist(a.frac, (1.0, 0.5, 0.1, 0.03)),
                            obs_seeds=seeds or (0,), index_file=os.path.join(a.index_dir, f"eval_index_{split}_r0.001.npz"),
                            uses="u,v" if a.uv else "v", max_fields=a.max_fields if a.max_fields is not None else 300, log=log)


if __name__ == "__main__":
    main()
