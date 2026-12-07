#!/usr/bin/env python3
"""Amendment 4 (exploratory): robustness to a change of the observation operator (structured sensor grid).

All methods were built/trained for random pixel masks. Here v is observed on a regular grid instead (every s-th pixel
in both directions, random offset per field; coverage 1/s^2), and compared with a random mask of the same coverage on
the same fields. Nothing is retrained or re-tuned: the frozen CNN ensemble, the frozen PINN configs and the frozen
DDPM config (A1) are used as they are.

    python run_shift.py eval    --dataset gs_output_v12/gs_dataset.npz [--methods cnn_ens,pinn,ddpm_A1]
    python run_shift.py compare --dataset gs_output_v12/gs_dataset.npz

Conditions (fixed in PHASE5_PLAN.md, amendment 4, before any run): noise 1%, obs seed 0, first 150 fields of each frozen
test index, masks: stride 2 (25%), random 25%, stride 4 (6.25%), random 6.25%.
Outputs: results/shift/{method}_{split}_{mask}_{summary.json,per_sample.npz}, results/shift/shift_compare.json,
results/shift/shift-{eval,compare}.log. Each (method, split, mask) is saved when it finishes; reruns skip finished ones.
"""
import argparse, contextlib, glob, json, os
import numpy as np

NOISE = 0.01
MASKS = (("stride", 2), ("random", 2), ("stride", 4), ("random", 4))   # (kind, s): random masks match coverage 1/s^2
METHODS = ("cnn_ens", "pinn", "cnn_pinn", "ddpm_A1", "ddpm_A0")
DEFAULT_METHODS = "cnn_ens,pinn,ddpm_A1"
REF = "ddpm_A1"


def coverage(s):
    return 1.0 / s ** 2


def mask_tag(kind, s):
    return f"stride{s}" if kind == "stride" else f"random{s}"          # random{s}: random mask with coverage 1/s^2


def log_to(path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    f = open(path, "a", encoding="utf-8")
    def log(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); f.write(s + "\n"); f.flush()
    return log


@contextlib.contextmanager
def stride_observe(stride):
    """evaluate_method always calls observe(..., mask_kind, obs_seed=...) with the default stride (2). Inside this block the
    stride is set explicitly; it is restored on exit. (Kept here so the shared, tested phase3_common is not changed.)"""
    import phase3_common as pc, inverse_task as it
    orig = pc.observe
    pc.observe = lambda *a, **k: it.observe(*a, **{**k, "stride": stride})
    try:
        yield
    finally:
        pc.observe = orig


# ----------------------------------------------------------------------- eval
def build_predict_fn(method, a, d, device, log):
    import torch
    if method == "cnn_ens":
        import cnn as C
        paths = sorted(glob.glob(os.path.join(a.out_dir, "cnn_m*.pt")))
        if not paths: raise SystemExit("no CNN checkpoints in --out-dir")
        return C.make_predict_fn(C.load_ensemble(paths, d, device), d, device, ensemble=True), {}
    if method in ("pinn", "cnn_pinn"):
        import cnn as C, pinn as PI
        from inverse_task import dataset_identity
        cpath = os.path.join(a.out_dir, "pinn_config" + ("_hybrid" if method == "cnn_pinn" else "") + ".json")
        cfg = json.load(open(cpath))
        if cfg["dataset_id"] != dataset_identity(d) or cfg["split"] != "val": raise SystemExit(f"{cpath} not tuned on this dataset's val split")
        models = C.load_ensemble(sorted(glob.glob(os.path.join(a.out_dir, "cnn_m*.pt"))), d, device) if method == "cnn_pinn" else None
        return PI.make_predict_fn(d, cfg["best"], models, device, a.pinn_batch, log), dict(pinn_config=cfg["best"], pinn_config_file=cpath)
    if method.startswith("ddpm_"):
        import ddpm, posterior as P
        from inverse_task import dataset_identity
        model, diff, ck = ddpm.load_model(a.ckpt, device)
        if ck["dataset_id"] != dataset_identity(d): raise SystemExit(f"{a.ckpt} was trained on a different dataset")
        for q in model.parameters(): q.requires_grad_(False)
        cfg = json.load(open(a.config))
        if cfg["dataset_id"] != dataset_identity(d) or cfg["split"] != "val" or cfg["ckpt_step"] != int(ck["step"]):
            raise SystemExit(f"{a.config} does not match this dataset / checkpoint")
        c = P.arm_config(method.split("_")[1], cfg["zeta"], cfg["lam"], {**cfg["base"], "batch": a.batch})
        return P.make_predict_fn(model, diff, ck, d, c, device, log=log), dict(phase5_config=c, phase5_config_file=a.config)
    raise ValueError(method)


def cmd_eval(a, d, log):
    import torch
    from phase3_common import evaluate_method
    device = torch.device(a.device) if a.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    max_fields = None if a.max_fields == 0 else a.max_fields
    for method in a.methods.split(","):
        if method not in METHODS: raise SystemExit(f"unknown method {method}; choose from {METHODS}")
        todo = [(split, kind, s) for split in a.splits.split(",") for kind, s in MASKS
                if a.force or not os.path.exists(os.path.join(a.results, f"{method}_{split}_{mask_tag(kind, s)}_summary.json"))]
        if not todo: log(f"[{method}] all masks done, skipping"); continue
        fn, meta = build_predict_fn(method, a, d, device, log)
        for split, kind, s in todo:
            prefix = os.path.join(a.results, f"{method}_{split}_{mask_tag(kind, s)}")
            log(f"== {method} on {split}: {kind} mask, coverage {coverage(s):g}" + (f" (stride {s})" if kind == "stride" else "") +
                f", noise {NOISE:g}, first {max_fields} fields")
            with stride_observe(s):
                evaluate_method(d, fn, method, split, prefix, conditions=[(NOISE, coverage(s))], obs_seeds=(0,), mask_kind=kind,
                                index_file=os.path.join(a.index_dir, f"eval_index_{split}_r0.001.npz"), uses="v", max_fields=max_fields, log=log)
            sm = json.load(open(prefix + "_summary.json")); sm.update(meta, mask=dict(kind=kind, stride=s if kind == "stride" else None,
                                                                                      coverage=coverage(s)), amendment=4)
            json.dump(sm, open(prefix + "_summary.json", "w"), indent=1)


# ----------------------------------------------------------------------- compare
def load_rows(path, box):
    z = np.load(path, allow_pickle=False)
    ok = z["ok"].astype(bool)
    Fa = np.where(ok, z["F_hat"], np.mean(box["F"])); ka = np.where(ok, z["k_hat"], np.mean(box["k"]))
    err = np.hypot((Fa - z["F"]) / (box["F"][1] - box["F"][0]), (ka - z["k"]) / (box["k"][1] - box["k"][0]))
    idx = z["idx"].astype(int)
    if len(np.unique(idx)) != len(idx): raise SystemExit(f"{path}: duplicate fields")
    return dict(zip(idx.tolist(), zip(err.tolist(), z["fingerprint"].astype(str).tolist())))


def boot_mean(x, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x, float)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def boot_median(x, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x, float)
    m = np.array([np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def shift_verdict(ci_by_split):
    """Amendment 4 rule for (D_m - D_A1), D = err(stride) - err(random, same coverage), per field (one row per field)."""
    if all(ci[0] > 0 for ci in ci_by_split): return "DDPM A1 is more robust to the structured mask than this method (both splits)"
    if all(ci[1] < 0 for ci in ci_by_split): return "this method is more robust to the structured mask than DDPM A1 (both splits)"
    return "no consistent difference in robustness"


def cmd_compare(a, d, log):
    box = d["config"]["box"]; rep = {}
    splits = a.splits.split(",")
    for s in sorted({s for _, s in MASKS}):
        rows = {}
        for split in splits:
            for m in METHODS:
                p = {k: os.path.join(a.results, f"{m}_{split}_{mask_tag(k, s)}_per_sample.npz") for k in ("stride", "random")}
                if all(os.path.exists(x) for x in p.values()): rows[(m, split)] = {k: load_rows(v, box) for k, v in p.items()}
        if not rows: continue
        log(f"\n===== stride {s} (coverage {coverage(s):g}) vs random mask of the same coverage, noise {NOISE:g} =====")
        log(f"{'method':9s} {'split':12s} {'n':>4s} | {'median stride':>13s} {'median random':>13s} | {'D = stride - random (mean, 95% CI)':>36s}")
        D = {}
        for (m, split), r in sorted(rows.items(), key=lambda x: (x[0][1], METHODS.index(x[0][0]))):
            common = sorted(set(r["stride"]) & set(r["random"]))
            es, er = np.array([r["stride"][i][0] for i in common]), np.array([r["random"][i][0] for i in common])
            D[(m, split)] = dict(zip(common, (es - er).tolist()))
            ci = boot_mean(es - er)
            rep.setdefault(f"stride{s}", {}).setdefault(split, {})[m] = dict(
                n=len(common), median_stride=float(np.median(es)), ci_median_stride=boot_median(es), median_random=float(np.median(er)),
                ci_median_random=boot_median(er), mean_D=float((es - er).mean()), ci_mean_D=ci)
            log(f"{m:9s} {split:12s} {len(common):4d} | {np.median(es):13.4f} {np.median(er):13.4f} | "
                f"{(es - er).mean():+12.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]")
        log(f"\n  difference in differences, (D_method - D_ddpm_A1); > 0 means the method degrades more than DDPM A1 under the grid mask")
        for m in METHODS:
            if m == REF: continue
            cis = []
            for split in splits:
                if (m, split) not in D or (REF, split) not in D: continue
                common = sorted(set(D[(m, split)]) & set(D[(REF, split)]))
                dd = np.array([D[(m, split)][i] - D[(REF, split)][i] for i in common]); ci = boot_mean(dd); cis.append(ci)
                rep[f"stride{s}"][split][f"DiD {m} - {REF}"] = dict(n=len(common), mean=float(dd.mean()), ci=ci)
                log(f"  {m:9s} {split:12s} {dd.mean():+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]")
            if len(cis) == len(splits):
                v = shift_verdict(cis); rep[f"stride{s}"][f"verdict {m}"] = v
                log(f"  -> {m} vs {REF} at stride {s}: {v}")
        log(f"\n  under the grid mask itself: paired difference {REF} - method (same observations; negative = DDPM better)")
        for split in splits:
            if (REF, split) not in rows: continue
            ref = rows[(REF, split)]["stride"]
            for m in METHODS:
                if m == REF or (m, split) not in rows: continue
                oth = rows[(m, split)]["stride"]; common = sorted(set(ref) & set(oth))
                bad = [i for i in common if ref[i][1] != oth[i][1]]
                if bad: raise SystemExit(f"observation mismatch between {REF} and {m} on {split} stride {s}: field {bad[0]}")
                dd = np.array([ref[i][0] - oth[i][0] for i in common]); ci = boot_mean(dd)
                rep[f"stride{s}"][split][f"{REF} - {m} (stride)"] = dict(n=len(common), mean=float(dd.mean()), ci=ci, median=float(np.median(dd)))
                log(f"  {split:12s} {REF} - {m:9s} {dd.mean():+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]  median {np.median(dd):+.4f}")
    path = os.path.join(a.results, "shift_compare.json"); json.dump(rep, open(path, "w"), indent=1); log(f"\nsaved {path}")
    return rep


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["eval", "compare"])
    p.add_argument("--dataset", required=True); p.add_argument("--results", default="results/shift")
    p.add_argument("--out-dir", default="models"); p.add_argument("--index-dir", default="audit_out")
    p.add_argument("--ckpt", default="models/ddpm/best_ema.pt"); p.add_argument("--config", default="models/phase5_config.json")
    p.add_argument("--methods", default=DEFAULT_METHODS, help=f"comma list from {METHODS}")
    p.add_argument("--splits", default="test_interp,test_ood"); p.add_argument("--max-fields", type=int, default=150)
    p.add_argument("--batch", type=int, default=64); p.add_argument("--pinn-batch", type=int, default=64)
    p.add_argument("--force", action="store_true"); p.add_argument("--device")
    a = p.parse_args()
    from phase3_common import load
    from inverse_task import dataset_identity
    os.makedirs(a.results, exist_ok=True)
    log = log_to(os.path.join(a.results, f"shift-{a.cmd}.log"))
    d = load(a.dataset)
    log(f"== shift {a.cmd} | dataset {a.dataset} (id {dataset_identity(d)})")
    dict(eval=cmd_eval, compare=cmd_compare)[a.cmd](a, d, log)


if __name__ == "__main__":
    main()
