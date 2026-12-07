#!/usr/bin/env python3
"""Phase 4 CLI: train the 2-channel (u, v) DDPM prior, draw samples, evaluate the learned distribution.

    python run_phase4.py train  --dataset gs_output_v12/gs_dataset.npz
    python run_phase4.py sample --dataset gs_output_v12/gs_dataset.npz --sampler ddpm --n 1000
    python run_phase4.py sample --dataset gs_output_v12/gs_dataset.npz --sampler ddim --steps 100 --n 1000
    python run_phase4.py eval   --dataset gs_output_v12/gs_dataset.npz --samples results/ddpm_samples_ddpm1000.npz
"""
import argparse, json, os, time
import numpy as np
import torch

from gray_scott import load_dataset
from inverse_task import dataset_identity
import ddpm


def log_to(path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    def log(msg):
        print(msg, flush=True)
        with open(path, "a", encoding="utf-8") as f: f.write(msg + "\n")
    return log


def cmd_train(a, d):
    log = log_to(os.path.join(a.out, "train.log"))
    ddpm.train(d, a.out, steps=a.steps, batch=a.batch, lr=a.lr, width=a.width, dropout=a.dropout, ema_decay=a.ema,
               eval_every=a.eval_every, preview_every=a.preview_every, seed=a.seed, resume=not a.no_resume, log=log)


def cmd_sample(a, d):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, diff, ck = ddpm.load_model(a.ckpt, device)
    if ck["dataset_id"] != dataset_identity(d): raise SystemExit(f"{a.ckpt} was trained on a different dataset")
    tag = f"{a.sampler}{diff.T if a.sampler == 'ddpm' else a.steps}" + ("" if a.sampler == "ddpm" else f"_eta{a.eta:g}") + \
          ("_quad" if a.sampler == "ddim" and a.spacing == "quad" else "")
    out = a.out or f"results/ddpm_samples_{tag}.npz"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    N = ck["model_cfg"]["size"]; xs = []; t0 = time.time()
    for i in range(0, a.n, a.batch):
        nb = min(a.batch, a.n - i)
        x = diff.sample(model, nb, (2, N, N), device, sampler=a.sampler, steps=a.steps, eta=a.eta,
                        clip=not a.no_clip, seed=a.seed * 100_003 + i, amp=a.amp, spacing=a.spacing)
        xs.append(x.cpu().numpy()); print(f"  {i + nb}/{a.n} samples  ({time.time() - t0:.0f}s)", flush=True)
    X = np.concatenate(xs); sec = time.time() - t0
    meta = dict(ckpt=a.ckpt, ckpt_step=int(ck["step"]), ckpt_val_loss=float(ck["val_loss"]), dataset_id=ck["dataset_id"], norm=ck["norm"],
                sampler=a.sampler, steps=a.steps if a.sampler == "ddim" else diff.T, eta=a.eta, spacing=a.spacing if a.sampler == "ddim" else "all", clip=not a.no_clip, amp=a.amp, seed=a.seed,
                n=a.n, seconds=sec, seconds_per_sample=sec / a.n, device=str(device))
    np.savez_compressed(out, x=X, meta=np.array(json.dumps(meta)))
    ddpm.save_grid(X[:8], ck["norm"], out.replace(".npz", ".png"), f"{tag}, EMA step {ck['step']}")
    print(f"saved {out} ({sec / a.n * 1000:.0f} ms/sample)")


def cmd_eval(a, d):
    import ddpm_eval
    for path in a.samples:
        z = np.load(path, allow_pickle=False); meta = json.loads(str(z["meta"]))
        if meta["dataset_id"] != dataset_identity(d): raise SystemExit(f"{path} comes from a model trained on a different dataset")
        prefix = os.path.join(a.out, os.path.basename(path).replace(".npz", ""))
        log = log_to(prefix + ".log")
        log(f"== {path}  ({meta['sampler']}, {meta['steps']} steps, EMA step {meta['ckpt_step']}) ==")
        res = ddpm_eval.evaluate(d, z["x"], meta["norm"], prefix, max_ref=a.max_ref, log=log)
        res["sampling"] = meta
        json.dump(res, open(prefix + "_summary.json", "w"), indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--dataset", required=True); t.add_argument("--out", default="models/ddpm")
    t.add_argument("--steps", type=int, default=150_000); t.add_argument("--batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=2e-4); t.add_argument("--width", type=int, default=64)
    t.add_argument("--dropout", type=float, default=0.1); t.add_argument("--ema", type=float, default=0.9999)
    t.add_argument("--eval-every", type=int, default=2500); t.add_argument("--preview-every", type=int, default=10_000)
    t.add_argument("--seed", type=int, default=0); t.add_argument("--no-resume", action="store_true")
    s = sub.add_parser("sample"); s.add_argument("--dataset", required=True); s.add_argument("--ckpt", default="models/ddpm/best_ema.pt")
    s.add_argument("--n", type=int, default=1000); s.add_argument("--batch", type=int, default=125)
    s.add_argument("--sampler", choices=["ddpm", "ddim"], default="ddpm"); s.add_argument("--steps", type=int, default=100)
    s.add_argument("--eta", type=float, default=0.0, help="DDIM only; eta=1 under-disperses on coarse step grids"); s.add_argument("--no-clip", action="store_true")
    s.add_argument("--amp", action="store_true", help="bf16 network evaluation (faster, less precise)")
    s.add_argument("--spacing", choices=["uniform", "quad"], default="uniform", help="DDIM timestep spacing (quad = denser near t=0)")
    s.add_argument("--seed", type=int, default=0); s.add_argument("--out")
    e = sub.add_parser("eval"); e.add_argument("--dataset", required=True); e.add_argument("--samples", nargs="+", required=True)
    e.add_argument("--out", default="results/ddpm_eval"); e.add_argument("--max-ref", type=int, help="subsample train reference (debug only)")
    a = p.parse_args()
    d = load_dataset(a.dataset)
    dict(train=cmd_train, sample=cmd_sample, eval=cmd_eval)[a.cmd](a, d)


if __name__ == "__main__":
    main()
