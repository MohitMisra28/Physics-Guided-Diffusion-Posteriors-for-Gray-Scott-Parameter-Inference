#!/usr/bin/env python3
"""Continue every stored Gray-Scott field until it is a true steady state ("polishing"), on the GPU.

Why: a continuation check (+100k steps) showed that fields accepted with residual < 1e-3 were still slowly
reorganising (median change 69%, 99/100 random val fields changed > 5%). This script resumes each stored
field with the SAME explicit-Euler scheme as gray_scott.py (float64, periodic 5-point Laplacian, dt = dx = 1)
and keeps a sample only if it genuinely stops changing.

    python polish_dataset.py run    --dataset gs_output_v11_resid/gs_dataset.npz --out gs_output_v12
    python polish_dataset.py verify --dataset gs_output_v12/gs_dataset.npz              # acceptance test

Stopping rule (checked every `window` steps):
    change = ||v - v_window_ago|| / ||v_window_ago|| < tol_change   AND   residual < tol_res
    for `patience` consecutive windows -> steady state.
    v_max < extinct_tol -> extinct (rejected). Not settled after max_steps extra steps -> rejected.
Afterwards the generator's own QC (gray_scott.evaluate: bounds, extinct/uniform, morphology label) is re-applied.
F, k, seeds and train/val/test splits are kept; only samples that fail are dropped.
Progress is saved per batch in <out>/polish_parts, so an interrupted run resumes where it stopped.

Acceptance test (verify): N random polished fields run +100k steps more; PASS if median change < 1% and
>= 95% of fields change < 5%, with no extinctions.
"""
import argparse, copy, hashlib, json, os, sys, time
import numpy as np
import torch
import gray_scott as gs

DEFAULTS = dict(window=10_000, patience=2, tol_change=1e-3, tol_res=1e-6, max_steps=300_000, extinct_tol=1e-5, batch=4000)


# ------------------------------------------------------------------ numerics (identical to gray_scott._euler)
def lap(a):
    return torch.roll(a, 1, -1) + torch.roll(a, -1, -1) + torch.roll(a, 1, -2) + torch.roll(a, -1, -2) - 4.0 * a


def euler(u, v, F, Fk, n, Du, Dv):
    for _ in range(n):
        uvv = u * v * v
        u, v = u + (Du * lap(u) - uvv + F * (1 - u)), v + (Dv * lap(v) + uvv - Fk * v)
    return u, v


def residual(u, v, F, Fk, Du, Dv):
    """Relative stationarity residual, same definition as gray_scott.stationarity_residual."""
    uvv = u * v * v
    ru = Du * lap(u) - uvv + F * (1 - u); rv = Dv * lap(v) + uvv - Fk * v
    return torch.sqrt((ru ** 2 + rv ** 2).mean((1, 2)) / 2) / (torch.sqrt((uvv ** 2).mean((1, 2))) + 1e-30)


def rel_change(a, b):
    return torch.linalg.vector_norm((a - b).flatten(1), dim=1) / (torch.linalg.vector_norm(b.flatten(1), dim=1) + 1e-30)


STATUS = {0: "steady", 1: "extinct", 2: "nonfinite", 3: "not_settled"}


@torch.inference_mode()
def polish_batch(u0, v0, F, k, s, Du, Dv, device, log, tag=""):
    """u0, v0: (B,N,N) numpy; F, k: (B,). Returns final fields + per-field status / extra steps / final change / residual."""
    B = len(F)
    u = torch.as_tensor(u0, dtype=torch.float64, device=device); v = torch.as_tensor(v0, dtype=torch.float64, device=device)
    Ft = torch.as_tensor(F, dtype=torch.float64, device=device).view(B, 1, 1)
    Fk = Ft + torch.as_tensor(k, dtype=torch.float64, device=device).view(B, 1, 1)
    out_u, out_v = np.array(u0, np.float64), np.array(v0, np.float64)
    status = np.full(B, 3, np.int8); extra = np.zeros(B, np.int64); fchange = np.full(B, np.nan); fres = np.full(B, np.nan)
    act = np.arange(B); streak = torch.zeros(B, dtype=torch.int64, device=device); snap = v.clone(); t = 0; t0 = time.time()
    while len(act) and t < s["max_steps"]:
        n = min(s["window"], s["max_steps"] - t)
        u, v = euler(u, v, Ft, Fk, n, Du, Dv); t += n
        ch = rel_change(v, snap); rs = residual(u, v, Ft, Fk, Du, Dv)
        fin = torch.isfinite(u).flatten(1).all(1) & torch.isfinite(v).flatten(1).all(1)
        ext = fin & (v.flatten(1).amax(1) < s["extinct_tol"])
        quiet = fin & ~ext & (ch < s["tol_change"]) & (rs < s["tol_res"])
        streak = torch.where(quiet, streak + 1, torch.zeros_like(streak))
        done = (streak >= s["patience"]) | ext | ~fin
        if t >= s["max_steps"]: done = torch.ones_like(done)
        dn = done.cpu().numpy()
        if dn.any():
            ids = act[dn]
            st = np.where(~fin.cpu().numpy()[dn], 2, np.where(ext.cpu().numpy()[dn], 1, np.where((streak >= s["patience"]).cpu().numpy()[dn], 0, 3)))
            status[ids] = st; extra[ids] = t; fchange[ids] = ch.cpu().numpy()[dn]; fres[ids] = rs.cpu().numpy()[dn]
            out_u[ids] = u[done].cpu().numpy(); out_v[ids] = v[done].cpu().numpy()
            keep = ~done
            u, v, Ft, Fk, streak = u[keep], v[keep], Ft[keep], Fk[keep], streak[keep]; act = act[~dn]
        snap = v.clone()
        log(f"  {tag} +{t:>7d} steps: {len(act):5d}/{B} still settling | steady {int((status == 0).sum()):5d} extinct {int((status == 1).sum())} "
            f"| {time.time() - t0:6.0f}s")
    return out_u, out_v, status, extra, fchange, fres


def settings_hash(s, src_id):
    return hashlib.md5(json.dumps([s, src_id], sort_keys=True).encode()).hexdigest()[:10]


def dataset_md5(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""): h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ run
def run(a, s, device, log):
    src = np.load(a.dataset, allow_pickle=False); keys = src.files
    cfg = json.loads(str(src["config_json"])); Du, Dv = cfg["solver"]["Du"], cfg["solver"]["Dv"]
    assert cfg["solver"]["dt"] == 1.0 and cfg["solver"]["dx"] == 1.0, "polish assumes dt = dx = 1 (as generated)"
    n = len(src["F"]); src_id = dataset_md5(a.dataset); sh = settings_hash(s, src_id)
    parts = os.path.join(a.out, "polish_parts"); os.makedirs(parts, exist_ok=True)
    log(f"source {a.dataset}: {n} samples (md5 {src_id}) | settings {s} | device {device}")
    U, V, F, K = src["u"], src["v"], src["F"], src["k"]
    for p0 in range(0, n, s["batch"]):
        path = os.path.join(parts, f"part_{p0 // s['batch']:03d}.npz")
        if os.path.exists(path):
            z = np.load(path)
            if str(z["settings_hash"]) == sh: log(f"  part {p0 // s['batch']} already done -> skipped"); continue
        sl = slice(p0, p0 + s["batch"])
        res = polish_batch(U[sl], V[sl], F[sl], K[sl], s, Du, Dv, device, log, tag=f"part {p0 // s['batch']}")
        np.savez(path, idx=np.arange(n)[sl], u=res[0].astype(np.float32), v=res[1].astype(np.float32), status=res[2],
                 extra=res[3], fchange=res[4], fres=res[5], settings_hash=np.array(sh))
    # ---- assemble, re-apply the generator's QC, write the polished dataset
    P = [np.load(os.path.join(parts, f"part_{i:03d}.npz")) for i in range((n + s["batch"] - 1) // s["batch"])]
    u = np.concatenate([p["u"] for p in P]); v = np.concatenate([p["v"] for p in P])
    status = np.concatenate([p["status"] for p in P]); extra = np.concatenate([p["extra"] for p in P])
    fchange = np.concatenate([p["fchange"] for p in P]); fres = np.concatenate([p["fres"] for p in P])
    log("re-applying generator QC (bounds, extinct/uniform, morphology) ...")
    qc_cfg = copy.deepcopy(cfg)
    ev = {key: [] for key in ("desc", "label", "reason", "umin", "umax", "vmin", "vmax")}
    for c0 in range(0, n, 1000):
        sl = slice(c0, c0 + 1000); m = len(u[sl])
        info = dict(finite=np.isfinite(u[sl]).all((1, 2)) & np.isfinite(v[sl]).all((1, 2)), converged=status[sl] == 0,
                    steps=src["q_steps"][sl] + extra[sl], final_change=fchange[sl])
        e = gs.evaluate(u[sl].astype(np.float64), v[sl].astype(np.float64), info, qc_cfg)
        for key in ev: ev[key].append(e[key])
    ev = {key: np.concatenate(val) for key, val in ev.items()}
    res32 = gs.stationarity_residual(u.astype(np.float64), v.astype(np.float64), F, K)       # from stored float32 fields
    keep = (status == 0) & (ev["reason"] == 0) & np.isin(ev["label"], gs.PATTERN_IDS)
    reasons = {STATUS[c]: int((status == c).sum()) for c in STATUS}
    reasons["failed_generator_qc_after_settling"] = int(((status == 0) & ~keep).sum())
    log(f"outcome: {reasons} -> kept {int(keep.sum())}/{n}")
    out = {}
    for key in keys:
        arr = src[key]
        out[key] = arr[keep] if (arr.ndim >= 1 and arr.shape[0] == n) else arr
    out.update(u=u[keep], v=v[keep], label=ev["label"][keep].astype(np.int8), desc=ev["desc"][keep], q_reason=ev["reason"][keep],
               q_umin=ev["umin"][keep], q_umax=ev["umax"][keep], q_vmin=ev["vmin"][keep], q_vmax=ev["vmax"][keep],
               q_converged=np.ones(int(keep.sum()), bool), q_steps=(src["q_steps"] + extra)[keep].astype(np.int32),
               q_final_change=fchange[keep].astype(np.float32), q_residual=res32[keep].astype(np.float32),
               polish_extra_steps=extra[keep].astype(np.int32), polish_residual_f64=fres[keep].astype(np.float64),
               parent_index=np.flatnonzero(keep).astype(np.int32))
    D = dict(u=out["u"], v=out["v"], split=out["split"])
    norm = gs.compute_norm(D, cfg)
    old_label = src["label"]
    lab_change = {f"{gs.LABELS[a_]}->{gs.LABELS[b_]}": int(c) for (a_, b_), c in
                  zip(*np.unique(np.stack([old_label[keep], ev["label"][keep]], 1), axis=0, return_counts=True)) if a_ != b_}
    polish = dict(settings=s, source=a.dataset, source_md5=src_id, n_source=n, n_kept=int(keep.sum()), outcome=reasons,
                  extra_steps_median=float(np.median(extra[keep])) if keep.any() else None,
                  extra_steps_max=int(extra[keep].max()) if keep.any() else None,
                  label_changes=lab_change, script_md5=hashlib.md5(open(__file__, "rb").read()).hexdigest())
    cfg2 = copy.deepcopy(cfg); cfg2["polish"] = polish; cfg2["version"] = "gs-dataset-v1.2-polished"
    summ = json.loads(str(src["summary_json"]))
    sp = out["split"]; lab = out["label"]
    summ2 = dict(version="gs-dataset-v1.2-polished", parent_summary=summ, polish=polish, n_samples=int(keep.sum()),
                 n_target=summ.get("n_target"), n_simulated_final=summ.get("n_simulated_final"), n_pilot_simulations=summ.get("n_pilot_simulations"),
                 n_rejected=int(summ.get("n_rejected", 0)) + int((~keep).sum()),
                 rejected_by_reason={**summ.get("rejected_by_reason", {}), **{f"polish_{k_}": v_ for k_, v_ in reasons.items() if k_ != "steady" and v_}},
                 by_morphology={gs.LABELS[i]: int((lab == i).sum()) for i in range(len(gs.LABELS)) if (lab == i).any()},
                 by_split={**{gs.SPLIT_NAMES[i]: int((sp == i).sum()) for i in range(4)}, "buffer_excluded": int((sp == -1).sum())},
                 n_nonconverged=0, residual=dict(max=float(res32[keep].max()), median=float(np.median(res32[keep])),
                                                 threshold=cfg["qc"].get("max_residual")))
    out["config_json"] = np.array(json.dumps(cfg2, default=gs._json_default))
    out["summary_json"] = np.array(json.dumps(summ2, default=gs._json_default))
    out["norm_json"] = np.array(json.dumps(norm))
    out["version"] = np.array("gs-dataset-v1.2-polished")
    path = os.path.join(a.out, "gs_dataset.npz"); np.savez_compressed(path, **out)
    json.dump(summ2, open(os.path.join(a.out, "polish_report.json"), "w"), indent=2, default=gs._json_default)
    log(f"saved {path} ({os.path.getsize(path) / 1e6:.0f} MB): {int(keep.sum())} steady samples | splits {summ2['by_split']}")
    log(f"morphology {summ2['by_morphology']}")
    log("next: python polish_dataset.py verify --dataset " + path)


# ------------------------------------------------------------------ verify (acceptance test)
@torch.inference_mode()
def verify(a, device, log):
    d = gs.load_dataset(a.dataset); cfg = d["config"]; Du, Dv = cfg["solver"]["Du"], cfg["solver"]["Dv"]
    n = len(d["F"]); rng = np.random.default_rng(a.seed); idx = np.sort(rng.choice(n, min(a.n, n), replace=False))
    log(f"verify: {len(idx)} random fields of {n}, +{a.steps} steps (seed {a.seed}) on {device}")
    u0, v0 = d["u"][idx].astype(np.float64), d["v"][idx].astype(np.float64)
    u = torch.as_tensor(u0, device=device); v = torch.as_tensor(v0, device=device)
    Ft = torch.as_tensor(d["F"][idx], device=device).view(-1, 1, 1); Fk = Ft + torch.as_tensor(d["k"][idx], device=device).view(-1, 1, 1)
    t0 = time.time()
    for c in range(0, a.steps, 10_000):
        u, v = euler(u, v, Ft, Fk, min(10_000, a.steps - c), Du, Dv)
        log(f"  +{min(c + 10_000, a.steps)} steps ({time.time() - t0:.0f}s)")
    ch = rel_change(v, torch.as_tensor(v0, device=device)).cpu().numpy(); vmax = v.flatten(1).amax(1).cpu().numpy()
    rs = residual(u, v, Ft, Fk, Du, Dv).cpu().numpy()
    labs = np.array([gs.LABELS.index(gs.classify(gs.describe(x), cfg["qc"])) for x in v.cpu().numpy()])
    changed = labs != d["label"][idx]
    r = dict(n=int(len(idx)), steps=a.steps, extinct=int((vmax < 1e-5).sum()), label_changed=int(changed.sum()),
             rel_change_median=float(np.median(ch)), rel_change_p95=float(np.percentile(ch, 95)), rel_change_max=float(ch.max()),
             frac_change_gt_5pct=float(np.mean(ch > 0.05)), residual_after_median=float(np.median(rs)))
    r["PASS"] = bool(r["rel_change_median"] < 0.01 and r["frac_change_gt_5pct"] <= 0.05 and r["extinct"] == 0)
    for k_, v_ in r.items(): log(f"  {k_:22s} {v_}")
    log("ACCEPTANCE TEST " + ("PASSED" if r["PASS"] else "FAILED") + "  (needs median change < 1%, <= 5% of fields > 5%, 0 extinct)")
    json.dump(r, open(os.path.join(os.path.dirname(a.dataset), "verify_report.json"), "w"), indent=2)
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["run", "verify"]); p.add_argument("--dataset", required=True); p.add_argument("--out", default="gs_output_v12")
    for k_, v_ in DEFAULTS.items(): p.add_argument("--" + k_.replace("_", "-"), type=type(v_), default=v_)
    p.add_argument("--n", type=int, default=300); p.add_argument("--steps", type=int, default=100_000); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device"); p.add_argument("--allow-cpu", action="store_true", help="run without a GPU (very slow; for testing)")
    a = p.parse_args()
    device = torch.device(a.device) if a.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not a.allow_cpu:
        raise SystemExit("No CUDA GPU visible to PyTorch. Install the CUDA build of PyTorch (PHASE3_GUIDE.md step 2) "
                         "and check torch.cuda.is_available(); or pass --allow-cpu (days, not hours, for 12,000 fields).")
    torch.backends.cuda.matmul.allow_tf32 = False
    os.makedirs(a.out if a.cmd == "run" else os.path.dirname(a.dataset) or ".", exist_ok=True)
    logf = open(os.path.join(a.out if a.cmd == "run" else os.path.dirname(a.dataset) or ".", f"polish_{a.cmd}.log"), "a")
    def log(*m):
        s_ = " ".join(str(x) for x in m); print(s_, flush=True); logf.write(s_ + "\n"); logf.flush()
    if a.cmd == "run": run(a, {k_: getattr(a, k_) for k_ in DEFAULTS}, device, log)
    else: verify(a, device, log)


if __name__ == "__main__":
    main()
