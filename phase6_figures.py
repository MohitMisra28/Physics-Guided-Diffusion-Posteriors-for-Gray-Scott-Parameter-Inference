#!/usr/bin/env python3
"""Phase 6: paper figures and tables from the saved Phase 5/6 results (no test-time tuning, nothing re-fitted).

    python phase6_figures.py --dataset gs_output_v12/gs_dataset.npz              # figures 1-5 + tables (CPU, ~1 min)
    python phase6_figures.py --dataset gs_output_v12/gs_dataset.npz --samples    # also figure 6 (GPU, ~1 min)

Inputs (all already on disk):
    results/phase5_compare.json, results/phase6_analysis.json, results/{method}_{split}_per_sample.npz
    figure 6 only: models/ddpm/best_ema.pt, models/phase5_config.json, audit_out/eval_index_test_ood_r0.001.npz
    figure 7 only: results/shift/shift_compare.json (amendment 4; skipped if absent)
Outputs: figures/fig{0..7}_*.pdf and .png, figures/tables.md

Figures
    0  dataset       the (F, k) box: every simulation coloured by split, plus one typical v field per morphology
    1  attribution   A1 - A0 and A1 - A3 per condition (mean paired difference, cluster CI), both splits
    2  residual      median stationarity residual of the samples per condition: A0, A1, A3
    3  methods       median box error per condition: A1, A0, cnn_ens, pinn, cnn_pinn (paired rows, cluster CI)
    4  morphology    median box error per morphology (groups with >= 10 fields): A1, A0, cnn_ens, pinn
    5  calibration   cov90 for F and k per condition: A1, A0, cnn_ens (nominal 0.90)
    6  samples       two test_ood fields: truth, observation, one A0 and one A1 posterior sample of v AND of the never-
                     observed u (with each sample's relative error), and the 16
                     per-sample (F, k) estimates of A0 and A1. Uses exactly the evaluation seeds, so the plotted
                     posterior is the one that was scored; the script checks this against the saved per-sample file.
    7  shift         median box error on a random mask vs a regular sensor grid of equal coverage (amendment 4)

Restyled 1 Nov 2026 for the paper: serif text (STIX, ships with matplotlib), larger type, panel letters, direction
labels. Only presentation changed; every plotted number is read from the same files by the same code as before.

Colour: three validated categorical slots (blue = A1, orange = A0, aqua = cnn_ens); every other method is drawn in
grey ink with its own marker. Every series also has its own marker shape and a legend, so nothing relies on colour.
"""
import argparse, json, os
import numpy as np

COND_ORDER = ((0.01, 1.0), (0.01, 0.5), (0.01, 0.1), (0.01, 0.03), (0.03, 1.0), (0.03, 0.1), (0.1, 1.0), (0.1, 0.1))
SPLITS = ("test_interp", "test_ood")
SPLIT_TITLE = dict(test_interp="Interpolation split", test_ood="Out-of-distribution split")
LETTERS = "abcdefgh"
INK = dict(primary="#0b0b0b", secondary="#52514e", muted="#898781", grid="#e1e0d9", axis="#c3c2b7", surface="#fcfcfb")
STYLE = {   # name -> (label, colour, marker)
    "ddpm_A1": ("DDPM + physics (A1)", "#2a78d6", "o"),
    "ddpm_A0": ("DDPM, obs. only (A0)", "#eb6834", "s"),
    "cnn_ens": ("CNN ensemble", "#1baf7a", "D"),
    "ddpm_A3": ("DDPM + random dir. (A3)", INK["secondary"], "^"),
    "pinn": ("PINN", INK["secondary"], "v"),
    "cnn_pinn": ("CNN$\\rightarrow$PINN", INK["muted"], "P"),
}
MIN_FIELDS = 10


def plain(m):
    """Series label without mathtext (for tables.md)."""
    return STYLE.get(m, (m,))[0].replace("$\\rightarrow$", "→")


def cond_label(nz, fr):
    return f"{nz * 100:g}% / {fr * 100:g}%"


def ckey(nz, fr):
    return f"{nz:g}|{fr:g}"


# ======================================================================= style
def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5,
        "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.unicode_minus": True, "axes.edgecolor": INK["axis"], "axes.linewidth": 0.8,
        "axes.labelcolor": INK["secondary"], "xtick.color": INK["muted"], "ytick.color": INK["muted"],
        "text.color": INK["primary"], "axes.titlecolor": INK["primary"], "xtick.labelcolor": INK["secondary"],
        "ytick.labelcolor": INK["secondary"], "axes.spines.top": False, "axes.spines.right": False,
        "axes.facecolor": INK["surface"], "figure.facecolor": "white", "savefig.dpi": 300, "pdf.fonttype": 42,
        "legend.frameon": False, "axes.grid": False,
    })
    return plt


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return os.path.join(out, f"{name}.pdf")


def panel_title(ax, i, text, pad=6.0):
    """'(a) Interpolation split' style title, left-aligned, letter in bold."""
    ax.set_title(f"$\\bf{{({LETTERS[i]})}}$  {text}", loc="left", pad=pad)


def direction_note(ax, ref, left, right, y=1.0):
    """Small arrows above the axis telling the reader which side of `ref` is better/worse."""
    from matplotlib.transforms import blended_transform_factory
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    kw = dict(transform=tr, fontsize=7.5, color=INK["secondary"], va="bottom", style="italic")
    ax.text(ref, y + 0.005, f"$\\leftarrow$ {left}  ", ha="right", **kw)
    ax.text(ref, y + 0.005, f"  {right} $\\rightarrow$", ha="left", **kw)


def dot_rows(ax, labels, series, logx=False, ref=None, xlabel=""):
    """Horizontal dot plot: one row per label, series dodged vertically.
    series: list of (name, values, lo, hi) with lo/hi None for no interval. Missing values (nan) are skipped."""
    n, k = len(labels), len(series)
    dodge = np.linspace(-0.27, 0.27, k) if k > 1 else np.zeros(1)
    for r in range(n):
        if r % 2 == 0: ax.axhspan(r - 0.5, r + 0.5, color="#f3f2ee", zorder=0, lw=0)
    if ref is not None: ax.axvline(ref, color=INK["muted"], lw=0.9, ls=(0, (3, 2)), zorder=1)
    seen = []
    for j, (name, val, lo, hi) in enumerate(series):
        lab, col, mk = STYLE.get(name, (name, INK["secondary"], "o"))
        seen += [np.asarray(x, float) for x in (val, lo, hi) if x is not None]
        y = np.arange(n) + dodge[j]
        val = np.asarray(val, float)
        if lo is not None:
            lo, hi = np.asarray(lo, float), np.asarray(hi, float)
            ok = np.isfinite(lo) & np.isfinite(hi)
            ax.hlines(y[ok], lo[ok], hi[ok], color=col, lw=1.6, zorder=2)
        ok = np.isfinite(val)
        ax.plot(val[ok], y[ok], ls="none", marker=mk, ms=5, mfc=col, mec="white", mew=0.8, color=col, zorder=3, label=lab)
    ax.set_yticks(np.arange(n)); ax.set_yticklabels(labels); ax.set_ylim(n - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter
    if logx:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}")); ax.xaxis.set_minor_formatter(NullFormatter())
        allv = np.concatenate(seen); allv = allv[np.isfinite(allv) & (allv > 0)]
        if len(allv):                                     # start the axis at a labelled tick (1 or 3 x 10^n) below the data
            e = np.floor(np.log10(allv.min())); left = 3 * 10 ** e if 3 * 10 ** e <= allv.min() else 10 ** e
            ax.set_xlim(left=left * 0.92)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(axis="x", color=INK["grid"], lw=0.6, zorder=0); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel)


def finish(fig, axes, ncol, xlabel=None, labels=None):
    """Shared x label and one legend under the panels (offsets in inches, so they hold for any figure height)."""
    axes = list(np.ravel(axes))
    h, l = axes[0].get_legend_handles_labels()
    H = fig.get_figheight()
    fig.tight_layout(rect=(0, 0.62 / H, 1, 1), w_pad=2.5)
    if xlabel: fig.text(0.5, 0.40 / H, xlabel, ha="center", va="center", color=INK["secondary"], fontsize=9)
    fig.legend(h, labels or l, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, 0.0), handletextpad=0.4, columnspacing=1.6)


# ======================================================================= data
def per_condition(rep, pair):
    """(labels, mean, lo, hi) for a paired comparison from phase5_compare.json (missing -> nan)."""
    pc = rep.get(pair, {}).get("per_condition", {})
    m, lo, hi = [], [], []
    for nz, fr in COND_ORDER:
        r = pc.get(ckey(nz, fr))
        m.append(r["mean"] if r else np.nan); lo.append(r["ci_mean"][0] if r else np.nan); hi.append(r["ci_mean"][1] if r else np.nan)
    return np.array(m), np.array(lo), np.array(hi)


def method_medians(results, split, box, methods, ref="ddpm_A1", n_boot=500):
    """Median failure-inclusive box error per condition on the reference method's rows (fingerprint-checked)."""
    import phase6_analysis as P6
    data = {m: P6.load_method(os.path.join(results, f"{m}_{split}_per_sample.npz"), box)
            for m in methods if os.path.exists(os.path.join(results, f"{m}_{split}_per_sample.npz"))}
    if ref not in data: raise SystemExit(f"{ref} per-sample results for {split} are required")
    al = P6.align(data, sorted(data[ref]["pos"]), lambda *a: None)
    out = {}
    for m, A in al.items():
        med, lo, hi = [], [], []
        for nz, fr in COND_ORDER:
            sel = np.isclose(A["noise"], nz) & np.isclose(A["frac"], fr)
            if not sel.any(): med.append(np.nan); lo.append(np.nan); hi.append(np.nan); continue
            med.append(float(np.median(A["err"][sel])))
            ci = P6.cluster_ci(A["err"][sel], A["idx"][sel], stat=np.median, n_boot=n_boot); lo.append(ci[0]); hi.append(ci[1])
        out[m] = (np.array(med), np.array(lo), np.array(hi))
    return out


# ======================================================================= figures 1-5
def fig_attribution(plt, cmp, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.7), sharey=True)
    labels = [cond_label(*c) for c in COND_ORDER]
    for i, (ax, split) in enumerate(zip(axes, SPLITS)):
        rep = cmp[split]
        series = [("ddpm_A0", *per_condition(rep, "ddpm_A1 - ddpm_A0"))]
        if "ddpm_A1 - ddpm_A3" in rep: series.append(("ddpm_A3", *per_condition(rep, "ddpm_A1 - ddpm_A3")))
        dot_rows(ax, labels, series, ref=0.0)
        panel_title(ax, i, SPLIT_TITLE[split], pad=16)
        direction_note(ax, 0.0, "A1 better", "A1 worse")
    axes[1].tick_params(axis="y", labelleft=False)
    axes[0].set_ylabel("noise / coverage")
    n = len(axes[0].get_legend_handles_labels()[1])
    finish(fig, axes, 2, "difference in box error, A1 minus comparison arm (mean over fields, 95% cluster-bootstrap CI)",
           ["A1 − A0  (vs. observation-only guidance)", "A1 − A3  (vs. random direction of equal size)"][:n])
    return save(fig, out, "fig1_attribution")


def fig_residual(plt, cmp, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6), sharey=True, sharex=True)
    labels = [cond_label(*c) for c in COND_ORDER]
    for i, (ax, split) in enumerate(zip(axes, SPLITS)):
        D = cmp[split]["diagnostics"]; series = []
        for arm in ("A0", "A3", "A1"):
            v = [D.get(f"{arm}|{ckey(*c)}", {}).get("residual", np.nan) for c in COND_ORDER]
            if np.isfinite(v).any(): series.append((f"ddpm_{arm}", v, None, None))
        dot_rows(ax, labels, series, logx=True)
        panel_title(ax, i, SPLIT_TITLE[split])
    axes[1].tick_params(axis="y", labelleft=False); axes[0].set_ylabel("noise / coverage")
    finish(fig, axes, 3, "median stationarity residual of the posterior samples (log scale; lower = closer to a steady state)")
    return save(fig, out, "fig2_residual")


def fig_methods(plt, meds, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.9), sharey=True)
    labels = [cond_label(*c) for c in COND_ORDER]
    order = ("ddpm_A1", "ddpm_A0", "cnn_ens", "pinn", "cnn_pinn")
    for i, (ax, split) in enumerate(zip(axes, SPLITS)):
        series = [(m, *meds[split][m]) for m in order if m in meds[split]]
        dot_rows(ax, labels, series, logx=True)
        panel_title(ax, i, SPLIT_TITLE[split])
    axes[1].tick_params(axis="y", labelleft=False); axes[0].set_ylabel("noise / coverage")
    finish(fig, axes, 5, "median box error over fields, failures included, 95% cluster-bootstrap CI (log scale; lower is better)")
    return save(fig, out, "fig3_methods")


def fig_morphology(plt, ana, out):
    order = ("ddpm_A1", "ddpm_A0", "cnn_ens", "pinn")
    groups = {s: [(g, v) for g, v in ana[s]["morphology"]["groups"].items() if v["n_fields"] >= MIN_FIELDS] for s in SPLITS}
    nrow = max(len(v) for v in groups.values())
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 0.55 * nrow + 1.5))
    for i, (ax, split) in enumerate(zip(axes, SPLITS)):
        G = groups[split]
        labels = [f"{g.replace('_', ' ')} ({v['n_fields']})" for g, v in G]
        series = [(m, [v["median_box_err"].get(m, np.nan) for _, v in G], None, None) for m in order]
        dot_rows(ax, labels, series, logx=True)
        panel_title(ax, i, SPLIT_TITLE[split])
    axes[0].set_ylabel("pattern type (fields)")
    finish(fig, axes, 4, "median box error, pooled over the 8 conditions (log scale; lower is better)")
    return save(fig, out, "fig4_morphology")


def fig_calibration(plt, ana, out):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.8), sharey=True, sharex=True)
    labels = [cond_label(*c) for c in COND_ORDER]
    order = ("ddpm_A1", "ddpm_A0", "cnn_ens")
    for i, split in enumerate(SPLITS):
        pm = ana[split]["calibration"]["per_method"]
        for j, par in enumerate(("F", "k")):
            ax = axes[i, j]
            series = [(m, [pm[m].get(ckey(*c), {}).get(f"cov90_{par}", np.nan) if m in pm else np.nan for c in COND_ORDER], None, None)
                      for m in order if m in pm]
            dot_rows(ax, labels, series, ref=0.9)
            panel_title(ax, 2 * i + j, f"{SPLIT_TITLE[split]}, ${par}$", pad=16)
            direction_note(ax, 0.9, "intervals too narrow", "too wide")
            if j: ax.tick_params(axis="y", labelleft=False)
    for ax in axes.flat: ax.set_xlim(0.25, 1.0)
    finish(fig, axes, 3, "fraction of true values inside the 90% posterior interval (dashed line: nominal 0.90)")
    return save(fig, out, "fig5_calibration")


# ======================================================================= figure 0 (dataset) and figure 7 (sensor grid)
SPLIT_STYLE = (("train", 0, "#c3c2b7", "training"), ("val", 1, "#898781", "validation"),
               ("test_interp", 2, "#2a78d6", "test, interpolation"), ("test_ood", 3, "#eb6834", "test, out of distribution"),
               ("buffer", -1, "#e1e0d9", "buffer (unused)"))
EXAMPLE_TYPES = ("spots", "spot_array", "stripes", "labyrinth", "maze", "holes")


def dataset_examples(d, label_names, min_count=20):
    """One typical training field per morphology: the field nearest (in box units) to that morphology's median (F, k).
    Deterministic; morphologies with fewer than min_count training fields are skipped."""
    box = d["config"]["box"]; wF, wk = box["F"][1] - box["F"][0], box["k"][1] - box["k"][0]
    F, k, lab, sp = (np.asarray(d[x]) for x in ("F", "k", "label", "split"))
    out = []
    for name in EXAMPLE_TYPES:
        if name not in label_names: continue
        sel = np.flatnonzero((lab == label_names.index(name)) & (sp == 0))
        if len(sel) < min_count: continue
        mF, mk = np.median(F[sel]), np.median(k[sel])
        i = int(sel[np.argmin(np.hypot((F[sel] - mF) / wF, (k[sel] - mk) / wk))])
        out.append(dict(name=name, i=i, F=float(F[i]), k=float(k[i])))
    return out


def fig_dataset(plt, d, label_names, out):
    """(a) every simulation in the (k, F) box coloured by split; (b) one typical v field per morphology, numbered on (a)."""
    box = d["config"]["box"]; F, k, sp = np.asarray(d["F"]), np.asarray(d["k"]), np.asarray(d["split"])
    ex = dataset_examples(d, label_names)
    fig = plt.figure(figsize=(7.0, 3.9))
    gs = fig.add_gridspec(1, 2, width_ratios=(1.0, 1.25), wspace=0.18, left=0.09, right=0.99, top=0.85, bottom=0.27)
    ax = fig.add_subplot(gs[0, 0])
    for name, code, col, lab in SPLIT_STYLE:
        m = sp == code
        if m.any(): ax.scatter(k[m], F[m], s=2.2, color=col, lw=0, rasterized=True, label=f"{lab} ({int(m.sum()):,})", zorder=2 if code >= 2 else 1)
    for j, e in enumerate(ex):
        ax.plot(e["k"], e["F"], marker="o", ms=9, mfc="white", mec=INK["primary"], mew=0.9, zorder=4)
        ax.text(e["k"], e["F"], str(j + 1), ha="center", va="center", fontsize=7, zorder=5)
    ax.set_xlim(*box["k"]); ax.set_ylim(*box["F"]); ax.set_xlabel("kill rate $k$"); ax.set_ylabel("feed rate $F$")
    ax.grid(color=INK["grid"], lw=0.5); ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.5, markerscale=3.5, handletextpad=0.2, columnspacing=1.0)
    panel_title(ax, 0, "Simulations in the parameter box", pad=18)
    cmap = blue_cmap()
    ncol = 3; nrow = max(1, int(np.ceil(len(ex) / ncol)))
    inner = gs[0, 1].subgridspec(nrow, ncol, wspace=0.08, hspace=0.32)
    for j, e in enumerate(ex):
        a = fig.add_subplot(inner[j // ncol, j % ncol]); a.imshow(np.asarray(d["v"][e["i"]], float), cmap=cmap, interpolation="nearest")
        a.set_xticks([]); a.set_yticks([]); [q.set_visible(False) for q in a.spines.values()]
        a.set_title(f"{j + 1}  {e['name'].replace('_', ' ')}", fontsize=8.5, pad=2.5)
        a.text(0.5, -0.04, f"$F$={e['F']:.4f}, $k$={e['k']:.4f}", transform=a.transAxes, ha="center", va="top", fontsize=6.8, color=INK["secondary"])

    if ex:
        x0 = gs[0, 1].get_position(fig).x0; y1 = ax.get_position().y1
        fig.text(x0, y1 + 18 / 72 / fig.get_figheight(), "$\\bf{(b)}$  Typical steady states ($v$), one training field per pattern type", ha="left", va="bottom",
                 fontsize=plt.rcParams["axes.titlesize"])
    return save(fig, out, "fig0_dataset")


SHIFT_METHODS = ("ddpm_A1", "cnn_ens", "pinn")


def fig_shift(plt, rep, out):
    """Median box error with a random mask (open marker) and a regular grid of equal coverage (filled), per method."""
    rows = [(s, m) for s in (2, 4) for m in SHIFT_METHODS if any(m in rep.get(f"stride{s}", {}).get(sp, {}) for sp in SPLITS)]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 0.42 * len(rows) + 1.55), sharey=True)
    ylab = [f"{STYLE[m][0].split(' (')[0]}, {100 / s ** 2:g}%" for s, m in rows]
    for i, (ax, split) in enumerate(zip(axes, SPLITS)):
        for r, (s, m) in enumerate(rows):
            e = rep.get(f"stride{s}", {}).get(split, {}).get(m)
            if r % 2 == 0: ax.axhspan(r - 0.5, r + 0.5, color="#f3f2ee", zorder=0, lw=0)
            if not e: continue
            lab, col, mk = STYLE[m]
            for key, dy, filled in (("random", -0.14, False), ("stride", 0.14, True)):
                lo, hi = e[f"ci_median_{key}"]; ax.hlines(r + dy, lo, hi, color=col, lw=1.3, zorder=2)
                ax.plot(e[f"median_{key}"], r + dy, ls="none", marker=mk, ms=6, mfc=col if filled else "white", mec=col, mew=1.3, zorder=3)
            ax.annotate("", xy=(e["median_stride"], r + 0.14), xytext=(e["median_random"], r - 0.14),
                        arrowprops=dict(arrowstyle="-|>", color=INK["muted"], lw=0.8, shrinkA=4, shrinkB=4), zorder=1)
        if len(rows) > 3: ax.axhline(2.5, color=INK["axis"], lw=0.8)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels(ylab); ax.set_ylim(len(rows) - 0.5, -0.5); ax.tick_params(axis="y", length=0)
        ax.set_xscale("log")
        from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0))); ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter()); ax.grid(axis="x", color=INK["grid"], lw=0.6); ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False); panel_title(ax, i, SPLIT_TITLE[split])
    axes[0].set_ylabel("method, coverage")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="none", marker="o", ms=6, mfc="white", mec=INK["secondary"], mew=1.3),
         Line2D([], [], ls="none", marker="o", ms=6, mfc=INK["secondary"], mec=INK["secondary"], mew=1.3)]
    H = fig.get_figheight(); fig.tight_layout(rect=(0, 0.62 / H, 1, 1), w_pad=2.5)
    fig.text(0.5, 0.40 / H, "median box error at 1% noise, 95% bootstrap CI (log scale); arrow: random mask $\\rightarrow$ grid",
             ha="center", va="center", color=INK["secondary"], fontsize=9)
    fig.legend(h, ["random pixel mask", "regular sensor grid (same coverage)"], loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    return save(fig, out, "fig7_shift")


# ======================================================================= figure 6 (posterior samples)
def draw_posterior(model, diff, ck, cfg, u, v, idx, cond, device):
    """Exactly the evaluation sampler for one field: same x_T, eta noise and random streams as run_phase5 eval.
    Returns per-arm dict(u, v, est) with est (S,2) per-sample (F, k), plus the observation (yv, M)."""
    import torch
    import posterior as P
    from inverse_task import observe, model_input
    from ddpm import from_model
    norm = ck["norm"]; N = ck["model_cfg"]["size"]
    _, yv, M = observe(u[None], v[None], np.array([idx]), cond[0], cond[1], obs_seed=0)
    X = model_input(yv, M, norm["v_lo"], norm["v_hi"])
    out = dict(yv=yv[0], M=M[0])
    for arm in ("A0", "A1"):
        c = P.arm_config(arm, cfg["zeta"], cfg["lam"], {**cfg["base"]}); S = c["n_samples"]
        xT = P.initial_noise(c["seed"], 0, idx, S, (2, N, N)).to(device)
        y = torch.as_tensor(np.repeat(X[:, 0], S, 0), device=device); m = torch.as_tensor(np.repeat(X[:, 1], S, 0), device=device)
        nz = P.StepNoise(c["seed"], 0, [idx], S, (2, N, N)) if c["eta"] > 0 else None
        x = P.guided_sample(model, diff, xT, y, m, norm, c["zeta"], c["lam_phys"], c["lam_smooth"], c["steps"], c["mode"],
                            spacing=c["spacing"], eta=c["eta"], noise=nz)
        us, vs = from_model(x.cpu().numpy(), norm)
        out[arm] = dict(u=us, v=vs, est=P.readout(us, vs))
    return out


def blue_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])


def orange_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("seq_orange", ["#fdebe0", "#f6b48f", "#eb6834", "#b8461b", "#6e260b"])


def fig_samples(plt, panels, box, out):
    """panels: list of dict(title, v_true, u_true, F, k, post) with post from draw_posterior.
    Per example: a v row (observed species) and a u row (never observed), plus the 16 per-sample (F, k) errors."""
    wF, wk = box["F"][1] - box["F"][0], box["k"][1] - box["k"][0]
    cmaps = dict(v=blue_cmap(), u=orange_cmap()); cmaps["v"].set_bad("#e1e0d9")
    n = len(panels); H = 2.45 * n + 0.75
    fig = plt.figure(figsize=(7.0, H))
    outer = fig.add_gridspec(n, 2, width_ratios=(4.0, 1.5), wspace=0.33, hspace=0.30,
                             left=0.075, right=0.985, top=1 - 0.30 / H, bottom=0.62 / H)
    rel = lambda x, t: float(np.sqrt(np.mean((x - t) ** 2)) / np.ptp(t))
    sc_axes = []
    for r, p in enumerate(panels):
        inner = outer[r, 0].subgridspec(2, 4, wspace=0.05, hspace=0.06)
        for row, sp in enumerate(("v", "u")):
            tru = p[f"{sp}_true"]; lo, hi = float(tru.min()), float(tru.max())
            if sp == "v":
                obs = np.where(p["post"]["M"], p["post"]["yv"], np.nan)
                second = (obs, "observed $v$")
            else:
                second = (None, "")
            ims = [(tru, f"true"), second, (p["post"]["A0"][sp][0], "A0 sample"), (p["post"]["A1"][sp][0], "A1 sample")]
            for c, (img, t) in enumerate(ims):
                ax = fig.add_subplot(inner[row, c]); ax.set_xticks([]); ax.set_yticks([])
                for q in ax.spines.values(): q.set_visible(False)
                if img is None:
                    ax.set_facecolor("#f3f2ee"); ax.text(0.5, 0.5, "$u$ is never\nobserved", ha="center", va="center",
                                                         transform=ax.transAxes, fontsize=8, color=INK["secondary"])
                else:
                    ax.imshow(img, cmap=cmaps[sp], vmin=lo, vmax=hi, interpolation="nearest")
                    if c >= 2:
                        ax.text(0.97, 0.04, f"err {rel(img, tru):.3f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5,
                                color="black", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
                if r == 0 and row == 0: ax.set_title({0: "true field", 1: "observation", 2: "A0 sample", 3: "A1 sample"}[c])
                if c == 0:
                    ax.set_ylabel((p["title"] + "\n" if row == 0 else "\n") + f"${sp}$", fontsize=8.5, color=INK["secondary"])
        ax = fig.add_subplot(outer[r, 1]); sc_axes.append(ax)
        ax.grid(color=INK["grid"], lw=0.6); ax.set_axisbelow(True)
        for arm in ("A0", "A1"):
            e = p["post"][arm]["est"]; e = e[np.isfinite(e).all(1)]
            lab, col, mk = STYLE[f"ddpm_{arm}"]
            ax.plot((e[:, 1] - p["k"]) / wk, (e[:, 0] - p["F"]) / wF, ls="none", marker=mk, ms=4, mfc=col, mec="white", mew=0.5,
                    alpha=0.9, label=f"{arm} samples")
            med = np.median(e, 0)
            ax.plot((med[1] - p["k"]) / wk, (med[0] - p["F"]) / wF, ls="none", marker=mk, ms=8, mfc="none", mec=col, mew=1.6)
        ax.plot(0, 0, ls="none", marker="*", ms=10, mfc=INK["primary"], mec="white", mew=0.6, label="truth")
        lim = max(0.02, 1.15 * np.nanmax(np.abs(np.concatenate([np.concatenate([(p["post"][a]["est"][:, 1] - p["k"]) / wk,
                                                                                  (p["post"][a]["est"][:, 0] - p["F"]) / wF]) for a in ("A0", "A1")]))))
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.set_xlabel("$k$ error (box widths)", fontsize=8); ax.set_ylabel("$F$ error (box widths)", fontsize=8)
        if r == 0: ax.set_title("16 estimates; rings = median", fontsize=9)
    h, l = sc_axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    return save(fig, out, "fig6_samples")


def check_against_eval(results, split, idx, cond, est_A1, box, log):
    """The redrawn A1 posterior must reproduce the scored one (median of per-sample estimates = saved F_hat, k_hat)."""
    p = os.path.join(results, f"ddpm_A1_{split}_per_sample.npz")
    if not os.path.exists(p): log(f"  (no {p}; skipped the reproduction check)"); return None
    z = np.load(p)
    sel = (z["idx"] == idx) & np.isclose(z["noise_rel"], cond[0]) & np.isclose(z["observed_frac"], cond[1]) & (z["obs_seed"] == 0)
    if sel.sum() != 1: log(f"  (row for field {idx} at {cond} not found; skipped the reproduction check)"); return None
    good = np.isfinite(est_A1).all(1); med = np.median(est_A1[good], 0)
    dF = abs(med[0] - float(z["F_hat"][sel][0])) / (box["F"][1] - box["F"][0]); dk = abs(med[1] - float(z["k_hat"][sel][0])) / (box["k"][1] - box["k"][0])
    ok = bool(max(dF, dk) < 1e-3)
    log(f"  reproduction check field {idx} {cond_label(*cond)}: |median - saved| = {dF:.1e} (F), {dk:.1e} (k) box widths -> "
        f"{'OK' if ok else 'MISMATCH (GPU nondeterminism or a different config; figure is still a valid posterior draw)'}")
    return ok


# ======================================================================= tables
def tables_md(cmp, ana, meds):
    L = ["# Phase 5/6 tables (generated by phase6_figures.py; do not edit by hand)", ""]
    L += ["## Primary and amendment-3 endpoints (mean paired difference in box error, 95% cluster CI)", "",
          "| Split | A1 − A0 | A1 − A2 | A1 − A3 (exploratory) |", "|---|---|---|---|"]
    f = lambda r: f"{r['mean']:+.4f} [{r['ci_mean'][0]:+.4f}, {r['ci_mean'][1]:+.4f}]" if r else "n/a"
    for s in SPLITS:
        rep = cmp[s]
        L.append(f"| {s} | {f(rep.get('ddpm_A1 - ddpm_A0'))} | {f(rep.get('ddpm_A1 - ddpm_A2'))} | {f(rep.get('ddpm_A1 - ddpm_A3'))} |")
    L += ["", "## Median box error per condition (paired rows, failure-inclusive; lowest per row in bold)", ""]
    for s in SPLITS:
        ms = [m for m in ("ddpm_A1", "ddpm_A0", "ddpm_A3", "cnn_ens", "pinn", "cnn_pinn") if m in meds[s]]
        L += [f"### {s}", "", "| noise / coverage | " + " | ".join(plain(m) for m in ms) + " |", "|---" * (len(ms) + 1) + "|"]
        for c, (nz, fr) in enumerate(COND_ORDER):
            cells = [f"{meds[s][m][0][c]:.4f}" if np.isfinite(meds[s][m][0][c]) else "–" for m in ms]
            best = int(np.nanargmin([meds[s][m][0][c] for m in ms]))
            cells[best] = f"**{cells[best]}**"
            L.append(f"| {cond_label(nz, fr)} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Calibration on paired rows (all 8 conditions)", "", "| Split | Method | cov50 F | cov90 F | cov90 k | CRPS F | CRPS k |", "|---|---|---|---|---|---|---|"]
    for s in SPLITS:
        pm = ana[s]["calibration"]["per_method"]
        for m in ("ddpm_A1", "ddpm_A0", "ddpm_A3", "cnn_ens"):
            if m not in pm: continue
            a = pm[m]["all"]
            L.append(f"| {s} | {plain(m)} | {a['cov50_F']:.2f} | {a['cov90_F']:.2f} | {a['cov90_k']:.2f} | {a['crps_F']:.4f} | {a['crps_k']:.4f} |")
    L += ["", f"## Median box error by morphology (groups with ≥ {MIN_FIELDS} fields; exploratory)", "",
          "| Split | Morphology (fields) | A1 | A0 | CNN ensemble | PINN | A1 − CNN ens. (mean, 95% CI) |", "|---|---|---|---|---|---|---|"]
    for s in SPLITS:
        mo = ana[s]["morphology"]
        for g, v in mo["groups"].items():
            if v["n_fields"] < MIN_FIELDS: continue
            d = mo["paired"].get("ddpm_A1 - cnn_ens", {}).get(g)
            mb = v["median_box_err"]
            L.append(f"| {s} | {g} ({v['n_fields']}) | {mb.get('ddpm_A1', np.nan):.4f} | {mb.get('ddpm_A0', np.nan):.4f} | "
                     f"{mb.get('cnn_ens', np.nan):.4f} | {mb.get('pinn', np.nan):.4f} | "
                     + (f"{d['mean']:+.4f} [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}]" if d else "n/a") + " |")
    return "\n".join(L) + "\n"


# ======================================================================= main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True); p.add_argument("--results", default="results"); p.add_argument("--out", default="figures")
    p.add_argument("--samples", action="store_true", help="also draw figure 6 (needs the DDPM checkpoint; GPU recommended)")
    p.add_argument("--ckpt", default="models/ddpm/best_ema.pt"); p.add_argument("--config", default="models/phase5_config.json")
    p.add_argument("--index-dir", default="audit_out"); p.add_argument("--device")
    p.add_argument("--shift-results", default="results/shift", help="folder with shift_compare.json (figure 7; skipped if absent)")
    a = p.parse_args()
    from phase3_common import load
    from gray_scott import LABELS
    log = print
    os.makedirs(a.out, exist_ok=True)
    d = load(a.dataset); box = d["config"]["box"]
    cmp = json.load(open(os.path.join(a.results, "phase5_compare.json")))
    ana = json.load(open(os.path.join(a.results, "phase6_analysis.json")))
    plt = setup_mpl()
    meds = {s: method_medians(a.results, s, box, ("ddpm_A1", "ddpm_A0", "ddpm_A3", "cnn_ens", "pinn", "cnn_pinn")) for s in SPLITS}
    made = [fig_dataset(plt, d, list(LABELS), a.out), fig_attribution(plt, cmp, a.out), fig_residual(plt, cmp, a.out), fig_methods(plt, meds, a.out),
            fig_morphology(plt, ana, a.out), fig_calibration(plt, ana, a.out)]
    sp = os.path.join(a.shift_results, "shift_compare.json")
    if os.path.exists(sp): made.append(fig_shift(plt, json.load(open(sp)), a.out))
    else: log(f"  ({sp} not found; figure 7 skipped)")
    open(os.path.join(a.out, "tables.md"), "w", encoding="utf-8").write(tables_md(cmp, ana, meds)); made.append(os.path.join(a.out, "tables.md"))
    if a.samples:
        import torch, ddpm
        from inverse_task import load_or_build_index, dataset_identity
        device = torch.device(a.device) if a.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        model, diff, ck = ddpm.load_model(a.ckpt, device)
        for q in model.parameters(): q.requires_grad_(False)
        cfg = json.load(open(a.config))
        if ck["dataset_id"] != dataset_identity(d) or cfg["ckpt_step"] != int(ck["step"]): raise SystemExit("checkpoint / config / dataset mismatch")
        idx_all, _, _, _ = load_or_build_index(d, "test_ood", 1e-3, os.path.join(a.index_dir, "eval_index_test_ood_r0.001.npz"))
        idx150 = idx_all[:150]; lab = np.asarray(d["label"])[idx150]
        picks = [("holes", (0.01, 0.03)), ("spot_array", (0.1, 1.0))]   # fixed in advance: the first field of each type
        panels = []
        for name, cond in picks:
            hit = np.flatnonzero(lab == LABELS.index(name))
            if not len(hit): log(f"  no {name} field among the first 150 test_ood fields; skipped"); continue
            i = int(idx150[hit[0]])
            post = draw_posterior(model, diff, ck, cfg, d["u"][i].astype(np.float64), d["v"][i].astype(np.float64), i, cond, device)
            check_against_eval(a.results, "test_ood", i, cond, post["A1"]["est"], box, log)
            panels.append(dict(title=f"{name.replace('_', ' ')}, {cond[0] * 100:g}% noise, {cond[1] * 100:g}% cov.", v_true=d["v"][i].astype(np.float64), u_true=d["u"][i].astype(np.float64), F=float(d["F"][i]), k=float(d["k"][i]), post=post))
        if panels: made.append(fig_samples(plt, panels, box, a.out))
    for m in made: log(f"wrote {m}")


if __name__ == "__main__":
    main()
