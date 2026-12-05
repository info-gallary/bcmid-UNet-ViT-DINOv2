"""Figures of the workflow analysis: learning dynamics, representation maps, attribution maps and reliance.

Reads the outputs of steps 2, 3, 11 and 12 and writes paper/figures/*.pdf (PNG copies in docs/figures/). Each
figure is skipped if its inputs are missing.
"""
import json

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import paths  # noqa: E402
from .data import load_tables  # noqa: E402
from .robustness import NAMES, reliance_summary  # noqa: E402

BLUE, ORANGE, GREY, INK = "#2a78d6", "#eb6834", "#898781", "#0b0b0b"
SHORT = {"full": "Standard", "restricted_train": "Homogeneous\nonly", "reweighted": "Reweighted",
         "wimil_norw": "WI-MIL\nno reweight", "wimil_noinv": "WI-MIL\nno invariance", "wimil": "WI-MIL"}


def _style():
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.6, "legend.frameon": False})


def _save(fig, name):
    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    paths.README_FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(paths.FIGURES / f"{name}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(paths.README_FIGURES / f"{name}.png", bbox_inches="tight", dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------- learning dynamics

def _run_dynamics(run_name, seed):
    """Per epoch, mean over folds: Spearman correlation of validation logits with the metadata logits, and AUROC."""
    hist_f = paths.RESULTS / run_name / "history.json"
    meta_name = "metadata_lr" if seed == 0 else f"metadata_lr_seed{seed}"
    meta_f = paths.RESULTS / meta_name / "val_predictions.csv"
    if not hist_f.exists() or not meta_f.exists():
        return None
    hist = json.load(open(hist_f))
    splits = json.load(open(paths.RESULTS / run_name / "splits.json"))
    meta = pd.read_csv(meta_f, dtype={"patient_id": str})
    rho, auc = [], []
    for k in range(len(splits)):
        h = hist.get(f"fold{k}")
        if not h or "val_logits" not in h[0]:
            return None
        m = meta[meta.fold == k].set_index("patient_id").logit_fused.reindex(splits[k]["val"]).to_numpy()
        rho.append([spearmanr(e["val_logits"], m).correlation for e in h])
        auc.append([e["val_auroc"] for e in h])
    return np.nanmean(np.array(rho), 0), np.mean(np.array(auc), 0)


def fig_dynamics():
    series = {}
    for variant, color in (("full", ORANGE), ("reweighted", GREY), ("wimil", BLUE)):
        runs = []
        for seed in (0, 1, 2):
            r = _run_dynamics(variant if seed == 0 else f"{variant}_seed{seed}", seed)
            if r is not None:
                runs.append(r)
        if runs:
            series[variant] = (color, np.array([r[0] for r in runs]), np.array([r[1] for r in runs]))
    if len(series) < 2:
        return False
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4))
    for variant, (color, rho, auc) in series.items():
        for ax, v in zip(axes, (auc, rho)):
            x = np.arange(1, v.shape[1] + 1)
            ax.plot(x, v.mean(0), color=color, lw=1.6, label=f"{NAMES[variant]} (n={len(v)} seed{'s' if len(v) > 1 else ''})")
            if len(v) > 1:
                ax.fill_between(x, v.min(0), v.max(0), color=color, alpha=0.18, lw=0)
    axes[0].set(xlabel="Epoch", ylabel="Validation AUROC", title="(a) Task performance")
    axes[1].set(xlabel="Epoch", ylabel="Spearman $\\rho$ with metadata score", title="(b) Likeness to the filing shortcut")
    axes[1].legend(fontsize=6.5)
    fig.tight_layout()
    _save(fig, "fig_dynamics")
    return True


# ---------------------------------------------------------------- representation maps

def fig_representation():
    f = paths.RESULTS / "representation_tsne.json"
    if not f.exists():
        return False
    coords = json.load(open(f))
    shown = [v for v in ("full", "wimil") if v in coords]
    if len(shown) < 2:
        return False
    _style()
    rows = (("label", "Reference standard", {0: ("Negative", GREY), 1: ("Suspicious", ORANGE)}),
            ("overlay", "Colour overlay on ultrasound", {0: ("Without", GREY), 1: ("With", BLUE)}),
            ("digital", "Mammography system", {0: ("Film", GREY), 1: ("Digital", "#1baf7a")}))
    fig, axes = plt.subplots(len(rows), len(shown), figsize=(5.4, 6.6))
    for j, v in enumerate(shown):
        c = coords[v]
        xy = np.array(c["xy"])
        for i, (key, title, legend) in enumerate(rows):
            ax = axes[i, j]
            vals = np.array(c[key])
            for val, (lab, col) in legend.items():
                m = vals == val
                ax.scatter(xy[m, 0], xy[m, 1], s=7, color=col, alpha=0.75, lw=0, label=lab)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if i == 0:
                ax.set_title(NAMES[v])
            if j == 0:
                ax.set_ylabel(title)
            if j == len(shown) - 1:
                ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=6.5, markerscale=1.4)
    fig.tight_layout()
    _save(fig, "fig_representation")
    return True


# ---------------------------------------------------------------- attribution maps

def fig_attribution(n_per_class=2):
    maps_f = paths.CACHE / "xai_maps.json"
    if not maps_f.exists():
        return False
    maps = json.load(open(maps_f))
    if not {"full", "wimil"} <= set(maps):
        return False
    from .overlay import overlay_masks
    from .xai import GRID, cell_overlay

    manifest, patients = load_tables()
    masks, _, _ = overlay_masks(manifest)
    us = np.load(paths.CACHE / "us.npy", mmap_mode="r")
    label = dict(zip(patients.patient_id, patients.label))
    both = [p for p in maps["full"] if p in maps["wimil"]]
    area = {p: int(masks[maps["full"][p]["frame"]].sum()) for p in both}
    # fixed rule: in each class, the studies whose attributed frame has the largest overlay
    pick = []
    for cls in (1, 0):
        pick += sorted([p for p in both if label[p] == cls], key=lambda p: (-area[p], p))[:n_per_class]
    _style()
    fig, axes = plt.subplots(len(pick), 3, figsize=(6.6, 1.75 * len(pick)))
    for i, p in enumerate(pick):
        frame = maps["full"][p]["frame"]
        img = np.asarray(us[frame])
        cells = cell_overlay(masks[frame])
        a = {v: np.clip(np.array(maps[v][p]["att"]), 0, None) for v in ("full", "wimil")}
        vmax = max(a["full"].max(), a["wimil"].max(), 1e-6)
        H, W = img.shape
        for j, key in enumerate((None, "full", "wimil")):
            ax = axes[i, j]
            ax.imshow(img, cmap="gray")
            if key:
                big = np.kron(a[key] / vmax, np.ones((H // GRID[0], W // GRID[1])))
                ax.imshow(big, cmap="inferno", alpha=np.clip(big, 0, 1) * 0.7, extent=(0, W, H, 0), vmin=0, vmax=1)
            else:
                for r, c in zip(*np.nonzero(cells)):
                    ax.add_patch(plt.Rectangle((c * W / GRID[1], r * H / GRID[0]), W / GRID[1], H / GRID[0],
                                               fill=False, ec="#35d0ff", lw=0.5))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
        axes[i, 0].set_ylabel("Suspicious" if label[p] == 1 else "Negative")
    for ax, t in zip(axes[0], ("Frame (overlay cells outlined)", NAMES["full"], NAMES["wimil"])):
        ax.set_title(t)
    fig.tight_layout()
    _save(fig, "fig_attribution")
    (paths.RESULTS / "xai_figure_cases.json").write_text(json.dumps(pick))
    return True


# ---------------------------------------------------------------- reliance on the workflow

def fig_reliance():
    rel = reliance_summary()
    if len(rel) < 2:
        return False
    keys = [k for k in SHORT if k in rel]
    panels = [("one_breast", "AUROC lost: one breast"), ("overlay_us", "AUROC lost: overlays removed\n(ultrasound head)"),
              ("all_routes", "AUROC lost: all three cues"), ("probe_overlay", "Overlay readable from\nembedding (AUROC)")]
    panels = [p for p in panels if all(p[0] in rel[k] for k in keys)]
    if not panels:
        return False
    _style()
    fig, axes = plt.subplots(1, len(panels), figsize=(1.9 * len(panels), 2.5), sharey=True)
    axes = np.atleast_1d(axes)
    y = np.arange(len(keys))
    for ax, (q, title) in zip(axes, panels):
        v = [rel[k][q] for k in keys]
        ax.barh(y, v, color=[BLUE if k.startswith("wimil") else GREY for k in keys], height=0.65)
        ax.set_title(title, fontsize=7.5)
        ax.axvline(0.5 if q.startswith("probe") else 0, color=INK, lw=0.6)
        if q.startswith("probe"):
            ax.set_xlim(0.4, 1.0)
    axes[0].set_yticks(y, [SHORT[k] for k in keys])
    axes[0].invert_yaxis()
    fig.tight_layout()
    _save(fig, "fig_reliance")
    return True


def run(log=print):
    for name, fn in (("dynamics", fig_dynamics), ("representation", fig_representation),
                     ("attribution", fig_attribution), ("reliance", fig_reliance)):
        log(f"{name}: {'written' if fn() else 'skipped (inputs missing)'}")
