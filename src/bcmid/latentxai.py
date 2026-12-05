"""Explanations and figures for the XCL latent model (latent.py).

* Case explanations: for selected held-out studies, a pixel attribution map of every image (SmoothGrad of the
  ensemble's fused logit, back-propagated through the frozen encoders to the pixels), the attention weight the
  bag pooling gave each image, the similarity of each modality to the two shared prototypes, and the nearest
  training studies in the shared latent.
* Latent map: t-SNE of the shared latent of one fold, mammography and ultrasound of the same study joined, coloured
  by label and by examination workflow.
* Results: AUROC per partition against the paper's models, and the workflow tests.
"""
import json

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

from . import foundation, latent, paths  # noqa: E402
from .data import MODALITIES  # noqa: E402
from .metrics import sigmoid  # noqa: E402
from .xaifigs import BLUE, GREY, INK, ORANGE, _style  # noqa: E402

FIGDIR = paths.RESULTS / "latent" / "figures"


def _save(fig, name):
    """Kept apart from the manuscript figures: results/latent/figures/<name>.{pdf,png}."""
    FIGDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGDIR / f"{name}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIGDIR / f"{name}.png", bbox_inches="tight", dpi=170)
    plt.close(fig)


def load_nets(run, k, device="cuda"):
    ck = torch.load(paths.RUNS / "latent" / run / f"fold{k}.pt", map_location=device, weights_only=False)
    nets = []
    for sd in ck["nets"]:
        n = latent.XCL(ck["dims"], prototype=ck["cfg"].get("prototype", True)).to(device)
        n.load_state_dict(sd)
        nets.append(n.eval())
    return nets, ck


class Attributor:
    """Frozen encoders with gradients enabled, producing the same per-image features as the cache."""

    def __init__(self, encoders, device="cuda"):
        self.encs = [foundation.Encoder(k, device) for k in encoders]
        self.device = device
        for e in self.encs:
            for p in e.parameters():
                p.requires_grad_(False)

    def features(self, x, m):
        outs = []
        for e in self.encs:
            o = foundation.Encoder.forward.__wrapped__(e, e.prepare(x, m), m)
            outs.append(torch.cat([o["cls"], o["mean"]], 1))
        return torch.cat(outs, 1)

    def study(self, bank, nets, pid, n_smooth=8, sigma=0.03, seed=0):
        """Per image: (attribution map at cache resolution, attention weight). Signed: positive = towards suspicious."""
        g = torch.Generator(device=self.device).manual_seed(seed)
        base = {m: bank.x[(m, "clean")][0, torch.as_tensor(bank.index[m][pid], device=self.device)] for m in MODALITIES}
        bags = {m: torch.zeros(len(base[m]), dtype=torch.long, device=self.device) for m in MODALITIES}
        with torch.no_grad():
            outs = [n({m: (base[m], bags[m]) for m in MODALITIES}, 1) for n in nets]
            att = {m: torch.stack([o[2][m] for o in outs]).mean(0).cpu().numpy() for m in MODALITIES}
        arrs = {"MG": np.load(paths.CACHE / "mg.npy", mmap_mode="r"), "US": np.load(paths.CACHE / "us.npy", mmap_mode="r")}
        maps = {}
        for m in MODALITIES:
            maps[m] = []
            for j, idx in enumerate(bank.index[m][pid]):
                x0 = torch.from_numpy(np.array(arrs[m][idx])).to(self.device).float()[None, None] / 255.0
                acc = torch.zeros_like(x0)
                for _ in range(n_smooth):
                    x = (x0 + sigma * torch.randn(x0.shape, generator=g, device=self.device)).clamp(0, 1).requires_grad_()
                    f = self.features(x, m)
                    feats = {mm: base[mm].clone() for mm in MODALITIES}
                    feats[m] = torch.cat([feats[m][:j], f, feats[m][j + 1:]])
                    lg = torch.stack([n({mm: (feats[mm], bags[mm]) for mm in MODALITIES}, 1)[0]["fused"] for n in nets]).mean()
                    (gr,) = torch.autograd.grad(lg, x)
                    acc += gr
                a = (acc / n_smooth)[0, 0].cpu().numpy()
                a = gaussian_filter(a, sigma=6)
                a[np.array(arrs[m][idx]) < 8] = 0           # background
                maps[m].append(a)
        return maps, att


def _overlay(ax, img, amap, title):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    pos = np.clip(amap, 0, None)
    hi = np.percentile(pos[pos > 0], 99) if (pos > 0).any() else 1.0
    ax.imshow(np.ma.masked_less(pos / max(hi, 1e-12), 0.25), cmap="inferno", alpha=0.55, vmin=0, vmax=1)
    ax.set_title(title, fontsize=7)
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)


def fig_cases(run, encoders, seed=0, device="cuda", log=print):
    """Three held-out studies: the most confident true positive, true negative and false positive."""
    _style()
    d = paths.RESULTS / "latent" / run
    oof = pd.read_csv(d / "oof_predictions.csv", dtype={"patient_id": str})
    tp = oof[oof.label == 1].sort_values("prob_fused").iloc[-1]
    tn = oof[oof.label == 0].sort_values("prob_fused").iloc[0]
    fp = oof[oof.label == 0].sort_values("prob_fused").iloc[-1]
    cases = [("True positive", tp), ("True negative", tn), ("False positive", fp)]
    bank = latent.FeatureBank(encoders, device)
    att = Attributor(encoders, device)
    arrs = {"MG": np.load(paths.CACHE / "mg.npy", mmap_mode="r"), "US": np.load(paths.CACHE / "us.npy", mmap_mode="r")}
    fig, axes = plt.subplots(len(cases), 5, figsize=(7.2, 2.35 * len(cases)),
                             gridspec_kw=dict(width_ratios=[0.8, 0.8, 1.15, 1.15, 1.25]))
    info = []
    for r, (name, row) in enumerate(cases):
        k, pid = int(row.fold), row.patient_id
        nets, ck = load_nets(run, k, device)
        maps, w = att.study(bank, nets, pid)
        # prototype similarities and nearest training studies
        (lt, zt), (_, ztr) = latent.score(bank, nets, [pid]), latent.score(bank, nets, ck["fold"]["train"])
        sims = ztr["fused"] @ zt["fused"][0]
        nn_idx = np.argsort(-sims)[:5]
        nn_lab = [int(bank.label[ck["fold"]["train"][i]]) for i in nn_idx]
        with torch.no_grad():
            p = F.normalize(torch.stack([n.protos for n in nets]).mean(0), dim=1).cpu().numpy()
        cos = {h: (float(zt[h][0] @ p[1]), float(zt[h][0] @ p[0])) for h in ("MG", "US")}
        cols = 0
        for m, n_show in (("MG", 2), ("US", 2)):
            order = np.argsort(-w[m])[:n_show]
            for j in range(n_show):
                ax = axes[r, cols]
                cols += 1
                if j < len(order):
                    jj = order[j]
                    idx = bank.index[m][pid][jj]
                    _overlay(ax, np.array(arrs[m][idx]), maps[m][jj], f"{m}  attention {w[m][jj]:.2f}")
                else:
                    ax.axis("off")
        ax = axes[r, 4]
        ax.axis("off")
        prob = float(row.prob_fused)
        txt = (f"{name}\nBI-RADS {row.birads}\nP(suspicious) = {prob:.2f}\n\n"
               f"cos to prototypes\n(suspicious / benign)\n  MG {cos['MG'][0]:+.2f} / {cos['MG'][1]:+.2f}\n"
               f"  US {cos['US'][0]:+.2f} / {cos['US'][1]:+.2f}\n\n"
               f"5 nearest training\nstudies: {sum(nn_lab)} of 5 suspicious")
        ax.text(0.02, 0.98, txt, va="top", ha="left", fontsize=7, color=INK, family="DejaVu Sans")
        info.append(dict(case=name, patient_id=pid, fold=k, prob=prob, birads=str(row.birads), cos=cos,
                         nearest_suspicious=int(sum(nn_lab)), attention={m: w[m].round(3).tolist() for m in MODALITIES}))
        log(f"case {name}: {pid} p={prob:.2f}")
    fig.tight_layout(w_pad=0.4, h_pad=0.6)
    _save(fig, "fig_xcl_cases")
    json.dump(info, open(d / "cases.json", "w"), indent=1)


def fig_latent_map(runs, encoders, fold=0, seed=0, device="cuda"):
    """t-SNE of the shared latent of one fold for each run: label and acquisition era."""
    from sklearn.manifold import TSNE

    _style()
    bank = latent.FeatureBank(encoders, device)
    fig, axes = plt.subplots(2, len(runs), figsize=(3.4 * len(runs), 6.2), squeeze=False)
    for c, (title, run) in enumerate(runs.items()):
        nets, ck = load_nets(run, fold, device)
        pids = ck["fold"]["train"] + ck["fold"]["test"]
        _, z = latent.score(bank, nets, pids)
        n = len(pids)
        e = TSNE(n_components=2, perplexity=30, init="pca", random_state=seed).fit_transform(
            np.concatenate([z["MG"], z["US"]]))
        mg, us = e[:n], e[n:]
        test = np.array([p in set(ck["fold"]["test"]) for p in pids])
        lab = np.array([bank.label[p] for p in pids])
        era = bank.wf.loc[pids, "digital_mg"].to_numpy()
        for r, (vals, names, colors) in enumerate(((lab, ("BI-RADS 1-3", "BI-RADS 4-5"), (BLUE, ORANGE)),
                                                   (era, ("film", "digital"), (GREY, INK)))):
            ax = axes[r, c]
            for i in np.where(test)[0]:
                ax.plot([mg[i, 0], us[i, 0]], [mg[i, 1], us[i, 1]], color="#c9c8c1", lw=0.5, zorder=1)
            for v, nm, col in zip((0, 1), names, colors):
                s = vals == v
                ax.scatter(mg[s, 0], mg[s, 1], s=np.where(test[s], 14, 4), marker="o", color=col, alpha=0.8,
                           label=f"{nm}, MG", zorder=2, linewidths=0)
                ax.scatter(us[s, 0], us[s, 1], s=np.where(test[s], 16, 5), marker="^", color=col, alpha=0.8,
                           label=f"{nm}, US", zorder=2, linewidths=0)
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(f"{title}: {'label' if r == 0 else 'acquisition era'}", fontsize=8)
            if c == 0:
                ax.legend(fontsize=6, loc="best", markerscale=1.2)
    fig.tight_layout()
    _save(fig, "fig_xcl_latent")


def fig_results():
    """Per-partition AUROC and workflow tests from results/latent/summary.csv."""
    _style()
    s = pd.read_csv(paths.RESULTS / "latent" / "summary.csv")
    s = s[s.per_split.notna() & (s.per_split.astype(str).str.len() > 0)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.32 * len(s) + 1.0), gridspec_kw=dict(width_ratios=[1.4, 1]))
    y = np.arange(len(s))
    for i, r in enumerate(s.itertuples()):
        vals = [float(v) for v in str(r.per_split).split()]
        col = ORANGE if r.run.startswith("xcl__") else (GREY if r.run.startswith("[paper]") else BLUE)
        axes[0].scatter(vals, [i] * len(vals), s=10, color=col, alpha=0.6, linewidths=0)
        axes[0].scatter([np.mean(vals)], [i], s=30, color=col, marker="|")
        if not np.isnan(r.dp_all_routes):
            axes[1].barh(i, r.dp_all_routes, color=col, height=0.6)
    for ax in axes:
        ax.set_yticks(y)
        ax.invert_yaxis()
    axes[0].set_yticklabels(s.run, fontsize=6.5)
    axes[1].set_yticklabels([])
    axes[0].set_xlabel("AUROC (dots: three partitions, bar: mean)")
    axes[1].set_xlabel("mean |change in P(suspicious)|\nwith all workflow cues removed")
    fig.tight_layout()
    _save(fig, "fig_xcl_results")
