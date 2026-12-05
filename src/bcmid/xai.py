"""Occlusion attribution on ultrasound frames, and how much of it falls on operator overlays.

A frame is divided into a grid of cells; each cell in turn is replaced by the frame mean and the drop in the fused
logit is its importance (positive: the cell supported the suspicious prediction). Occlusion needs no gradient
through the frozen trunk and no model-specific rule, so the maps of two models are directly comparable.

For every held-out study with a coloured overlay, the frame with the largest overlay is attributed. The
overlay enrichment is the share of positive attribution that falls on cells containing overlay pixels, divided by
the share of cells that contain them: 1 means the overlay is no more important than any other part of the image.
"""
import json

import numpy as np
import torch
import torch.nn.functional as F

from . import paths
from .data import load_tables
from .infer import load_fold
from .overlay import _Scorer, overlay_masks

GRID = (9, 12)          # cells over the 252 x 336 ultrasound input (28 x 28 pixels each)
BATCH = 27


@torch.no_grad()
def frame_attribution(model, sc, mg_emb, us_emb, frame, j, device):
    """frame: (1,H,W) model-resolution tensor of ultrasound image j. Returns a GRID array of logit drops."""
    gh, gw = GRID
    H, W = frame.shape[-2:]
    ch, cw = H // gh, W // gw
    base = _fused_logit(model, mg_emb, us_emb, device)
    fill = frame.mean()
    occ = frame.repeat(gh * gw, 1, 1)
    for r in range(gh):
        for c in range(gw):
            occ[r * gw + c, r * ch:(r + 1) * ch, c * cw:(c + 1) * cw] = fill
    embs = torch.cat([sc.encode(occ[i:i + BATCH].unsqueeze(1), "US") for i in range(0, gh * gw, BATCH)])
    out = np.zeros(gh * gw)
    for i in range(gh * gw):
        e = us_emb.clone()
        e[j] = embs[i]
        out[i] = base - _fused_logit(model, mg_emb, e, device)
    return out.reshape(gh, gw)


def _fused_logit(model, mg_emb, us_emb, device):
    pooled = []
    for m, emb in (("MG", mg_emb), ("US", us_emb)):
        bag = torch.zeros(len(emb), dtype=torch.long, device=device)
        pooled.append(model.pool_bags(emb, bag, 1, m)[0])
    return float(model.fusion(torch.cat(pooled, 1)).squeeze().float().cpu())


def cell_overlay(mask):
    """Cache-resolution overlay mask -> GRID boolean array (cell contains overlay pixels)."""
    t = torch.from_numpy(mask.astype(np.float32))[None, None]
    return (F.adaptive_max_pool2d(t, GRID)[0, 0] > 0).numpy()


def run(variants, device=None, log=print):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    manifest, patients = load_tables()
    masks, _, _ = overlay_masks(manifest)
    mg_all = np.load(paths.CACHE / "mg.npy", mmap_mode="r")
    us_all = np.load(paths.CACHE / "us.npy", mmap_mode="r")
    labelled = set(patients[patients.label >= 0].patient_id)
    res, store = {}, {}
    for variant in variants:
        if not (paths.RUNS / variant / "fold4.pt").exists():
            log(f"[{variant}] not trained yet, skipping")
            continue
        splits = json.load(open(paths.RESULTS / variant / "splits.json"))
        per_study, enrich = {}, []
        for k, fold in enumerate(splits):
            model, ckpt = load_fold(variant, k, device)
            sc = _Scorer(model, ckpt, device)
            hw = ckpt["hw"]

            def prep(arr, m):
                x = torch.from_numpy(np.asarray(arr)).to(device).float().unsqueeze(1)
                return F.interpolate(x, size=tuple(hw[m]), mode="area") / 255.0

            for pid in fold["test"]:
                if pid not in labelled:
                    continue
                st = manifest[manifest.patient_id == pid]
                us_idx = np.sort(st[st.modality == "US"].idx.to_numpy())
                with_ov = [(int(masks[int(i)].sum()), j) for j, i in enumerate(us_idx) if int(i) in masks]
                if not with_ov:
                    continue
                _, j = max(with_ov)
                mg_idx = np.sort(st[st.modality == "MG"].idx.to_numpy())
                mg_emb = sc.encode(prep(mg_all[mg_idx], "MG"), "MG")
                us_x = prep(us_all[us_idx], "US")
                us_emb = sc.encode(us_x, "US")
                att = frame_attribution(model, sc, mg_emb, us_emb, us_x[j], j, device)
                cells = cell_overlay(masks[int(us_idx[j])])
                pos = np.clip(att, 0, None)
                if pos.sum() > 1e-6 and 0 < cells.mean() < 1:
                    enrich.append(float((pos[cells].sum() / pos.sum()) / cells.mean()))
                per_study[pid] = {"att": att.round(4).tolist(), "frame": int(us_idx[j])}
            del model
            log(f"[{variant}] fold {k} attributed")
        e = np.array(enrich)
        rng = np.random.default_rng(0)
        boot = [np.mean(rng.choice(e, len(e))) for _ in range(2000)]
        res[variant] = {"n": int(len(e)), "enrichment": [float(e.mean()), float(np.percentile(boot, 2.5)),
                                                         float(np.percentile(boot, 97.5))],
                        "median_enrichment": float(np.median(e))}
        store[variant] = per_study
        log(f"[{variant}] overlay enrichment {res[variant]}")
    json.dump(res, open(paths.RESULTS / "xai_overlay.json", "w"), indent=1)
    json.dump(store, open(paths.CACHE / "xai_maps.json", "w"))
    return res
