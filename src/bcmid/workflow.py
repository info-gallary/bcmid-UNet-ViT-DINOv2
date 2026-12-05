"""Workflow counterfactuals: does the trained model use how a study was filed and acquired?

In BCMID the label is associated with decisions taken during the examination: negative studies were often filed
with both breasts, positive studies carry more ultrasound frames. A pixel-free classifier exploits these
associations directly (the metadata baseline). This module asks whether the image model exploits them too, by
changing one workflow cue at a time in each held-out study and re-scoring it with the fold model that never saw
it:

* one breast: a study with mammograms of both breasts is shown with the views of one breast only (each breast
  in turn, scores averaged), which removes the bilateral-filing cue while keeping real images;
* one frame: the ultrasound bag is reduced to a single frame (three random draws, scores averaged), which removes
  the frame-count cue;
* both changes together;
* all routes closed: one breast, one frame, and the coloured overlays of that frame inpainted (see overlay.py).

If the model relied on these cues, the AUROC should fall towards that of a model without them; if it relied on
image content, the AUROC should change little.
"""
import json

import numpy as np
import pandas as pd
import torch

from . import paths
from .data import load_tables
from .infer import load_fold
from .metrics import bootstrap_ci, paired_bootstrap_delta
from .overlay import _Scorer, _inpaint, overlay_masks

N_DRAWS = 3
CONDS = ("original", "one_breast", "one_frame", "one_breast_one_frame", "all_routes")


def run(variant="full", device=None, seed=0, log=print):
    suffix = "" if variant == "full" else f"_{variant}"
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    manifest, patients = load_tables()
    mg_all = np.load(paths.CACHE / "mg.npy", mmap_mode="r")
    us_all = np.load(paths.CACHE / "us.npy", mmap_mode="r")
    splits = json.load(open(paths.RESULTS / variant / "splits.json"))
    rng = np.random.default_rng(seed)
    log("finding coloured overlays ...")
    masks, _, _ = overlay_masks(manifest)
    rows = []
    for k, fold in enumerate(splits):
        model, ckpt = load_fold(variant, k, device)
        hw = ckpt["hw"]
        sc = _Scorer(model, ckpt, device)
        thr = ckpt["thresholds"]["fused"]

        def prep(arr, m):
            x = torch.from_numpy(np.asarray(arr)).to(device).float().unsqueeze(1)
            return torch.nn.functional.interpolate(x, size=tuple(hw[m]), mode="area") / 255.0

        for pid in fold["test"]:
            st = manifest[manifest.patient_id == pid]
            mg = st[st.modality == "MG"].sort_values("idx")
            us_idx = np.sort(st[st.modality == "US"].idx.to_numpy())
            mg_emb = sc.encode(prep(mg_all[mg.idx.to_numpy()], "MG"), "MG")
            base = np.asarray(us_all[us_idx])
            us_emb = sc.encode(prep(base, "US"), "US")
            changed = [j for j, i in enumerate(us_idx) if int(i) in masks]
            us_clean = us_emb.clone()
            if changed:
                us_clean[changed] = sc.encode(prep(np.stack([_inpaint(base[j], masks[int(us_idx[j])]) for j in changed]), "US"), "US")
            sides = [s for s in ("L", "R") if (mg.laterality == s).any()]
            bilateral = len(sides) == 2
            lat = mg.laterality.to_numpy()

            def mg_variants():
                if not bilateral:
                    return [mg_emb]
                return [mg_emb[torch.as_tensor(lat == s, device=device)] for s in sides]

            picks = [int(rng.integers(len(us_idx))) for _ in range(N_DRAWS)] if len(us_idx) > 1 else None

            def us_variants(emb=us_emb):
                if picks is None:
                    return [emb]
                return [emb[j:j + 1] for j in picks]

            def mean_prob(mgs, uss):
                ps = [sc.probs(a, b) for a in mgs for b in uss]
                return {h: float(np.mean([p[h] for p in ps])) for h in ("fused", "US")}

            res = {"original": sc.probs(mg_emb, us_emb),
                   "one_breast": mean_prob(mg_variants(), [us_emb]),
                   "one_frame": mean_prob([mg_emb], us_variants()),
                   "one_breast_one_frame": mean_prob(mg_variants(), us_variants()),
                   "all_routes": mean_prob(mg_variants(), us_variants(us_clean))}
            row = {"patient_id": pid, "fold": k, "bilateral": bilateral, "n_us": len(us_idx), "thr": thr}
            for c in CONDS:
                row[f"{c}_fused"], row[f"{c}_US"] = res[c]["fused"], res[c]["US"]
            rows.append(row)
        log(f"fold {k} scored ({len(fold['test'])} studies)")
        del model
    df = pd.DataFrame(rows).merge(patients[["patient_id", "label", "birads"]], on="patient_id")
    df.to_csv(paths.RESULTS / f"workflow_counterfactuals{suffix}.csv", index=False)

    out = {"n": int(len(df)), "n_bilateral": int(df.bilateral.sum()), "n_bilateral_pos": int(df[df.bilateral].label.sum()),
           "n_multi_frame": int((df.n_us > 1).sum()), "auroc": {}, "delta": {}, "bilateral": {}}
    y = df.label.to_numpy()
    for c in CONDS:
        out["auroc"][c] = list(bootstrap_ci(y, df[f"{c}_fused"].to_numpy(), n_boot=2000)["auroc"])
        if c != "original":
            out["delta"][c] = paired_bootstrap_delta(df.label, df.original_fused, df[f"{c}_fused"], n_boot=2000)
    bil = df[df.bilateral]
    for c in ("original", "one_breast"):
        out["bilateral"][c] = {"median_prob": float(bil[f"{c}_fused"].median()),
                               "flagged": int((bil[f"{c}_fused"] >= bil.thr).sum())}
    json.dump(out, open(paths.RESULTS / f"workflow_counterfactuals{suffix}.json", "w"), indent=1)
    return out
