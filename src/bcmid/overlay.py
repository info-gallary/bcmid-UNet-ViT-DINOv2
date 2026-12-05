"""Coloured overlays on ultrasound frames (Doppler boxes and flow, coloured calipers) and an occlusion test.

BCMID ultrasound frames are scanner screenshots. Inside the scan area some frames carry colour: the green box of
a colour-Doppler region, the colour flow itself and coloured measurement calipers. Grey-scale tissue has equal
red, green and blue values, so any pixel whose channels differ markedly belongs to an overlay. White text and
white calipers are not detected this way.

The test asks whether the trained model depends on these overlays. Each held-out study is scored by the fold
model that never saw it (i) as stored, (ii) with the overlay pixels inpainted from their surroundings and
(iii) with a control mask of identical shape and size moved to a random position inside the scan area and
inpainted the same way. If the overlays carry the signal, (ii) should cost more than (iii).
"""
import io
import json
import zipfile

import cv2
import numpy as np
import pandas as pd
import torch

from . import paths
from .data import load_tables
from .infer import load_fold
from .metrics import bootstrap_ci, paired_bootstrap_delta, sigmoid
from .preprocess import US_CACHE_HW

SAT_THR = 50          # max-min over RGB channels; grey-scale tissue is 0
MIN_PIXELS = 50       # fewer overlay pixels inside the scan area count as none
N_CONTROLS = 3


def _letterbox_mask(mask, out_hw=US_CACHE_HW):
    """Same geometry as preprocess._letterbox (centred), applied to a binary mask."""
    oh, ow = out_hw
    h, w = mask.shape
    s = min(oh / h, ow / w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    res = cv2.resize(mask.astype(np.uint8) * 255, (nw, nh), interpolation=cv2.INTER_AREA) > 0
    out = np.zeros((oh, ow), bool)
    y0, x0 = (oh - nh) // 2, (ow - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = res
    return out, (y0, y0 + nh, x0, x0 + nw)


def overlay_masks(manifest):
    """Per ultrasound cache index: (overlay mask at cache resolution, content box) for frames with an overlay."""
    us = manifest[manifest.modality == "US"]
    masks, boxes, n_px = {}, {}, {}
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    with zipfile.ZipFile(paths.RAW_ZIP) as z:
        for r in us.itertuples():
            arr = cv2.imdecode(np.frombuffer(z.read(r.member), np.uint8), cv2.IMREAD_COLOR).astype(np.int16)
            crop = arr[int(r.y0):int(r.y1), int(r.x0):int(r.x1)]
            sat = crop.max(2) - crop.min(2)
            m = sat > SAT_THR
            n_px[int(r.idx)] = int(m.sum())
            if m.sum() < MIN_PIXELS:
                continue
            m = cv2.dilate(m.astype(np.uint8), k, iterations=1) > 0
            masks[int(r.idx)], boxes[int(r.idx)] = _letterbox_mask(m)
    return masks, boxes, n_px


def _shifted(mask, box, rng):
    """The same mask moved by a random offset, wrapping around inside the content box."""
    y0, y1, x0, x1 = box
    sub = mask[y0:y1, x0:x1]
    dy, dx = rng.integers(sub.shape[0] // 4, 3 * sub.shape[0] // 4), rng.integers(sub.shape[1] // 4, 3 * sub.shape[1] // 4)
    out = np.zeros_like(mask)
    out[y0:y1, x0:x1] = np.roll(sub, (dy, dx), axis=(0, 1))
    return out


def _inpaint(img, mask):
    return cv2.inpaint(np.ascontiguousarray(img), mask.astype(np.uint8), 3, cv2.INPAINT_TELEA)


class _Scorer:
    """Scores one study under several versions of its ultrasound frames, re-encoding only the frames that change."""

    def __init__(self, model, ckpt, device):
        self.model, self.ckpt, self.device = model, ckpt, device

    def _ac(self):
        return torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda")

    @torch.no_grad()
    def encode(self, x, modality):
        with self._ac():
            return self.model.encode_images(x, modality)["emb"].float()

    @torch.no_grad()
    def probs(self, mg_emb, us_emb):
        m = self.model
        bag_mg = torch.zeros(len(mg_emb), dtype=torch.long, device=self.device)
        bag_us = torch.zeros(len(us_emb), dtype=torch.long, device=self.device)
        p_mg, _, _ = m.pool_bags(mg_emb, bag_mg, 1, "MG")
        p_us, _, z_us = m.pool_bags(us_emb, bag_us, 1, "US")
        z = m.fusion(torch.cat([p_mg, p_us], 1)).squeeze(-1)
        res = {}
        for h, zz in (("fused", z), ("US", z_us)):
            a, b = self.ckpt["platt"][h]
            res[h] = float(sigmoid(a * float(zz.float().cpu()) + b))
        return res


def run(variant="full", device=None, seed=0, log=print):
    suffix = "" if variant == "full" else f"_{variant}"
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    manifest, patients = load_tables()
    log("finding coloured overlays ...")
    masks, boxes, n_px = overlay_masks(manifest)
    us_rows = manifest[manifest.modality == "US"]
    frames = us_rows.assign(overlay=us_rows.idx.map(lambda i: int(i) in masks))
    per_study = frames.groupby("patient_id").overlay.any()
    lab = patients[patients.label >= 0].set_index("patient_id")
    has = per_study.reindex(lab.index).fillna(False).astype(bool)
    from scipy.stats import fisher_exact
    table = [[int((has & (lab.label == 1)).sum()), int((has & (lab.label == 0)).sum())],
             [int((~has & (lab.label == 1)).sum()), int((~has & (lab.label == 0)).sum())]]
    stats = {"n_frames": int(len(frames)), "n_frames_overlay": int(frames.overlay.sum()),
             "n_studies": int(len(lab)), "n_studies_overlay": int(has.sum()),
             "pos_with": table[0][0], "n_with": table[0][0] + table[0][1],
             "pos_without": table[1][0], "n_without": table[1][0] + table[1][1],
             "fisher_p": float(fisher_exact(table)[1]),
             "overlay_px_fraction_median": float(np.median([m.mean() for m in masks.values()])) if masks else 0.0}
    log(f"overlay frames {stats['n_frames_overlay']}/{stats['n_frames']}; studies with overlay "
        f"{stats['n_with']} ({stats['pos_with']} positive), without {stats['n_without']} ({stats['pos_without']} positive)")

    mg_all = np.load(paths.CACHE / "mg.npy", mmap_mode="r")
    us_all = np.load(paths.CACHE / "us.npy", mmap_mode="r")
    splits = json.load(open(paths.RESULTS / variant / "splits.json"))
    rng = np.random.default_rng(seed)
    conds = ["original", "overlay_removed"] + [f"control{c}" for c in range(N_CONTROLS)]
    rows = []
    for k, fold in enumerate(splits):
        model, ckpt = load_fold(variant, k, device)
        hw = ckpt["hw"]

        def prep(arr, m):
            x = torch.from_numpy(np.asarray(arr)).to(device).float().unsqueeze(1)
            return torch.nn.functional.interpolate(x, size=tuple(hw[m]), mode="area") / 255.0

        sc = _Scorer(model, ckpt, device)
        for pid in fold["test"]:
            st = manifest[manifest.patient_id == pid]
            mg_emb = sc.encode(prep(mg_all[np.sort(st[st.modality == "MG"].idx.to_numpy())], "MG"), "MG")
            us_idx = np.sort(st[st.modality == "US"].idx.to_numpy())
            base = np.asarray(us_all[us_idx])
            us_emb = sc.encode(prep(base, "US"), "US")
            changed = [j for j, i in enumerate(us_idx) if int(i) in masks]
            row = {"patient_id": pid, "fold": k, "overlay": bool(changed)}
            scores = {"original": sc.probs(mg_emb, us_emb)}
            if changed:
                versions = {"overlay_removed": [_inpaint(base[j], masks[int(us_idx[j])]) for j in changed]}
                for c in range(N_CONTROLS):
                    versions[f"control{c}"] = [_inpaint(base[j], _shifted(masks[int(us_idx[j])], boxes[int(us_idx[j])], rng))
                                               for j in changed]
                for name, imgs in versions.items():
                    emb = us_emb.clone()
                    emb[changed] = sc.encode(prep(np.stack(imgs), "US"), "US")
                    scores[name] = sc.probs(mg_emb, emb)
            for name in conds:
                s = scores.get(name, scores["original"])     # studies without overlay are unchanged
                row[f"{name}_fused"], row[f"{name}_US"] = s["fused"], s["US"]
            rows.append(row)
        log(f"fold {k} scored ({len(fold['test'])} studies)")
        del model
    df = pd.DataFrame(rows).merge(patients[["patient_id", "label", "birads"]], on="patient_id")
    out = paths.RESULTS / f"overlay_occlusion{suffix}.csv"
    df.to_csv(out, index=False)

    res = {"stats": stats, "auroc": {}, "delta": {}}
    for sub_name, sub in (("all", df), ("with_overlay", df[df.overlay])):
        y = sub.label.to_numpy()
        for h in ("fused", "US"):
            sub = sub.assign(**{f"control_{h}": sub[[f"control{c}_{h}" for c in range(N_CONTROLS)]].mean(1)})
            for name in ("original", "overlay_removed", "control"):
                res["auroc"][f"{sub_name}:{h}:{name}"] = list(bootstrap_ci(y, sub[f"{name}_{h}"].to_numpy(), n_boot=2000)["auroc"])
            for name in ("overlay_removed", "control"):
                d = paired_bootstrap_delta(sub.label, sub[f"original_{h}"], sub[f"{name}_{h}"], n_boot=2000)
                res["delta"][f"{sub_name}:{h}:{name}"] = d
    json.dump(res, open(paths.RESULTS / f"overlay_occlusion{suffix}.json", "w"), indent=1)
    return res
