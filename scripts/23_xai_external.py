"""Explanations checked against ground truth: where do the BCMID-trained models look in external ultrasound?

Occlusion attribution (as src/bcmid/xai.py, 9 x 12 cells, logit drop of the ultrasound head) on external images that have a
radiologist's lesion mask: all images of BrEaST and 200 images of BUS-BRA drawn at random (seed 0). Each map is the mean over the
five fold models of partition 0. Per image:
  lesion share      positive attribution on cells that contain lesion pixels / all positive attribution
  lesion enrichment lesion share / share of cells that contain lesion pixels (1 = no preference for the lesion)
  pointing          the most important cell contains lesion pixels
and, on the same image with calipers drawn away from the lesion (stress test of the paper), the same quantities for the caliper
cells. Standard training and WI-MIL are compared on identical images. Exploratory (designed after the external results).
Writes results/xai_external.json and the maps to ~/bcmid_work/external/xai_maps.npz.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from bcmid import paths  # noqa: E402
from bcmid.infer import load_fold  # noqa: E402

GRID, EXT = (9, 12), paths.WORK / "external"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cells(mask):
    t = torch.from_numpy(mask.astype(np.float32))[None, None]
    return (F.adaptive_max_pool2d(t, GRID)[0, 0] > 0).numpy()


@torch.no_grad()
def attribution(models, img):
    """Mean over models of the logit drop when each cell is replaced by the image mean."""
    gh, gw = GRID
    out = np.zeros(gh * gw)
    for model, hw in models:
        x = F.interpolate(torch.from_numpy(np.array(img)).to(dev).float()[None, None], size=hw, mode="area")[0] / 255.0
        H, W = x.shape[-2:]
        ch, cw = H // gh, W // gw
        occ = x.repeat(gh * gw + 1, 1, 1)
        for r in range(gh):
            for c in range(gw):
                occ[r * gw + c, r * ch:(r + 1) * ch, c * cw:(c + 1) * cw] = x.mean()
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            emb = model.encode_images(occ.unsqueeze(1), "US")["emb"].float()
        z = model.branches["US"].head(emb).squeeze(1).float().cpu().numpy()
        out += z[-1] - z[:-1]
    return (out / len(models)).reshape(gh, gw)


def summary(att, lesion, other=None):
    pos = np.clip(att, 0, None)
    tot = pos.sum()
    r = {}
    for nm, m in (("lesion", lesion), ("calipers", other)):
        if m is None or not (0 < m.mean() < 1) or tot <= 1e-9:
            continue
        r[f"{nm}_share"] = float(pos[m].sum() / tot)
        r[f"{nm}_enrichment"] = float(pos[m].sum() / tot / m.mean())
        r[f"{nm}_pointing"] = float(m.flat[int(np.argmax(att))])
    return r


def boot(v, n=2000):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    rng = np.random.default_rng(0)
    b = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return [float(v.mean()), *map(float, np.percentile(b, [2.5, 97.5]))]


def main():
    rows, maps = [], {}
    sel = {}
    for c, n in (("breast", None), ("busbra", 200)):
        t = pd.read_csv(EXT / c / "table.csv", dtype={"case": str})
        pk = np.load(EXT / c / "masks.npy", mmap_mode="r")
        x = np.load(EXT / c / "images.npy", mmap_mode="r")
        cal = np.load(EXT / c / "stress" / "calipers_elsewhere.npy", mmap_mode="r")
        idx = [i for i in range(len(t)) if np.unpackbits(np.array(pk[i]), axis=-1, count=x.shape[-1]).sum() >= 20]
        if n:
            idx = sorted(np.random.default_rng(0).choice(idx, n, replace=False).tolist())
        sel[c] = (t, pk, x, cal, idx)
    part_dir = EXT / "xai_parts"
    part_dir.mkdir(exist_ok=True)
    for variant in ("full", "wimil"):
        todo = [c for c in sel if not (part_dir / f"{variant}_{c}.csv").exists()]
        if not todo:
            continue
        models = []
        for k in range(5):
            m, ck = load_fold(variant, k, dev)
            models.append((m, tuple(ck["hw"]["US"])))
        for c in todo:
            t, pk, x, cal, idx = sel[c]
            part_rows, part_maps = [], {}
            for i in idx:
                lesion_px = np.unpackbits(np.array(pk[i]), axis=-1, count=x.shape[-1]).astype(bool)
                cal_px = np.array(cal[i]) != np.array(x[i])
                a0, a1 = attribution(models, x[i]), attribution(models, cal[i])
                part_maps[f"{variant}__{c}__{i}__orig"], part_maps[f"{variant}__{c}__{i}__cal"] = a0.astype(np.float32), a1.astype(np.float32)
                part_rows.append(dict(variant=variant, cohort=c, idx=int(i), label=int(t.label[i]),
                                 **{f"orig_{k}": v for k, v in summary(a0, cells(lesion_px)).items()},
                                 **{f"cal_{k}": v for k, v in summary(a1, cells(lesion_px), cells(cal_px)).items()}))
            pd.DataFrame(part_rows).to_csv(part_dir / f"{variant}_{c}.csv", index=False)       # saved part by part, so a crash loses one part
            np.savez_compressed(part_dir / f"{variant}_{c}.npz", **part_maps)
            print(f"[{variant}] {c}: {len(idx)} images attributed", flush=True)
        del models
        torch.cuda.empty_cache()
    df = pd.concat([pd.read_csv(part_dir / f"{v}_{c}.csv") for v in ("full", "wimil") for c in sel], ignore_index=True)
    df.to_csv(ROOT / "results/xai_external.csv", index=False)
    R = {}
    for (v, c), g in df.groupby(["variant", "cohort"]):
        R[f"{v}/{c}"] = {k: boot(g[k]) for k in g.columns if k.startswith(("orig_", "cal_"))} | {"n": int(len(g))}
    for c in sel:
        a = df[(df.variant == "full") & (df.cohort == c)].set_index("idx")
        b = df[(df.variant == "wimil") & (df.cohort == c)].set_index("idx")
        for k in ("orig_lesion_share", "cal_calipers_share", "cal_lesion_share"):
            R[f"wimil_minus_full/{c}/{k}"] = boot((b[k] - a[k]).to_numpy())
    json.dump(R, open(ROOT / "results/xai_external.json", "w"), indent=1)
    for k, v in R.items():
        if isinstance(v, dict):
            print(k, {q: round(w[0], 3) for q, w in v.items() if q != "n"}, flush=True)
        else:
            print(k, [round(w, 3) for w in v], flush=True)


if __name__ == "__main__":
    main()
