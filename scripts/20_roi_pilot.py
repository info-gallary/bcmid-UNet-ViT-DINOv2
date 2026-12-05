"""Stage 0 pilot of docs/frontier_plan.md: lesion crops from erased operator marks. Crop rule and GO criterion are fixed there.

    python scripts/20_roi_pilot.py sheet <png>     contact sheet of random BCMID crops, no scores, no PyTorch
    python scripts/20_roi_pilot.py run             encode and score -> results/roi_pilot.json
"""
import io
import json
import os
import sys
import warnings
import zipfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

WORK = Path.home() / "bcmid_work"
HW, SIDE = (504, 672), 384
SAT, MIN_PX, EDGE, MARGIN, MIN_SIDE = 50, 50, 0.04, 0.25, 96


def letterbox_mask(mask):
    """Geometry of preprocess._letterbox; returns the mask and the content box."""
    h, w = mask.shape
    s = min(HW[0] / h, HW[1] / w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    r = cv2.resize(mask.astype(np.uint8) * 255, (nw, nh), interpolation=cv2.INTER_AREA) > 0
    out, y0, x0 = np.zeros(HW, bool), (HW[0] - nh) // 2, (HW[1] - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = r
    return out, (y0, y0 + nh, x0, x0 + nw)


def square(img, y0, y1, x0, x1):
    """Crop of the box with margin, at least MIN_SIDE, padded to a square and resized."""
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    s = max((y1 - y0), (x1 - x0)) * (1 + 2 * MARGIN)
    s = int(round(max(s, MIN_SIDE)))
    a, b = int(round(cy - s / 2)), int(round(cx - s / 2))
    out = np.zeros((s, s), np.uint8)
    ya, yb, xa, xb = max(a, 0), min(a + s, img.shape[0]), max(b, 0), min(b + s, img.shape[1])
    out[ya - a:yb - a, xa - b:xb - b] = img[ya:yb, xa:xb]
    return cv2.resize(out, (SIDE, SIDE), interpolation=cv2.INTER_AREA if s > SIDE else cv2.INTER_LINEAR)


def bcmid_crops():
    kw = dict(dtype={"patient_id": str}, keep_default_na=False)
    man = pd.read_csv(WORK / "processed/manifest.csv", **kw)
    us, cache = man[man.modality == "US"], np.load(WORK / "processed/us.npy", mmap_mode="r")
    k, k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    rows, crops, whole, dropped = [], [], [], 0
    with zipfile.ZipFile(WORK / "raw/BCMID.zip") as z:
        for r in us.itertuples():
            arr = cv2.imdecode(np.frombuffer(z.read(r.member), np.uint8), cv2.IMREAD_COLOR).astype(np.int16)
            c = arr[int(r.y0):int(r.y1), int(r.x0):int(r.x1)]
            m = (c.max(2) - c.min(2)) > SAT
            if m.sum() < MIN_PX:
                continue
            m, (y0, y1, x0, x1) = letterbox_mask(cv2.dilate(m.astype(np.uint8), k) > 0)
            ey, ex = EDGE * (y1 - y0), EDGE * (x1 - x0)
            n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k2))
            keep = [i for i in range(1, n) if st[i, 0] > x0 + ex and st[i, 1] > y0 + ey and st[i, 0] + st[i, 2] < x1 - ex
                    and st[i, 1] + st[i, 3] < y1 - ey]
            if not keep:
                dropped += 1
                continue
            b = np.array([[st[i, 1], st[i, 1] + st[i, 3], st[i, 0], st[i, 0] + st[i, 2]] for i in keep])
            img = cv2.inpaint(np.ascontiguousarray(cache[int(r.idx)]), m.astype(np.uint8), 3, cv2.INPAINT_TELEA)
            crops.append(square(img, b[:, 0].min(), b[:, 1].max(), b[:, 2].min(), b[:, 3].max()))
            whole.append(img)
            rows.append(dict(case=r.patient_id, idx=int(r.idx)))
    return pd.DataFrame(rows), np.stack(crops), np.stack(whole), dropped


def external_crops(name):
    d = WORK / "external" / name
    t = pd.read_csv(d / "table.csv", dtype={"case": str, "patient": str})
    x, pk = np.load(d / "images.npy", mmap_mode="r"), np.load(d / "masks.npy", mmap_mode="r")
    keep, crops = [], []
    for i in range(len(x)):
        ys, xs = np.where(np.unpackbits(np.array(pk[i]), axis=-1, count=x.shape[-1]))
        if len(ys) >= 20:
            keep.append(i)
            crops.append(square(np.array(x[i]), ys.min(), ys.max() + 1, xs.min(), xs.max() + 1))
    return t.iloc[keep].reset_index(drop=True), np.stack(crops), np.array(x[keep])


def main():
    if sys.argv[1] == "sheet":
        t, crops, whole, dropped = bcmid_crops()
        print(f"{len(t)} frames with a usable mark in {t.case.nunique()} studies; {dropped} marked frames dropped (only edge components)")
        i = np.random.default_rng(0).choice(len(t), 24, False)
        cv2.imwrite(sys.argv[2], np.vstack([np.hstack([np.hstack([cv2.resize(whole[j], (200, 150)), cv2.resize(crops[j], (150, 150))])
                                                       for j in i[r * 4:r * 4 + 4]]) for r in range(6)]))
        return
    import torch
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from bcmid.foundation import Encoder

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc = Encoder("dinov3_s", dev)

    def encode(x):
        f = []
        for i in range(0, len(x), 16):
            t = torch.from_numpy(np.array(x[i:i + 16])).to(dev).float().unsqueeze(1) / 255.0
            if t.shape[-1] != SIDE:
                t = enc.prepare(t, "US")
            o = enc(t, "US")
            f.append(torch.cat([o["cls"], o["mean"]], 1).cpu().numpy())
        return np.concatenate(f)

    def cases(t, f):
        ids = t.case.drop_duplicates().tolist()
        return ids, np.stack([f[(t.case == c).to_numpy()].mean(0) for c in ids])

    pat = pd.read_csv(WORK / "processed/patients.csv", dtype={"patient_id": str}, keep_default_na=False).set_index("patient_id")
    t, c, w, dropped = bcmid_crops()
    ok = t.case.map(lambda p: int(pat.label[p]) >= 0).to_numpy()
    t, c, w = t[ok].reset_index(drop=True), c[ok], w[ok]
    ids, B = {}, {}
    for k, x in (("crop", c), ("whole", w)):
        ids[k], B[k] = cases(t, encode(x))
    yb = np.array([int(pat.label[p]) for p in ids["crop"]])
    E = {}
    for n in ("busbra", "breast"):
        tt, cc, ww = external_crops(n)
        i1, fc = cases(tt, encode(cc))
        _, fw = cases(tt, encode(ww))
        g = tt.drop_duplicates("case").set_index("case")
        E[n] = dict(crop=fc, whole=fw, y=g.label[i1].to_numpy(), g=g.patient[i1].to_numpy())

    def fit(X, y, Xt):
        return make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-4, 0, 9), cv=5, scoring="roc_auc",
                                                                    class_weight="balanced", max_iter=3000)).fit(X, y).predict_proba(Xt)[:, 1]

    def boot(y, g, a, b=None, n=2000):
        u, inv = np.unique(g, return_inverse=True)
        mem, r, d = [np.where(inv == i)[0] for i in range(len(u))], np.random.default_rng(0), []
        while len(d) < n:
            i = np.concatenate([mem[q] for q in r.integers(0, len(u), len(u))])
            if y[i].min() != y[i].max():
                d.append(roc_auc_score(y[i], a[i]) - (roc_auc_score(y[i], b[i]) if b is not None else 0))
        return [float(roc_auc_score(y, a) - (roc_auc_score(y, b) if b is not None else 0)), *map(float, np.percentile(d, [2.5, 97.5]))]

    R = dict(n_studies=len(yb), n_pos=int(yb.sum()), n_frames=len(t), dropped_frames=dropped, device=dev)
    go = True
    for n, e in E.items():
        o = "breast" if n == "busbra" else "busbra"
        pc, pw = fit(B["crop"], yb, e["crop"]), fit(B["whole"], yb, e["whole"])
        d = boot(e["y"], e["g"], pc, pw)
        R[n] = dict(bcmid_crop=boot(e["y"], e["g"], pc), bcmid_whole=boot(e["y"], e["g"], pw), gain=d,
                    other_crop=boot(e["y"], e["g"], fit(E[o]["crop"], E[o]["y"], e["crop"])),
                    other_whole=boot(e["y"], e["g"], fit(E[o]["whole"], E[o]["y"], e["whole"])))
        go &= R[n]["bcmid_crop"][0] >= 0.75 and d[0] >= 0.05 and d[1] > 0
        print(n, json.dumps({k: [round(z, 3) for z in v] for k, v in R[n].items()}), flush=True)
    R["GO"] = bool(go)
    print("GO" if go else "NO-GO", flush=True)
    json.dump(R, open(ROOT / "results/roi_pilot.json", "w"), indent=1)


if __name__ == "__main__":
    main()
