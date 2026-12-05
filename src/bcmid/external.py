"""External cohorts: caches, scoring with the BCMID-trained models, pixel-free audits and lesion-mask stress tests.

Follows docs/analysis_plan.md, sections B-D, written before any model was applied to an external image. Raw archives
are expected in ~/bcmid_work/external/{busbra,breast,cmmd} (see README). Nothing here trains or tunes a BCMID model.

Cohorts
  busbra  BUS-BRA (Brazil): ultrasound, biopsy-confirmed, lesion masks; unit = case (patient)
  breast  BrEaST (Poland): ultrasound, confirmed diagnosis, lesion masks; unit = case (patient)
  cmmd    CMMD (China): mammography, biopsy-confirmed; unit = breast with a clinical record
"""
import csv
import io
import json
import zipfile

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from . import paths
from .infer import load_fold
from .metrics import sigmoid
from .overlay import _letterbox_mask
from .preprocess import MG_CACHE_HW, decode, preprocess_ultrasound

EXT = paths.WORK / "external"
OUT = paths.RESULTS / "external"
US_COHORTS, COHORTS = ("busbra", "breast"), ("busbra", "breast", "cmmd")
MODALITY = {"busbra": "US", "breast": "US", "cmmd": "MG"}
VARIANTS = ("full", "wimil")
DEV_SEEDS = (0, 1, 2)
N_BOOT = 2000


# ------------------------------------------------------------------------------------------------ caches

def _us_record(img_bytes, mask_bytes):
    arr = decode(img_bytes)
    img, meta = preprocess_ultrasound(arr)
    mask = np.zeros(img.shape, bool)
    for b in mask_bytes:
        m = decode(b)
        m = (m if m.ndim == 2 else m[..., :3].max(2)) > 127
        if m.shape != arr.shape[:2]:
            m = cv2.resize(m.astype(np.uint8), (arr.shape[1], arr.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        mask |= _letterbox_mask(m[meta["y0"]:meta["y1"], meta["x0"]:meta["x1"]])[0]
    return img, mask, meta


def build_busbra():
    rows, imgs, masks = [], [], []
    with zipfile.ZipFile(EXT / "busbra" / "BUSBRA.zip") as z:
        data = list(csv.DictReader(io.TextIOWrapper(z.open("BUSBRA/bus_data.csv"), encoding="utf-8-sig")))
        for i, r in enumerate(data):
            stem = r["ID"]
            img, mask, meta = _us_record(z.read(f"BUSBRA/Images/{stem}.png"),
                                         [z.read(f"BUSBRA/Masks/{stem.replace('bus_', 'mask_')}.png")])
            imgs.append(img), masks.append(mask)
            rows.append(dict(idx=i, case=r["Case"], patient=r["Case"], label=int(r["Pathology"] == "malignant"),
                             birads=int(r["BIRADS"]), device=r["Device"], width=int(r["Width"]), height=int(r["Height"]),
                             seg_ok=meta["seg_ok"]))
    return rows, imgs, masks


def build_breast():
    import openpyxl

    d = EXT / "breast"
    ws = openpyxl.load_workbook(next(d.glob("*.xlsx")), read_only=True).worksheets[0]
    it = ws.iter_rows(values_only=True)
    cols = next(it)
    rows, imgs, masks = [], [], []
    with zipfile.ZipFile(next(d.glob("*.zip"))) as z:
        names = {n.rsplit("/", 1)[-1]: n for n in z.namelist()}
        for i, vals in enumerate(it):
            r = dict(zip(cols, vals))
            mk = [m.strip() for m in str(r["Mask_tumor_filename"]).split("&") if m.strip() in names]
            raw = z.read(names[r["Image_filename"].strip()])
            img, mask, meta = _us_record(raw, [z.read(names[m]) for m in mk])
            imgs.append(img), masks.append(mask)
            rows.append(dict(idx=i, case=r["CaseID"], patient=r["CaseID"], label=int(r["Classification"] == "malignant"),
                             classification=r["Classification"], birads=str(r["BIRADS"]), pixel_size=float(r["Pixel_size"]),
                             width=meta["orig_w"], height=meta["orig_h"], seg_ok=meta["seg_ok"]))
    return rows, imgs, masks


def build_cmmd():
    import openpyxl

    ws = openpyxl.load_workbook(EXT / "cmmd" / "clinical.xlsx", read_only=True).worksheets[0]
    it = ws.iter_rows(values_only=True)
    cols = next(it)
    clin = pd.DataFrame([dict(zip(cols, v)) for v in it if v[0]])
    clin["y"] = (clin.classification.str.strip().str.lower() == "malignant").astype(int)
    lab = clin.groupby(["ID1", "LeftRight"]).y.max().to_dict()
    rows, where = [], []
    for s in json.load(open(EXT / "cmmd" / "series_list.json")):
        path = EXT / "cmmd" / "series" / f"{s['SeriesInstanceUID']}.npz"
        with np.load(path) as f:
            meta = json.loads(str(f["meta"]))
        breasts = len({m["laterality"] for m in meta})
        for j, m in enumerate(meta):
            key = (m["patient"], m["laterality"])
            if key not in lab:                       # the contralateral breast has no clinical record
                continue
            rows.append(dict(idx=len(where), case=f"{key[0]}_{key[1]}", patient=key[0], label=lab[key], subset=key[0][:2],
                             n_images_study=len(meta), n_breasts_study=breasts, width=m["cols"], height=m["rows"],
                             manufacturer=str(m["manufacturer"]), model=str(m["model"]), view=m["view"], seg_ok=m["seg_ok"]))
            where.append((path, j))
    # second pass: write straight into a file-backed array, one series in memory at a time
    out = np.lib.format.open_memmap(EXT / "cmmd" / "images.npy", mode="w+", dtype=np.uint8, shape=(len(where), *MG_CACHE_HW))
    last, x = None, None
    for i, (path, j) in enumerate(where):
        if path != last:
            with np.load(path) as f:
                x, last = f["images"], path
        out[i] = x[j]
    out.flush()
    return rows, None, None


def build(cohort, log=print):
    rows, imgs, masks = {"busbra": build_busbra, "breast": build_breast, "cmmd": build_cmmd}[cohort]()
    d = EXT / cohort
    if imgs is not None:
        np.save(d / "images.npy", np.stack(imgs))
    if masks is not None:
        np.save(d / "masks.npy", np.packbits(np.stack(masks), axis=-1))
    pd.DataFrame(rows).to_csv(d / "table.csv", index=False)
    log(f"[{cohort}] {len(rows)} images cached")


class PackedMasks:
    """Lesion masks kept packed (1 bit per pixel) and unpacked one image at a time."""

    def __init__(self, path, width):
        self.p, self.w = np.load(path, mmap_mode="r"), width

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        return np.unpackbits(np.array(self.p[i]), axis=-1, count=self.w).astype(bool)


def load(cohort, lazy=False):
    d = EXT / cohort
    t = pd.read_csv(d / "table.csv", dtype={"case": str, "patient": str})
    x = np.load(d / "images.npy", mmap_mode="r")
    m = None
    if lazy and (d / "masks.npy").exists():
        m = PackedMasks(d / "masks.npy", x.shape[-1])
    elif (d / "masks.npy").exists():
        m = np.unpackbits(np.load(d / "masks.npy"), axis=-1, count=x.shape[-1]).astype(bool)
    return t, x, m


# --------------------------------------------------------------------------------- lesion-mask manipulations

def _content_box(img):
    ys, xs = np.where(img > 0)
    return (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1) if len(ys) else (0, img.shape[0], 0, img.shape[1])


def _move_away(mask, img, rng, tries=200):
    """The lesion mask shifted inside the scan area to the sampled position with the least overlap with the lesion."""
    y0, y1, x0, x1 = _content_box(img)
    ys, xs = np.where(mask)
    h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    best, best_ov = None, None
    for _ in range(tries):
        ty = int(rng.integers(y0, max(y0 + 1, y1 - h + 1)))
        tx = int(rng.integers(x0, max(x0 + 1, x1 - w + 1)))
        ny, nx = ys - ys.min() + ty, xs - xs.min() + tx
        ok = (ny < mask.shape[0]) & (nx < mask.shape[1])
        ov = mask[ny[ok], nx[ok]].mean()
        if best is None or ov < best_ov:
            best, best_ov = (ny[ok], nx[ok]), ov
        if ov == 0:
            break
    out = np.zeros_like(mask)
    out[best] = True
    return out, float(best_ov)


def draw_calipers(img, mask, step=7, arm=5):
    """White measurement calipers: two dotted axes through the mask's bounding box, each ending in crosses."""
    out = img.copy()
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    for (ya, xa), (yb, xb) in (((cy, x0), (cy, x1)), ((y0, cx), (y1, cx))):
        n = max(2, int(max(abs(yb - ya), abs(xb - xa)) // step))
        for t in np.linspace(0, 1, n + 1):
            cv2.circle(out, (int(round(xa + t * (xb - xa))), int(round(ya + t * (yb - ya)))), 1, 255, -1)
        for y, x in ((ya, xa), (yb, xb)):
            cv2.line(out, (int(x - arm), int(y)), (int(x + arm), int(y)), 255, 2)
            cv2.line(out, (int(x), int(y - arm)), (int(x), int(y + arm)), 255, 2)
    return out


def _inpaint(img, mask):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    return cv2.inpaint(np.ascontiguousarray(img), cv2.dilate(mask.astype(np.uint8), k), 5, cv2.INPAINT_TELEA)


def stress_versions(x, masks, seed=0, folder=None):
    """Per condition the manipulated copy of every ultrasound image (images without a lesion mask are unchanged).
    With `folder`, the copies are file-backed arrays, so that they do not occupy memory."""
    rng = np.random.default_rng(seed)
    names = ("calipers_lesion", "calipers_elsewhere", "lesion_removed", "control_removed")
    if folder is None:
        v = {k: np.array(x) for k in names}
    else:
        folder.mkdir(parents=True, exist_ok=True)
        v = {k: np.lib.format.open_memmap(folder / f"{k}.npy", mode="w+", dtype=np.uint8, shape=x.shape) for k in names}
    overlap = []
    for i in range(len(x)):
        mask = masks[i]
        img = np.ascontiguousarray(x[i])
        if mask.sum() < 20:
            for k in names:
                v[k][i] = img
            continue
        away, ov = _move_away(mask, img, rng)
        overlap.append(ov)
        v["calipers_lesion"][i] = draw_calipers(img, mask)
        v["calipers_elsewhere"][i] = draw_calipers(img, away)
        v["lesion_removed"][i] = _inpaint(img, mask)
        v["control_removed"][i] = _inpaint(img, away)
    return v, overlap


# ----------------------------------------------------------------------------------------------- scoring

def _members(variant, device, seeds=DEV_SEEDS):
    trunk = None
    for s in seeds:
        name = variant if s == 0 else f"{variant}_seed{s}"
        for k in range(5):
            model, ck = load_fold(name, k, device)
            if trunk is None:
                trunk = model.trunk
            model.trunk = trunk
            yield s, k, model, ck


@torch.no_grad()
def case_scores(versions, table, modality, variant, device="cuda", batch=32):
    """Calibrated probability of every case, fold model and version of the images: {version: (n_members, n_cases)}."""
    device = torch.device(device)
    cases = table.case.drop_duplicates().tolist()
    bag = torch.as_tensor(table.case.map({c: i for i, c in enumerate(cases)}).to_numpy().copy(), device=device)
    out, members, thr = {v: [] for v in versions}, [], []
    for s, k, model, ck in _members(variant, device):
        members.append((s, k))
        thr.append(ck["thresholds"][modality])
        a, b = ck["platt"][modality]
        hw = tuple(ck["hw"][modality])
        for name, x in versions.items():
            embs = []
            for i in range(0, len(x), batch):
                t = torch.from_numpy(np.array(x[i:i + batch])).to(device).float().unsqueeze(1)
                t = F.interpolate(t, size=hw, mode="area") / 255.0
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    embs.append(model.encode_images(t, modality)["emb"].float())
            _, _, z = model.pool_bags(torch.cat(embs), bag, len(cases), modality)
            out[name].append(sigmoid(a * z.float().cpu().numpy() + b))
        del model
    return cases, {v: np.stack(p) for v, p in out.items()}, members, np.array(thr)


def case_table(table):
    agg = dict(patient=("patient", "first"), label=("label", "max"), n_images=("idx", "size"))
    for c in ("birads", "device", "subset", "manufacturer", "model", "classification"):
        if c in table:
            agg[c] = (c, "first")
    for c in ("width", "height", "pixel_size", "n_images_study", "n_breasts_study"):
        if c in table:
            agg[c] = (c, "mean")
    return table.groupby("case", sort=False).agg(**agg).reset_index()


def score_cohort(cohort, device="cuda", log=print):
    table, x, masks = load(cohort, lazy=True)
    m = MODALITY[cohort]
    versions = {"original": x}
    info = {}
    if m == "US":
        extra, ov = stress_versions(x, masks, folder=EXT / cohort / "stress")
        versions.update(extra)
        info = {"images_with_mask": len(ov), "median_overlap_control": float(np.median(ov)), "max_overlap_control": float(np.max(ov))}
    ct = case_table(table)
    for variant in VARIANTS:
        cases, probs, members, thr = case_scores(versions, table, m, variant, device)
        assert cases == ct.case.tolist()
        for name, p in probs.items():
            ct[f"{variant}:{name}"] = p.mean(0)
            if name == "original":
                for s in DEV_SEEDS:
                    ct[f"{variant}:seed{s}"] = p[[i for i, (ss, _) in enumerate(members) if ss == s]].mean(0)
        info[f"thr_{variant}"] = float(thr.mean())
        log(f"[{cohort}] {variant} scored ({len(cases)} cases, {len(versions)} versions)")
    OUT.mkdir(parents=True, exist_ok=True)
    ct.to_csv(OUT / f"{cohort}_scores.csv", index=False)
    json.dump(info, open(OUT / f"{cohort}_info.json", "w"), indent=1)


# ------------------------------------------------------------------------------------------ pixel-free audit

def descriptors(cohort, ct):
    d = pd.DataFrame(index=ct.index)
    if cohort == "busbra":
        d = pd.concat([ct[["width", "height", "n_images"]], pd.get_dummies(ct.device, dtype=float)], axis=1)
    elif cohort == "breast":
        d = ct[["width", "height", "pixel_size"]]
    elif cohort == "cmmd":
        d = pd.concat([ct[["width", "height", "n_images_study", "n_breasts_study"]],
                       pd.get_dummies(ct.manufacturer, dtype=float)], axis=1)
    return d.astype(float)


@torch.no_grad()
def encode_dinov3(cohort, device="cuda", batch=16):
    """Case means of the frozen DINOv3 ViT-S/16 features (class token and mean patch token)."""
    from .foundation import Encoder

    table, x, _ = load(cohort)
    m, enc = MODALITY[cohort], Encoder("dinov3_s", device)
    f = []
    for i in range(0, len(x), batch):
        t = torch.from_numpy(np.array(x[i:i + batch])).to(device).float().unsqueeze(1) / 255.0
        o = enc(enc.prepare(t, m), m)
        f.append(torch.cat([o["cls"], o["mean"]], 1).cpu().numpy())
    f = np.concatenate(f)
    cases = table.case.drop_duplicates().tolist()
    np.savez(EXT / cohort / "dinov3_s.npz", cases=np.array(cases),
             feats=np.stack([f[(table.case == c).to_numpy()].mean(0) for c in cases]))


def _cv_scores(X, y, groups, kind, seeds=(0, 1, 2)):
    """Out-of-fold probabilities of a pixel-free or frozen-feature classifier, five folds grouped by patient, one column per seed."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    out = np.zeros((len(y), len(seeds)))
    for j, s in enumerate(seeds):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, groups):
            if kind == "gb":
                clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, random_state=s)
            else:
                clf = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-4, 0, 9), cv=5, scoring="roc_auc",
                                                                           class_weight="balanced", max_iter=3000))
            out[te, j] = clf.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out


# -------------------------------------------------------------------------------------------- statistics

def boot_idx(patients, n_boot=N_BOOT, seed=0):
    """Case indices of patient-level bootstrap resamples."""
    u, inv = np.unique(np.asarray(patients), return_inverse=True)
    members = [np.where(inv == i)[0] for i in range(len(u))]
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.concatenate([members[i] for i in rng.integers(0, len(u), len(u))])


def auc_ci(y, p, patients):
    y, p = np.asarray(y), np.asarray(p)
    b = [roc_auc_score(y[i], p[i]) for i in boot_idx(patients) if y[i].min() != y[i].max()]
    return [float(roc_auc_score(y, p)), *map(float, np.percentile(b, [2.5, 97.5]))]


def paired(y, a, b, patients):
    """AUROC(a) - AUROC(b) with a paired patient-level bootstrap."""
    y, a, b = map(np.asarray, (y, a, b))
    d = np.array([roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]) for i in boot_idx(patients) if y[i].min() != y[i].max()])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return dict(delta=float(roc_auc_score(y, a) - roc_auc_score(y, b)), lo=float(np.percentile(d, 2.5)),
                hi=float(np.percentile(d, 97.5)), p=float(min(1.0, max(p, 1 / len(d)))))


def mean_ci(v, patients):
    v = np.asarray(v, float)
    b = [v[i].mean() for i in boot_idx(patients)]
    return [float(v.mean()), *map(float, np.percentile(b, [2.5, 97.5]))]


def holm(ps):
    order = sorted(ps, key=ps.get)
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        out[k] = run
    return out


def analyse(log=print):
    """Everything in sections B-D of the plan -> results/external/summary.json."""
    res = {}
    for cohort in COHORTS:
        f = OUT / f"{cohort}_scores.csv"
        if not f.exists():
            log(f"[{cohort}] not scored yet, skipped")
            continue
        ct_all = pd.read_csv(f, dtype={"case": str, "patient": str})
        info = json.load(open(OUT / f"{cohort}_info.json"))
        feats = np.load(EXT / cohort / "dinov3_s.npz")
        assert feats["cases"].tolist() == ct_all.case.tolist()
        subsets = {"": np.ones(len(ct_all), bool)}
        if cohort == "cmmd":
            subsets = {"": (ct_all.subset == "D1").to_numpy(), "_all": np.ones(len(ct_all), bool)}
        for tag, keep in subsets.items():
            ct = ct_all[keep].reset_index(drop=True)
            y, pat = ct.label.to_numpy(), ct.patient.to_numpy()
            r = dict(n_cases=int(len(ct)), n_patients=int(ct.patient.nunique()), n_pos=int(y.sum()), n_images=int(ct.n_images.sum()),
                     info=info)
            for v in VARIANTS:
                r[f"auc_{v}"] = auc_ci(y, ct[f"{v}:original"], pat)
                r[f"auc_{v}_seeds"] = [float(roc_auc_score(y, ct[f"{v}:seed{s}"])) for s in DEV_SEEDS]
                r[f"brier_{v}"] = float(np.mean((ct[f"{v}:original"] - y) ** 2))
                r[f"mean_prob_{v}"] = float(ct[f"{v}:original"].mean())
                pred = ct[f"{v}:original"] >= info[f"thr_{v}"]
                r[f"sens_{v}"], r[f"spec_{v}"] = float(pred[y == 1].mean()), float(1 - pred[y == 0].mean())
            r["wimil_minus_full"] = paired(y, ct["wimil:original"], ct["full:original"], pat)
            if "birads" in ct:
                b4 = ct.birads.astype(str).str[0].isin(["4", "5", "6"]).astype(int).to_numpy()
                r["birads4"] = dict(n_pos=int(b4.sum()), **{v: auc_ci(b4, ct[f"{v}:original"], pat) for v in VARIANTS})
            # C: pixel-free audit and frozen features, same folds
            D = descriptors(cohort, ct)
            X = feats["feats"][np.where(keep)[0]]
            meta, gb = _cv_scores(D.to_numpy(), y, pat, "lr"), _cv_scores(D.to_numpy(), y, pat, "gb")
            dino = _cv_scores(X, y, pat, "lr")
            r["descriptors"] = list(D.columns)
            r["auc_meta"], r["auc_meta_gb"], r["auc_dino"] = (auc_ci(y, q.mean(1), pat) for q in (meta, gb, dino))
            r["meta_seeds"] = [float(roc_auc_score(y, meta[:, j])) for j in range(3)]
            r["dino_minus_meta"] = paired(y, dino.mean(1), meta.mean(1), pat)
            # D: stress tests
            if f"full:calipers_lesion" in ct:
                r["stress"] = {}
                neg = y == 0
                for v in VARIANTS:
                    p0, thr = ct[f"{v}:original"], info[f"thr_{v}"]
                    s = {}
                    for c in ("calipers_lesion", "calipers_elsewhere", "lesion_removed", "control_removed"):
                        pc = ct[f"{v}:{c}"]
                        s[c] = dict(abs_dp=mean_ci((pc - p0).abs(), pat), dp=mean_ci(pc - p0, pat),
                                    dp_pos=mean_ci((pc - p0)[y == 1], pat[y == 1]), dp_neg=mean_ci((pc - p0)[neg], pat[neg]),
                                    neg_newly_flagged=float(((pc >= thr) & (p0 < thr))[neg].mean()),
                                    auc=float(roc_auc_score(y, pc)), auc_change=paired(y, pc, p0, pat))
                    r["stress"][v] = s
                r["stress"]["abs_dp_diff_calipers"] = mean_ci((ct["wimil:calipers_lesion"] - ct["wimil:original"]).abs()
                                                              - (ct["full:calipers_lesion"] - ct["full:original"]).abs(), pat)
            res[cohort + tag] = r
            log(f"[{cohort}{tag}] n={len(ct)} pos={y.sum()} full {r['auc_full'][0]:.3f} wimil {r['auc_wimil'][0]:.3f} "
                f"meta {r['auc_meta'][0]:.3f} dinov3 {r['auc_dino'][0]:.3f}")
    prim = {c: res[c]["wimil_minus_full"]["p"] for c in COHORTS if c in res}
    for c, p in holm(prim).items():
        res[c]["wimil_minus_full"]["p_holm"] = p
    json.dump(res, open(OUT / "summary.json", "w"), indent=1)
    return res
