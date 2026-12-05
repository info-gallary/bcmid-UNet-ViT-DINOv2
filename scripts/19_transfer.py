"""Exploratory: why do BCMID-trained models fail in other hospitals? A decomposition on frozen DINOv3 features.

Designed on 2026-12-03 AFTER the external results of docs/analysis_plan.md had been seen, so everything here is exploratory.
One classifier (standardised logistic regression) and one encoder (DINOv3 ViT-S/16, never trained on breast images) are used
throughout; only the training data change. Each experiment isolates one candidate cause:

  hospital  train in one cohort, test in the others (off-diagonal of the transfer matrix)
  label     BUS-BRA and BrEaST carry both a BI-RADS category and a biopsy-based label: same images, two training labels
  size      BUS-BRA subsampled to the number of positive and negative studies of BCMID
  scanner   inside BUS-BRA, train on one scanner model and test on the other
  leak      BCMID with coloured marks inpainted, and BCMID restricted to workflow-homogeneous studies
  mixing    does adding BCMID to another cohort help or hurt in the third?

No PyTorch: reads cached features only (runs beside a GPU job). Writes results/transfer.json.
"""
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegressionCV  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from bcmid.preprocess import group_id  # noqa: E402

WORK = Path.home() / "bcmid_work"
RNG = np.random.default_rng(0)


def lr():
    return make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-4, 0, 9), cv=5, scoring="roc_auc",
                                                                class_weight="balanced", max_iter=3000))


def ci(y, p, g, n=1000, ref=None):
    """AUROC with a patient bootstrap; with `ref`, the paired difference AUROC(p) - AUROC(ref)."""
    u, inv = np.unique(g, return_inverse=True)
    mem = [np.where(inv == i)[0] for i in range(len(u))]
    r, b = np.random.default_rng(0), []

    def m(i):
        return roc_auc_score(y[i], p[i]) - (roc_auc_score(y[i], ref[i]) if ref is not None else 0.0)
    while len(b) < n:
        i = np.concatenate([mem[k] for k in r.integers(0, len(u), len(u))])
        if y[i].min() != y[i].max():
            b.append(m(i))
    return [float(m(np.arange(len(y)))), *map(float, np.percentile(b, [2.5, 97.5]))]


def cohort(name):
    t = pd.read_csv(ROOT / "results/external" / f"{name}_scores.csv", dtype={"case": str, "patient": str})
    f = np.load(WORK / "external" / name / "dinov3_s.npz")
    assert f["cases"].tolist() == t.case.tolist()
    return t, f["feats"].astype(np.float32)


# ---------------------------------------------------------------- BCMID at study level (mean over the images of the study)
kw = dict(dtype={"patient_id": str, "group_id": str}, keep_default_na=False)
man, pat = pd.read_csv(WORK / "processed/manifest.csv", **kw), pd.read_csv(WORK / "processed/patients.csv", **kw)
pat = pat[pat.label.astype(int) >= 0].reset_index(drop=True)
mg, us = man[man.modality == "MG"], man[man.modality == "US"]
digital = (~mg.inverted.astype(str).str.lower().eq("true")).groupby(mg.patient_id).any()
bilat = mg[mg.laterality.isin(["L", "R"])].groupby("patient_id").laterality.nunique().gt(1)
untag = us.laterality.eq("UNK").groupby(us.patient_id).any()
F = np.load(WORK / "features/dinov3_s.npz")
feat = {"MG": np.concatenate([F["MG_clean_cls"][0], F["MG_clean_mean"][0]], 1).astype(np.float32),
        "US": np.concatenate([F["US_clean_cls"][0], F["US_clean_mean"][0]], 1).astype(np.float32),
        "USinp": np.concatenate([F["US_inpainted_cls"], F["US_inpainted_mean"]], 1).astype(np.float32)}


def study(key):
    g = (mg if key == "MG" else us).groupby("patient_id").idx.apply(lambda s: s.astype(int).to_numpy())
    return np.stack([feat[key][g[p]].mean(0) for p in pat.patient_id])


yb, gb = pat.label.astype(int).to_numpy(), pat.patient_id.map(group_id).to_numpy()
homo = np.array([not (digital.get(p, False) or bilat.get(p, False) or untag.get(p, False)) for p in pat.patient_id])
print("BCMID", len(pat), "studies,", yb.sum(), "positive; homogeneous", homo.sum(), yb[homo].sum(), flush=True)

bra, Xbra = cohort("busbra")
pol, Xpol = cohort("breast")
chn, Xchn = cohort("cmmd")
b4 = {"bra": bra.birads.astype(str).str[0].isin(list("456")).astype(int).to_numpy(),
      "pol": pol.birads.astype(str).str[0].isin(list("456")).astype(int).to_numpy()}
D = {"BCMID": (study("US"), yb, gb), "BUS-BRA": (Xbra, bra.label.to_numpy(), bra.patient.to_numpy()),
     "BrEaST": (Xpol, pol.label.to_numpy(), pol.patient.to_numpy())}
R = {}


def fit_score(X, y, Xt):
    return lr().fit(X, y).predict_proba(Xt)[:, 1]


def show(k, v):
    R[k] = v
    print(f"{k:62s} " + (f"{v[0]:.3f} ({v[1]:.3f}-{v[2]:.3f})" if isinstance(v, list) else str(v)), flush=True)


# hospital: full matrix (diagonal: five-fold cross-validation grouped by patient)
for a, (X, y, g) in D.items():
    for b, (Xt, yt, gt) in D.items():
        if a == b:
            p = np.zeros(len(y))
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g):
                p[te] = fit_score(X[tr], y[tr], X[te])
        else:
            p = fit_score(X, y, Xt)
        show(f"matrix: {a} -> {b}", ci(yt, p, gt))

# label: the same images with the radiologist's category instead of the biopsy result as training label
show("label: BUS-BRA trained on BI-RADS>=4 -> BrEaST (biopsy)", ci(D["BrEaST"][1], fit_score(Xbra, b4["bra"], Xpol), D["BrEaST"][2]))
show("label: BrEaST trained on BI-RADS>=4 -> BUS-BRA (biopsy)", ci(D["BUS-BRA"][1], fit_score(Xpol, b4["pol"], Xbra), D["BUS-BRA"][2]))
show("label: BCMID -> BUS-BRA (BI-RADS>=4)", ci(b4["bra"], fit_score(*D["BCMID"][:2], Xbra), D["BUS-BRA"][2]))
show("label: BCMID -> BrEaST (BI-RADS>=4)", ci(b4["pol"], fit_score(*D["BCMID"][:2], Xpol), D["BrEaST"][2]))

# size: BUS-BRA cut to the size and class balance of BCMID, 20 draws
np_, nn_ = int(yb.sum()), int((yb == 0).sum())
for lab, yy in (("biopsy", bra.label.to_numpy()), ("BI-RADS>=4", b4["bra"])):
    v = []
    for _ in range(20):
        i = np.concatenate([RNG.choice(np.where(yy == 1)[0], np_, False), RNG.choice(np.where(yy == 0)[0], nn_, False)])
        v.append(roc_auc_score(D["BrEaST"][1], fit_score(Xbra[i], yy[i], Xpol)))
    show(f"size: BUS-BRA cut to BCMID size, {lab} label -> BrEaST", [float(np.mean(v)), float(np.min(v)), float(np.max(v))])

# scanner: leave one scanner out inside BUS-BRA
dev = bra.device.str.split("@").str[0].str.strip().to_numpy()
for a, b in (("GE Logiq 7", "GE Logiq 5"), ("GE Logiq 5", "GE Logiq 7")):
    i, j = dev == a, dev == b
    show(f"scanner: BUS-BRA {a} -> {b} (n={i.sum()}/{j.sum()})", ci(bra.label.to_numpy()[j], fit_score(Xbra[i], bra.label.to_numpy()[i], Xbra[j]),
                                                                        bra.patient.to_numpy()[j]))

# leak: close the BCMID routes that can be closed, then transfer
for nm, X, keep in (("marks inpainted", study("USinp"), np.ones(len(yb), bool)), ("homogeneous studies only", study("US"), homo),
                    ("homogeneous + marks inpainted", study("USinp"), homo)):
    for t in ("BUS-BRA", "BrEaST"):
        show(f"leak: BCMID {nm} -> {t}", ci(D[t][1], fit_score(X[keep], yb[keep], D[t][0]), D[t][2]))

# mixing: hospital-standardised pooling of two cohorts, tested on the third
Z = {k: (StandardScaler().fit_transform(X), y, g) for k, (X, y, g) in D.items()}
for tr, te in ((("BUS-BRA",), "BrEaST"), (("BUS-BRA", "BCMID"), "BrEaST"), (("BrEaST",), "BUS-BRA"), (("BrEaST", "BCMID"), "BUS-BRA"),
               (("BCMID",), "BUS-BRA"), (("BCMID",), "BrEaST"), (("BUS-BRA", "BrEaST"), "BCMID")):
    X, y = np.concatenate([Z[k][0] for k in tr]), np.concatenate([Z[k][1] for k in tr])
    show(f"mixing (each cohort standardised by itself): {' + '.join(tr)} -> {te}", ci(Z[te][1], fit_score(X, y, Z[te][0]), Z[te][2]))

# task: BCMID negatives are partly normal studies; the external cohorts contain lesions only (BrEaST has four normal cases)
bir = pat.birads.astype(str).str[0].astype(int).to_numpy()
Xus = study("US")
ov = set(int(i) for i in F["US_has_overlay"])
g = us.groupby("patient_id").idx.apply(lambda s: s.astype(int).to_numpy())
marked = [np.array([i for i in g[p] if i in ov]) for p in pat.patient_id]
has = np.array([len(m) > 0 for m in marked])
Xmk = np.stack([feat["USinp"][m].mean(0) if len(m) else np.zeros(feat["USinp"].shape[1]) for m in marked])
for nm, X, keep in (("BI-RADS 1 vs 4-6", Xus, (bir == 1) | (bir >= 4)), ("BI-RADS 2-3 vs 4-6", Xus, (bir == 2) | (bir == 3) | (bir >= 4)),
                    ("BI-RADS 3 vs 4-6", Xus, bir >= 3), ("frames the operator marked only, marks inpainted", Xmk, has)):
    for t in ("BUS-BRA", "BrEaST"):
        show(f"task: BCMID {nm} ({(yb[keep] == 0).sum()}/{yb[keep].sum()}) -> {t}", ci(D[t][1], fit_score(X[keep], yb[keep], D[t][0]), D[t][2]))

# frames: the gain of training on the frames the operator marked could come from WHICH studies have marks;
# compare frame choices within the same studies
def frames(sel, keep):
    return np.stack([feat["USinp"][s].mean(0) for s, k in zip(sel, keep) if k])


un = [np.array([i for i in g[p] if i not in ov]) for p in pat.patient_id]
allf = [g[p] for p in pat.patient_id]
both = has & np.array([len(u) > 0 for u in un])
for t in ("BUS-BRA", "BrEaST"):
    y, gg, Xt = D[t][1], D[t][2], D[t][0]
    ref = fit_score(frames(allf, has), yb[has], Xt)
    show(f"frames: studies with a mark, all frames, marks erased -> {t}", ci(y, ref, gg))
    show(f"frames: same studies, marked frames only, paired difference -> {t}",
         ci(y, fit_score(frames(marked, has), yb[has], Xt), gg, ref=ref))
    ref2 = fit_score(frames(allf, both), yb[both], Xt)
    for nm, sel in (("marked frames only", marked), ("unmarked frames only", un)):
        show(f"frames: studies with both kinds, {nm}, paired difference -> {t}", ci(y, fit_score(frames(sel, both), yb[both], Xt), gg, ref=ref2))

# mammography
d1 = (chn.subset == "D1").to_numpy()
Xm, yc, gc = study("MG"), chn.label.to_numpy(), chn.patient.to_numpy()
show("mammography: BCMID -> CMMD D1", ci(yc[d1], fit_score(Xm, yb, Xchn[d1]), gc[d1]))
show("mammography: CMMD D1 -> BCMID", ci(yb, fit_score(Xchn[d1], yc[d1], Xm), gb))
show("mammography: BCMID -> CMMD D1, each standardised by itself",
     ci(yc[d1], fit_score(StandardScaler().fit_transform(Xm), yb, StandardScaler().fit_transform(Xchn[d1])), gc[d1]))
json.dump(R, open(ROOT / "results/transfer.json", "w"), indent=1)
