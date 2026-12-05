"""BI-RADS lexicon as an architectural prior: a descriptor bottleneck for breast-ultrasound malignancy.

The radiologist describes a lesion with the BI-RADS ultrasound lexicon (shape, margin, echo pattern, posterior features,
calcifications) and decides from the description. The model is built the same way: an image is first scored on lexicon
descriptors, and malignancy is predicted from those scores only, so every prediction is a weighted list of findings a
radiologist can check.

Descriptor scores come from BiomedCLIP's shared image-text space without any training (zero-shot): the score of a descriptor
is the cosine similarity of the image to sentences stating the finding minus that to sentences stating its absence. The
sentences below were written from the lexicon before any score was computed and were not changed afterwards. BrEaST
provides the radiologists' own descriptor annotations, so the zero-shot scores can be checked against them.

Exploratory relative to docs/analysis_plan.md (designed after the external results were known); its confirmatory test is on
cohorts that were sealed at the time of writing (docs/frontier_plan.md).
"""
import json

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import foundation, paths
from .preprocess import group_id

EXT = paths.WORK / "external"
OUT = paths.RESULTS / "concepts"
T = "breast ultrasound image of a mass with {}"
# descriptor: (sentences stating the finding, sentences stating its absence), BI-RADS fifth edition wording
LEXICON = {
    "irregular_shape": (["an irregular shape", "an irregular, non-oval outline"], ["an oval shape", "a round, regular shape"]),
    "not_circumscribed": (["a non-circumscribed margin", "ill-defined margins"], ["a circumscribed margin", "well-defined, smooth margins"]),
    "indistinct": (["indistinct margins", "a blurred, indistinct border"], ["a sharp, distinct border", "a clearly defined margin"]),
    "angular": (["angular margins", "sharp angular corners along the margin"], ["smooth margins without angles", "a rounded margin"]),
    "microlobulated": (["microlobulated margins", "small undulations along the margin"], ["a smooth margin", "an even, non-lobulated margin"]),
    "spiculated": (["spiculated margins", "radiating spicules from the margin"], ["a smooth margin without spicules", "a circumscribed margin"]),
    "hypoechoic": (["hypoechoic echo pattern", "a darker echo texture than fat"], ["isoechoic echo pattern", "an echo texture similar to fat"]),
    "heterogeneous": (["a heterogeneous echo pattern", "mixed internal echoes"], ["a homogeneous echo pattern", "uniform internal echoes"]),
    "anechoic": (["an anechoic interior like a simple cyst", "no internal echoes"], ["solid internal echoes", "an echogenic solid interior"]),
    "complex_cystic_solid": (["a complex cystic and solid pattern", "both cystic and solid components"],
                             ["a purely solid pattern", "a uniform solid interior"]),
    "posterior_shadowing": (["posterior acoustic shadowing", "a dark shadow behind the mass"],
                            ["no posterior acoustic features", "no shadow behind the mass"]),
    "posterior_enhancement": (["posterior acoustic enhancement", "a bright band behind the mass"],
                              ["no posterior acoustic features", "no enhancement behind the mass"]),
    "echogenic_halo": (["an echogenic halo around it", "a bright rim surrounding the mass"], ["no halo around it", "no rim surrounding the mass"]),
    "calcifications": (["calcifications within it", "bright echogenic foci inside"], ["no calcifications", "no echogenic foci inside"]),
}
# expected direction for malignancy according to the lexicon (+1 suspicious, -1 reassuring); used only to read the weights
EXPECTED = {"irregular_shape": 1, "not_circumscribed": 1, "indistinct": 1, "angular": 1, "microlobulated": 1, "spiculated": 1,
            "hypoechoic": 1, "heterogeneous": 1, "anechoic": -1, "complex_cystic_solid": 1, "posterior_shadowing": 1,
            "posterior_enhancement": -1, "echogenic_halo": 1, "calcifications": 1}


def breast_truth(table):
    """Radiologist descriptor labels of BrEaST, aligned with LEXICON (NaN where not applicable)."""
    import openpyxl

    ws = openpyxl.load_workbook(next((EXT / "breast").glob("*.xlsx")), read_only=True).worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    d = pd.DataFrame(rows[1:], columns=rows[0]).astype(str).set_index("CaseID")
    d = d.loc[table.case.astype(str)]
    na = d.Shape.eq("not applicable").to_numpy()
    m, e, p = d.Margin.str, d.Echogenicity, d.Posterior_features
    lab = {"irregular_shape": d.Shape.eq("irregular"), "not_circumscribed": m.startswith("not circumscribed"),
           "indistinct": m.contains("indistinct"), "angular": m.contains("angular"), "microlobulated": m.contains("microlobulated"),
           "spiculated": m.contains("spiculated"), "hypoechoic": e.eq("hypoechoic"), "heterogeneous": e.eq("heterogeneous"),
           "anechoic": e.eq("anechoic"), "complex_cystic_solid": e.str.startswith("complex"),
           "posterior_shadowing": p.isin(["shadowing", "combined"]), "posterior_enhancement": p.isin(["enhancement", "combined"]),
           "echogenic_halo": d.Halo.eq("yes"), "calcifications": d.Calcifications.isin(["in a mass", "intraductal"])}
    out = pd.DataFrame({k: v.to_numpy().astype(float) for k, v in lab.items()})
    out.loc[na] = np.nan
    return out


@torch.no_grad()
def text_axes(device="cpu"):
    """One unit vector per descriptor: mean embedding of its 'present' sentences minus that of its 'absent' sentences."""
    import open_clip

    enc = foundation.Encoder("biomedclip", device)
    tok = open_clip.get_tokenizer(f"local-dir:{foundation.ENCODERS['biomedclip']['dir']}")

    def emb(texts):
        z = enc.net.encode_text(tok([T.format(t) for t in texts]).to(device)).float()
        return torch.nn.functional.normalize(z, dim=-1).mean(0)

    axes = np.stack([(emb(pos) - emb(neg)).cpu().numpy() for pos, neg in LEXICON.values()])
    return enc, axes


@torch.no_grad()
def joint(enc, x, batch=32):
    out = []
    for i in range(0, len(x), batch):
        t = torch.from_numpy(np.array(x[i:i + batch])).to(enc.dev).float().unsqueeze(1) / 255.0
        out.append(enc(enc.prepare(t, "US"), "US")["joint"].cpu().numpy())
    return np.concatenate(out)


def lr():
    return make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-4, 1, 11), cv=5, scoring="roc_auc",
                                                                class_weight="balanced", max_iter=5000))


def ci(y, p, g, ref=None, n=1000):
    u, inv = np.unique(g, return_inverse=True)
    mem, r, b = [np.where(inv == i)[0] for i in range(len(u))], np.random.default_rng(0), []

    def m(i):
        return roc_auc_score(y[i], p[i]) - (roc_auc_score(y[i], ref[i]) if ref is not None else 0.0)
    while len(b) < n:
        i = np.concatenate([mem[k] for k in r.integers(0, len(u), len(u))])
        if y[i].min() != y[i].max():
            b.append(m(i))
    return [float(m(np.arange(len(y)))), *map(float, np.percentile(b, [2.5, 97.5]))]


def run(device="cpu", log=print):
    OUT.mkdir(parents=True, exist_ok=True)
    enc, axes = text_axes(device)
    names = list(LEXICON)
    R = {"descriptors": names}

    # ---- images -> joint embeddings (case means), clean and stressed
    cohorts = {}
    for c in ("busbra", "breast"):
        t = pd.read_csv(EXT / c / "table.csv", dtype={"case": str, "patient": str})
        x = np.load(EXT / c / "images.npy", mmap_mode="r")
        ver = {"original": joint(enc, x)}
        for v in ("calipers_lesion", "calipers_elsewhere", "lesion_removed"):
            ver[v] = joint(enc, np.load(EXT / c / "stress" / f"{v}.npy", mmap_mode="r"))
        cohorts[c] = (t, ver)
        log(f"[{c}] {len(t)} images embedded in 4 versions")
    F = np.load(paths.WORK / "features" / "biomedclip.npz")
    kw = dict(dtype={"patient_id": str}, keep_default_na=False)
    man, pat = pd.read_csv(paths.CACHE / "manifest.csv", **kw), pd.read_csv(paths.CACHE / "patients.csv", **kw)
    pat = pat[pat.label.astype(int) >= 0].reset_index(drop=True)
    us = man[man.modality == "US"].groupby("patient_id").idx.apply(lambda s: s.astype(int).to_numpy())
    jb = F["US_inpainted_joint"].astype(np.float32)                 # coloured marks erased, as in the leak-closed analyses
    jb = jb / np.linalg.norm(jb, axis=1, keepdims=True)

    # ---- 1. do the zero-shot descriptor scores agree with the radiologists? (BrEaST, image level)
    tb, vb = cohorts["breast"]
    truth = breast_truth(tb)
    sb = vb["original"] @ axes.T
    R["validity"] = {}
    for j, k in enumerate(names):
        ok = truth[k].notna().to_numpy()
        y = truth[k].to_numpy()[ok]
        if 0 < y.sum() < len(y):
            R["validity"][k] = dict(n_pos=int(y.sum()), n=int(len(y)), auc=ci(y, sb[ok, j], tb.case.to_numpy()[ok]))
            log(f"validity {k:24s} n+={int(y.sum()):3d} AUROC {R['validity'][k]['auc'][0]:.3f}")

    # ---- 2. transfer: descriptor bottleneck versus black box on the same encoder
    def case_level(t, z):
        ids = t.case.drop_duplicates().tolist()
        g = t.drop_duplicates("case").set_index("case")
        return np.stack([z[(t.case == c).to_numpy()].mean(0) for c in ids]), g.label[ids].to_numpy(), g.patient[ids].to_numpy()

    D = {"BCMID": (np.stack([jb[us[p]].mean(0) for p in pat.patient_id]), pat.label.astype(int).to_numpy(),
                   pat.patient_id.map(group_id).to_numpy())}
    for c, nm in (("busbra", "BUS-BRA"), ("breast", "BrEaST")):
        D[nm] = case_level(*cohorts[c][:1], cohorts[c][1]["original"])
    R["transfer"] = {}
    for a in D:
        for b in D:
            if a == b:
                continue
            Za, ya, _ = D[a]
            Zb, yb, gb = D[b]
            pc = lr().fit(Za @ axes.T, ya).predict_proba(Zb @ axes.T)[:, 1]
            pk = lr().fit(Za, ya).predict_proba(Zb)[:, 1]
            R["transfer"][f"{a} -> {b}"] = dict(descriptors=ci(yb, pc, gb), black_box=ci(yb, pk, gb), difference=ci(yb, pc, gb, ref=pk))
            log(f"transfer {a:8s} -> {b:8s} descriptors {R['transfer'][f'{a} -> {b}']['descriptors'][0]:.3f} "
                f"black box {R['transfer'][f'{a} -> {b}']['black_box'][0]:.3f}")

    # ---- 3. which findings carry the decision (bottleneck trained on all of BUS-BRA)
    Z, y, _ = D["BUS-BRA"]
    m = lr().fit(Z @ axes.T, y)
    w = m[-1].coef_[0]
    R["weights_busbra"] = {k: float(v) for k, v in zip(names, w)}
    R["weights_agree"] = int(sum(np.sign(w[j]) == EXPECTED[k] for j, k in enumerate(names)))

    # ---- 4. caliper stress test: does the bottleneck react less to drawn marks than the black box?
    R["stress"] = {}
    for train, test, c in (("BUS-BRA", "BrEaST", "breast"), ("BrEaST", "BUS-BRA", "busbra"), ("BCMID", "BUS-BRA", "busbra"),
                           ("BCMID", "BrEaST", "breast")):
        Za, ya, _ = D[train]
        t, ver = cohorts[c]
        mc, mk = lr().fit(Za @ axes.T, ya), lr().fit(Za, ya)
        base = {v: case_level(t, ver[v]) for v in ver}
        yb, gb = base["original"][1], base["original"][2]
        res = {}
        for kind, model, f in (("descriptors", mc, lambda z: z @ axes.T), ("black_box", mk, lambda z: z)):
            p0 = model.predict_proba(f(base["original"][0]))[:, 1]
            thr = np.quantile(p0[yb == 0], 0.9)                      # 90% specificity on the cohort as stored
            for v in ("calipers_lesion", "calipers_elsewhere", "lesion_removed"):
                p1 = model.predict_proba(f(base[v][0]))[:, 1]
                res[f"{kind}:{v}"] = dict(abs_dp=float(np.abs(p1 - p0).mean()), dp_pos=float((p1 - p0)[yb == 1].mean()),
                                          dp_neg=float((p1 - p0)[yb == 0].mean()),
                                          neg_flagged=float(((p1 >= thr) & (p0 < thr))[yb == 0].mean()), auc=float(roc_auc_score(yb, p1)))
        R["stress"][f"{train} -> {test}"] = res
        log(f"stress {train} -> {test}: calipers on lesion, newly flagged benign: descriptors "
            f"{res['descriptors:calipers_lesion']['neg_flagged']:.2f}, black box {res['black_box:calipers_lesion']['neg_flagged']:.2f}")
    json.dump(R, open(OUT / "concepts.json", "w"), indent=1)
    np.save(OUT / "text_axes.npy", axes)
    return R
