"""What the study representation keeps about the examination workflow.

For each fold model, the study embedding is the concatenation of the pooled mammography and ultrasound vectors
(the input of the fusion head). Three questions are answered per training variant:

1. Decodability: can a linear probe read a workflow factor from the embedding? The probe is fitted on the fold's
   training studies and scored on its held-out studies; held-out probabilities are pooled. Because the factors are
   associated with the label, each factor is also scored among label-negative studies only, where the probe
   cannot succeed by reading suspicion.
2. Invariance: how far does the embedding move (cosine distance) when a held-out study is shown with one breast
   only, or with its coloured overlays inpainted?
3. Map: t-SNE of the embeddings of all labelled studies under one fold model, for a qualitative view.
"""
import json

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import paths
from .data import load_tables
from .infer import load_fold
from .overlay import _inpaint, _Scorer, overlay_masks
from .report import study_flags

FACTORS = {"bilateral": "Bilateral filing", "overlay": "Colour overlay on ultrasound",
           "many_us": "More than two ultrasound frames", "digital": "Digital mammography system"}


def _study_embeddings(model, sc, ds_cache, manifest, masks, pids, hw, device):
    """Embedding as stored, with one breast only and with overlays removed, per study."""
    mg_all, us_all = ds_cache

    def prep(arr, m):
        x = torch.from_numpy(np.asarray(arr)).to(device).float().unsqueeze(1)
        return torch.nn.functional.interpolate(x, size=tuple(hw[m]), mode="area") / 255.0

    def pool(emb, m):
        bag = torch.zeros(len(emb), dtype=torch.long, device=device)
        return model.pool_bags(emb, bag, 1, m)[0][0]

    out = {"stored": {}, "one_breast": {}, "overlay_removed": {}}
    for pid in pids:
        st = manifest[manifest.patient_id == pid]
        mg = st[st.modality == "MG"].sort_values("idx")
        us_idx = np.sort(st[st.modality == "US"].idx.to_numpy())
        base = np.asarray(us_all[us_idx])
        mg_emb = sc.encode(prep(mg_all[mg.idx.to_numpy()], "MG"), "MG")
        us_emb = sc.encode(prep(base, "US"), "US")
        p_mg, p_us = pool(mg_emb, "MG"), pool(us_emb, "US")
        out["stored"][pid] = torch.cat([p_mg, p_us]).float().cpu().numpy()
        lat = mg.laterality.to_numpy()
        if (lat == "L").any() and (lat == "R").any():
            sides = [torch.cat([pool(mg_emb[torch.as_tensor(lat == s, device=device)], "MG"), p_us]) for s in "LR"]
            out["one_breast"][pid] = [v.float().cpu().numpy() for v in sides]
        changed = [j for j, i in enumerate(us_idx) if int(i) in masks]
        if changed:
            clean = us_emb.clone()
            clean[changed] = sc.encode(prep(np.stack([_inpaint(base[j], masks[int(us_idx[j])]) for j in changed]), "US"), "US")
            out["overlay_removed"][pid] = torch.cat([p_mg, pool(clean, "US")]).float().cpu().numpy()
    return out


def _cos_dist(a, b):
    return float(1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def run(variants, device=None, tsne_fold=0, log=print):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    manifest, patients = load_tables()
    lab = patients[patients.label >= 0].set_index("patient_id")
    masks, _, _ = overlay_masks(manifest)
    mg_all = np.load(paths.CACHE / "mg.npy", mmap_mode="r")
    us_all = np.load(paths.CACHE / "us.npy", mmap_mode="r")
    flags = study_flags(manifest, lab.reset_index())
    us = manifest[manifest.modality == "US"]
    has_ov = us.assign(o=us.idx.map(lambda i: int(i) in masks)).groupby("patient_id").o.any()
    factor = {"bilateral": flags.bilateral_mg, "overlay": has_ov.reindex(lab.index).fillna(False).astype(bool),
              "many_us": flags.many_us, "digital": flags.digital_mg}
    res, maps = {}, {}
    for variant in variants:
        if not (paths.RUNS / variant / "fold4.pt").exists():
            log(f"[{variant}] not trained yet, skipping")
            continue
        splits = json.load(open(paths.RESULTS / variant / "splits.json"))
        held = {f: {} for f in FACTORS}
        shift = {"one_breast": [], "overlay_removed": []}
        for k, fold in enumerate(splits):
            model, ckpt = load_fold(variant, k, device)
            sc = _Scorer(model, ckpt, device)
            ids = fold["train"] + fold["val"] + fold["test"]
            with torch.no_grad():
                emb = _study_embeddings(model, sc, (mg_all, us_all), manifest, masks, ids, ckpt["hw"], device)
            Xtr = np.stack([emb["stored"][p] for p in fold["train"]])
            Xte = np.stack([emb["stored"][p] for p in fold["test"]])
            for f in FACTORS:
                ytr = factor[f].loc[fold["train"]].to_numpy().astype(int)
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced"))
                clf.fit(Xtr, ytr)
                for p, s in zip(fold["test"], clf.predict_proba(Xte)[:, 1]):
                    held[f][p] = float(s)
            for p in fold["test"]:
                if p in emb["one_breast"]:
                    shift["one_breast"].append(np.mean([_cos_dist(emb["stored"][p], v) for v in emb["one_breast"][p]]))
                if p in emb["overlay_removed"]:
                    shift["overlay_removed"].append(_cos_dist(emb["stored"][p], emb["overlay_removed"][p]))
            if k == tsne_fold:
                pids = list(lab.index)
                maps[variant] = (pids, np.stack([emb["stored"][p] for p in pids]), set(fold["test"]))
            del model
            log(f"[{variant}] fold {k} embedded")
        r = {"probe": {}, "probe_negatives": {}, "shift": {k: float(np.mean(v)) for k, v in shift.items() if v}}
        for f in FACTORS:
            ids = list(held[f])
            y = factor[f].loc[ids].to_numpy().astype(int)
            s = np.array([held[f][p] for p in ids])
            r["probe"][f] = float(roc_auc_score(y, s))
            neg = lab.label.loc[ids].to_numpy() == 0
            if len(np.unique(y[neg])) == 2:
                r["probe_negatives"][f] = float(roc_auc_score(y[neg], s[neg]))
        res[variant] = r
        log(f"[{variant}] {r}")
    json.dump(res, open(paths.RESULTS / "representation.json", "w"), indent=1)

    from sklearn.manifold import TSNE

    coords = {}
    for variant, (pids, X, test) in maps.items():
        Z = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(
            StandardScaler().fit_transform(X))
        coords[variant] = {"ids": pids, "xy": Z.tolist(), "test": [p in test for p in pids],
                           "label": lab.label.loc[pids].astype(int).tolist(),
                           **{f: factor[f].loc[pids].astype(int).tolist() for f in FACTORS}}
    json.dump(coords, open(paths.RESULTS / "representation_tsne.json", "w"))
    return res
