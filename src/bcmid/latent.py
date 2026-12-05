"""Workflow-conditional cross-modal contrastive latent model (XCL) on frozen foundation features.

Idea. Mammography and ultrasound of the same breast are two views of one lesion; the shared latent space should
keep what the two modalities agree on. A plain cross-modal contrastive objective would also reward anything else
the two modalities share, and in BCMID that includes the examination workflow (film or digital era, one or both
breasts filed, side-tagged files), which predicts the label. XCL therefore conditions the contrastive negatives
on the workflow: a study's mammography must be matched to its own ultrasound against studies with the same
workflow pattern, so the pattern itself is useless for matching. Two workflow counterfactuals of every study
(one breast, random number of ultrasound frames, overlays removed or pasted) are also contrasted as positives.
Classification is a prototype rule in the shared latent: both modalities share a "suspicious" and a "benign"
prototype, so every study and every modality can be explained by its distance to them and by its nearest
training studies.

    image features (frozen encoders, cached)  ->  modality adapter  ->  gated-attention bag pooling
      ->  projection to the shared latent (unit sphere)  ->  prototype logits (fused, MG, US)

    loss = weighted BCE  +  LAMBDA_XM * conditional cross-modal InfoNCE  +  LAMBDA_CF * counterfactual InfoNCE

All hyper-parameters below were fixed before the first cross-validated run and are not tuned on test folds.
"""
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import foundation, paths
from .data import MODALITIES, load_tables, make_folds
from .metrics import fit_platt, sigmoid, youden_threshold

D_HID, D_LAT, DROP = 256, 128, 0.25
TAU = 0.1
LAMBDA_XM, LAMBDA_CF = 0.5, 0.5
STEPS, LR, WD = 300, 1e-3, 1e-2
N_ENSEMBLE = 5
P_FILING, P_REMOVE, P_PASTE, P_CLEAN = 0.5, 0.5, 0.25, 0.2
MIN_GROUP = 4                   # conditional negatives fall back to all studies for smaller workflow groups

VARIANTS = {
    "xcl": {},
    # development change after the first ablations: the counterfactual InfoNCE also draws its negatives from
    # studies with the same workflow pattern (unconditioned, it made acquisition era decodable from the latent)
    "xcl2": dict(cond_cf=True),
    "xcl_uncond": dict(conditional=False),          # cross-modal negatives not conditioned on the workflow
    "xcl_noxm": dict(lambda_xm=0.0),                # no cross-modal term
    "xcl_nocf": dict(lambda_cf=0.0, counterfactual=False),   # no workflow counterfactuals
    "xcl_cls": dict(lambda_xm=0.0, lambda_cf=0.0, counterfactual=False),  # classifier only, same network
    "xcl_linear": dict(prototype=False),            # linear heads instead of shared prototypes
}


# ----------------------------------------------------------------------------------------------- data

def workflow_table():
    """Per study: the binary workflow pattern used to condition negatives, and the metadata descriptors."""
    manifest, patients = load_tables()
    mg, us = manifest[manifest.modality == "MG"], manifest[manifest.modality == "US"]
    digital = (~mg.inverted.astype(str).str.lower().eq("true")).groupby(mg.patient_id).any()
    bilateral = mg[mg.laterality.isin(["L", "R"])].groupby("patient_id").laterality.nunique().gt(1)
    untagged = us.laterality.eq("UNK").groupby(us.patient_id).any()
    t = patients.set_index("patient_id")[["label", "n_mg", "n_us"]].copy()
    t["digital_mg"] = digital.reindex(t.index).fillna(False).astype(int)
    t["bilateral_mg"] = bilateral.reindex(t.index).fillna(False).astype(int)
    t["untagged_us"] = untagged.reindex(t.index).fillna(False).astype(int)
    t["pattern"] = t.digital_mg * 4 + t.bilateral_mg * 2 + t.untagged_us
    return t


class FeatureBank:
    """Cached features of several encoders, concatenated per image, on the device."""

    def __init__(self, encoders, device="cuda"):
        self.device, self.encoders = device, list(encoders)
        manifest, patients = load_tables()
        self.patients, self.wf = patients, workflow_table()
        self.label = dict(zip(patients.patient_id, patients.label))
        feats = [foundation.load(k) for k in self.encoders]
        self.x = {}
        for m in MODALITIES:
            for src in (("clean", "inpainted", "pasted") if m == "US" else ("clean",)):
                parts = []
                for f in feats:
                    key = f"{m}_{src}" if f"{m}_{src}_cls" in f else f"{m}_clean"
                    cls, mean = f[f"{key}_cls"], f[f"{key}_mean"]
                    if src != "clean":
                        cls, mean = (cls[0], mean[0]) if cls.ndim == 3 else (cls, mean)
                        cls, mean = cls[None], mean[None]
                    parts.append(np.concatenate([cls, mean], -1))
                self.x[(m, src)] = torch.from_numpy(np.concatenate(parts, -1)).to(device).float()
        self.dim = {m: self.x[(m, "clean")].shape[-1] for m in MODALITIES}
        self.n_views = self.x[("MG", "clean")].shape[0]
        self.has_overlay = torch.zeros(self.x[("US", "clean")].shape[1], dtype=torch.bool, device=device)
        self.has_overlay[torch.as_tensor(feats[0]["US_has_overlay"], device=device)] = True
        lat = manifest[manifest.modality == "MG"].set_index("idx").laterality.map({"L": 0, "R": 1}).fillna(2)
        self.mg_lat = torch.full((self.x[("MG", "clean")].shape[1],), 2, dtype=torch.long, device=device)
        self.mg_lat[torch.as_tensor(lat.index.to_numpy().copy(), device=device)] = torch.as_tensor(
            lat.to_numpy().astype(int).copy(), device=device)
        self.index = {m: manifest[manifest.modality == m].groupby("patient_id").idx.apply(
            lambda s: np.sort(s.to_numpy())).to_dict() for m in MODALITIES}

    def subset(self, pids):
        """Flat image lists of the given studies: image -> study position."""
        out = {}
        for m in MODALITIES:
            img = np.concatenate([self.index[m][p] for p in pids])
            st = np.concatenate([np.full(len(self.index[m][p]), b) for b, p in enumerate(pids)])
            out[m] = (torch.as_tensor(img, device=self.device), torch.as_tensor(st, device=self.device))
        pat = torch.as_tensor(self.wf.loc[pids, "pattern"].to_numpy().copy(), device=self.device)
        bil = torch.as_tensor(self.wf.loc[pids, "bilateral_mg"].to_numpy().copy(), device=self.device).bool()
        return dict(img=out, n=len(pids), pattern=pat, bilateral=bil)

    def view(self, sub, gen, counterfactual=True, augment=True):
        """One random (counterfactual) view of every study in `sub`: per modality (features, bag index)."""
        dev, n = self.device, sub["n"]

        def rand(k):
            return torch.rand(k, generator=gen, device=dev)

        out = {}
        for m in MODALITIES:
            img, st = sub["img"][m]
            keep = torch.ones(len(img), dtype=torch.bool, device=dev)
            if counterfactual and m == "MG":
                one = sub["bilateral"] & (rand(n) < P_FILING)
                side = (rand(n) < 0.5).long()
                keep = ~one[st] | (self.mg_lat[img] == side[st])
            if counterfactual and m == "US":
                cnt = torch.bincount(st, minlength=n)
                k = (rand(n) * cnt).floor().long() + 1                    # uniform 1..n_frames
                order = torch.argsort(st.float() + rand(len(img)) * 0.5)  # random order within each study
                start = torch.cumsum(cnt, 0) - cnt
                pos = torch.empty_like(order)
                pos[order] = torch.arange(len(img), device=dev) - start[st[order]]
                keep = pos < k[st]
            img, st = img[keep], st[keep]
            v = torch.randint(self.n_views, (len(img),), generator=gen, device=dev) if augment \
                else torch.zeros(len(img), dtype=torch.long, device=dev)
            if augment:
                v = torch.where(rand(len(img)) < P_CLEAN, torch.zeros_like(v), v)
            x = self.x[(m, "clean")][v, img]
            if counterfactual and m == "US":
                u, has = rand(len(img)), self.has_overlay[img]
                rem, pas = has & (u < P_REMOVE), ~has & (u < P_PASTE)
                x = torch.where(rem[:, None], self.x[(m, "inpainted")][0, img], x)
                x = torch.where(pas[:, None], self.x[(m, "pasted")][0, img], x)
            out[m] = (x, st)
        return out


# ---------------------------------------------------------------------------------------------- model

class GatedAttention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.v, self.u, self.w = nn.Linear(d, d // 2), nn.Linear(d, d // 2), nn.Linear(d // 2, 1)

    def forward(self, h, bag, n):
        a = self.w(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h))).squeeze(1)
        amax = torch.full((n,), -1e9, device=h.device).scatter_reduce(0, bag, a, "amax", include_self=True)
        e = torch.exp(a - amax[bag])
        s = torch.zeros(n, device=h.device).index_add(0, bag, e)
        w = e / s[bag].clamp_min(1e-12)
        return torch.zeros(n, h.shape[1], device=h.device).index_add(0, bag, w[:, None] * h), w


class XCL(nn.Module):
    def __init__(self, dims, prototype=True):
        super().__init__()
        self.adapt = nn.ModuleDict({m: nn.Sequential(nn.LayerNorm(d), nn.Dropout(DROP), nn.Linear(d, D_HID), nn.GELU(),
                                                     nn.Dropout(DROP), nn.Linear(D_HID, D_HID)) for m, d in dims.items()})
        self.pool = nn.ModuleDict({m: GatedAttention(D_HID) for m in dims})
        self.proj = nn.ModuleDict({m: nn.Sequential(nn.Linear(D_HID, D_HID), nn.GELU(), nn.Linear(D_HID, D_LAT))
                                   for m in dims})
        self.prototype = prototype
        if prototype:
            self.protos = nn.Parameter(torch.randn(2, D_LAT) * 0.1)
            self.log_scale = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))
            self.bias = nn.Parameter(torch.zeros(3))
        else:
            self.heads = nn.ModuleDict({h: nn.Linear(D_LAT, 1) for h in ("fused", *dims)})

    def forward(self, view, n):
        z, att = {}, {}
        for m, (x, bag) in view.items():
            b, att[m] = self.pool[m](self.adapt[m](x), bag, n)
            z[m] = F.normalize(self.proj[m](b), dim=1)
        z["fused"] = F.normalize(z["MG"] + z["US"], dim=1)
        logits = {}
        for j, h in enumerate(("fused", "MG", "US")):
            if self.prototype:
                p = F.normalize(self.protos, dim=1)
                logits[h] = self.log_scale.exp() * (z[h] @ (p[1] - p[0])) + self.bias[j]
            else:
                logits[h] = self.heads[h](z[h]).squeeze(1)
        return logits, z, att


def info_nce(a, b, tau=TAU, pattern=None):
    """Symmetric InfoNCE between rows of a and b (row i of a matches row i of b). With `pattern`, the negatives of
    a row are restricted to rows with the same workflow pattern (rows of rare patterns keep every negative)."""
    logits = a @ b.T / tau
    if pattern is not None:
        same = pattern[:, None] == pattern[None, :]
        small = same.sum(1) < MIN_GROUP
        mask = same | small[:, None] | small[None, :]
        logits = logits.masked_fill(~mask, float("-inf"))
    t = torch.arange(len(a), device=a.device)
    return 0.5 * (F.cross_entropy(logits, t) + F.cross_entropy(logits.T, t))


# ------------------------------------------------------------------------------------------- training

def _weights(bank, pids, reweight=True):
    from .train import metadata_weights

    y = np.array([bank.label[p] for p in pids], float)
    w = metadata_weights(list(pids)) if reweight else {p: 1.0 for p in pids}
    w = np.array([w[p] for p in pids])
    w = w * np.where(y == 1, (1 - y.mean()) / y.mean(), 1.0)
    return torch.as_tensor(y, device=bank.device).float(), torch.as_tensor(w / w.mean(), device=bank.device).float()


def train_one(bank, pids, seed, cfg):
    torch.manual_seed(seed)
    gen = torch.Generator(device=bank.device).manual_seed(seed)
    sub = bank.subset(pids)
    y, w = _weights(bank, pids, cfg.get("reweight", True))
    net = XCL(bank.dim, prototype=cfg.get("prototype", True)).to(bank.device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS, pct_start=0.1)
    cf = cfg.get("counterfactual", True)
    lxm, lcf = cfg.get("lambda_xm", LAMBDA_XM), cfg.get("lambda_cf", LAMBDA_CF)
    pattern = sub["pattern"] if cfg.get("conditional", True) else None
    net.train()
    for _ in range(STEPS):
        va, vb = bank.view(sub, gen, counterfactual=cf), bank.view(sub, gen, counterfactual=cf)
        (la, za, _), (lb, zb, _) = net(va, sub["n"]), net(vb, sub["n"])
        loss = 0.0
        for lg in (la, lb):
            bce = sum(F.binary_cross_entropy_with_logits(lg[h], y, weight=w) * c
                      for h, c in (("fused", 1.0), ("MG", 0.5), ("US", 0.5)))
            loss = loss + 0.5 * bce
        if lxm:
            loss = loss + lxm * 0.5 * (info_nce(za["MG"], zb["US"], pattern=pattern) +
                                       info_nce(zb["MG"], za["US"], pattern=pattern))
        if lcf:
            loss = loss + lcf * info_nce(za["fused"], zb["fused"], pattern=pattern if cfg.get("cond_cf") else None)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    return net


@torch.no_grad()
def score(bank, nets, pids, view=None):
    """Mean logits of the ensemble on clean, complete studies (or on a given view)."""
    sub = bank.subset(pids)
    v = view or bank.view(sub, None, counterfactual=False, augment=False)
    outs = [net(v, sub["n"]) for net in nets]
    logits = {h: torch.stack([o[0][h] for o in outs]).mean(0).cpu().numpy() for h in ("fused", "MG", "US")}
    z = {h: torch.stack([o[1][h] for o in outs]).mean(0).cpu().numpy() for h in ("fused", "MG", "US")}
    return logits, z


# ------------------------------------------------------------------------------ workflow counterfactuals

@torch.no_grad()
def counterfactual_scores(bank, nets, pids, calib, rng, n_draws=3):
    """Same conditions as workflow.py, at feature level: original, one breast, one frame, both, all routes."""
    rows = []
    a, b = calib
    for pid in pids:
        mg = bank.index["MG"][pid]
        us = bank.index["US"][pid]
        lat = bank.mg_lat[torch.as_tensor(mg, device=bank.device)].cpu().numpy()
        sides = [s for s in (0, 1) if (lat == s).any()]
        mg_sets = [mg[lat == s] for s in sides] if len(sides) == 2 else [mg]
        picks = [int(rng.integers(len(us))) for _ in range(n_draws)] if len(us) > 1 else None
        us_sets = [us[[j]] for j in picks] if picks else [us]

        def prob(mg_idx, us_idx, inpaint=False):
            mgx = bank.x[("MG", "clean")][0, torch.as_tensor(mg_idx, device=bank.device)]
            ui = torch.as_tensor(us_idx, device=bank.device)
            usx = bank.x[("US", "clean")][0, ui]
            if inpaint:
                usx = torch.where(bank.has_overlay[ui][:, None], bank.x[("US", "inpainted")][0, ui], usx)
            v = {"MG": (mgx, torch.zeros(len(mg_idx), dtype=torch.long, device=bank.device)),
                 "US": (usx, torch.zeros(len(us_idx), dtype=torch.long, device=bank.device))}
            lg = torch.stack([net(v, 1)[0]["fused"] for net in nets]).mean().item()
            return float(sigmoid(a * lg + b))

        res = {"original": prob(mg, us),
               "one_breast": np.mean([prob(s, us) for s in mg_sets]),
               "one_frame": np.mean([prob(mg, u) for u in us_sets]),
               "one_breast_one_frame": np.mean([prob(s, u) for s in mg_sets for u in us_sets]),
               "all_routes": np.mean([prob(s, u, inpaint=True) for s in mg_sets for u in us_sets]),
               "overlay_removed": prob(mg, us, inpaint=True)}
        rows.append({"patient_id": pid, "bilateral": len(mg_sets) == 2, "n_us": len(us), **res})
    return rows


# ----------------------------------------------------------------------------------------------- run

def run_name(variant, encoders, seed):
    enc = "+".join(encoders)
    return f"{variant}__{enc}" + ("" if seed == 0 else f"_seed{seed}")


def run(variant="xcl", encoders=("dinov3_s", "dinov2_s"), seed=0, device=None, log=print):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = VARIANTS[variant]
    bank = FeatureBank(encoders, device)
    folds = make_folds(bank.patients, seed=seed)
    rng = np.random.default_rng(seed)
    frames, cf_rows, xm, probe_rows = [], [], [], []
    ckpt_dir = paths.RUNS / "latent" / run_name(variant, encoders, seed)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for k, f in enumerate(folds):
        nets = [train_one(bank, f["train"], 1000 * seed + 10 * k + e, cfg) for e in range(N_ENSEMBLE)]
        (lv, zv), (lt, zt) = score(bank, nets, f["val"]), score(bank, nets, f["test"])
        _, ztr = score(bank, nets, f["train"])
        # workflow decodability: a linear probe fitted on the training studies' latents, applied to the test studies
        from sklearn.linear_model import LogisticRegression
        for var in ("digital_mg", "bilateral_mg", "untagged_us"):
            ytr = bank.wf.loc[f["train"], var].to_numpy()
            if len(set(ytr)) < 2:
                continue
            pr = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(ztr["fused"], ytr)
            for pid, s in zip(f["test"], pr.decision_function(zt["fused"])):
                probe_rows.append(dict(patient_id=pid, fold=k, var=var, score=float(s),
                                       target=int(bank.wf.loc[pid, var]), label=int(bank.label[pid])))
        yv = np.array([bank.label[p] for p in f["val"]])
        dfs = {s: pd.DataFrame({"patient_id": f[s], "fold": k}) for s in ("test", "val")}
        calib = None
        for h in ("fused", "MG", "US"):
            a, b = fit_platt(lv[h], yv)
            thr = youden_threshold(sigmoid(a * lv[h] + b), yv)
            if h == "fused":
                calib = (a, b)
            for s, lg in (("val", lv[h]), ("test", lt[h])):
                dfs[s][f"logit_{h}"], dfs[s][f"prob_{h}"], dfs[s][f"thr_{h}"] = lg, sigmoid(a * lg + b), thr
        for s, z in (("val", zv), ("test", zt)):
            zdf = pd.concat([pd.DataFrame(z[h], columns=[f"z_{h}_{i}" for i in range(D_LAT)]) for h in ("fused", "MG", "US")],
                            axis=1)
            dfs[s] = pd.concat([dfs[s].reset_index(drop=True), zdf], axis=1)
        frames += [dfs["test"].assign(split="test"), dfs["val"].assign(split="val")]
        # cross-modal retrieval on the held-out studies: rank of the own ultrasound for each mammography
        sim = zt["MG"] @ zt["US"].T
        ranks = (sim > np.diag(sim)[:, None]).sum(1)
        pat = bank.wf.loc[f["test"], "pattern"].to_numpy()
        same = pat[:, None] == pat[None, :]
        ranks_c = ((sim > np.diag(sim)[:, None]) & same).sum(1)
        xm.append(dict(fold=k, n=len(ranks), top1=float((ranks == 0).mean()), top5=float((ranks < 5).mean()),
                       top1_within_pattern=float((ranks_c == 0).mean()), chance_top1=float(1 / len(ranks))))
        for r in counterfactual_scores(bank, nets, f["test"], calib, rng):
            cf_rows.append({**r, "fold": k, "thr": float(dfs["test"].thr_fused.iloc[0])})
        torch.save(dict(nets=[n.state_dict() for n in nets], calib=calib, cfg=cfg, encoders=list(encoders),
                        dims=bank.dim, fold=f, thr=float(dfs["test"].thr_fused.iloc[0])), ckpt_dir / f"fold{k}.pt")
        log(f"[{variant}|{'+'.join(encoders)}|seed {seed}] fold {k}: test AUROC "
            f"{_auc(dfs['test'].patient_id, lt['fused'], bank):.3f}")
        del nets
    preds = pd.concat(frames, ignore_index=True)
    preds = preds.merge(bank.patients[["patient_id", "group_id", "birads", "category", "label"]], on="patient_id")
    out = paths.RESULTS / "latent" / run_name(variant, encoders, seed)
    out.mkdir(parents=True, exist_ok=True)
    zcols = [c for c in preds.columns if c.startswith("z_")]
    preds[preds.split == "test"].drop(columns=["split", *zcols]).to_csv(out / "oof_predictions.csv", index=False)
    preds[preds.split == "val"].drop(columns=["split", *zcols]).to_csv(out / "val_predictions.csv", index=False)
    preds[preds.split == "test"][["patient_id", "fold", *zcols]].to_csv(out / "oof_latent.csv.gz", index=False)
    cf = pd.DataFrame(cf_rows).merge(bank.patients[["patient_id", "label", "birads"]], on="patient_id")
    cf.to_csv(out / "workflow_counterfactuals.csv", index=False)
    pd.DataFrame(probe_rows).to_csv(out / "workflow_probe.csv", index=False)
    json.dump(dict(variant=variant, encoders=list(encoders), seed=seed, cfg=cfg, retrieval=xm,
                   hparams=dict(D_HID=D_HID, D_LAT=D_LAT, DROP=DROP, TAU=TAU, LAMBDA_XM=LAMBDA_XM, LAMBDA_CF=LAMBDA_CF,
                                STEPS=STEPS, LR=LR, WD=WD, N_ENSEMBLE=N_ENSEMBLE, P_FILING=P_FILING, P_REMOVE=P_REMOVE,
                                P_PASTE=P_PASTE, P_CLEAN=P_CLEAN, MIN_GROUP=MIN_GROUP)),
              open(out / "run.json", "w"), indent=1)
    return out


def probe_run(encoders=("dinov3_s",), seed=0, device=None, log=print):
    """Baseline: study mean of the clean features per modality -> logistic regression (as baselines.py), with the
    same workflow counterfactuals applied to the mean."""
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    bank = FeatureBank(encoders, device)
    X0 = {m: bank.x[(m, "clean")][0].cpu().numpy() for m in MODALITIES}
    Xi = bank.x[("US", "inpainted")][0].cpu().numpy()
    has = bank.has_overlay.cpu().numpy()
    lat = bank.mg_lat.cpu().numpy()

    def feat(mg_idx, us_idx, inpaint=False):
        us = np.where(has[us_idx][:, None], Xi[us_idx], X0["US"][us_idx]) if inpaint else X0["US"][us_idx]
        return np.concatenate([X0["MG"][mg_idx].mean(0), us.mean(0)])

    def Xs(pids):
        return np.stack([feat(bank.index["MG"][p], bank.index["US"][p]) for p in pids])

    folds = make_folds(bank.patients, seed=seed)
    rng = np.random.default_rng(seed)
    frames, cf_rows = [], []
    for k, f in enumerate(folds):
        ytr = np.array([bank.label[p] for p in f["train"]])
        yv = np.array([bank.label[p] for p in f["val"]])
        Xtr, Xv, Xt = Xs(f["train"]), Xs(f["val"]), Xs(f["test"])
        d_mg = X0["MG"].shape[1]
        dfs = {s: pd.DataFrame({"patient_id": f[s], "fold": k, "split": s}) for s in ("val", "test")}
        for h, sl in (("fused", slice(None)), ("MG", slice(0, d_mg)), ("US", slice(d_mg, None))):
            m_ = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-4, 0, 9), cv=5, scoring="roc_auc",
                                                                      class_weight="balanced", max_iter=2000,
                                                                      random_state=seed)).fit(Xtr[:, sl], ytr)
            zv, zt = m_.decision_function(Xv[:, sl]), m_.decision_function(Xt[:, sl])
            a_, b_ = fit_platt(zv, yv)
            thr_ = youden_threshold(sigmoid(a_ * zv + b_), yv)
            for s, z in (("val", zv), ("test", zt)):
                dfs[s][f"logit_{h}"], dfs[s][f"prob_{h}"], dfs[s][f"thr_{h}"] = z, sigmoid(a_ * z + b_), thr_
            if h == "fused":
                clf, a, b, thr = m_, a_, b_, thr_
        frames += list(dfs.values())
        for pid in f["test"]:
            mg, us = bank.index["MG"][pid], bank.index["US"][pid]
            sides = [s for s in (0, 1) if (lat[mg] == s).any()]
            mg_sets = [mg[lat[mg] == s] for s in sides] if len(sides) == 2 else [mg]
            us_sets = [us[[int(rng.integers(len(us)))]] for _ in range(3)] if len(us) > 1 else [us]

            def p(mi, ui, inp=False):
                return float(sigmoid(a * clf.decision_function(feat(mi, ui, inp)[None])[0] + b))

            cf_rows.append(dict(patient_id=pid, fold=k, bilateral=len(mg_sets) == 2, n_us=len(us), thr=thr,
                                original=p(mg, us), one_breast=np.mean([p(s, us) for s in mg_sets]),
                                one_frame=np.mean([p(mg, u) for u in us_sets]),
                                one_breast_one_frame=np.mean([p(s, u) for s in mg_sets for u in us_sets]),
                                all_routes=np.mean([p(s, u, True) for s in mg_sets for u in us_sets]),
                                overlay_removed=p(mg, us, True)))
        log(f"[lr|{'+'.join(encoders)}|seed {seed}] fold {k}: test AUROC {_auc(f['test'], dfs['test'].logit_fused, bank):.3f}")
    preds = pd.concat(frames, ignore_index=True).merge(
        bank.patients[["patient_id", "group_id", "birads", "category", "label"]], on="patient_id")
    out = paths.RESULTS / "latent" / run_name("lr", encoders, seed)
    out.mkdir(parents=True, exist_ok=True)
    preds[preds.split == "test"].drop(columns="split").to_csv(out / "oof_predictions.csv", index=False)
    preds[preds.split == "val"].drop(columns="split").to_csv(out / "val_predictions.csv", index=False)
    pd.DataFrame(cf_rows).merge(bank.patients[["patient_id", "label", "birads"]], on="patient_id").to_csv(
        out / "workflow_counterfactuals.csv", index=False)
    return out


def _auc(pids, logits, bank):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score([bank.label[p] for p in pids], logits)
