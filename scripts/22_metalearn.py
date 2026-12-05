"""Exploratory: can a meta-learner restore transfer to an unseen hospital? Leave-one-hospital-out on frozen DINOv3 features.

Hospitals (ultrasound): BCMID, BUS-BRA, BrEaST. For each held-out hospital the model is trained on the other two and tested on it.
All configurations below were fixed before the first run and are reported whatever their result:
  erm_lr    pooled logistic regression, each training hospital standardised by its own statistics
  erm_mlp   pooled two-layer network (128 hidden units, dropout 0.3), class-balanced loss
  mldg      the same network trained by meta-learning for domain generalisation (Li et al., AAAI 2018): at every step one training
            hospital is the meta-train domain and the other the meta-test domain; loss = L_train(w) + beta * L_test(w - alpha * grad L_train)
  *_tta     the same models with the held-out hospital standardised by its own feature statistics (unlabelled, transductive)
Five seeds per network. Writes results/metalearn.json. CPU only.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.linear_model import LogisticRegressionCV  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from bcmid.preprocess import group_id  # noqa: E402

torch.set_num_threads(3)
WORK = Path.home() / "bcmid_work"
STEPS, LR, WD, ALPHA, BETA, SEEDS = 400, 1e-3, 1e-3, 0.1, 1.0, (0, 1, 2, 3, 4)


def cohort(name):
    t = pd.read_csv(ROOT / "results/external" / f"{name}_scores.csv", dtype={"case": str, "patient": str})
    f = np.load(WORK / "external" / name / "dinov3_s.npz")
    assert f["cases"].tolist() == t.case.tolist()
    return f["feats"].astype(np.float32), t.label.to_numpy(), t.patient.to_numpy()


kw = dict(dtype={"patient_id": str}, keep_default_na=False)
man, pat = pd.read_csv(WORK / "processed/manifest.csv", **kw), pd.read_csv(WORK / "processed/patients.csv", **kw)
pat = pat[pat.label.astype(int) >= 0].reset_index(drop=True)
Fz = np.load(WORK / "features/dinov3_s.npz")
xu = np.concatenate([Fz["US_clean_cls"][0], Fz["US_clean_mean"][0]], 1).astype(np.float32)
g = man[man.modality == "US"].groupby("patient_id").idx.apply(lambda s: s.astype(int).to_numpy())
H = {"BCMID": (np.stack([xu[g[p]].mean(0) for p in pat.patient_id]), pat.label.astype(int).to_numpy(), pat.patient_id.map(group_id).to_numpy()),
     "BUS-BRA": cohort("busbra"), "BrEaST": cohort("breast")}


def zs(x, ref=None):
    ref = x if ref is None else ref
    return (x - ref.mean(0)) / (ref.std(0) + 1e-6)


def ci(y, p, grp, n=1000):
    u, inv = np.unique(grp, return_inverse=True)
    mem, r, b = [np.where(inv == i)[0] for i in range(len(u))], np.random.default_rng(0), []
    while len(b) < n:
        i = np.concatenate([mem[k] for k in r.integers(0, len(u), len(u))])
        if y[i].min() != y[i].max():
            b.append(roc_auc_score(y[i], p[i]))
    return [float(roc_auc_score(y, p)), *map(float, np.percentile(b, [2.5, 97.5]))]


class Net(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.l1, self.l2, self.drop = nn.Linear(d, 128), nn.Linear(128, 1), nn.Dropout(0.3)

    def forward(self, x, w=None):
        w = w or dict(self.named_parameters())
        h = self.drop(F.gelu(F.linear(x, w["l1.weight"], w["l1.bias"])))
        return F.linear(h, w["l2.weight"], w["l2.bias"]).squeeze(1)


def bce(logit, y):
    pw = (1 - y).sum() / y.sum().clamp_min(1)
    return F.binary_cross_entropy_with_logits(logit, y, pos_weight=pw)


def train(src, seed, meta):
    torch.manual_seed(seed)
    net = Net(src[0][0].shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    D = [(torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))) for x, y in src]
    rng = np.random.default_rng(seed)
    for _ in range(STEPS):
        net.train()
        if meta:
            i, j = rng.permutation(2)
            w = dict(net.named_parameters())
            lt = bce(net(D[i][0], w), D[i][1])
            grads = torch.autograd.grad(lt, list(w.values()), create_graph=True)
            fast = {k: v - ALPHA * gr for (k, v), gr in zip(w.items(), grads)}
            loss = lt + BETA * bce(net(D[j][0], fast), D[j][1])
        else:
            loss = bce(net(torch.cat([d[0] for d in D])), torch.cat([d[1] for d in D]))
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    return net


R = {}
for tgt in H:
    srcs = [h for h in H if h != tgt]
    xs = [(zs(H[h][0]), H[h][1]) for h in srcs]
    xt, yt, gt = H[tgt]
    ref = np.concatenate([H[h][0] for h in srcs])
    tests = {"": zs(xt, ref), "_tta": zs(xt)}                  # pooled source statistics, or the target's own
    res = {}
    lr = LogisticRegressionCV(Cs=np.logspace(-4, 0, 9), cv=5, scoring="roc_auc", class_weight="balanced", max_iter=4000)
    lr.fit(np.concatenate([x for x, _ in xs]), np.concatenate([y for _, y in xs]))
    for tag, x in tests.items():
        res[f"erm_lr{tag}"] = ci(yt, lr.predict_proba(x)[:, 1], gt)
    for name, meta in (("erm_mlp", False), ("mldg", True)):
        nets = [train(xs, s, meta) for s in SEEDS]
        for tag, x in tests.items():
            with torch.no_grad():
                p = np.mean([torch.sigmoid(n(torch.from_numpy(x.astype(np.float32)))).numpy() for n in nets], 0)
            res[f"{name}{tag}"] = ci(yt, p, gt)
    R[f"{' + '.join(srcs)} -> {tgt}"] = res
    print(tgt, {k: round(v[0], 3) for k, v in res.items()}, flush=True)
json.dump(R, open(ROOT / "results/metalearn.json", "w"), indent=1)
