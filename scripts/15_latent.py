"""Train and evaluate the workflow-conditional cross-modal contrastive latent model (XCL) on cached features.

    python scripts/15_latent.py --variant xcl --encoders dinov3_s dinov2_s --seeds 0 1 2
    python scripts/15_latent.py --summary            # table of every run under results/latent
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from bcmid import latent, paths  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--variant", nargs="*", default=["xcl"])
ap.add_argument("--encoders", nargs="*", default=["dinov3_s", "dinov2_s"])
ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
ap.add_argument("--summary", action="store_true")
ap.add_argument("--probe", action="store_true", help="frozen-feature logistic-regression baseline instead of XCL")
ap.add_argument("--device", default=None)
a = ap.parse_args()


def auc(df, col="prob_fused"):
    return roc_auc_score(df.label, df[col])


def homogeneous(df, col="prob_fused"):
    """AUROC on the acquisition-homogeneous studies (unilateral, film, side-tagged), where metadata is uninformative."""
    keep = df.patient_id.astype(str).isin(HOMO)
    return roc_auc_score(df.label[keep], df[col][keep])


def summary():
    global HOMO
    from bcmid.train import restricted_ids
    HOMO = {str(p) for p in restricted_ids()}
    rows = []
    ref = {"standard": "full", "wimil": "wimil", "metadata": "metadata_lr", "dinov2_lr": "dinov2_lr"}
    for name, d in ref.items():
        r = {"run": f"[paper] {name}"}
        for s in (0, 1, 2):
            p = paths.RESULTS / (d if s == 0 else f"{d}_seed{s}") / "oof_predictions.csv"
            if p.exists():
                df = pd.read_csv(p, dtype={"patient_id": str})
                r[f"auc_s{s}"] = auc(df)
                r.setdefault("_homo", []).append(homogeneous(df))
        cfp = [paths.RESULTS / f"workflow_counterfactuals{'' if (d == 'full' and s == 0) else '_' + (d if s == 0 else f'{d}_seed{s}')}.csv"
               for s in (0, 1, 2)]
        for p in cfp:
            if p.exists():
                c = pd.read_csv(p)
                r.setdefault("_dp", []).append((c.all_routes_fused - c.original_fused).abs().mean())
                r.setdefault("_closed", []).append(roc_auc_score(c.label, c.all_routes_fused))
                r.setdefault("_lost", []).append(roc_auc_score(c.label, c.original_fused) - r["_closed"][-1])
        rows.append(r)
    for d in sorted((paths.RESULTS / "latent").glob("*")):
        if not (d / "oof_predictions.csv").exists():
            continue
        base = d.name.split("_seed")[0]
        seed = int(d.name.split("_seed")[1]) if "_seed" in d.name else 0
        r = next((x for x in rows if x["run"] == base), None)
        if r is None:
            r = {"run": base}
            rows.append(r)
        p = pd.read_csv(d / "oof_predictions.csv", dtype={"patient_id": str})
        r[f"auc_s{seed}"] = auc(p)
        r.setdefault("_homo", []).append(homogeneous(p))
        r[f"aucMG_s{seed}"], r[f"aucUS_s{seed}"] = auc(p, "prob_MG"), auc(p, "prob_US")
        c = pd.read_csv(d / "workflow_counterfactuals.csv")
        r.setdefault("_dp", []).append((c.all_routes - c.original).abs().mean())
        r.setdefault("_closed", []).append(roc_auc_score(c.label, c.all_routes))
        r.setdefault("_lost", []).append(roc_auc_score(c.label, c.original) - r["_closed"][-1])
        if (d / "workflow_probe.csv").exists():
            pr = pd.read_csv(d / "workflow_probe.csv")
            for var, g in pr.groupby("var"):
                # within each label class, so the probe cannot read the workflow through the diagnosis
                vals = [roc_auc_score(s.target, s.score) for _, s in g.groupby("label") if s.target.nunique() == 2]
                r.setdefault(f"_probe_{var}", []).append(np.mean(vals))
    out = []
    for r in rows:
        aucs = [r[f"auc_s{s}"] for s in (0, 1, 2) if f"auc_s{s}" in r]
        o = {"run": r["run"], "auroc_mean": np.mean(aucs) if aucs else np.nan,
             "per_split": " ".join(f"{x:.3f}" for x in aucs)}
        for h in ("MG", "US"):
            v = [r[f"auc{h}_s{s}"] for s in (0, 1, 2) if f"auc{h}_s{s}" in r]
            o[f"{h}_mean"] = np.mean(v) if v else np.nan
        o["auroc_homogeneous"] = np.mean(r["_homo"]) if "_homo" in r else np.nan
        o["auroc_cues_removed"] = np.mean(r["_closed"]) if "_closed" in r else np.nan
        o["dp_all_routes"] = np.mean(r["_dp"]) if "_dp" in r else np.nan
        o["auroc_lost_all_routes"] = np.mean(r["_lost"]) if "_lost" in r else np.nan
        for var in ("digital_mg", "bilateral_mg", "untagged_us"):
            o[f"probe_{var}"] = np.mean(r[f"_probe_{var}"]) if f"_probe_{var}" in r else np.nan
        out.append(o)
    df = pd.DataFrame(out)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    df.to_csv(paths.RESULTS / "latent" / "summary.csv", index=False)


if a.summary:
    summary()
elif a.probe:
    for s in a.seeds:
        latent.probe_run(tuple(a.encoders), seed=s, device=a.device, log=lambda m: print(m, flush=True))
else:
    for v in a.variant:
        for s in a.seeds:
            latent.run(v, tuple(a.encoders), seed=s, log=lambda m: print(m, flush=True))
    summary()
