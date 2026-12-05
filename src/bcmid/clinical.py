"""Clinically framed analyses of the saved cross-validation predictions.

Nothing here retrains a model. Every analysis reads the out-of-fold (test) and
validation predictions written by ``train.collect`` and ``baselines``:

  * clinical operating points: a high-sensitivity triage threshold and a
    high-specificity threshold, each chosen on the fold's validation split and
    applied unchanged to its test fold;
  * discrimination across clinically meaningful BI-RADS contrasts, including
    the management boundary between BI-RADS 3 (short-interval follow-up) and
    BI-RADS 4 (tissue sampling) and a contrast between two negative groups
    (normal versus benign or probably benign findings);
  * rank agreement between the predicted probability and the ordinal BI-RADS
    category.

The analyses were specified from the clinical meaning of the BI-RADS
categories; none of them changes a model, a threshold of the main analysis or
a fold assignment.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

from . import paths
from .metrics import bootstrap_ci, paired_bootstrap_delta

N_BOOT = 2000
TRIAGE_SENS = 0.90        # high-sensitivity point: at most one suspicious study in ten may be deprioritised
RULE_IN_SPEC = 0.95       # high-specificity point: at most one non-suspicious study in twenty is flagged

# BI-RADS contrasts: (key, label, negative categories, positive categories)
CONTRASTS = [
    ("main", "1--3 vs.\\ 4--6 (primary task)", (1, 2, 3), (4, 5, 6)),
    ("b3b4", "3 vs.\\ 4 (follow-up vs.\\ biopsy)", (3,), (4,)),
    ("nob3", "1--2 vs.\\ 4--6 (3 excluded)", (1, 2), (4, 5, 6)),
    ("nob6", "1--3 vs.\\ 4--5 (6 excluded)", (1, 2, 3), (4, 5)),
    ("finding", "1 vs.\\ 2--3 (both negative)", (1,), (2, 3)),
]
MODELS = {"full": "ViT-UNet MIL", "dinov2_lr": "DINOv2 + LR", "metadata_lr": "Metadata only"}


def _load(key, kind):
    f = paths.RESULTS / key / f"{kind}_predictions.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f, dtype={"patient_id": str, "group_id": str})
    return df.sort_values("patient_id").reset_index(drop=True)


def triage_threshold(prob, y, target=TRIAGE_SENS):
    """Highest threshold whose sensitivity on (prob, y) is at least ``target``."""
    # drop_intermediate=False: the default drops points of the ROC curve, among them the threshold sought here
    fpr, tpr, thr = roc_curve(y, prob, drop_intermediate=False)
    ok = np.where(tpr >= target - 1e-12)[0]
    return float(np.clip(thr[ok].max() if len(ok) else thr.min(), 0.0, 1.0))


def rule_in_threshold(prob, y, target=RULE_IN_SPEC):
    """Lowest threshold whose specificity on (prob, y) is at least ``target``."""
    fpr, tpr, thr = roc_curve(y, prob, drop_intermediate=False)
    ok = np.where(fpr <= 1 - target + 1e-12)[0]
    return float(np.clip(thr[ok].min(), 0.0, 1.0))


def operating_points(oof, val, head="fused"):
    """Apply validation-selected thresholds to the test folds and pool the results."""
    rules = {"youden": None, "triage": triage_threshold, "rule_in": rule_in_threshold}
    out = {}
    for name, rule in rules.items():
        thr = {}
        for k, g in val.groupby("fold"):
            thr[int(k)] = (float(g[f"thr_{head}"].iloc[0]) if rule is None
                           else rule(g[f"prob_{head}"].to_numpy(), g.label.to_numpy()))
        t = oof.fold.map(thr).to_numpy()
        pred = (oof[f"prob_{head}"].to_numpy() >= t).astype(int)
        y = oof.label.to_numpy()
        m = bootstrap_ci(y, oof[f"prob_{head}"].to_numpy(), pred, n_boot=N_BOOT)
        low = 1 - pred
        boot = _boot_fraction(low)
        missed = oof[(pred == 0) & (y == 1)].birads.value_counts().sort_index()
        out[name] = {
            "thresholds": thr,
            "sensitivity": m["sensitivity"], "specificity": m["specificity"],
            "ppv": m["ppv"], "npv": m["npv"],
            "low_priority_frac": [float(low.mean()), *boot],
            "tp": m["tp"], "tn": m["tn"], "fp": m["fp"], "fn": m["fn"],
            "missed_by_birads": {str(int(b)): int(n) for b, n in missed.items()},
            "fold_sensitivity": [float(((pred == 1) & (y == 1))[oof.fold == k].sum() /
                                       max((y == 1)[oof.fold == k].sum(), 1)) for k in sorted(thr)],
        }
    return out


def _boot_fraction(x, seed=0):
    rng = np.random.default_rng(seed)
    n = len(x)
    draws = [x[rng.integers(0, n, n)].mean() for _ in range(N_BOOT)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


def contrasts(oof):
    """AUROC for each BI-RADS contrast, per model and head, from the same out-of-fold predictions."""
    rows = []
    for key, name, neg, pos in CONTRASTS:
        row = {"key": key, "name": name, "auroc": {}, "delta": {}}
        for model, df in oof.items():
            sub = df[df.birads.isin(neg + pos)]
            y = sub.birads.isin(pos).astype(int).to_numpy()
            row["n"], row["n_pos"] = int(len(sub)), int(y.sum())
            heads = ("fused", "MG", "US") if model == "full" else ("fused",)
            for h in heads:
                row["auroc"][f"{model}:{h}"] = list(bootstrap_ci(y, sub[f"prob_{h}"].to_numpy(), n_boot=N_BOOT)["auroc"])
        if "full" in oof:
            ref = oof["full"][oof["full"].birads.isin(neg + pos)]
            y = ref.birads.isin(pos).astype(int).to_numpy()
            for other in ("metadata_lr", "dinov2_lr"):
                if other in oof:
                    cmp_ = oof[other][oof[other].birads.isin(neg + pos)]
                    assert (cmp_.patient_id.values == ref.patient_id.values).all()
                    row["delta"][other] = paired_bootstrap_delta(y, ref.prob_fused, cmp_.prob_fused, n_boot=N_BOOT)
        rows.append(row)
    return rows


def ordinal_agreement(oof, cats=(1, 2, 3, 4, 5, 6), seed=0):
    """Spearman correlation between predicted probability and BI-RADS category, with a bootstrap CI."""
    out = {}
    for model, df in oof.items():
        sub = df[df.birads.isin(cats)]
        b, p = sub.birads.to_numpy(), sub.prob_fused.to_numpy()
        rho = spearmanr(b, p).statistic
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(b), len(b))
            draws.append(spearmanr(b[i], p[i]).statistic)
        lo, hi = np.nanpercentile(draws, [2.5, 97.5])
        out[model] = [float(rho), float(lo), float(hi)]
    return out


def summarise():
    oof = {k: _load(k, "oof") for k in MODELS}
    oof = {k: v for k, v in oof.items() if v is not None}
    val = _load("full", "val")
    ref = oof["full"]
    for k, df in oof.items():
        assert (df.patient_id.values == ref.patient_id.values).all(), k
    out = {
        "targets": {"triage_sensitivity": TRIAGE_SENS, "rule_in_specificity": RULE_IN_SPEC},
        "prevalence": float(ref.label.mean()),
        "n_val_per_fold": {int(k): int(len(g)) for k, g in val.groupby("fold")},
        "n_val_pos_per_fold": {int(k): int(g.label.sum()) for k, g in val.groupby("fold")},
        "operating_points": operating_points(ref, val),
        "contrasts": contrasts(oof),
        "spearman_1_6": ordinal_agreement(oof, (1, 2, 3, 4, 5, 6)),
        "spearman_1_5": ordinal_agreement(oof, (1, 2, 3, 4, 5)),
    }
    json.dump(out, open(paths.RESULTS / "clinical.json", "w"), indent=1)
    return out


# ---------------------------------------------------------------- LaTeX

def _pct(v):
    return f"{100 * v:.1f}"


def _pct_ci(v):
    return f"{100 * v[1]:.1f}--{100 * v[2]:.1f}"


def _ci(v, d=2):
    return f"{v[0]:.{d}f} ({v[1]:.{d}f}--{v[2]:.{d}f})"


def _s(x):
    return f"${x:+.3f}$"


def _p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def make_latex(s):
    n_val, n_val_pos = s["n_val_per_fold"], s["n_val_pos_per_fold"]
    n_val_neg = {k: n_val[k] - n_val_pos[k] for k in n_val}
    # sample size for estimating a sensitivity of TRIAGE_SENS with a 95% CI half-width of 5 points (normal approximation)
    n_pos_needed = int(np.ceil(1.959964 ** 2 * TRIAGE_SENS * (1 - TRIAGE_SENS) / 0.05 ** 2))
    prevalence = s["prevalence"]
    mac = {"TriageTargetPct": f"{100 * TRIAGE_SENS:.0f}", "RuleInTargetPct": f"{100 * RULE_IN_SPEC:.0f}",
           "ValPosMin": min(n_val_pos.values()), "ValPosMax": max(n_val_pos.values()),
           "ValNMin": min(n_val.values()), "ValNMax": max(n_val.values()),
           "ValNegMin": min(n_val_neg.values()), "ValNegMax": max(n_val_neg.values()),
           "NPosNeeded": n_pos_needed, "NStudiesNeeded": int(np.ceil(n_pos_needed / prevalence / 10.0) * 10)}
    names = {"youden": "Youden", "triage": "Triage", "rule_in": "RuleIn"}
    for key, op in s["operating_points"].items():
        n = names[key]
        for met, short in (("sensitivity", "Sens"), ("specificity", "Spec"), ("ppv", "PPV"), ("npv", "NPV"),
                           ("low_priority_frac", "Low")):
            mac[f"Op{n}{short}"], mac[f"Op{n}{short}CI"] = _pct(op[met][0]), _pct_ci(op[met])
        for c in ("tp", "tn", "fp", "fn"):
            mac[f"Op{n}{c.upper()}"] = op[c]
        mac[f"Op{n}FoldSensMin"] = f"{100 * min(op['fold_sensitivity']):.0f}"
        mac[f"Op{n}FoldSensMax"] = f"{100 * max(op['fold_sensitivity']):.0f}"
        mac[f"Op{n}LowN"] = op["tn"] + op["fn"]
        words = {"4": "Four", "5": "Five", "6": "Six"}
        for b in ("4", "5", "6"):
            mac[f"Op{n}Missed{words[b]}"] = op["missed_by_birads"].get(b, 0)
    cshort = {"main": "Main", "b3b4": "BThreeFour", "nob3": "NoBThree", "nob6": "NoBSix", "finding": "Finding"}
    mshort = {"full:fused": "", "full:MG": "MG", "full:US": "US", "dinov2_lr:fused": "Dino", "metadata_lr:fused": "Meta"}
    for r in s["contrasts"]:
        c = "Ctr" + cshort[r["key"]]
        mac[c + "N"], mac[c + "Pos"] = r["n"], r["n_pos"]
        for mk, suf in mshort.items():
            if mk in r["auroc"]:
                v = r["auroc"][mk]
                mac[c + suf + "Auroc"], mac[c + suf + "AurocCI"] = f"{v[0]:.3f}", f"{v[1]:.3f}--{v[2]:.3f}"
        for other, suf in (("metadata_lr", "Meta"), ("dinov2_lr", "Dino")):
            d = r["delta"].get(other)
            if d:
                mac[c + "Delta" + suf] = _s(d["delta"])
                mac[c + "Delta" + suf + "CI"] = f"{_s(d['lo'])} to {_s(d['hi'])}"
                mac[c + "P" + suf] = _p(d["p"])
    sshort = {"full": "", "dinov2_lr": "Dino", "metadata_lr": "Meta"}
    for rng_key, suf in (("spearman_1_6", "Six"), ("spearman_1_5", "Five")):
        for model, v in s[rng_key].items():
            mac[f"Rho{sshort[model]}{suf}"] = f"{v[0]:.2f}"
            mac[f"Rho{sshort[model]}{suf}CI"] = f"{v[1]:.2f}--{v[2]:.2f}"

    paths.GENERATED.mkdir(parents=True, exist_ok=True)
    with open(paths.GENERATED / "macros_clinical.tex", "w", encoding="utf-8") as fh:
        fh.write("% Auto-generated by scripts/06_clinical.py -- do not edit.\n")
        for k, v in mac.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

    labels = {"youden": "Youden (main analysis)",
              "triage": f"Triage (sens.\\ $\\geq${100 * TRIAGE_SENS:.0f}\\%)",
              "rule_in": f"Rule-in (spec.\\ $\\geq${100 * RULE_IN_SPEC:.0f}\\%)"}
    lines = []
    for key, op in s["operating_points"].items():
        lines.append(f"{labels[key]} & {_pct(op['sensitivity'][0])} ({_pct_ci(op['sensitivity'])}) & "
                     f"{_pct(op['specificity'][0])} ({_pct_ci(op['specificity'])}) & "
                     f"{_pct(op['ppv'][0])} & {_pct(op['npv'][0])} & "
                     f"{_pct(op['low_priority_frac'][0])} & {op['fn']} \\\\")
    open(paths.GENERATED / "table_operating.tex", "w", encoding="utf-8").write("\n".join(lines) + "\n\\bottomrule\n")

    cols = ["full:fused", "full:MG", "full:US", "dinov2_lr:fused", "metadata_lr:fused"]
    lines = []
    for r in s["contrasts"]:
        cells = [(_ci(r["auroc"][k]) if k in r["auroc"] else "--") for k in cols]
        lines.append(f"{r['name']} & {r['n']} ({r['n_pos']}) & " + " & ".join(cells) + " \\\\")
        if r["key"] == "main":
            lines.append("\\midrule")
    open(paths.GENERATED / "table_contrasts.tex", "w", encoding="utf-8").write("\n".join(lines) + "\n\\bottomrule\n")


def run():
    s = summarise()
    make_latex(s)
    return s
