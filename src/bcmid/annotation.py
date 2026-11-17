"""Analysis of the blinded clinical review of ultrasound annotations.

Reads the worksheets filled in by the clinical reviewer (see tools/make_clinical_review_kit.py and
tools/REVIEW_PROTOCOL.md), joins them to the study key and to the saved out-of-fold predictions, and
answers two questions:

  * are sonographer marks inside the scan area (text labels, calipers, colour overlays) associated with
    the label, and how well do they predict it on their own?
  * how do the models perform in studies whose ultrasound frames carry no such marks, alone and
    combined with the acquisition-homogeneous restrictions of the shortcut audit?

No model is retrained. Writes results/annotation.json and the LaTeX fragments
paper/generated/macros_annotation.tex and table_annotation.tex; the paper includes the annotation
sections only when these files exist.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from . import paths
from .data import load_tables
from .metrics import bootstrap_ci, paired_bootstrap_delta
from .report import study_flags

REVIEW = paths.WORK / "clinical_review"
N_BOOT = 2000
MARKS = ("text_label", "calipers", "colour_overlay")
MODELS = {"full": "ViT-UNet MIL", "dinov2_lr": "DINOv2 + LR", "metadata_lr": "Metadata only"}
SUBSETS = {"all": "All labelled studies", "no_marks": "No marks on any ultrasound frame",
           "no_marks_restricted": "No marks and all three acquisition restrictions"}


def _check(df, cols, allowed, name):
    for c in cols:
        bad = ~df[c].isin(allowed)
        if bad.any():
            rows = df.loc[bad, ["code"] + (["frame"] if "frame" in df else [])].head(10).to_dict("records")
            raise ValueError(f"{name}: column '{c}' has {int(bad.sum())} empty or invalid values, e.g. {rows}. "
                             f"Allowed: {sorted(allowed)}")


def load_review():
    key = pd.read_csv(REVIEW / "key_frames.csv", dtype={"patient_id": str, "code": str})
    fr = pd.read_csv(REVIEW / "reviewer" / "us_frames.csv", dtype={"code": str})
    st = pd.read_csv(REVIEW / "reviewer" / "studies.csv", dtype={"code": str})
    _check(fr, MARKS, {0, 1}, "us_frames.csv")
    _check(fr, ("focal_lesion",), {0, 1, 9}, "us_frames.csv")
    _check(st, ("mg_clip_or_marker",), {0, 1}, "studies.csv")
    fr = fr.merge(key, on=["code", "frame"], how="inner", validate="one_to_one")
    assert len(fr) == len(key), "us_frames.csv does not cover every frame of the key"
    fr["any_mark"] = fr[list(MARKS)].max(axis=1)
    g = fr.groupby("patient_id")
    studies = pd.DataFrame({
        "any_text": g.text_label.max(), "any_calipers": g.calipers.max(), "any_colour": g.colour_overlay.max(),
        "any_mark": g.any_mark.max(), "frac_marked": g.any_mark.mean(),
        "any_lesion": g.focal_lesion.apply(lambda s: int((s == 1).any())),
    })
    clip = st.merge(key.drop_duplicates("code")[["code", "patient_id"]], on="code").set_index("patient_id")
    studies["mg_clip"] = clip.mg_clip_or_marker.reindex(studies.index).astype(int)
    return fr, studies


def agreement(fr):
    f2 = REVIEW / "reviewer" / "us_frames_rater2.csv"
    if not f2.exists():
        return None
    r2 = pd.read_csv(f2, dtype={"code": str})
    out = {}
    for c in ("text_label", "calipers"):
        both = fr[["code", "frame", c]].merge(r2[["code", "frame", c]], on=["code", "frame"], suffixes=("", "_2"))
        both = both[both[c + "_2"].isin([0, 1])]
        if len(both) >= 10:
            out[c] = {"n_frames": int(len(both)), "kappa": float(cohen_kappa_score(both[c], both[c + "_2"])),
                      "agreement": float((both[c] == both[c + "_2"]).mean())}
    return out or None


def summarise():
    fr, studies = load_review()
    manifest, patients = load_tables()
    labelled = patients[patients.label >= 0]
    y = labelled.set_index("patient_id").label.astype(int)
    studies = studies.reindex(y.index)
    acq = study_flags(manifest, labelled)
    restricted = ~acq.bilateral_mg & ~acq.digital_mg & ~acq.untagged_us
    oof = {}
    for k in MODELS:
        f = paths.RESULTS / k / "oof_predictions.csv"
        if f.exists():
            oof[k] = pd.read_csv(f, dtype={"patient_id": str}).sort_values("patient_id").reset_index(drop=True)

    out = {"n_frames": int(len(fr)), "n_studies": int(len(studies)), "associations": [], "subsets": [],
           "frames": {}, "agreement": agreement(fr)}
    lab_frames = fr.merge(y.rename("label"), left_on="patient_id", right_index=True)
    for lab, g in lab_frames.groupby("label"):
        out["frames"][int(lab)] = {"n": int(len(g)), "marked": float(g.any_mark.mean()),
                                   "lesion": float((g.focal_lesion == 1).mean()),
                                   "marked_given_lesion": float(g[g.focal_lesion == 1].any_mark.mean())
                                   if (g.focal_lesion == 1).any() else float("nan")}
    for flag in ("any_text", "any_calipers", "any_colour", "any_mark", "any_lesion", "mg_clip"):
        f = studies[flag].astype(bool)
        table = [[int((f & (y == 1)).sum()), int((f & (y == 0)).sum())],
                 [int((~f & (y == 1)).sum()), int((~f & (y == 0)).sum())]]
        out["associations"].append({"flag": flag, "n_with": int(f.sum()), "pos_with": table[0][0],
                                    "n_without": int((~f).sum()), "pos_without": table[1][0],
                                    "fisher_p": float(fisher_exact(table)[1])})
    out["mark_only_auroc"] = float(roc_auc_score(y, studies.frac_marked)) if y.nunique() == 2 else None

    keep = {"all": pd.Series(True, index=y.index), "no_marks": studies.any_mark == 0,
            "no_marks_restricted": (studies.any_mark == 0) & restricted.reindex(y.index)}
    for key, name in SUBSETS.items():
        ids = set(keep[key][keep[key]].index)
        row = {"key": key, "name": name, "n": len(ids), "n_pos": int(y[list(ids)].sum()), "auroc": {}, "delta": {}}
        for model, df in oof.items():
            sub = df[df.patient_id.isin(ids)]
            if sub.label.nunique() < 2 or sub.label.sum() < 5:
                continue
            for h in (("fused", "MG", "US") if model == "full" else ("fused",)):
                row["auroc"][f"{model}:{h}"] = list(bootstrap_ci(sub.label.to_numpy(), sub[f"prob_{h}"].to_numpy(),
                                                                 n_boot=N_BOOT)["auroc"])
        if "full" in oof and "metadata_lr" in oof and "full:fused" in row["auroc"]:
            a = oof["full"][oof["full"].patient_id.isin(ids)]
            b = oof["metadata_lr"][oof["metadata_lr"].patient_id.isin(ids)]
            row["delta"]["metadata_lr"] = paired_bootstrap_delta(a.label, a.prob_fused, b.prob_fused, n_boot=N_BOOT)
        out["subsets"].append(row)
    json.dump(out, open(paths.RESULTS / "annotation.json", "w"), indent=1)
    return out


def _p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def _ci(v, d=2):
    return f"{v[0]:.{d}f} ({v[1]:.{d}f}--{v[2]:.{d}f})"


def make_latex(s):
    mac = {"AnnFrames": s["n_frames"], "AnnStudies": s["n_studies"]}
    names = {"any_text": "Text", "any_calipers": "Calipers", "any_colour": "Colour", "any_mark": "Mark",
             "any_lesion": "Lesion", "mg_clip": "Clip"}
    for a in s["associations"]:
        n = "Ann" + names[a["flag"]]
        mac.update({n + "N": a["n_with"], n + "Pos": a["pos_with"], n + "RestN": a["n_without"],
                    n + "RestPos": a["pos_without"], n + "P": _p(a["fisher_p"]),
                    n + "PosPct": f"{100 * a['pos_with'] / max(a['n_with'], 1):.0f}",
                    n + "RestPosPct": f"{100 * a['pos_without'] / max(a['n_without'], 1):.0f}"})
    for lab, w in s["frames"].items():
        n = "AnnFramesPos" if int(lab) == 1 else "AnnFramesNeg"
        mac[n + "Marked"] = f"{100 * w['marked']:.0f}"
        mac[n + "Lesion"] = f"{100 * w['lesion']:.0f}"
    if s["mark_only_auroc"] is not None:
        mac["AnnMarkOnlyAuroc"] = f"{s['mark_only_auroc']:.3f}"
    sh = {"all": "All", "no_marks": "NoMarks", "no_marks_restricted": "NoMarksRestr"}
    msh = {"full:fused": "", "full:MG": "MG", "full:US": "US", "dinov2_lr:fused": "Dino", "metadata_lr:fused": "Meta"}
    for r in s["subsets"]:
        c = "Ann" + sh[r["key"]]
        mac[c + "N"], mac[c + "Pos"] = r["n"], r["n_pos"]
        for mk, suf in msh.items():
            if mk in r["auroc"]:
                v = r["auroc"][mk]
                mac[c + suf + "Auroc"], mac[c + suf + "AurocCI"] = f"{v[0]:.3f}", f"{v[1]:.3f}--{v[2]:.3f}"
        d = r["delta"].get("metadata_lr")
        if d:
            mac[c + "DeltaMeta"] = f"${d['delta']:+.3f}$"
            mac[c + "DeltaMetaCI"] = f"${d['lo']:+.3f}$ to ${d['hi']:+.3f}$"
            mac[c + "PMeta"] = _p(d["p"])
    if s["agreement"]:
        for col, n in (("text_label", "Text"), ("calipers", "Calipers")):
            if col in s["agreement"]:
                mac[f"AnnKappa{n}"] = f"{s['agreement'][col]['kappa']:.2f}"
                mac[f"AnnKappa{n}Frames"] = s["agreement"][col]["n_frames"]
    with open(paths.GENERATED / "macros_annotation.tex", "w", encoding="utf-8") as fh:
        fh.write("% Auto-generated by scripts/07_annotation.py -- do not edit.\n")
        if s["agreement"]:
            fh.write("\\newcommand{\\AnnHasKappa}{}\n")
        for k, v in mac.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

    cols = ["full:fused", "full:MG", "full:US", "dinov2_lr:fused", "metadata_lr:fused"]
    lines = []
    for r in s["subsets"]:
        cells = [(_ci(r["auroc"][k]) if k in r["auroc"] else "--") for k in cols]
        lines.append(f"{r['name']} & {r['n']} ({r['n_pos']}) & " + " & ".join(cells) + " \\\\")
    open(paths.GENERATED / "table_annotation.tex", "w", encoding="utf-8").write("\n".join(lines) + "\n\\bottomrule\n")


def run():
    s = summarise()
    make_latex(s)
    return s
