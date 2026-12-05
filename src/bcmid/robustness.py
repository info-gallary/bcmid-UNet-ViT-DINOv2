"""Robustness and shortcut-mitigation summary: repeated cross-validation, mitigation runs, overlay occlusion.

Reads the prediction files written by steps 2, 3 and 9 and writes paper/generated/macros_robustness.tex and two
table fragments. Runs that are missing are skipped, so the step can be rerun as more results arrive.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from . import paths
from .data import load_tables
from .metrics import bootstrap_ci, paired_bootstrap_delta
from .report import study_flags

SEEDS = (0, 1, 2)
# training variants of the same architecture, in the order of the tables
VARIANTS = ("full", "restricted_train", "reweighted", "wimil_norw", "wimil_noinv", "wimil")
NAMES = {"full": "Standard training", "restricted_train": "Homogeneous studies only",
         "reweighted": "Metadata-balanced reweighting", "wimil_norw": "WI-MIL without reweighting",
         "wimil_noinv": "WI-MIL without invariance loss", "wimil": "WI-MIL (full method)",
         "dinov2_lr": "DINOv2 features + LR", "metadata_lr": "Metadata only (no pixels)"}
N_BOOT = 2000


def _oof(name):
    f = paths.RESULTS / name / "oof_predictions.csv"
    if not f.exists():
        return None
    return pd.read_csv(f, dtype={"patient_id": str}).sort_values("patient_id").reset_index(drop=True)


def _name(key, seed):
    return key if seed == 0 else f"{key}_seed{seed}"


def _subsets():
    manifest, patients = load_tables()
    lab = patients[patients.label >= 0]
    f = study_flags(manifest, lab)
    restricted = ~f.bilateral_mg & ~f.digital_mg & ~f.untagged_us
    return set(restricted[restricted].index), set(restricted[~restricted].index)


def _auc(df, ids, col="prob_fused"):
    sub = df[df.patient_id.isin(ids)]
    return float(roc_auc_score(sub.label, sub[col]))


def seeds_summary(restricted):
    rows = {}
    for s in SEEDS:
        full, meta, dino, nodec = (_oof(_name(k, s)) for k in ("full", "metadata_lr", "dinov2_lr", "no_decoder"))
        wi = _oof(_name("wimil", s))
        if full is None or meta is None:
            continue
        r = {"full": _auc(full, set(full.patient_id)), "meta": _auc(meta, set(meta.patient_id)),
             "full_restricted": _auc(full, restricted), "meta_restricted": _auc(meta, restricted)}
        r["delta_restricted"] = r["full_restricted"] - r["meta_restricted"]
        if dino is not None:
            r["dino"], r["dino_restricted"] = _auc(dino, set(dino.patient_id)), _auc(dino, restricted)
        if nodec is not None:
            r["nodec"] = _auc(nodec, set(nodec.patient_id))
            r["delta_decoder"] = r["full"] - r["nodec"]
        if wi is not None:
            r["wimil"] = _auc(wi, set(wi.patient_id))
            r["wimil_restricted"] = _auc(wi, restricted)
            r["delta_wimil"] = r["wimil"] - r["full"]
        for v in ("full", "wimil"):                 # AUROC lost with workflow cues removed, per seed
            name = _name(v, s)
            suffix = "" if name == "full" else f"_{name}"
            wf, ov = _load(f"workflow_counterfactuals{suffix}.json"), _load(f"overlay_occlusion{suffix}.json")
            if wf:
                r[f"{v}_lost_all"] = wf["delta"]["all_routes"]["delta"]
                r[f"{v}_lost_breast"] = wf["delta"]["one_breast"]["delta"]
            if ov:
                r[f"{v}_lost_overlay"] = ov["delta"]["all:US:overlay_removed"]["delta"]
            wf_pred = paths.RESULTS / f"workflow_counterfactuals{suffix}.csv"
            ov_pred = paths.RESULTS / f"overlay_occlusion{suffix}.csv"
            if wf_pred.exists() and ov_pred.exists():        # mean absolute change of the predicted probability
                d, o = pd.read_csv(wf_pred), pd.read_csv(ov_pred)
                r[f"{v}_dp_breast"] = float((d.one_breast_fused - d.original_fused).abs().mean())
                r[f"{v}_dp_all"] = float((d.all_routes_fused - d.original_fused).abs().mean())
                r[f"{v}_dp_overlay"] = float((o.overlay_removed_US - o.original_US).abs().mean())
        rows[s] = r
    return rows


def mitigation_summary(restricted, outside):
    full, meta = _oof("full"), _oof("metadata_lr")
    if full is None or meta is None:
        return {}
    meta_score = meta.set_index("patient_id").logit_fused
    out = {}
    for key in (*VARIANTS, "metadata_lr", "dinov2_lr"):
        df = _oof(key)
        if df is None:
            continue
        r = {}
        for sub_name, ids in (("all", set(df.patient_id)), ("restricted", restricted), ("outside", outside)):
            sub = df[df.patient_id.isin(ids)]
            r[sub_name] = list(bootstrap_ci(sub.label.to_numpy(), sub.prob_fused.to_numpy(), n_boot=N_BOOT)["auroc"])
        r["n_restricted"], r["n_outside"] = len(df[df.patient_id.isin(restricted)]), len(df[df.patient_id.isin(outside)])
        if key != "metadata_lr":
            rho = spearmanr(df.set_index("patient_id").logit_fused, meta_score.reindex(df.patient_id)).correlation
            r["rho_meta"] = float(rho)
        if key in VARIANTS[1:]:
            r["delta_vs_full_all"] = paired_bootstrap_delta(full.label, df.prob_fused, full.prob_fused, n_boot=N_BOOT)
            a = full[full.patient_id.isin(restricted)]
            b = df[df.patient_id.isin(restricted)]
            assert (a.patient_id.values == b.patient_id.values).all()
            r["delta_vs_full_restricted"] = paired_bootstrap_delta(a.label, b.prob_fused, a.prob_fused, n_boot=N_BOOT)
            m = meta[meta.patient_id.isin(restricted)]
            r["delta_vs_meta_restricted"] = paired_bootstrap_delta(b.label, b.prob_fused, m.prob_fused, n_boot=N_BOOT)
        out[key] = r
    return out


def _f(x, d=3):
    return f"{x:.{d}f}"


def _ci(v, d=3):
    return f"{v[0]:.{d}f} ({v[1]:.{d}f}--{v[2]:.{d}f})"


def _s(x):
    return "$0.000$" if abs(x) < 0.0005 else f"${x:+.3f}$"


def _p(p):
    """Relation and value, to be set inside math mode after the letter p."""
    return "<0.001" if p < 0.001 else f"={p:.3f}"


def _load(name):
    f = paths.RESULTS / name
    return json.load(open(f)) if f.exists() else None


def reliance_summary():
    """How much each training variant relies on the workflow: counterfactual AUROC drops, representation, XAI."""
    rep, xai = _load("representation.json") or {}, _load("xai_overlay.json") or {}
    out = {}
    for v in VARIANTS:
        suffix = "" if v == "full" else f"_{v}"
        wf, ov = _load(f"workflow_counterfactuals{suffix}.json"), _load(f"overlay_occlusion{suffix}.json")
        r = {}
        if wf:
            r["one_breast"] = wf["delta"]["one_breast"]["delta"]
            if "all_routes" in wf["delta"]:
                r["all_routes"] = wf["delta"]["all_routes"]["delta"]
        pred = paths.RESULTS / f"workflow_counterfactuals{suffix}.csv"
        if pred.exists():                      # mean absolute change of the predicted probability, per counterfactual
            d = pd.read_csv(pred)
            r["dp_one_breast"] = float((d.one_breast_fused - d.original_fused).abs().mean())
            r["dp_all_routes"] = float((d.all_routes_fused - d.original_fused).abs().mean())
        if ov:
            r["overlay_us"] = ov["delta"]["all:US:overlay_removed"]["delta"]
        if v in rep:
            r["probe_overlay"] = rep[v]["probe_negatives"].get("overlay", rep[v]["probe"]["overlay"])
            r["probe_bilateral"] = rep[v]["probe"]["bilateral"]
            r["shift_overlay"] = rep[v]["shift"].get("overlay_removed")
            r["shift_breast"] = rep[v]["shift"].get("one_breast")
            r["probe_digital"] = rep[v]["probe"]["digital"]
        if v in xai:
            r["enrichment"] = xai[v]["enrichment"][0]
            r["enrich_lo"], r["enrich_hi"] = xai[v]["enrichment"][1], xai[v]["enrichment"][2]
            r["enrich_n"] = xai[v]["n"]
        if r:
            out[v] = r
    return out


def _write_table(name, lines):
    # \bottomrule lives in the generated file: \input directly before a rule breaks tabular parsing
    (paths.GENERATED / name).write_text("\n".join(lines) + "\n\\bottomrule\n", encoding="utf-8")


def run():
    paths.GENERATED.mkdir(parents=True, exist_ok=True)
    restricted, outside = _subsets()
    seeds = seeds_summary(restricted)
    mit = mitigation_summary(restricted, outside)
    occ_file = paths.RESULTS / "overlay_occlusion.json"
    occ = json.load(open(occ_file)) if occ_file.exists() else None
    summary = {"seeds": seeds, "mitigation": mit, "overlay": occ}
    json.dump(summary, open(paths.RESULTS / "robustness.json", "w"), indent=1)

    mac = {}
    if seeds:
        mac["NSeeds"] = len(seeds)
        mac["SeedMetaWins"] = ["no", "one", "two", "all three"][sum(r["meta"] > r["full"] for r in seeds.values())]
        for q, nm in (("full", "Full"), ("meta", "Meta"), ("dino", "Dino"), ("nodec", "NoDecoder"),
                      ("full_restricted", "FullRestricted"), ("meta_restricted", "MetaRestricted"),
                      ("dino_restricted", "DinoRestricted"), ("delta_restricted", "DeltaRestricted"),
                      ("delta_decoder", "DeltaDecoder"), ("wimil", "WI"), ("wimil_restricted", "WIRestricted"),
                      ("delta_wimil", "DeltaWI"), ("full_lost_all", "FullLostAll"), ("wimil_lost_all", "WILostAll"),
                      ("full_lost_breast", "FullLostBreast"), ("wimil_lost_breast", "WILostBreast"),
                      ("full_lost_overlay", "FullLostOverlay"), ("wimil_lost_overlay", "WILostOverlay"),
                      ("full_dp_breast", "FullDPBreast"), ("wimil_dp_breast", "WIDPBreast"),
                      ("full_dp_all", "FullDPAll"), ("wimil_dp_all", "WIDPAll"),
                      ("full_dp_overlay", "FullDPOverlay"), ("wimil_dp_overlay", "WIDPOverlay")):
            v = [r[q] for r in seeds.values() if q in r]
            if not v:
                continue
            fmt = _s if q.startswith("delta") or "_lost_" in q else _f
            mac[f"Seed{nm}Mean"] = fmt(float(np.mean(v)))
            mac[f"Seed{nm}SD"] = _f(float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
            mac[f"Seed{nm}Min"], mac[f"Seed{nm}Max"] = fmt(min(v)), fmt(max(v))
            if "_lost_" in q:
                mac[f"Seed{nm}Abs"] = f"{np.mean(v):.3f}"
                mac[f"Seed{nm}Each"] = ", ".join(f"{x:.3f}" for x in v)
        lines = []
        labels = (("full", "ViT--U-Net MIL, all studies"), ("nodec", "Without U-Net decoder, all studies"),
                  ("dino", "DINOv2 features + LR, all studies"), ("meta", "Metadata only, all studies"),
                  ("full_restricted", "ViT--U-Net MIL, homogeneous subset"),
                  ("dino_restricted", "DINOv2 features + LR, homogeneous subset"),
                  ("meta_restricted", "Metadata only, homogeneous subset"),
                  ("delta_restricted", "Image model $-$ metadata, homogeneous subset"),
                  ("delta_decoder", "With $-$ without decoder, all studies"),
                  ("wimil", "WI-MIL, all studies"), ("wimil_restricted", "WI-MIL, homogeneous subset"),
                  ("delta_wimil", "WI-MIL $-$ standard, all studies"),
                  ("full_lost_all", "Lost with all cues removed, standard"),
                  ("wimil_lost_all", "Lost with all cues removed, WI-MIL"),
                  ("full_lost_overlay", "US lost with overlays removed, standard"),
                  ("wimil_lost_overlay", "US lost with overlays removed, WI-MIL"),
                  ("full_dp_breast", "$|\\Delta p|$, one breast, standard"),
                  ("wimil_dp_breast", "$|\\Delta p|$, one breast, WI-MIL"),
                  ("full_dp_all", "$|\\Delta p|$, all cues removed, standard"),
                  ("wimil_dp_all", "$|\\Delta p|$, all cues removed, WI-MIL"),
                  ("full_dp_overlay", "$|\\Delta p|$, US overlays removed, standard"),
                  ("wimil_dp_overlay", "$|\\Delta p|$, US overlays removed, WI-MIL"))
        for q, label in labels:
            fmt = _s if q.startswith("delta") or "_lost_" in q else _f
            cells = [fmt(seeds[s][q]) if s in seeds and q in seeds[s] else "--" for s in SEEDS]
            v = [seeds[s][q] for s in seeds if q in seeds[s]]
            if not v:
                continue
            mean = fmt(float(np.mean(v)))
            sd = _f(float(np.std(v, ddof=1))) if len(v) > 1 else "--"
            lines.append(f"{label} & " + " & ".join(cells) + f" & {mean} $\\pm$ {sd} \\\\")
        open(paths.GENERATED / "table_seeds.tex", "w", encoding="utf-8").write("\n".join(lines) + "\n\\bottomrule\n")

    short = {"full": "Full", "restricted_train": "RT", "reweighted": "RW", "metadata_lr": "Meta", "dinov2_lr": "Dino",
             "wimil_norw": "WNoRW", "wimil_noinv": "WNoInv", "wimil": "WI"}
    if mit:
        any_r = next(iter(mit.values()))
        mac["MitRestrictedN"], mac["MitOutsideN"] = any_r["n_restricted"], any_r["n_outside"]
        for key, r in mit.items():
            c = short[key]
            for sub in ("all", "restricted", "outside"):
                mac[f"Mit{c}{sub.capitalize()}Auroc"] = _f(r[sub][0])
                mac[f"Mit{c}{sub.capitalize()}AurocCI"] = f"{r[sub][1]:.3f}--{r[sub][2]:.3f}"
            if "rho_meta" in r:
                mac[f"Mit{c}Rho"] = f"{r['rho_meta']:.2f}"
            for dk, dn in (("delta_vs_full_restricted", "DeltaFull"), ("delta_vs_meta_restricted", "DeltaMeta"),
                           ("delta_vs_full_all", "DeltaFullAll")):
                if dk in r:
                    d = r[dk]
                    mac[f"Mit{c}{dn}"], mac[f"Mit{c}{dn}CI"] = _s(d["delta"]), f"{_s(d['lo'])} to {_s(d['hi'])}"
                    mac[f"Mit{c}{dn}P"] = _p(d["p"])
        lines = []
        for key in (*VARIANTS, "dinov2_lr", "metadata_lr"):
            if key in mit:
                r = mit[key]
                rho = f"{r['rho_meta']:.2f}" if "rho_meta" in r else "--"
                if key == "dinov2_lr":
                    lines.append("\\midrule")
                lines.append(f"{NAMES[key]} & {_ci(r['all'], 2)} & {_ci(r['restricted'], 2)} & "
                             f"{_ci(r['outside'], 2)} & {rho} \\\\")
        _write_table("table_mitigation.tex", lines)

    reliance = reliance_summary()
    summary["reliance"] = reliance
    if reliance:
        if "full" in reliance and "wimil" in reliance:      # head-to-head with all workflow cues removed
            a = pd.read_csv(paths.RESULTS / "workflow_counterfactuals.csv", dtype={"patient_id": str}).sort_values("patient_id")
            b = pd.read_csv(paths.RESULTS / "workflow_counterfactuals_wimil.csv", dtype={"patient_id": str}).sort_values("patient_id")
            assert (a.patient_id.values == b.patient_id.values).all()
            d = paired_bootstrap_delta(a.label, b.all_routes_fused, a.all_routes_fused, n_boot=N_BOOT)
            mac["ClosedDelta"], mac["ClosedDeltaCI"] = _s(d["delta"]), f"{_s(d['lo'])} to {_s(d['hi'])}"
            mac["ClosedP"] = _p(d["p"])
            mac["ClosedGain"] = _f(d["delta"])
            for v in ("full", "reweighted", "wimil_norw", "wimil_noinv", "wimil"):
                suffix = "" if v == "full" else f"_{v}"
                wf = _load(f"workflow_counterfactuals{suffix}.json")
                if wf:
                    c = short[v]
                    mac[f"Rel{c}StoredAuroc"] = _f(wf["auroc"]["original"][0])
                    mac[f"Rel{c}ClosedAuroc"] = _f(wf["auroc"]["all_routes"][0])
                    mac[f"Rel{c}AllRoutesCI"] = (f"{_s(wf['delta']['all_routes']['lo'])} to "
                                                 f"{_s(wf['delta']['all_routes']['hi'])}")
                    mac[f"Rel{c}AllRoutesP"] = _p(wf["delta"]["all_routes"]["p"])
                    mac[f"Rel{c}FlagStored"] = wf["bilateral"]["original"]["flagged"]
                    mac[f"Rel{c}FlagOne"] = wf["bilateral"]["one_breast"]["flagged"]
        lines = []
        for key in VARIANTS:
            if key not in reliance:
                continue
            r, c = reliance[key], short[key]
            for q, nm, fmt in (("one_breast", "OneBreast", _s), ("overlay_us", "OverlayUS", _s), ("all_routes", "AllRoutes", _s),
                               ("dp_one_breast", "DPOneBreast", _f), ("dp_all_routes", "DPAllRoutes", _f),
                               ("probe_overlay", "ProbeOverlay", _f), ("probe_bilateral", "ProbeBilateral", _f),
                               ("shift_overlay", "ShiftOverlay", _f), ("enrichment", "Enrich", lambda v: _f(v, 2)),
                               ("shift_breast", "ShiftBreast", _f), ("probe_digital", "ProbeDigital", lambda v: _f(v, 2)),
                               ("enrich_lo", "EnrichLo", lambda v: _f(v, 2)), ("enrich_hi", "EnrichHi", lambda v: _f(v, 2)),
                               ("enrich_n", "EnrichN", str)):
                if q in r:
                    mac[f"Rel{c}{nm}"] = fmt(r[q])
                    if q in ("one_breast", "overlay_us", "all_routes"):      # unsigned, for prose
                        mac[f"Rel{c}{nm}Lost"] = "0.000" if abs(r[q]) < 0.0005 else f"{r[q]:.3f}"
            cells = [fmt(r[q]) if q in r else "--" for q, fmt in
                     (("one_breast", _s), ("overlay_us", _s), ("all_routes", _s), ("dp_all_routes", _f), ("probe_overlay", _f),
                      ("shift_overlay", _f), ("enrichment", lambda v: _f(v, 2)))]
            lines.append(f"{NAMES[key]} & " + " & ".join(cells) + " \\\\")
        _write_table("table_reliance.tex", lines)

    if occ:
        st = occ["stats"]
        mac.update(OvFrames=st["n_frames_overlay"], OvFramesTotal=st["n_frames"], OvStudies=st["n_studies_overlay"],
                   OvPosWith=st["pos_with"], OvNWith=st["n_with"], OvPosWithout=st["pos_without"],
                   OvNWithout=st["n_without"], OvFisherP=_p(st["fisher_p"]),
                   OvPosWithPct=f"{100 * st['pos_with'] / max(st['n_with'], 1):.0f}",
                   OvPosWithoutPct=f"{100 * st['pos_without'] / max(st['n_without'], 1):.0f}",
                   OvPxPct=f"{100 * st['overlay_px_fraction_median']:.1f}")
        for sub, sn in (("all", ""), ("with_overlay", "Sub")):
            for h, hn in (("fused", ""), ("US", "US")):
                for cond, cn in (("original", "Orig"), ("overlay_removed", "Removed"), ("control", "Control")):
                    v = occ["auroc"][f"{sub}:{h}:{cond}"]
                    mac[f"Ov{sn}{hn}{cn}Auroc"] = _f(v[0])
                    mac[f"Ov{sn}{hn}{cn}AurocCI"] = f"{v[1]:.3f}--{v[2]:.3f}"
                for cond, cn in (("overlay_removed", "Removed"), ("control", "Control")):
                    d = occ["delta"][f"{sub}:{h}:{cond}"]
                    # original minus occluded: a positive value is the AUROC lost by occluding
                    mac[f"Ov{sn}{hn}{cn}Delta"], mac[f"Ov{sn}{hn}{cn}DeltaCI"] = _s(d["delta"]), f"{_s(d['lo'])} to {_s(d['hi'])}"
                    mac[f"Ov{sn}{hn}{cn}Lost"] = _f(d["delta"])
                    mac[f"Ov{sn}{hn}{cn}P"] = _p(d["p"])
    wf_file = paths.RESULTS / "workflow_counterfactuals.json"
    wf = json.load(open(wf_file)) if wf_file.exists() else None
    summary["workflow"] = wf
    if wf:
        mac.update(WfN=wf["n"], WfNBilateral=wf["n_bilateral"], WfNBilateralPos=wf["n_bilateral_pos"],
                   WfNMultiFrame=wf["n_multi_frame"])
        names = {"original": "Orig", "one_breast": "OneBreast", "one_frame": "OneFrame", "one_breast_one_frame": "Both",
                 "all_routes": "AllRoutes"}
        for c, cn in names.items():
            if c not in wf["auroc"]:
                continue
            v = wf["auroc"][c]
            mac[f"Wf{cn}Auroc"], mac[f"Wf{cn}AurocCI"] = _f(v[0]), f"{v[1]:.3f}--{v[2]:.3f}"
            if c in wf["delta"]:
                d = wf["delta"][c]
                mac[f"Wf{cn}Delta"], mac[f"Wf{cn}DeltaCI"] = _s(d["delta"]), f"{_s(d['lo'])} to {_s(d['hi'])}"
                mac[f"Wf{cn}Lost"] = _f(d["delta"])
                mac[f"Wf{cn}P"] = _p(d["p"])
        for c, cn in (("original", "Orig"), ("one_breast", "OneBreast")):
            b = wf["bilateral"][c]
            mac[f"WfBil{cn}Median"], mac[f"WfBil{cn}Flagged"] = f"{b['median_prob']:.3f}", b["flagged"]
        json.dump(summary, open(paths.RESULTS / "robustness.json", "w"), indent=1)
    from .xaifigs import _run_dynamics

    for v, c in (("full", "Full"), ("wimil", "WI"), ("reweighted", "RW")):
        runs = [d for s in SEEDS if (d := _run_dynamics(_name(v, s), s)) is not None]
        if runs:
            mac[f"Dyn{c}Rho"] = f"{np.mean([r[0][-1] for r in runs]):.2f}"
            mac[f"Dyn{c}N"] = len(runs)
    with open(paths.GENERATED / "macros_robustness.tex", "w", encoding="utf-8") as fh:
        fh.write("% Auto-generated by scripts/08_robustness.py -- do not edit.\n")
        for k, v in mac.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    return summary
