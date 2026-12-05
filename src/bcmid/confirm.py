"""Tables, macros and figures of the confirmatory partitions, the latent model, the encoders and the external cohorts.

Reads what scripts 02, 03, 10, 15 and 16 wrote. Writes paper/generated/macros_final.tex, table_*.tex fragments,
paper/figures/fig_{confirm,external,stress}.pdf (PNG copies in docs/figures) and results/confirm.json.
"""
import json

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import paths  # noqa: E402
from .robustness import _auc, _ci, _f, _p, _s, _subsets, _write_table  # noqa: E402
from .xaifigs import BLUE, GREY, INK, ORANGE, _save, _style  # noqa: E402

DEV, CONF = (0, 1, 2), (3, 4, 5)
LAT = paths.RESULTS / "latent"
ENC2 = "dinov3_s+dinov2_s"
ENCODERS = (("dinov3_s", "DINOv3 ViT-S/16", "natural images"), ("dinov3_b", "DINOv3 ViT-B/16", "natural images"),
            ("dinov2_s", "DINOv2 ViT-S/14", "natural images"), ("biomedclip", "BiomedCLIP ViT-B/16", "biomedical figures and text"),
            ("rad_dino", "RAD-DINO ViT-B/14", "chest radiographs"),
            ("mammoclip_b2", "Mammo-CLIP EfficientNet-B2", "mammograms and reports"),
            ("mammoclip_native", "Mammo-CLIP, native input size", "mammograms and reports"))
COHORT = {"busbra": "BUS-BRA", "breast": "BrEaST", "cmmd": "CMMD (D1)", "cmmd_all": "CMMD (D1+D2)"}
WORDS = {0: "no", 1: "one", 2: "two", 3: "three"}


def _n(key, s):
    return key if s == 0 else f"{key}_seed{s}"


def _read(folder):
    f = folder / "oof_predictions.csv"
    return pd.read_csv(f, dtype={"patient_id": str}) if f.exists() else None


def partitions(homo):
    """Per seed: the BCMID quantities of section A of the plan."""
    rows = {}
    for s in (*DEV, *CONF):
        r = {}
        for key, nm in (("full", "full"), ("wimil", "wimil"), ("metadata_lr", "meta"), ("dinov2_lr", "dino2")):
            df = _read(paths.RESULTS / _n(key, s))
            if df is None:
                continue
            r[nm], r[f"{nm}_homo"] = float(roc_auc_score(df.label, df.prob_fused)), _auc(df, homo)
            if nm in ("full", "wimil"):
                r[f"{nm}_sdp"] = float(df.prob_fused.std())
                meta = _read(paths.RESULTS / _n("metadata_lr", s))
                if meta is not None:
                    m = df.merge(meta[["patient_id", "logit_fused"]], on="patient_id", suffixes=("", "_meta"))
                    r[f"{nm}_rho"] = float(spearmanr(m.logit_fused, m.logit_fused_meta).correlation)
                tag = "" if _n(key, s) == "full" else f"_{_n(key, s)}"
                f = paths.RESULTS / f"workflow_counterfactuals{tag}.csv"
                if f.exists():
                    d = pd.read_csv(f)
                    r[f"{nm}_dp"] = float((d.all_routes_fused - d.original_fused).abs().mean())
                    r[f"{nm}_dpbreast"] = float((d.one_breast_fused - d.original_fused).abs().mean())
                    r[f"{nm}_closed"] = float(roc_auc_score(d.label, d.all_routes_fused))
                    r[f"{nm}_lost"] = float(roc_auc_score(d.label, d.original_fused)) - r[f"{nm}_closed"]
        df = _read(LAT / _n("lr__dinov3_s", s))
        if df is not None:
            r["dino3"], r["dino3_homo"] = float(roc_auc_score(df.label, df.prob_fused)), _auc(df, homo)
        if "full" in r and "wimil" in r:
            r["delta"] = r["wimil"] - r["full"]
        rows[s] = r
    return rows


def latent_rows(homo):
    out = {}
    for v in ("xcl_cls", "xcl", "xcl2"):
        for s in (*DEV, *CONF):
            d = LAT / _n(f"{v}__{ENC2}", s)
            df = _read(d)
            if df is None:
                continue
            c = pd.read_csv(d / "workflow_counterfactuals.csv")
            r = {"auc": float(roc_auc_score(df.label, df.prob_fused)), "homo": _auc(df, homo),
                 "closed": float(roc_auc_score(c.label, c.all_routes)),
                 "dp": float((c.all_routes - c.original).abs().mean())}
            if (d / "workflow_probe.csv").exists():
                for var, g in pd.read_csv(d / "workflow_probe.csv").groupby("var"):
                    r[f"probe_{var}"] = float(np.mean([roc_auc_score(x.target, x.score) for _, x in g.groupby("label")
                                                       if x.target.nunique() == 2]))
            run = json.load(open(d / "run.json"))
            r["top1"] = float(np.average([q["top1"] for q in run["retrieval"]], weights=[q["n"] for q in run["retrieval"]]))
            r["chance"] = float(np.average([q["chance_top1"] for q in run["retrieval"]], weights=[q["n"] for q in run["retrieval"]]))
            out.setdefault(v, {})[s] = r
    return out


def encoder_rows(homo):
    out = {}
    for e, _, _ in ENCODERS:
        for s in (*DEV, *CONF):
            df = _read(LAT / _n(f"lr__{e}", s))
            if df is None or "logit_MG" not in df:
                continue
            r = {h: float(roc_auc_score(df.label, df[f"prob_{h}"])) for h in ("fused", "MG", "US")}
            r["homo"] = _auc(df, homo)
            r["homo_MG"] = _auc(df, homo, "prob_MG")
            out.setdefault(e, {})[s] = r
    return out


def _ms(v, d=3):
    v = [x for x in v if x is not None]
    return f"{np.mean(v):.{d}f} $\\pm$ {np.std(v, ddof=1):.{d}f}" if len(v) > 1 else (f"{v[0]:.{d}f}" if v else "--")


def run(log=print):
    homo, _ = _subsets()
    P, L, E = partitions(homo), latent_rows(homo), encoder_rows(homo)
    ext = json.load(open(paths.RESULTS / "external" / "summary.json"))
    ext = {k: v for k, v in ext.items() if isinstance(v, dict) and "auc_full" in v}
    json.dump(dict(partitions=P, latent=L, encoders=E), open(paths.RESULTS / "confirm.json", "w"), indent=1)
    mac = {}

    # ---- A: confirmatory partitions
    def col(q, seeds):
        return [P[s][q] for s in seeds if q in P[s]]

    names = dict(full="Full", wimil="WI", meta="Meta", dino2="DinoTwo", dino3="DinoThree", full_homo="FullHomo", wimil_homo="WIHomo",
                 meta_homo="MetaHomo", dino3_homo="DinoThreeHomo", full_dp="FullDP", wimil_dp="WIDP", full_lost="FullLost",
                 wimil_lost="WILost", full_sdp="FullSDP", wimil_sdp="WISDP", full_rho="FullRho", wimil_rho="WIRho", delta="Delta",
                 full_closed="FullClosed", wimil_closed="WIClosed", dino2_homo="DinoTwoHomo")
    for q, nm in names.items():
        for tag, seeds in (("Dev", DEV), ("Conf", CONF), ("Six", (*DEV, *CONF))):
            v = col(q, seeds)
            if v:
                fm = _s if q == "delta" else _f
                mac[f"P{tag}{nm}"] = fm(float(np.mean(v)))
                mac[f"P{tag}{nm}Min"], mac[f"P{tag}{nm}Max"] = fm(min(v)), fm(max(v))
                mac[f"P{tag}{nm}Each"] = ", ".join(fm(x) for x in v)
    def both(seeds, a, b):
        return [s for s in seeds if a in P[s] and b in P[s]]
    ok = both(CONF, "wimil_dp", "full_dp")
    mac["NConfDone"] = WORDS[len(ok)]
    mac["ConfDPWins"] = WORDS[sum(P[s]["wimil_dp"] < P[s]["full_dp"] for s in ok)]
    mac["ConfLostWins"] = WORDS[sum(P[s]["wimil_lost"] < P[s]["full_lost"] for s in ok)]
    mac["ConfMetaWins"] = WORDS[sum(P[s]["meta"] > P[s]["full"] for s in both(CONF, "meta", "full"))]
    six = both((*DEV, *CONF), "wimil_dp", "full_dp")
    mac["SixLostWins"], mac["SixDPWins"], mac["NSixDone"] = (sum(P[s]["wimil_lost"] < P[s]["full_lost"] for s in six),
                                                              sum(P[s]["wimil_dp"] < P[s]["full_dp"] for s in six), len(six))
    mac["SixAucWins"] = sum(P[s]["wimil"] > P[s]["full"] for s in both((*DEV, *CONF), "wimil", "full"))
    mac["NSixAuc"] = len(both((*DEV, *CONF), "wimil", "full"))
    lab = (("full", "Standard training"), ("wimil", "WI-MIL"), ("meta", "Metadata only (no pixels)"), ("dino2", "DINOv2 ViT-S + LR"),
           ("dino3", "DINOv3 ViT-S + LR"), None, ("full_homo", "Standard training"), ("wimil_homo", "WI-MIL"), ("meta_homo", "Metadata only"),
           ("dino3_homo", "DINOv3 ViT-S + LR"), None, ("full_dp", "Standard training"), ("wimil_dp", "WI-MIL"), None,
           ("full_lost", "Standard training"), ("wimil_lost", "WI-MIL"), None, ("full_sdp", "Standard training"), ("wimil_sdp", "WI-MIL"))
    heads = ["AUROC, all studies", "AUROC, acquisition-homogeneous subset", "$|\\Delta p|$, all workflow cues removed",
             "AUROC lost, all workflow cues removed", "Standard deviation of the predicted probabilities"]
    lines = [f"\\emph{{{heads[0]}}} & & & & & \\\\"]          # a \multicolumn cannot open an \input-ed table
    h = 0
    for item in lab:
        if item is None:
            h += 1
            lines += ["\\addlinespace", f"\\emph{{{heads[h]}}} & & & & & \\\\"]
            continue
        q, name = item
        fm = _s if q.endswith("lost") else _f
        cells = [fm(P[s][q]) if q in P[s] else "--" for s in CONF]
        conf = col(q, CONF)
        lines.append(f"\\quad {name} & {fm(float(np.mean(col(q, DEV))))} & " + " & ".join(cells)
                     + f" & {fm(float(np.mean(conf))) if conf else '--'} \\\\")
    _write_table("table_confirm.tex", lines)

    # ---- latent model
    lines = []
    nm = {"xcl_cls": "Classification loss only", "xcl": "Contrastive, cross-modal negatives conditioned",
          "xcl2": "Contrastive, all negatives conditioned"}
    mt = {"xcl_cls": "Cls", "xcl": "Part", "xcl2": "Cond"}
    for v, rows in L.items():
        def g(q, seeds):
            return [rows[s][q] for s in seeds if s in rows and q in rows[s]]
        for q, qn in (("auc", "Auc"), ("homo", "Homo"), ("closed", "Closed"), ("dp", "DP"), ("probe_digital_mg", "Era"),
                      ("probe_untagged_us", "Tag"), ("probe_bilateral_mg", "Bil"), ("top1", "Top"), ("chance", "Chance")):
            for tag, seeds in (("Dev", DEV), ("Conf", CONF)):
                x = g(q, seeds)
                if x:
                    mac[f"X{mt[v]}{tag}{qn}"] = _f(float(np.mean(x)))
                    mac[f"X{mt[v]}{tag}{qn}Each"] = ", ".join(_f(z) for z in x)
        lines.append(f"{nm[v]} & " + " & ".join(
            _f(float(np.mean(g(q, seeds)))) for q, seeds in (("auc", DEV), ("auc", CONF), ("closed", CONF), ("probe_digital_mg", DEV),
                                                             ("probe_digital_mg", CONF), ("probe_untagged_us", CONF))) + " \\\\")
    _write_table("table_latent.tex", lines)
    mac["XEraWins"] = WORDS[sum(L["xcl2"][s]["probe_digital_mg"] < L["xcl"][s]["probe_digital_mg"] for s in CONF)]
    mac["XAucWins"] = WORDS[sum(L["xcl2"][s]["auc"] > L["xcl"][s]["auc"] for s in CONF)]

    # ---- exploratory: transfer decomposition and the crop pilot
    tr = json.load(open(paths.RESULTS / "transfer.json"))
    names_t = {"matrix: BCMID -> BCMID": "BcBc", "matrix: BCMID -> BUS-BRA": "BcBra", "matrix: BCMID -> BrEaST": "BcPol",
               "matrix: BUS-BRA -> BCMID": "BraBc", "matrix: BUS-BRA -> BUS-BRA": "BraBra", "matrix: BUS-BRA -> BrEaST": "BraPol",
               "matrix: BrEaST -> BCMID": "PolBc", "matrix: BrEaST -> BUS-BRA": "PolBra", "matrix: BrEaST -> BrEaST": "PolPol",
               "label: BUS-BRA trained on BI-RADS>=4 -> BrEaST (biopsy)": "LabBra", "label: BrEaST trained on BI-RADS>=4 -> BUS-BRA (biopsy)": "LabPol",
               "size: BUS-BRA cut to BCMID size, biopsy label -> BrEaST": "Size", "size: BUS-BRA cut to BCMID size, BI-RADS>=4 label -> BrEaST": "SizeB",
               "leak: BCMID marks inpainted -> BUS-BRA": "LeakBra", "leak: BCMID marks inpainted -> BrEaST": "LeakPol",
               "leak: BCMID homogeneous studies only -> BUS-BRA": "HomoBra", "leak: BCMID homogeneous studies only -> BrEaST": "HomoPol",
               "mixing (each cohort standardised by itself): BUS-BRA -> BrEaST": "MixRef",
               "mixing (each cohort standardised by itself): BUS-BRA + BCMID -> BrEaST": "Mix",
               "task: BCMID BI-RADS 1 vs 4-6 (50/63) -> BUS-BRA": "NormBra", "task: BCMID BI-RADS 1 vs 4-6 (50/63) -> BrEaST": "NormPol",
               "task: BCMID BI-RADS 2-3 vs 4-6 (214/63) -> BUS-BRA": "LesBra", "task: BCMID BI-RADS 2-3 vs 4-6 (214/63) -> BrEaST": "LesPol",
               "frames: same studies, marked frames only, paired difference -> BUS-BRA": "FrBra",
               "frames: same studies, marked frames only, paired difference -> BrEaST": "FrPol",
               "mammography: BCMID -> CMMD D1": "MgBcChn", "mammography: CMMD D1 -> BCMID": "MgChnBc"}
    for k, nm in names_t.items():
        v = tr[k]
        signed = nm.startswith("Fr")
        mac[f"Tr{nm}"] = _s(v[0]) if signed else _f(v[0])
        mac[f"Tr{nm}CI"] = f"{_s(v[1])} to {_s(v[2])}" if signed else f"{v[1]:.3f}--{v[2]:.3f}"
    sc = [v for k, v in tr.items() if k.startswith("scanner")]
    mac["TrScanMin"], mac["TrScanMax"] = _f(min(v[0] for v in sc)), _f(max(v[0] for v in sc))
    mac["NTransfer"] = len(tr)
    roi = json.load(open(paths.RESULTS / "roi_pilot.json"))
    mac["RoiN"], mac["RoiPos"], mac["RoiFrames"] = roi["n_studies"], roi["n_pos"], roi["n_frames"]
    for k, t_ in (("busbra", "Bra"), ("breast", "Pol")):
        for q, qn in (("bcmid_crop", "Crop"), ("bcmid_whole", "Whole")):
            mac[f"Roi{t_}{qn}"] = _f(roi[k][q][0])
        g = roi[k]["gain"]
        mac[f"Roi{t_}Gain"], mac[f"Roi{t_}GainCI"] = _s(g[0]), f"{_s(g[1])} to {_s(g[2])}"

    # ---- every latent configuration run on the development partitions
    desc = {"xcl": "As first designed: cross-modal negatives conditioned, counterfactual negatives not",
            "xcl2": "All negatives conditioned", "xcl_uncond": "No negatives conditioned", "xcl_noxm": "No cross-modal term",
            "xcl_nocf": "No counterfactual views or term", "xcl_linear": "Linear heads instead of prototypes",
            "xcl_cls": "Classification loss only, no counterfactual views"}
    lines = []
    for enc, en in ((ENC2, "DINOv3-S + DINOv2-S"), ("dinov3_s", "DINOv3-S")):
        for v, text in desc.items():
            a, c, e = [], [], []
            for s in DEV:
                d = LAT / _n(f"{v}__{enc}", s)
                df = _read(d)
                if df is None:
                    continue
                cf, pr = pd.read_csv(d / "workflow_counterfactuals.csv"), pd.read_csv(d / "workflow_probe.csv")
                a.append(roc_auc_score(df.label, df.prob_fused)), c.append(roc_auc_score(cf.label, cf.all_routes))
                e.append(np.mean([roc_auc_score(x.target, x.score) for _, x in pr[pr["var"] == "digital_mg"].groupby("label")
                                  if x.target.nunique() == 2]))
            if a:
                lines.append(f"{en} & {text} & {_ms(a)} & {_f(float(np.mean(c)))} & {_f(float(np.mean(e)))} \\\\")
    _write_table("table_latentdev.tex", lines)
    mac["NLatentDev"] = len(lines)

    # ---- encoders (six partitions)
    lines = []
    for e, name, data in ENCODERS:
        if e not in E:
            continue
        r = E[e]
        c = {q: [r[s][q] for s in r] for q in ("fused", "MG", "US", "homo", "homo_MG")}
        key = "".join(w.capitalize() for w in e.replace("2", "Two").replace("3", "Three").split("_"))
        for q, qn in (("fused", "Fused"), ("MG", "MG"), ("US", "US"), ("homo", "Homo")):
            mac[f"E{key}{qn}"] = _f(float(np.mean(c[q])))
        dash = e == "mammoclip_native"
        lines.append(f"{name} & {data} & {'--' if dash else _ms(c['fused'])} & {_ms(c['MG'])} & {'--' if dash else _ms(c['US'])} & "
                     f"{'--' if dash else _ms(c['homo'])} \\\\")
    _write_table("table_encoders.tex", lines)

    # ---- external cohorts
    lines, aud = [], []
    for k, name in COHORT.items():
        if k not in ext:
            continue
        r = ext[k]
        t = {"busbra": "Bra", "breast": "Pol", "cmmd": "Chn", "cmmd_all": "ChnAll"}[k]
        d = r["wimil_minus_full"]
        mac.update({f"Ext{t}N": r["n_cases"], f"Ext{t}Patients": r["n_patients"], f"Ext{t}Pos": r["n_pos"], f"Ext{t}Images": r["n_images"],
                    f"Ext{t}Delta": _s(d["delta"]), f"Ext{t}DeltaCI": f"{_s(d['lo'])} to {_s(d['hi'])}", f"Ext{t}DeltaP": _p(d["p"])})
        if "p_holm" in d:
            mac[f"Ext{t}DeltaPHolm"] = _p(d["p_holm"])
        for q, qn in (("auc_full", "Full"), ("auc_wimil", "WI"), ("auc_meta", "Meta"), ("auc_meta_gb", "MetaGB"), ("auc_dino", "Dino")):
            mac[f"Ext{t}{qn}"], mac[f"Ext{t}{qn}CI"] = _f(r[q][0]), f"{r[q][1]:.3f}--{r[q][2]:.3f}"
        for v, vn in (("full", "Full"), ("wimil", "WI")):
            mac[f"Ext{t}{vn}Each"] = ", ".join(_f(x) for x in r[f"auc_{v}_seeds"])
            mac[f"Ext{t}{vn}Sens"], mac[f"Ext{t}{vn}Spec"] = (f"{100 * r[f'{q}_{v}']:.0f}" for q in ("sens", "spec"))
            mac[f"Ext{t}{vn}Mean"], mac[f"Ext{t}{vn}Brier"] = _f(r[f"mean_prob_{v}"], 2), _f(r[f"brier_{v}"])
            if "birads4" in r:
                mac[f"Ext{t}{vn}Bfour"], mac[f"Ext{t}{vn}BfourCI"] = _f(r["birads4"][v][0]), f"{r['birads4'][v][1]:.3f}--{r['birads4'][v][2]:.3f}"
        dm = r["dino_minus_meta"]
        mac[f"Ext{t}DinoMeta"], mac[f"Ext{t}DinoMetaCI"] = _s(dm["delta"]), f"{_s(dm['lo'])} to {_s(dm['hi'])}"
        mac[f"Ext{t}PosPct"] = f"{100 * r['n_pos'] / r['n_cases']:.0f}"
        holm = _p(d["p_holm"]).lstrip("=") if "p_holm" in d else "--"
        holm = f"${holm}$" if holm.startswith("<") else holm
        lines.append(f"{name} & {r['n_cases']} ({r['n_pos']}) & {_ci(r['auc_full'])} & {_ci(r['auc_wimil'])} & "
                     f"{_s(d['delta'])} ({_s(d['lo'])} to {_s(d['hi'])}) & {holm} \\\\")
        aud.append(f"{name} & {_ci(r['auc_meta'])} & {_ci(r['auc_meta_gb'])} & {_ci(r['auc_dino'])} & {_s(dm['delta'])} "
                   f"({_s(dm['lo'])} to {_s(dm['hi'])}) \\\\")
    _write_table("table_external.tex", lines)
    _write_table("table_extaudit.tex", aud)

    # ---- stress tests
    lines = []
    cond = (("calipers_lesion", "Calipers on the lesion", "CalL"), ("calipers_elsewhere", "Calipers elsewhere (control)", "CalE"),
            ("lesion_removed", "Lesion inpainted", "Les"), ("control_removed", "Same shape elsewhere (control)", "Con"))
    for k, t in (("busbra", "Bra"), ("breast", "Pol")):
        st = ext[k]["stress"]
        lines.append(f"\\emph{{{COHORT[k]}}} & & & & & & \\\\")
        for c, name, cn in cond:
            cells = []
            for v, vn in (("full", "Full"), ("wimil", "WI")):
                q = st[v][c]
                cells += [f"{q['abs_dp'][0]:.3f}", f"{q['dp_pos'][0]:+.3f}".join("$$"), f"{q['dp_neg'][0]:+.3f}".join("$$")]
                mac.update({f"St{t}{vn}{cn}Abs": _f(q["abs_dp"][0]), f"St{t}{vn}{cn}AbsCI": f"{q['abs_dp'][1]:.3f}--{q['abs_dp'][2]:.3f}",
                            f"St{t}{vn}{cn}Pos": _s(q["dp_pos"][0]), f"St{t}{vn}{cn}Neg": _s(q["dp_neg"][0]),
                            f"St{t}{vn}{cn}PosCI": f"{_s(q['dp_pos'][1])} to {_s(q['dp_pos'][2])}",
                            f"St{t}{vn}{cn}Dp": _s(q["dp"][0]), f"St{t}{vn}{cn}DpCI": f"{_s(q['dp'][1])} to {_s(q['dp'][2])}",
                            f"St{t}{vn}{cn}Flag": f"{100 * q['neg_newly_flagged']:.1f}", f"St{t}{vn}{cn}Auc": _f(q["auc"]),
                            f"St{t}{vn}{cn}AucChange": _s(q["auc_change"]["delta"]),
                            f"St{t}{vn}{cn}AucChangeCI": f"{_s(q['auc_change']['lo'])} to {_s(q['auc_change']['hi'])}"})
            lines.append(f"\\quad {name} & " + " & ".join(cells) + " \\\\")
        dd = st["abs_dp_diff_calipers"]
        mac[f"St{t}CalDiff"], mac[f"St{t}CalDiffCI"] = _s(dd[0]), f"{_s(dd[1])} to {_s(dd[2])}"
        mac[f"St{t}Overlap"] = f"{100 * ext[k]['info']['median_overlap_control']:.0f}"
        lines.append("\\addlinespace")
    _write_table("table_stress.tex", lines[:-1])

    with open(paths.GENERATED / "macros_final.tex", "w", encoding="utf-8") as fh:
        fh.write("% Auto-generated by scripts/18_confirm.py -- do not edit.\n")
        for k, v in mac.items():
            assert k.isalpha(), k
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    figures(P, L, ext)
    log(f"{len(mac)} macros written")


def figures(P, L, ext):
    _style()
    # confirmatory partitions
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
    S = (*DEV, *CONF)
    for a, (qf, qw, ttl) in zip(ax, (("full", "wimil", "AUROC, all studies"), ("full_dp", "wimil_dp", "|Δp|, workflow cues removed"),
                                     ("full_lost", "wimil_lost", "AUROC lost, cues removed"))):
        a.axvspan(2.5, 5.5, color="#f0efe9", zorder=0)
        for q, c, m, nm in ((qf, ORANGE, "o", "Standard"), (qw, BLUE, "s", "WI-MIL")):
            a.plot(range(6), [P[s].get(q, np.nan) for s in S], color=c, marker=m, ms=4, lw=1, label=nm)
        if qf == "full":
            a.plot(range(6), [P[s]["meta"] for s in S], color=GREY, marker="^", ms=4, lw=1, label="Metadata only")
        a.set_xticks(range(6), [str(s) for s in S])
        a.set_title(ttl, fontsize=8)
        a.set_xlabel("partition (shaded: confirmatory)")
    ax[1].set_ylim(0), ax[2].axhline(0, color=INK, lw=0.6)
    ax[0].legend(fontsize=6.5)
    fig.tight_layout()
    _save(fig, "fig_confirm")

    # external cohorts
    keys = [k for k in COHORT if k in ext]
    fig, ax = plt.subplots(figsize=(5.6, 0.82 * len(keys) + 0.7))
    series = (("auc_full", ORANGE, "o", "BCMID-trained, standard"), ("auc_wimil", BLUE, "s", "BCMID-trained, WI-MIL"),
              ("auc_meta", GREY, "^", "Pixel-free descriptors (cross-validated in the cohort)"),
              ("auc_dino", INK, "D", "DINOv3 features + LR (cross-validated in the cohort)"))
    for i, k in enumerate(keys):
        for j, (q, c, m, nm) in enumerate(series):
            v, y = ext[k][q], i + (j - 1.5) * 0.18
            ax.plot(v[1:], [y, y], color=c, lw=1.2)
            ax.plot(v[0], y, color=c, marker=m, ms=4.5, ls="", label=nm if i == 0 else None)
    ax.axvline(0.5, color=INK, lw=0.7, ls=":")
    ax.set_yticks(range(len(keys)), [f"{COHORT[k]}\n{ext[k]['n_cases']} cases" for k in keys])
    ax.invert_yaxis()
    ax.set_xlabel("AUROC for malignancy (95% CI)")
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.45, -0.16 - 0.2 / len(keys)), ncol=2)
    _save(fig, "fig_external")

    # stress tests: shown on one example plus the mean change
    from . import external as X
    fig, ax = plt.subplots(2, 5, figsize=(7.2, 2.5), gridspec_kw=dict(wspace=0.04, hspace=0.12))
    ttl = ("As stored", "Calipers on lesion", "Calipers elsewhere", "Lesion inpainted", "Control inpainted")
    for r, cohort in enumerate(("busbra", "breast")):
        t, x, m = X.load(cohort, lazy=True)
        # fixed rule: the malignant image whose lesion area is closest to the cohort median
        area = np.array([m[i].sum() for i in range(len(m))])
        pos = np.where((t.label == 1) & (area >= 20))[0]
        i = pos[np.argmin(np.abs(area[pos] - np.median(area[pos])))]
        v, _ = X.stress_versions(x[i:i + 1], [m[i]])
        ims = [np.array(x[i])] + [v[k][0] for k in ("calipers_lesion", "calipers_elsewhere", "lesion_removed", "control_removed")]
        for c, im in enumerate(ims):
            ax[r, c].imshow(im, cmap="gray", vmin=0, vmax=255)
            if c == 0:
                ax[r, c].contour(m[i].astype(float), [0.5], colors=[ORANGE], linewidths=0.8)
                ax[r, c].set_ylabel(COHORT[cohort], fontsize=7)
            ax[r, c].set_xticks([]), ax[r, c].set_yticks([]), ax[r, c].grid(False)
            if r == 0:
                ax[r, c].set_title(ttl[c], fontsize=7)
    _save(fig, "fig_stress")


def fig_xai():
    """Occlusion maps on one malignant image per ultrasound cohort (fixed rule: median lesion size among the attributed
    malignant images), as stored and with calipers drawn away from the lesion."""
    from scipy.ndimage import zoom

    from . import external as X

    parts = paths.WORK / "external" / "xai_parts"
    if not (parts / "wimil_busbra.npz").exists():
        return
    _style()
    fig, ax = plt.subplots(2, 4, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.04, hspace=0.16))
    ttl = ("Image and lesion", "Standard, as stored", "Standard, calipers", "WI-MIL, calipers")
    for r, (cohort, name) in enumerate((("busbra", "BUS-BRA"), ("breast", "BrEaST"))):
        t, x, m = X.load(cohort, lazy=True)
        rows = pd.read_csv(parts / f"full_{cohort}.csv")
        cand = rows[rows.label == 1].idx.to_numpy()
        area = np.array([m[i].sum() for i in cand])
        i = int(cand[np.argmin(np.abs(area - np.median(area)))])
        cal = np.load(paths.WORK / "external" / cohort / "stress" / "calipers_elsewhere.npy", mmap_mode="r")[i]
        maps = {v: np.load(parts / f"{v}_{cohort}.npz") for v in ("full", "wimil")}
        panels = ((np.array(x[i]), None), (np.array(x[i]), maps["full"][f"full__{cohort}__{i}__orig"]),
                  (np.array(cal), maps["full"][f"full__{cohort}__{i}__cal"]), (np.array(cal), maps["wimil"][f"wimil__{cohort}__{i}__cal"]))
        for c, (img, a) in enumerate(panels):
            ax[r, c].imshow(img, cmap="gray", vmin=0, vmax=255)
            if a is None:
                ax[r, c].contour(m[i].astype(float), [0.5], colors=[ORANGE], linewidths=0.8)
                ax[r, c].set_ylabel(name, fontsize=7)
            else:
                pos = np.clip(a, 0, None)
                up = zoom(pos / max(pos.max(), 1e-9), (img.shape[0] / pos.shape[0], img.shape[1] / pos.shape[1]), order=1)
                ax[r, c].imshow(np.ma.masked_less(up, 0.2), cmap="inferno", alpha=0.55, vmin=0, vmax=1)
                ax[r, c].contour(m[i].astype(float), [0.5], colors=[ORANGE], linewidths=0.6)
            ax[r, c].set_xticks([]), ax[r, c].set_yticks([]), ax[r, c].grid(False)
            if r == 0:
                ax[r, c].set_title(ttl[c], fontsize=7)
    _save(fig, "fig_xai")


def extra(log=print):
    """Descriptor bottleneck, meta-learning and explanation checks (all exploratory)."""
    mac = {}
    cr = json.load(open(paths.RESULTS / "concepts" / "concepts.json"))
    nice = {"irregular_shape": "Irregular shape", "not_circumscribed": "Not circumscribed margin", "indistinct": "Indistinct margin",
            "angular": "Angular margin", "microlobulated": "Microlobulated margin", "spiculated": "Spiculated margin",
            "hypoechoic": "Hypoechoic", "heterogeneous": "Heterogeneous echo pattern", "anechoic": "Anechoic",
            "complex_cystic_solid": "Complex cystic and solid", "posterior_shadowing": "Posterior shadowing",
            "posterior_enhancement": "Posterior enhancement", "echogenic_halo": "Echogenic halo", "calcifications": "Calcifications"}
    val = cr["validity"]
    lines = []
    for k, v in val.items():
        name = "".join(w.capitalize() for w in k.split("_"))
        mac[f"CVal{name}"] = _f(v["auc"][0])
        w = cr["weights_busbra"][k]
        lines.append(f"{nice[k]} & {v['n_pos']}/{v['n']} & {_ci(v['auc'])} & {w:+.2f} \\\\")
    _write_table("table_validity.tex", lines)
    aucs = [v["auc"][0] for v in val.values()]
    mac.update(CValMedian=_f(float(np.median(aucs))), CValN=len(aucs), CValGood=sum(a >= 0.7 for a in aucs),
               CValChance=sum(a < 0.55 for a in aucs), CWAgree=cr["weights_agree"], CWTotal=len(cr["weights_busbra"]))
    mac["CValCIHalf"] = sum(v["auc"][1] <= 0.5 for v in val.values())               # 95% interval includes 0.5
    mac["CWAgainst"] = len(cr["weights_busbra"]) - cr["weights_agree"]
    # caliper stress test at a threshold that is comparable across models: 90% specificity on the unaltered cohort, and the caliper response
    # relative to the response to removing the lesion (a model that reacts less to everything also reacts less to calipers)
    exs = json.load(open(paths.RESULTS / "external" / "summary.json"))
    for c, t_ in (("busbra", "Bra"), ("breast", "Pol")):
        s = pd.read_csv(paths.RESULTS / "external" / f"{c}_scores.csv")
        y = s.label.to_numpy()
        for v, vn in (("full", "Full"), ("wimil", "WI")):
            p0 = s[f"{v}:original"].to_numpy()
            thr = np.quantile(p0[y == 0], 0.9)
            for k, kn in (("calipers_lesion", "CalL"), ("calipers_elsewhere", "CalE")):
                p1 = s[f"{v}:{k}"].to_numpy()
                mac[f"St{t_}{vn}{kn}FlagSpec"] = f"{100 * ((p1 >= thr) & (p0 < thr))[y == 0].mean():.0f}"
            st = exs[c]["stress"][v]
            mac[f"St{t_}{vn}Ratio"] = f"{st['calipers_lesion']['abs_dp'][0] / st['lesion_removed']['abs_dp'][0]:.1f}"
    short = {"BCMID": "Bc", "BUS-BRA": "Bra", "BrEaST": "Pol"}
    lines = []
    wins = 0
    for k, v in cr["transfer"].items():
        a, b = (s.strip() for s in k.split("->"))
        nm = short[a] + short[b]
        d = v["difference"]
        wins += d[1] > 0
        mac[f"CT{nm}Desc"], mac[f"CT{nm}BB"] = _f(v["descriptors"][0]), _f(v["black_box"][0])
        mac[f"CT{nm}Diff"], mac[f"CT{nm}DiffCI"] = _s(d[0]), f"{_s(d[1])} to {_s(d[2])}"
        lines.append(f"{a} $\\rightarrow$ {b} & {_ci(v['descriptors'])} & {_ci(v['black_box'])} & {_s(d[0])} ({_s(d[1])} to {_s(d[2])}) \\\\")
    _write_table("table_concepts.tex", lines)
    mac["CTWins"] = WORDS.get(wins, str(wins))
    mac["CTLosses"] = WORDS.get(sum(v["difference"][2] < 0 for v in cr["transfer"].values()), "?")
    for k, v in cr["stress"].items():
        a, b = (s.strip() for s in k.split("->"))
        nm = short[a] + short[b]
        for kind, kn in (("descriptors", "Desc"), ("black_box", "BB")):
            q = v[f"{kind}:calipers_lesion"]
            mac[f"CS{nm}{kn}Flag"], mac[f"CS{nm}{kn}Abs"] = f"{100 * q['neg_flagged']:.0f}", _f(q["abs_dp"])
    ml = json.load(open(paths.RESULTS / "metalearn.json"))
    lines = []
    tgt = {"BCMID": "Bc", "BUS-BRA": "Bra", "BrEaST": "Pol"}
    names = (("erm_lr", "Pooled logistic regression"), ("erm_mlp", "Pooled two-layer network"),
             ("mldg", "Meta-learning (MLDG)"), ("erm_lr_tta", "Logistic regression, target standardised"),
             ("mldg_tta", "MLDG, target standardised"))
    keys = list(ml)
    for m, label in names:
        cells = []
        for k in keys:
            v = ml[k][m]
            t_ = tgt[k.split("->")[1].strip()]
            mac[f"ML{t_}{''.join(w.capitalize() for w in m.split('_'))}"] = _f(v[0])
            cells.append(_ci(v))
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    _write_table("table_metalearn.tex", lines)
    mac["MLHeads"] = " & ".join(k.split("->")[1].strip() for k in keys)
    xf = paths.RESULTS / "xai_external.json"
    if xf.exists():
        xr = json.load(open(xf))
        for v, vn in (("full", "Full"), ("wimil", "WI")):
            for c, cn in (("breast", "Pol"), ("busbra", "Bra")):
                r = xr.get(f"{v}/{c}")
                if not r:
                    continue
                mac[f"XA{vn}{cn}N"] = r["n"]
                for q, qn in (("orig_lesion_share", "Les"), ("orig_lesion_enrichment", "LesEnr"), ("orig_lesion_pointing", "LesPt"),
                              ("cal_calipers_share", "Cal"), ("cal_calipers_enrichment", "CalEnr"), ("cal_calipers_pointing", "CalPt"),
                              ("cal_lesion_share", "CalLes")):
                    if q in r:
                        val_ = r[q]
                        pct = q.endswith(("share", "pointing"))
                        mac[f"XA{vn}{cn}{qn}"] = f"{100 * val_[0]:.0f}" if pct else f"{val_[0]:.2f}"
                        mac[f"XA{vn}{cn}{qn}CI"] = (f"{100 * val_[1]:.0f}--{100 * val_[2]:.0f}" if pct else f"{val_[1]:.2f}--{val_[2]:.2f}")
        for c, cn in (("breast", "Pol"), ("busbra", "Bra")):
            for q, qn in (("orig_lesion_share", "Les"), ("cal_calipers_share", "Cal"), ("cal_lesion_share", "CalLes")):
                d = xr.get(f"wimil_minus_full/{c}/{q}")
                if d:
                    mac[f"XAD{cn}{qn}"] = f"{100 * d[0]:+.0f}".replace("+", "$+$").replace("-", "$-$")
                    mac[f"XAD{cn}{qn}CI"] = f"{100 * d[1]:+.0f} to {100 * d[2]:+.0f}"
    with open(paths.GENERATED / "macros_concepts.tex", "w", encoding="utf-8") as fh:
        fh.write("% Auto-generated by scripts/18_confirm.py -- do not edit.\n")
        for k, v in mac.items():
            assert k.isalpha(), k
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    log(f"{len(mac)} exploratory macros written")
    fig_xai()
