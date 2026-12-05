# The workflow knows the diagnosis: label leakage through filing, acquisition and operator marks in multimodal breast imaging AI

Nisarg Vashi, Dishant Sarkale, Heli Shah, Rachna Vashi. Manuscript in preparation, November 2026.

This repository holds the code, fold assignments and predictions behind the paper.

Study-level prediction of a suspicious BI-RADS assessment (categories 4-6 vs 1-3) from paired mammography and
ultrasound, on the public [BCMID dataset](https://doi.org/10.5281/zenodo.19402690) (CC BY 4.0).

![ROC and precision-recall curves of the proposed model for the fused, mammography-only and ultrasound-only heads](docs/figures/fig_roc_pr.png)

- `src/bcmid/` – preprocessing, model, training, evaluation
- `scripts/` – the pipeline, one numbered step per script
- `dashboard/app.py` – Streamlit dashboard with live inference
- `results/` – out-of-fold predictions, fold assignments, metrics
- `docs/figures/` – the figures shown on this page, written by steps 4 and 5
- `paper/` – not in this repository; steps 4 and 5 write figures, LaTeX tables and number macros here

**Research prototype. Not a medical device and not for clinical use.**

## Main idea

In BCMID the label leaks through the examination workflow: how a study was filed (one breast or both), how many
ultrasound frames were stored, and what the operator marked on them (Doppler boxes, coloured calipers). A model that
never sees a pixel exploits this. **WI-MIL** (workflow-invariant multiple-instance learning, `src/bcmid/wimil.py`)
trains on counterfactuals of each study's own workflow and penalises changes of its representation.

![AUROC lost when workflow cues are removed, by training strategy](docs/figures/fig_reliance.png)

## Model

A frozen DINOv2 ViT-S/14 trunk is shared by a mammography branch and an ultrasound branch. Each branch
fine-tunes the last two transformer blocks and adds a three-level U-Net decoder fed from intermediate ViT
layers. BCMID has no segmentation masks, so the decoder is not trained to segment: one head reconstructs
masked image patches, the other produces a saliency map that weights the pooling of the ViT tokens. The images
of a study are pooled with gated-attention multiple-instance learning (MIL), and the two modalities are fused
by a small MLP.

```mermaid
flowchart LR
    X["Images of one modality<br/>(patches masked in training)"] --> T["Frozen DINOv2 ViT-S/14<br/>blocks 1-10, shared"]
    T --> F["ViT blocks 11-12<br/>fine-tuned"]
    F -- tokens --> P["Saliency-weighted<br/>token pooling + class token"]
    P --> M["Gated-attention MIL<br/>over the study's images"]
    M --> U["Fusion MLP<br/>mammography + ultrasound"]
    U --> Y["P(BI-RADS 4-6)"]
    T -- "skips: blocks 4, 8" --> D["U-Net decoder<br/>3 levels"]
    F --> D
    D --> R["Reconstruction<br/>of masked patches"]
    D -- "saliency map" --> P
```

The branch from the input to the MIL block exists once per modality.

## Preprocessing

BCMID mixes two mammography sources: film-type images stored with inverted grey levels, a grey frame and
burned-in view markers (875 images), and digital mammograms with standard polarity (76 images). Polarity is
detected automatically, the film frame is trimmed, and every mammogram is cropped to the breast with the chest
wall on the left. Ultrasound frames are scanner screenshots and are cropped to the scan area.

![A film mammogram, a digital mammogram and an ultrasound screenshot, each shown as stored and after preprocessing](docs/figures/fig_preprocessing.png)

## Where the large files live

The raw archive (12.9 GB), the image cache and the checkpoints are kept outside the project, by default in
`~/bcmid_work` (`C:\Users\<you>\bcmid_work` on Windows). Set `BCMID_WORK_DIR` to use another location.

```text
bcmid_work/
  raw/BCMID.zip, BCMID_annotations.tsv
  processed/mg.npy, us.npy, manifest.csv, patients.csv, qa/
  runs/<variant>/fold{0..4}.pt
```

## Reproduce

```bash
pip install -r requirements.txt

python tools/download_bcmid.py ~/bcmid_work/raw        # archive + annotations; resumable, verifies both MD5s
python scripts/01_build_cache.py                       # crop / normalise all images (reads the zip directly)
python scripts/02_train_cv.py --variant full           # proposed model, 5-fold CV
python scripts/02_train_cv.py --variant no_decoder     # ablation: ViT + MIL without the U-Net decoder
python scripts/02_train_cv.py --variant no_recon       # ablation: decoder without masked reconstruction
# optional, not part of the reported results: --variant frozen (no fine-tuning of the last ViT blocks)
python scripts/03_baselines.py                         # frozen-feature + logistic-regression baselines
python scripts/04_report.py                            # metrics with CIs, figures, LaTeX tables and macros
python scripts/05_qualitative.py                       # saliency and preprocessing figures, statistics
python scripts/06_clinical.py                          # clinical operating points, BI-RADS contrasts (no retraining)
python scripts/09_overlay.py --device cuda             # inpaint colour overlays on ultrasound vs shape-matched control
python scripts/10_workflow.py --device cuda            # workflow counterfactuals: one breast, one ultrasound frame
# repeat 09/10 with --variant <name> for the other trained variants and seeds
python scripts/02_train_cv.py --variant restricted_train   # mitigation: train on acquisition-homogeneous studies only
python scripts/02_train_cv.py --variant reweighted     # mitigation: metadata-balanced inverse-propensity weights
python scripts/02_train_cv.py --variant full --seed 1  # repeated CV (also seed 2, no_decoder, and 03_baselines.py --seed 1/2)
python scripts/02_train_cv.py --variant wimil          # workflow-invariant training (also wimil_noinv, wimil_norw, --seed 1/2)
python scripts/11_representation.py                    # linear probes, counterfactual shift, t-SNE of study embeddings
python scripts/12_xai.py                               # occlusion attribution on ultrasound frames
python scripts/08_robustness.py                        # seeds, mitigation, overlay and workflow summaries
python scripts/13_figures_workflow.py                  # learning-dynamics, representation, attribution, reliance figures
```

Optional blinded clinical review of the ultrasound annotations (calipers, text labels) inside the scan area:

```bash
python tools/make_clinical_review_kit.py               # blinded PDF + worksheets in ~/bcmid_work/clinical_review/reviewer
# the reviewer fills in us_frames.csv and studies.csv following tools/REVIEW_PROTOCOL.md, then:
python scripts/07_annotation.py                        # marks vs label, AUROC in studies without marks
```

Training one variant takes about 30 minutes on a 6 GB laptop GPU. Each fold is checkpointed, so an
interrupted run resumes where it stopped.

## Results in brief

Pooled out-of-fold predictions, 327 labelled studies (63 positive) from 323 women, 95% bootstrap confidence
intervals, first random partition. Full tables are in `results/metrics_table.csv`, `results/summary.json` and
`results/robustness.json`.

| Model (fusion of mammography + ultrasound) | AUROC |
| --- | --- |
| ViT-UNet MIL, standard training | 0.852 (0.794-0.908) |
| ViT-UNet MIL, WI-MIL training | 0.858 |
| without masked reconstruction | 0.844 (0.777-0.905) |
| without U-Net decoder (ViT + MIL) | 0.842 (0.774-0.907) |
| DINOv2 ViT-S/14 features + logistic regression | 0.792 (0.728-0.854) |
| ResNet-50 features + logistic regression | 0.730 (0.659-0.802) |
| **Metadata only, no pixels** + logistic regression | 0.832 (0.784-0.878) |

![AUROC with 95% confidence intervals for the proposed model, its ablations and the baselines](docs/figures/fig_models.png)

Four things to know before using these numbers.

### 1. The label is partly encoded in how studies were filed

All 142 bilateral (4-view) mammography studies are negative, all 78 studies with untagged ultrasound files
are negative, and the digital mammography system is 50% positive against 16% on film. A model that sees no
pixel reaches AUROC 0.832, and on one of three random partitions it scored higher than the image model.

### 2. The image model is clearly better only inside acquisition-homogeneous subsets

Restricted to unilateral, film, side-tagged studies (166 studies, 49 positive), the standard model scores
0.843 (0.768-0.914) against 0.573 (0.477-0.671) for metadata. On all studies the two are indistinguishable.

![AUROC inside acquisition-homogeneous subsets](docs/figures/fig_audit.png)

### 3. WI-MIL is less sensitive to the workflow at the same accuracy

Over three random partitions WI-MIL matched standard training (mean AUROC 0.859 for both). Removing the workflow
cues from held-out studies moved its predicted probabilities by 0.026 on average against 0.045. The AUROC lost by
removing them was smaller on average (0.021 against 0.034) but not in every partition. It does not blind the
representation to what the workflow accompanies, and does not address the scanner system. Metadata-balanced
reweighting did not reduce the reliance.

### 4. The U-Net decoder does not measurably help here

Removing it changes AUROC by 0.010 (95% CI -0.023 to +0.043), and the sign changes between partitions. Its
saliency maps carry little spatial information and are not lesion maps. BCMID has no lesion masks to train the
decoder on.

The four held-out studies below were chosen by a fixed rule (highest- and median-scoring true positive,
lowest-scoring false negative, highest-scoring false positive), each scored by the fold model that never saw
it. The orange tint is the saliency map, stretched per image for display.

![Mammogram and ultrasound frame with saliency overlay for four held-out studies](docs/figures/fig_qualitative.png)

### Calibration and BI-RADS categories

After Platt scaling on the validation splits, the fused probabilities have a Brier score of 0.100 and an
expected calibration error of 0.034. The model was trained on the binary label only, yet the median predicted
probability rises with the BI-RADS category from 1 to 5.

![Reliability diagram of the fused head, and out-of-fold predicted probability by BI-RADS category](docs/figures/fig_calibration_birads.png)

## Dashboard

```bash
streamlit run dashboard/app.py
```

Pages: dataset overview, model performance (ROC/PR, calibration, operating point, ablations, shortcut audit),
a case explorer that scores each study with the fold model that never saw it and overlays the decoder's
saliency map, and a page that runs the five-model ensemble on uploaded images.

## Figures and tables

Steps 4 and 5 write the figures on this page to `docs/figures/`. They also write print versions to
`paper/figures/` and the LaTeX tables and number macros to `paper/generated/`; that folder is ignored by git,
and the manuscript itself is not part of this repository.

## Evaluation protocol in one paragraph

Five-fold cross-validation, stratified by label and grouped by woman. Entries whose codes share a number once
leading zeros are dropped are treated as one woman: three women have one entry per breast (01566y21 / 01566y211)
and six codes recur with different two-digit suffixes (0323y15 / 0323y18), apparently repeat examinations. This
gives 323 women for 332 entries.
Inside each training part, 20% of the studies are held out for epoch selection, Platt calibration and the
Youden threshold; the test fold is scored once. Metrics are computed on pooled out-of-fold predictions with
2,000-sample bootstrap confidence intervals. Hyperparameters were fixed in advance and not tuned on test folds.

## Image credit

The mammograms and ultrasound frames shown on this page come from BCMID (Seddik Tawfik et al., Zenodo, 2026,
[doi:10.5281/zenodo.19402690](https://doi.org/10.5281/zenodo.19402690)), licensed under CC BY 4.0, and are
shown cropped and intensity-normalised.

## License

The code is released under the [MIT License](LICENSE). BCMID itself is not included and stays under its own
CC BY 4.0 licence.
