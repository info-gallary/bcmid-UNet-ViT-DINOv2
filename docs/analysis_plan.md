# Analysis plan for the confirmatory and external analyses

Written on 2026-12-03, after the BCMID analyses of partitions 0-2 and before any model was applied to an external image
and before partitions 3-5 were trained. It is a dated file in this repository, not a public registration.

## What was already known when this was written

- All BCMID results of partitions 0-2 (seeds 0-2), including WI-MIL and the latent models. They are development results.
- BUS-BRA: totals of pathology, BI-RADS, scanner and side columns (no cross-tabulation, no image, no model score).
- BrEaST and CMMD: what their data descriptors say (numbers of patients and images, biopsy confirmation).

## A. Confirmatory BCMID partitions (seeds 3, 4, 5)

Standard training, WI-MIL, the metadata baseline, and the frozen-feature logistic regression on DINOv3 ViT-S/16, DINOv2
ViT-S/14, DINOv3 ViT-B/16, RAD-DINO, BiomedCLIP and Mammo-CLIP are run once per partition with unchanged settings.
Mammo-CLIP is a mammography encoder, so encoders are also compared on the mammography half of the input alone.

- A1 (primary): mean |change of the predicted probability| when all workflow cues are removed, WI-MIL against standard
  training. The hypothesis is confirmed if WI-MIL is lower in all three fresh partitions.
- A2: pooled AUROC of WI-MIL minus standard training. No direction is predicted.
- A3: AUROC lost when the cues are removed. No direction is predicted: it was inconsistent in partitions 0-2.

Contrastive latent model (frozen DINOv3-S + DINOv2-S features): `xcl` (cross-modal negatives conditioned on the workflow
pattern, counterfactual negatives not), `xcl2` (all negatives conditioned) and `xcl_cls` (classification loss only).

- A4: acquisition system decodable from the latent, within label class: xcl2 lower than xcl in all three partitions.
- A5: AUROC of xcl2 against xcl and xcl_cls. No direction is predicted.

## B. External test of the BCMID-trained models (no retraining, no tuning, no threshold change)

Models: the 15 fold models (partitions 0-2, five folds) of standard training and of WI-MIL. A case score is the mean of
the 15 Platt-scaled probabilities of the head for the available modality (ultrasound or mammography).

| Cohort | Modality | Unit | Positive | Used |
|---|---|---|---|---|
| BUS-BRA (Brazil, CC BY 4.0) | ultrasound | patient case | malignant at biopsy | all cases |
| BrEaST (Poland, CC BY 4.0) | ultrasound | patient image | malignant | benign and normal are negative |
| CMMD (China, CC BY 4.0) | mammography | breast with a clinical record | malignant at biopsy | subset D1; D1+D2 as sensitivity analysis, because D2 contains only malignant cases |

- B1 (primary): AUROC of WI-MIL minus AUROC of standard training, per cohort, two-sided paired bootstrap over patients
  (2,000 resamples), Holm correction over the three cohorts. No direction is predicted with confidence; both outcomes are
  reported.
- B2: AUROC of each model with 95% CI; the same against BI-RADS >= 4 in BUS-BRA and BrEaST; per partition.
- B3: calibration is reported but not corrected (the label differs: BI-RADS suspicion in BCMID, biopsy outside it).

## C. Pixel-free audit of the external cohorts

A logistic regression on descriptors that need no pixel content, five-fold cross-validation grouped by patient, repeated
over three seeds; gradient boosting as a non-linear check. Descriptors are fixed here: BUS-BRA: scanner, image width and
height, number of images of the case; BrEaST: image width and height, and pixel size if given; CMMD (D1, and D1+D2): number of images
of the study, number of breasts in the study, image size, manufacturer. Age and findings are clinical, not workflow, and
are not used. Next to it, logistic regression on frozen DINOv3 ViT-S features of the same folds.

## D. Stress tests with lesion masks (BUS-BRA and BrEaST)

These use manipulations that WI-MIL was never trained with, because its training altered coloured overlays only.

- D1: white measurement calipers (two dotted axes ending in crosses) drawn around the lesion mask of cases without any
  other change. Outcome: mean |change of probability| and share of non-malignant cases that cross the BCMID threshold
  because of the marks. Control: the same calipers drawn at a random place away from the lesion.
- D2: the lesion inpainted from its surroundings; control: a mask of the same shape elsewhere. A model that reads the
  lesion should lose score for malignant cases under D2 and little under the control.

## Reporting

Every analysis above is reported whatever its result. Deviations are listed in the paper. Everything else is exploratory
and labelled so.
