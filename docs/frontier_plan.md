# Next project: from shortcut to supervision

Written on 2026-12-03, after the external results and the exploratory transfer decomposition (scripts/19_transfer.py) had been
seen. The three external cohorts are therefore development data from here on. Final claims need the sealed datasets below.

## The question

Operator marks (colour-Doppler boxes, calipers) are a shortcut when they stay in the picture. They also say where the operator saw
the lesion. Can the marks, erased from the image, replace the lesion outlines that most archives lack, and does that make a model
trained in one hospital work in another?

## What the evidence says so far (exploratory, frozen DINOv3 ViT-S/16 + logistic regression)

- BCMID -> BUS-BRA 0.690, BCMID -> BrEaST 0.648; BUS-BRA -> BrEaST 0.756, BrEaST -> BUS-BRA 0.763.
- Training-set size (0.756 when BUS-BRA is cut to the size of BCMID) and scanner model (0.862 and 0.867 across the two main scanners of
  BUS-BRA) do not explain the gap. BI-RADS instead of biopsy labels costs 0.01 to 0.04.
- Closing the BCMID leak (marks erased, homogeneous studies) gains 0.00 to 0.02.
- Training on normal versus suspicious studies transfers worst (0.633, 0.539).
- Selecting the marked FRAMES does not help: same studies, +0.003 on BUS-BRA and -0.027 (-0.049 to -0.007) on BrEaST. An apparent gain
  (0.739 against 0.690) came mainly from which studies have marks.

## Stage 0: go/no-go pilot (scripts/20_roi_pilot.py, about 10 minutes of GPU)

Crop BCMID frames around the operator's mark, erase the mark, train on the crops, test on lesion crops of BUS-BRA and BrEaST.
Crop rule, fixed before any score: union box of the coloured overlay pixels, without components that touch the outer 4% of the scan
area (colour scales), 25% margin, at least 96 pixels; frames without a usable box are dropped.

GO only if, in BOTH external cohorts, the crop model reaches an AUROC of at least 0.75 AND beats the whole-image model trained on
the same frames by at least 0.05 with a paired 95% interval above zero. Otherwise the idea is dropped and reported as negative.

## Stage 1 (only after GO): the method

1. Mark-guided localiser: a small head on frozen DINOv3 patch tokens, trained on mark-derived regions of BCMID, so that no mark or
   mask is needed at test time. Checked against the lesion masks of BUS-BRA and BrEaST (never used for training).
2. Lesion-level multiple-instance classifier on the localised tokens, compared with whole-image training.

## Stage 2: the requested techniques, each as a test with a control, not as decoration

| Technique | Role here | Laptop cost (estimate) | Dropped if |
|---|---|---|---|
| Diffusion | Erase marks by diffusion inpainting instead of Telea, whose fan-shaped artefacts a model may notice. Small latent diffusion on about 3,000 frames with a pretrained autoencoder | 6-10 h GPU | no gain over Telea in transfer, or a classifier still detects the erased places |
| Self-supervised learning | Adapt DINOv3-S to breast ultrasound with low-rank adapters on unlabelled frames of the training hospitals only | 3-5 h GPU | no gain over frozen DINOv3 in leave-one-hospital-out |
| Meta-learning | Episodes that simulate a new hospital (MLDG) on cached features, against plain pooled training | under 1 h CPU | no gain over plain training, which is the usual outcome in domain-generalisation benchmarks |
| MedSigLIP | One more frozen encoder, and text prompts for BI-RADS descriptors | 1 h GPU, 3.4 GB download | needs the user's Hugging Face login; its model card lists no mammography or breast ultrasound |
| Physics | Not a PINN: the data are scanner screenshots without the raw echo signal, so there is no equation to enforce. Instead, physics-based augmentation: depth attenuation, gain, log-compression range | under 1 h GPU | no gain over ordinary augmentation |

## Evaluation that could convince a reviewer

- Leave-one-hospital-out over BCMID, BUS-BRA and BrEaST for development.
- SEALED until the method is frozen: BUSI_WHU (China, 927 images, Mendeley k6cpmwybk3) and BUS-UCLM (Spain, 683 images, Mendeley
  7fvgj4jsp7), both CC BY 4.0. Not downloaded. They are opened once, with the plan for that test written beforehand.
- Paired bootstrap by patient, Holm correction over the sealed cohorts, every tried configuration listed.

## Prior work to beat or cite

FastDiME (ECCV 2024, diffusion counterfactuals for shortcuts), counterfactual contrastive learning for scanner shift (arXiv
2403.09605, 2409.10365), BUSGen (3.5 million breast ultrasound images), Wang 2026 (lesion crops help transfer), BUSClean (caliper
detection). A search found no work that trains on erased operator marks as localisation labels; a systematic search is still due.
