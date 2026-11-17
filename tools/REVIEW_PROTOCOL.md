# Clinical review protocol: ultrasound annotations in BCMID

**Purpose.** The model may be using marks that the sonographer drew on a frame, rather than the breast tissue
itself, to recognise suspicious studies. Calipers and labels such as "LT 3 O'CLOCK" are usually added when a
lesion is documented, so they carry the operator's own judgement. You will record which frames carry such
marks and whether a focal lesion is visible. The analysis then checks how the model performs in studies with
no marks.

**Blinding.** You will not see BI-RADS categories, labels, patient identifiers or model scores. Please do not
open `key_frames.csv` or any file in the project's `results/` folder until the review is finished. Study
codes (R001, R002, ...) are in random order.

## What you receive

| File | What it is |
|---|---|
| `studies.pdf` | One page per study. Top row: the mammograms (small). Below: every ultrasound frame, numbered. The images are exactly the regions the model sees. The scanner interface has been cropped away, so only marks *inside* the scan area remain. |
| `us_frames.csv` | One row per ultrasound frame. Fill in four columns. |
| `studies.csv` | One row per study. Fill in one column. |

Open the CSV files in Excel or LibreOffice. Keep the format (CSV) and do not change the `code` or `frame`
columns.

## What to record

### `us_frames.csv` (per ultrasound frame)

| Column | Enter 1 if... | Otherwise |
|---|---|---|
| `text_label` | Any text is drawn inside the scan area: side (RT/LT), clock-face position, "AXILLA", distance from the nipple, lesion number, or other words. | 0 |
| `calipers` | Any measurement mark is visible: caliper crosses (+ or x), dotted measurement lines, or measurement readouts inside the scan area. | 0 |
| `colour_overlay` | Colour Doppler, power Doppler or elastography colour is present. | 0 |
| `focal_lesion` | In your clinical judgement, a focal lesion (mass, cyst, or area of distortion or shadowing) is visible in this frame. Enter 9 if you are unsure. | 0 |
| `notes` | Optional free text: for example "body marker only", "post-biopsy change?", "image too dark". | |

Rate the marks (the first three columns) from what is visible, whatever their meaning. Rate `focal_lesion`
from the tissue alone, as far as possible ignoring whether the frame is labelled or measured.

### `studies.csv` (per study)

| Column | Enter 1 if... | Otherwise |
|---|---|---|
| `mg_clip_or_marker` | A biopsy clip, skin marker or other metallic marker is visible on any mammogram. | 0 |
| `notes` | Optional free text. | |

## Practical notes

- There are about 330 study pages and about 1,050 ultrasound frames. Expect roughly 3 to 4 hours of work.
  Several shorter sessions are better than one long one.
- Zoom into each frame. Calipers are small.
- If a frame is blank or unreadable, enter 0 for the marks, 9 for `focal_lesion`, and write "unreadable" in
  `notes`.
- **Optional second rater (recommended).** A second person reviews a random 20% of the studies for
  `text_label` and `calipers` only, in a copy of the worksheet saved as `us_frames_rater2.csv`. The analysis
  then reports inter-rater agreement (Cohen's kappa). These two columns need no clinical training.
- When you are done, return the two filled CSV files. Then run `python scripts/07_annotation.py` from the
  project folder.
