"""Build a blinded clinical review kit for the ultrasound annotation audit.

The kit lets the reviewer record, frame by frame, what the sonographer drew inside the
ultrasound scan area (text labels, calipers, colour overlays) and whether a focal lesion
is visible, without seeing labels, BI-RADS categories, identifiers or model scores.

Output (in <BCMID_WORK_DIR>/clinical_review/):
    reviewer/                     <- give only this folder to the reviewer
        studies.pdf               one page per study, in random order, coded R001...
        us_frames.csv             one row per ultrasound frame, to be filled in
        studies.csv               one row per study, to be filled in
        REVIEW_PROTOCOL.md        definitions and instructions
    key_frames.csv                code/frame -> study and file (do NOT share with the reviewer)

The images are the preprocessed cache, i.e. exactly the regions the model sees: the
ultrasound scan area after the scanner interface is cropped away, and the masked mammogram.

Usage:  python tools/make_clinical_review_kit.py [--seed 2026]
Then, after review:  python scripts/07_annotation.py
"""
import argparse
import os
import shutil
import site
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
if site.getusersitepackages() not in sys.path:
    site.addsitedir(site.getusersitepackages())

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from bcmid import paths
from bcmid.data import load_tables

OUT = paths.WORK / "clinical_review"
PAGE_W, MARGIN, GAP = 2100, 30, 14
US_COLS = 3


def _font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def study_page(code, mg_imgs, us_imgs):
    """Mammograms (small, top row) and ultrasound frames (full cache resolution, numbered)."""
    f_big, f_small = _font(40), _font(30)
    mg_h = 420
    mg_tiles = [Image.fromarray(a).resize((int(a.shape[1] * mg_h / a.shape[0]), mg_h)) for a in mg_imgs]
    uw, uh = us_imgs[0].shape[1], us_imgs[0].shape[0]
    rows = int(np.ceil(len(us_imgs) / US_COLS))
    top = MARGIN + 60
    us_top = top + mg_h + 80
    height = us_top + rows * (uh + 50 + GAP) + MARGIN
    page = Image.new("L", (PAGE_W, height), 255)
    d = ImageDraw.Draw(page)
    d.text((MARGIN, MARGIN), f"Study {code}   -   {len(mg_imgs)} mammogram(s), {len(us_imgs)} ultrasound frame(s)",
           fill=0, font=f_big)
    x = MARGIN
    for t in mg_tiles:
        page.paste(t, (x, top))
        x += t.width + GAP
    d.text((MARGIN, top + mg_h + 20), "Ultrasound frames (record each frame in us_frames.csv)", fill=0, font=f_small)
    for i, a in enumerate(us_imgs):
        r, c = divmod(i, US_COLS)
        x0 = MARGIN + c * (uw + GAP)
        y0 = us_top + r * (uh + 50 + GAP)
        d.text((x0, y0), f"Frame {i + 1}", fill=0, font=f_small)
        page.paste(Image.fromarray(a), (x0, y0 + 42))
        d.rectangle([x0 - 1, y0 + 41, x0 + uw, y0 + 42 + uh], outline=0, width=2)
    return page


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    manifest, patients = load_tables()
    mg_all = np.load(paths.CACHE / "mg.npy", mmap_mode="r")
    us_all = np.load(paths.CACHE / "us.npy", mmap_mode="r")

    order = np.random.default_rng(args.seed).permutation(len(patients))
    studies = patients.iloc[order].reset_index(drop=True)
    studies["code"] = [f"R{i + 1:03d}" for i in range(len(studies))]

    rev = OUT / "reviewer"
    rev.mkdir(parents=True, exist_ok=True)
    key_rows, frame_rows, study_rows, pages = [], [], [], []
    for _, s in studies.iterrows():
        m = manifest[manifest.patient_id == s.patient_id]
        mg = m[m.modality == "MG"].sort_values("member")
        us = m[m.modality == "US"].sort_values("member")
        mg_imgs = [np.asarray(mg_all[int(i)]) for i in mg.idx]
        us_imgs = [np.asarray(us_all[int(i)]) for i in us.idx]
        pages.append(study_page(s.code, mg_imgs, us_imgs).convert("RGB"))
        for k, (_, fr) in enumerate(us.iterrows(), start=1):
            key_rows.append({"code": s.code, "frame": k, "patient_id": s.patient_id, "member": fr.member})
            frame_rows.append({"code": s.code, "frame": k, "text_label": "", "calipers": "", "colour_overlay": "",
                               "focal_lesion": "", "notes": ""})
        study_rows.append({"code": s.code, "mg_clip_or_marker": "", "notes": ""})
        if len(pages) % 50 == 0:
            print(f"{len(pages)} / {len(studies)} pages", flush=True)

    pages[0].save(rev / "studies.pdf", save_all=True, append_images=pages[1:], resolution=150, quality=82)
    pd.DataFrame(frame_rows).to_csv(rev / "us_frames.csv", index=False)
    pd.DataFrame(study_rows).to_csv(rev / "studies.csv", index=False)
    pd.DataFrame(key_rows).to_csv(OUT / "key_frames.csv", index=False)
    shutil.copy(os.path.join(ROOT, "tools", "REVIEW_PROTOCOL.md"), rev / "REVIEW_PROTOCOL.md")
    print(f"wrote {len(pages)} pages, {len(frame_rows)} frames -> {rev}")
    print(f"key (keep away from the reviewer): {OUT / 'key_frames.csv'}")


if __name__ == "__main__":
    main()
