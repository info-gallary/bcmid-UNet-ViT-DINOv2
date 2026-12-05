"""Cache frozen foundation-encoder features (clean, augmented, overlay-inpainted) for the latent models.

    python scripts/14_foundation_features.py                 # every encoder whose weights are on disk
    python scripts/14_foundation_features.py --encoders dinov3_s medsiglip --n-aug 8
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bcmid import foundation  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--encoders", nargs="*", default=None)
ap.add_argument("--n-aug", type=int, default=8)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--force", action="store_true")
a = ap.parse_args()

keys = a.encoders or foundation.available()
print("encoders:", keys, flush=True)
for k in keys:
    if (foundation.FEATURES / f"{k}.npz").exists() and not a.force:
        print(f"[{k}] cached, skipping", flush=True)
        continue
    foundation.extract(k, n_aug=a.n_aug, batch=a.batch, log=lambda s: print(s, flush=True))
