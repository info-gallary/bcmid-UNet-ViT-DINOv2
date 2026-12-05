"""Step 9: do coloured overlays on ultrasound frames (Doppler, coloured calipers) drive the predictions?

Scores every held-out study with its own fold model as stored, with the overlays inpainted, and with
shape-matched control masks at random positions (see src/bcmid/overlay.py). Runs on the CPU by default so that
it can share the machine with training.
"""
import os
import site
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
if site.getusersitepackages() not in sys.path:      # only needed when run isolated (python -I)
    site.addsitedir(site.getusersitepackages())
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
import argparse

import torch

from bcmid import overlay

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="full")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=10)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    res = overlay.run(args.variant, device=args.device, log=lambda s: print(s, flush=True))
    for k, v in res["auroc"].items():
        print(f"{k:38s} AUROC {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]")
    for k, d in res["delta"].items():
        print(f"{k:38s} delta {d['delta']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] p={d['p']:.3f}")
