"""Step 10: workflow counterfactuals. Each held-out study is re-scored by its own fold model with the views of one
breast only and with a single ultrasound frame (see src/bcmid/workflow.py)."""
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

from bcmid import workflow

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="full")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=10)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    res = workflow.run(args.variant, device=args.device, log=lambda s: print(s, flush=True))
    for k, v in res["auroc"].items():
        print(f"{k:24s} AUROC {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]")
    for k, d in res["delta"].items():
        print(f"{k:24s} original minus counterfactual {d['delta']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] p={d['p']:.3f}")
    print("bilateral studies", res["bilateral"])
