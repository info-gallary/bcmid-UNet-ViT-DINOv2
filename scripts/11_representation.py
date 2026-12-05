"""Step 11: workflow decodability, counterfactual invariance and t-SNE of the study embeddings."""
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

from bcmid import representation

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["full", "reweighted", "wimil_norw", "wimil_noinv", "wimil"])
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    res = representation.run(args.variants, device=args.device, log=lambda s: print(s, flush=True))
    for k, v in res.items():
        print(k, v)
