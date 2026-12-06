"""Step 2: cross-validated training of one model variant."""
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

from bcmid import train

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="full", choices=sorted(train.VARIANTS))
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0, help="changes the fold assignment and the initialisation")
    args = ap.parse_args()
    over = {"seed": args.seed} if args.epochs is None else {"epochs": args.epochs, "seed": args.seed}
    # Optional cap on the GPU memory PyTorch may reserve (fraction of the card). Without it, recent Windows drivers let
    # CUDA spill past the card into system RAM instead of raising an out-of-memory error. It changes no computation.
    if os.environ.get("BCMID_GPU_FRACTION"):
        import torch
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(float(os.environ["BCMID_GPU_FRACTION"]))
    train.run_cv(args.variant, args.folds, log=lambda s: print(s, flush=True), **over)
