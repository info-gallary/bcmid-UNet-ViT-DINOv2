"""Step 7 (after the clinical review): analyse the blinded ultrasound annotation worksheets.

Requires the kit from tools/make_clinical_review_kit.py with us_frames.csv and studies.csv filled in.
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

from bcmid import annotation

if __name__ == "__main__":
    s = annotation.run()
    for a in s["associations"]:
        print(f"{a['flag']:14s} positive {a['pos_with']}/{a['n_with']} with, {a['pos_without']}/{a['n_without']} "
              f"without  Fisher p={a['fisher_p']:.4f}")
    print("AUROC of the share of marked frames alone:", s["mark_only_auroc"])
    for r in s["subsets"]:
        cells = "  ".join(f"{k} {v[0]:.3f} [{v[1]:.3f},{v[2]:.3f}]" for k, v in r["auroc"].items())
        print(f"{r['key']:20s} n={r['n']} pos={r['n_pos']}  {cells}")
    print("agreement:", s["agreement"])
