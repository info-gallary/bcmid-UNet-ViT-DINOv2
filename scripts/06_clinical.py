"""Step 6: clinically framed analyses of the saved predictions (operating points, BI-RADS contrasts)."""
import os
import site
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
if site.getusersitepackages() not in sys.path:      # only needed when run isolated (python -I)
    site.addsitedir(site.getusersitepackages())
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

from bcmid import clinical

if __name__ == "__main__":
    s = clinical.run()
    for k, op in s["operating_points"].items():
        print(f"{k:8s} sens {op['sensitivity'][0]:.3f} [{op['sensitivity'][1]:.3f}, {op['sensitivity'][2]:.3f}]  "
              f"spec {op['specificity'][0]:.3f}  ppv {op['ppv'][0]:.3f}  npv {op['npv'][0]:.3f}  "
              f"low-priority {op['low_priority_frac'][0]:.3f}  missed {op['missed_by_birads']}  "
              f"fold sens {[round(x, 2) for x in op['fold_sensitivity']]}  thr {[round(t, 3) for t in op['thresholds'].values()]}")
    for r in s["contrasts"]:
        cells = "  ".join(f"{k} {v[0]:.3f} [{v[1]:.3f},{v[2]:.3f}]" for k, v in r["auroc"].items())
        d = r["delta"].get("metadata_lr")
        print(f"{r['key']:8s} n={r['n']} pos={r['n_pos']}  {cells}  "
              + (f"d_meta {d['delta']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}] p={d['p']:.3f}" if d else ""))
    print("spearman 1-6", s["spearman_1_6"])
    print("spearman 1-5", s["spearman_1_5"])
    print("val n per fold", s["n_val_per_fold"], "val pos", s["n_val_pos_per_fold"])
