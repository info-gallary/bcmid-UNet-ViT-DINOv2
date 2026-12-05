"""Step 8: repeated cross-validation, shortcut-mitigation runs and the overlay occlusion test, summarised."""
import os
import site
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
if site.getusersitepackages() not in sys.path:      # only needed when run isolated (python -I)
    site.addsitedir(site.getusersitepackages())
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
from bcmid import robustness

if __name__ == "__main__":
    s = robustness.run()
    for seed, r in s["seeds"].items():
        print("seed", seed, {k: round(v, 3) for k, v in r.items()})
    for key, r in s["mitigation"].items():
        print(f"{key:18s} all {r['all'][0]:.3f}  homogeneous {r['restricted'][0]:.3f}  outside {r['outside'][0]:.3f}  "
              f"rho(meta) {r.get('rho_meta', float('nan')):.2f}")
