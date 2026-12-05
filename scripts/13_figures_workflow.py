"""Step 13: figures of the workflow analysis (dynamics, representation, attribution, reliance)."""
import os
import site
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
if site.getusersitepackages() not in sys.path:      # only needed when run isolated (python -I)
    site.addsitedir(site.getusersitepackages())
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
from bcmid import xaifigs

if __name__ == "__main__":
    xaifigs.run(log=lambda s: print(s, flush=True))
