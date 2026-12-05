"""Step 21 (exploratory): BI-RADS descriptor bottleneck on BiomedCLIP; validity, transfer, weights, caliper stress test."""
import os
import site
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if site.getusersitepackages() not in sys.path:
    site.addsitedir(site.getusersitepackages())
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
from bcmid import concepts  # noqa: E402

import torch  # noqa: E402

concepts.run(device="cuda" if torch.cuda.is_available() else "cpu", log=lambda s: print(s, flush=True))
