"""External cohorts (BUS-BRA, BrEaST, CMMD): caches, scoring with the BCMID-trained models and analysis.

    python scripts/16_external.py build busbra breast cmmd
    python scripts/16_external.py score busbra breast cmmd
    python scripts/16_external.py analyse
"""
import argparse
import site
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if site.getusersitepackages() not in sys.path:
    site.addsitedir(site.getusersitepackages())
import warnings  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
from bcmid import external  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("step", choices=("build", "score", "analyse"))
ap.add_argument("cohorts", nargs="*", default=list(external.COHORTS))
ap.add_argument("--device", default="cuda")
a = ap.parse_args()


def log(s):
    print(s, flush=True)


if a.step == "analyse":
    external.analyse(log)
else:
    for c in a.cohorts:
        if a.step == "build":
            external.build(c, log)
        else:
            external.score_cohort(c, a.device, log)
            external.encode_dinov3(c, a.device)
