"""Step 18: tables, macros and figures of the confirmatory, latent, encoder and external analyses."""
import site
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if site.getusersitepackages() not in sys.path:
    site.addsitedir(site.getusersitepackages())
from bcmid import confirm  # noqa: E402

confirm.run(lambda s: print(s, flush=True))
confirm.extra(lambda s: print(s, flush=True))
