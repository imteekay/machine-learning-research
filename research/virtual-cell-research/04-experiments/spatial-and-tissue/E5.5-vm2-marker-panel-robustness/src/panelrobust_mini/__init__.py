"""E5.5: VirTues-M2 marker-panel robustness (mini)."""
import sys
from pathlib import Path

SHIM_DIR = Path(__file__).parent / "xformers_shim"


def install_shim() -> None:
    """Make `import xformers` resolve to the pure-torch stand-in (call before importing virtuesm2)."""
    if str(SHIM_DIR) not in sys.path:
        sys.path.insert(0, str(SHIM_DIR))
