"""Draw the main study plots from this run without invoking Slurm accounting."""

import sys
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
import BUILD_RESULTS as results

(root / "figures").mkdir(exist_ok=True)
results.plots(
    results.read(root / "results/analysis.json"),
    results.read(root / "calibration_lock.json"),
)
