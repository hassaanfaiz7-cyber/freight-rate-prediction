"""Project-wide constants: paths, seed, split dates, thresholds.

Nothing in this file runs code; it is imported by every other module.
"""

from pathlib import Path

# CSVs live in the project root (no data/ subfolder)
ROOT = Path(__file__).parent.parent

TRAIN_FILE = ROOT / "train-test.csv"
VALID_FILE = ROOT / "validation.csv"
DECEMBER_FILE = ROOT / "december-chart-inputs.csv"
TEMPLATE_FILE = ROOT / "validation-predictions-template.csv"
PREDICTIONS_OUT = ROOT / "validation_predictions.csv"

SEED = 42

# Local time-based split: train Jan-Aug, hold out Sep-Oct.
# Mirrors the real task where the model must predict Nov-Dec from Jan-Oct data.
TRAIN_END = "2025-08-31"
VAL_START = "2025-09-01"

# Target-outlier thresholds: rates outside this band vs. lane+equipment median
# are almost certainly data-entry errors (e.g. $14/mile on a 315-mile lane).
# Dropped from training only; kept in validation so the error metrics stay honest.
OUTLIER_HIGH = 2.0
OUTLIER_LOW = 0.5

# Road/straight-line distance ratio above which we flag a row as anomalous.
DIST_RATIO_THRESHOLD = 1.6

# LightGBM early-stopping split within the Jan-Aug training period.
# Gradient updates use Jan-Jul; Aug monitors early stopping.
# This prevents Sep-Oct validation from influencing model selection in any way.
LGBM_TRAIN_END = "2025-07-31"
LGBM_EARLY_STOP_START = "2025-08-01"

# Smoothing strength for target encodings.
# A lane with k observations gets weight k/(k+alpha) on its own mean.
# At alpha=10: 1 load → 9% own mean; 10 loads → 50%; 100 loads → 91%.
SMOOTHING_ALPHA = 10

# August regime-check split: train Jan-Jun, early-stop Jul, evaluate Aug.
# Aug has near-zero quote_signal correlation — the same regime as Nov-Dec.
# This makes Aug a proxy validation month for the actual submission.
AUG_CHECK_TRAIN_END = "2025-06-30"
AUG_CHECK_ES_START = "2025-07-01"
AUG_CHECK_EVAL_START = "2025-08-01"
AUG_CHECK_EVAL_END = "2025-08-31"

# Blend threshold: use baseline for lanes with >= this many training observations.
BLEND_THRESHOLD = 5
