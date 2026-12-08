"""Project-wide constants: paths, seed, split dates, thresholds."""

from pathlib import Path

# The provided CSVs live in the project root (no data/ subfolder)
ROOT = Path(__file__).parent.parent

TRAIN_FILE = ROOT / "train-test.csv"
VALID_FILE = ROOT / "validation.csv"
DECEMBER_FILE = ROOT / "december-chart-inputs.csv"
TEMPLATE_FILE = ROOT / "validation-predictions-template.csv"
PREDICTIONS_OUT = ROOT / "validation_predictions.csv"

FIGURES_DIR = ROOT / "reports" / "figures"
RESULTS_DIR = ROOT / "reports" / "results"
ROLLING_FOLDS_FILE = RESULTS_DIR / "rolling_folds.csv"

SEED = 42

# Main local split: train Jan-Aug, hold out Sep-Oct.
# Mirrors the real task, where Nov-Dec must be predicted from Jan-Oct.
TRAIN_END = "2025-08-31"
VAL_START = "2025-09-01"

# Inside Jan-Aug, gradient updates use Jan-Jul and Aug drives early stopping,
# so Sep-Oct never influences any modelling choice.
LGBM_TRAIN_END = "2025-07-31"
LGBM_EARLY_STOP_START = "2025-08-01"

# Rolling folds: (label, gradient end, early-stop start, eval start, eval end).
# Each fold trains on everything before the eval month. Aug matters most:
# quote_signal is unrelated to price there, exactly as in Nov-Dec.
FOLDS = [
    ("Jul", "2025-05-31", "2025-06-01", "2025-07-01", "2025-07-31"),
    ("Aug", "2025-06-30", "2025-07-01", "2025-08-01", "2025-08-31"),
    ("Sep", "2025-07-31", "2025-08-01", "2025-09-01", "2025-09-30"),
    ("Oct", "2025-08-31", "2025-09-01", "2025-10-01", "2025-10-31"),
]

# Rates outside [LOW, HIGH] x their typical rate per mile are treated as
# data-entry errors (e.g. $14/mile on a 315-mile lane). Dropped from training
# only; kept in evaluation so the error metrics stay honest.
OUTLIER_HIGH = 2.0
OUTLIER_LOW = 0.5

# A median of one or two loads can't tell which load is wrong, so lanes with
# fewer loads than this are compared with similar loads instead (same
# equipment and distance band). Short hauls cost more per mile, hence the bands.
MIN_LANE_LOADS = 3
DIST_BINS = [0, 300, 700, 1500, float("inf")]
DIST_LABELS = ["<300", "300-700", "700-1500", "1500+"]

# Road distance more than 1.6x the straight-line distance gets flagged.
DIST_RATIO_THRESHOLD = 1.6

# Target-encoding smoothing: a lane with k loads puts weight k/(k+alpha) on
# its own mean. At alpha=10: 1 load -> 9%, 10 loads -> 50%, 100 loads -> 91%.
SMOOTHING_ALPHA = 10

# Training rows are weighted 0.5 ** (age_days / half_life). The price level for
# a given market_index drifted upward during 2025, so recent loads describe
# next month better than January loads do. Chosen once, not tuned.
RECENCY_HALF_LIFE_DAYS = 90
