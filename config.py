"""Project-wide configuration. Every tunable lives here."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_RAW        = BASE_DIR / "data" / "raw"
DATA_PROCESSED  = BASE_DIR / "data" / "processed"
MODELS_DIR      = BASE_DIR / "models"
ARTIFACTS_DIR   = BASE_DIR / "artifacts"          # production model bundles
REPORTS_DIR     = BASE_DIR / "reports"            # metrics + plots from a run
DATASET_PATH    = DATA_PROCESSED / "dataset_v2.npz"

# ── Remote sources ─────────────────────────────────────────────────────────────
OPENPHISH_URL   = "https://openphish.com/feed.txt"
URLHAUS_URL     = "https://urlhaus.abuse.ch/downloads/csv_recent/"
TRANCO_URL      = "https://tranco-list.eu/top-1m.csv.zip"
TRANCO_PATH     = DATA_RAW / "tranco_1m.csv"
MALICIOUS_SAMPLE_SIZE = 50_000

# ── Data ───────────────────────────────────────────────────────────────────────
KAGGLE_CSV_PATH = DATA_RAW / "kaggle_malicious.csv"
KAGGLE_LABEL_MAP = {"benign": 0, "phishing": 1, "defacement": 2, "malware": 3}
TRAIN_SPLIT = 0.70
VAL_SPLIT   = 0.15
TEST_SPLIT  = 0.15
RANDOM_SEED = 42

# Stage 1 is trained balanced: as many benign URLs as malicious ones.
BALANCE_BENIGN = True
CLEAN_LABELS    = True      # drop rows confident learning flags as mislabelled
TRANCO_BENIGN_N = 30_000    # popular-site homepages added as benign (fixes bare-domain bias)
LIVE_BENIGN_N   = 300       # unseen top-20k Tranco domains for the live eval set
LIVE_EVAL_PATH  = DATA_PROCESSED / "live_eval.csv"
LEGIT_SAMPLE_SIZE = 111_544  # used only by the legacy Tranco-as-benign loader

STAGE1_CLASS_NAMES = {0: "benign", 1: "malicious"}
STAGE2_CLASS_NAMES = {0: "phishing", 1: "defacement", 2: "malware"}
NUM_CLASSES_STAGE2 = 3

SUSPICIOUS_TLDS = {
    ".tk", ".ml", ".ga", ".cf", ".gq", ".xyz", ".top", ".zip", ".mov",
    ".work", ".click", ".link", ".support", ".rest", ".country", ".kim",
    ".review", ".stream", ".download", ".racing", ".win", ".bid",
}

# ── Model ──────────────────────────────────────────────────────────────────────
STAGE1_HIDDEN  = (256, 128, 64)
STAGE2_HIDDEN  = (256, 128, 64)
DROPOUT        = 0.2
BATCH_SIZE     = 1024
LR             = 2e-3
WEIGHT_DECAY   = 1e-4
BASELINE_EPOCHS = 40
EARLY_STOP_PATIENCE = 6

# ── Threat model ───────────────────────────────────────────────────────────────
# An attacker edits the URL. In standardised feature space that is an L∞ ball
# of radius ε on the *mutable* features, followed by projection back onto
# values a real URL can have (non-negative integers, 0/1 flags, ratios in
# [0, 1]). Reputation (Tranco membership) is immutable.
ATTACK_EPSILON      = 0.25   # main ε used for training and headline metrics
EVAL_EPSILONS       = (0.10, 0.25, 0.50)
PGD_STEPS_TRAIN     = 7
PGD_STEPS_EVAL      = 20
PGD_RESTARTS_EVAL   = 2

# ── Adversarial hardening ──────────────────────────────────────────────────────
# Each round: (1) train one generative attacker per malicious class against
# the current defenders, (2) fine-tune both defenders with TRADES on clean
# data + per-batch PGD examples + the attackers' examples, (3) keep the
# checkpoint only if clean val F1 stays within MAX_CLEAN_F1_DROP of baseline.
NUM_ROUNDS          = 10
EPOCHS_PER_ROUND    = 3
TRADES_BETA         = 3.0
ATTACKER_EXAMPLES_PER_ROUND = {0: 4_000, 1: 4_000, 2: 2_000}  # phishing, defacement, malware
ATTACKER_EPOCHS     = 60
ATTACKER_LR         = 1e-3
MAX_CLEAN_F1_DROP   = 0.015

# ── Serving ────────────────────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = int(os.getenv("PORT", "8000"))
API_KEY  = os.getenv("PHISH_API_KEY")            # unset → auth disabled
MAX_URL_LENGTH  = 2_048
MAX_BATCH_SIZE  = 1_000
STAGE2_MIN_CONFIDENCE = 0.50   # below this the subclass is reported as "unknown"

# ── Drift monitoring ───────────────────────────────────────────────────────────
DRIFT_WINDOW            = 2_000   # most recent scored URLs kept for drift stats
DRIFT_MIN_SAMPLES       = 200
DRIFT_PSI_WARN          = 0.10
DRIFT_PSI_ALERT         = 0.25
DRIFT_CONFIDENCE_THRESHOLD = 0.65  # mean |p - 0.5|·2 below this = model unsure
