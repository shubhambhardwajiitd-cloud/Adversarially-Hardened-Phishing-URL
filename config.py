import os
from pathlib import Path

BASE_DIR = Path(__file__).parent

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_RAW        = BASE_DIR / "data" / "raw"
DATA_PROCESSED  = BASE_DIR / "data" / "processed"
DATA_ADV        = BASE_DIR / "data" / "adversarial"
MODELS_DIR      = BASE_DIR / "models"

# ── Remote sources ─────────────────────────────────────────────────────────────
OPENPHISH_URL   = "https://openphish.com/feed.txt"
URLHAUS_URL     = "https://urlhaus.abuse.ch/downloads/csv_recent/"
TRANCO_URL      = "https://tranco-list.eu/top-1m.csv.zip"

# ── Data ───────────────────────────────────────────────────────────────────────
TRAIN_SPLIT = 0.70
VAL_SPLIT   = 0.15
TEST_SPLIT  = 0.15

# ── Class labels ───────────────────────────────────────────────────────────────
# Stage 1: binary
STAGE1_CLASS_NAMES = {0: "benign", 1: "malicious"}

# Stage 2: subclass (malicious only)
STAGE2_CLASS_NAMES = {1: "phishing", 2: "defacement", 3: "malware"}

NUM_CLASSES_STAGE1 = 2
NUM_CLASSES_STAGE2= 3

# ── Per-class sample caps ──────────────────────────────────────────────────────
SAMPLE_CAPS = {
    0: 111_544,   # benign 
    1: 93_751,    # phishing
    2: 95_308,    # defacement
    3: 23_636,    # malware
}
LEGIT_SAMPLE_SIZE = 111_544

# ── Kaggle ─────────────────────────────────────────────────────────────────────
KAGGLE_CSV_PATH = DATA_RAW / "kaggle_malicious.csv"
KAGGLE_LABEL_MAP = {
    "phishing":   1,
    "defacement": 2,
    "malware":    3,
}

# ── Features ───────────────────────────────────────────────────────────────────

LEAKAGE_FEATURE_INDICES = [12, 18]
NUM_FEATURES    = 26
NUM_FEATURES_TRAIN = 24
SUSPICIOUS_TLDS = {'.tk', '.ml', '.ga', '.cf', '.gq', '.xyz', '.top'}

# WHOIS + DNS
WHOIS_TIMEOUT = 3          # seconds before giving up on WHOIS query
DNS_TIMEOUT = 2            # seconds before giving up on DNS query
WHOIS_CACHE_SIZE = 50000   # max domains to cache in memory




# ── Stage 1 Defender — binary (benign vs malicious) ───────────────────────────
STAGE1_HIDDEN_1   = 128
STAGE1_HIDDEN_2   = 64
STAGE1_HIDDEN_3   = 32
STAGE1_DROPOUT    = 0.3
STAGE1_LR         = 0.001
STAGE1_EPOCHS     = 100
STAGE1_BATCH_SIZE = 256
STAGE1_THRESHOLD  = 0.50

# ── Stage 2 Defender — subclass (phishing / defacement / malware) ─────────────
STAGE2_HIDDEN_1   = 64
STAGE2_HIDDEN_2   = 32
STAGE2_DROPOUT    = 0.3
STAGE2_LR         = 0.001
STAGE2_EPOCHS     = 100
STAGE2_BATCH_SIZE = 256
STAGE2_THRESHOLD  = 0.50   # top softmax class must clear this or return "unknown"

# ── Attacker — one per malicious class, targets Stage 1 and Stage 2 ───────────
ATTACKER_EPSILON = {
    1: 0.20,   # phishing
    2: 0.15,   # defacement
    3: 0.25,   # malware
}
ATTACKER_LR     = 0.0005
ATTACKER_EPOCHS = 50

# ── Adversarial loop ───────────────────────────────────────────────────────────
NUM_ROUNDS       = 10
ADV_MIXING_RATIO = 0.2

ADV_EXAMPLES_PER_ROUND = {
    1: 2_000,   # phishing
    2: 3_000,   # defacement
    3: 1_000,   # malware
}

# ── API ────────────────────────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000

# ── Drift detection (post-deploy, v2) ─────────────────────────────────────────
DRIFT_CONFIDENCE_THRESHOLD = 0.65   # avg Stage 1 confidence below this = drift alert
DRIFT_CHECK_SAMPLE_SIZE    = 500    # how many live feed URLs to score per daily check

# ── Misc ───────────────────────────────────────────────────────────────────────
RANDOM_SEED      = 42