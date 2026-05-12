import os
import torch

# ================== CONFIG ==================
ID_DATASET = 'cifar10'          # change to 'cifar100' if needed
NUM_CLASSES = 10 if ID_DATASET == 'cifar10' else 100

NUM_HEADS = 12
LAMBDA_MIN = 0.1
LAMBDA_MAX = 4.0

NUM_EPOCHS = 200
NUM_RUNS   = 5
BATCH_SIZE = 64
LR = 1e-4

SEED = 42
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── Fusion methods ────────────────────────────────────────────────────────────
FUSION_METHODS       = ['average', 'product', 'selective']
SELECTIVE_FALLBACK_K = 3     # high-λ fallback heads (used for selective if needed)
MAX_WEIGHT           = 0.7   # maximum allowed weight for a single head
LDIV_COEFF           = 0.0001  # default strength of diversity loss (Entropy)

# ── CIFAR-10-C ────────────────────────────────────────────────────────────────
CIFAR10C_SEVERITIES = [1, 2, 3, 4, 5]

# ── Diversity tracking ────────────────────────────────────────────────────────
TRACK_DIVERSITY_EVERY = 5

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR   = './data'
OUTPUT_DIR = './outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def out(filename: str) -> str:
    return os.path.join(OUTPUT_DIR, filename)
