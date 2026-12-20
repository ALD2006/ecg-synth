"""
Constantes du contrat commun. Un seul endroit à changer si on renegocie.
Tout le pôle IA importe depuis ici.
"""
from pathlib import Path

# --- Contrat commun (voir README) ---
BEAT_LEN = 256        # longueur d'un battement (points)
FS = 180              # Hz, fréquence de travail
NUM_CLASSES = 2       # 0 = normal, 1 = rare
CLASS_NAMES = {0: "normal", 1: "rare"}

# --- Chemins ---
ROOT = Path(__file__).resolve().parent.parent   # .../projet-ecg
DATA_DIR = ROOT / "data"
BEATS_PATH = DATA_DIR / "beats_real.npy"
LABELS_PATH = DATA_DIR / "labels.npy"
WEIGHTS_PATH = ROOT / "ai" / "vae.pt"

# --- Hyperparamètres VAE (modifiables librement, c'est ton terrain) ---
LATENT_DIM = 16
BETA = 1.0            # poids de la divergence KL dans la perte
LEARNING_RATE = 1e-3
EPOCHS = 60
BATCH_SIZE = 64
SEED = 42
