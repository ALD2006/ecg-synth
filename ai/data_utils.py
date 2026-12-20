"""
Chargement des battements au format du contrat commun + utilitaires tensor.
Fonctionne pareil sur données factices et sur les vraies (mêmes fichiers pivots).
"""
import numpy as np
import torch

from config import BEATS_PATH, LABELS_PATH, BEAT_LEN


def load_beats():
    """Charge data/beats_real.npy + labels.npy. Erreur claire si absents."""
    if not BEATS_PATH.exists() or not LABELS_PATH.exists():
        raise FileNotFoundError(
            f"Données introuvables ({BEATS_PATH.name} / {LABELS_PATH.name}).\n"
            f"Lance d'abord :  python ai/fake_data.py  (ou attends le Pôle 2)."
        )
    beats = np.load(BEATS_PATH).astype(np.float32)
    labels = np.load(LABELS_PATH).astype(np.int64)
    assert beats.ndim == 2 and beats.shape[1] == BEAT_LEN, \
        f"beats doit être (N,{BEAT_LEN}), reçu {beats.shape}"
    assert len(beats) == len(labels), "beats et labels de tailles différentes"
    return beats, labels


def to_tensors(beats, labels, device="cpu"):
    """numpy -> tensors. x : (N,1,L), y : (N,)."""
    x = torch.from_numpy(beats).unsqueeze(1).to(device)   # (N,1,L)
    y = torch.from_numpy(labels).to(device)               # (N,)
    return x, y
