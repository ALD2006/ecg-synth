"""
API publique du pôle IA. C'est LA porte d'entrée pour l'app (Pôle 3).

    from ai.api import generate, metrics_vs_real, tstr_report, is_ready

Tout est en numpy en entrée/sortie (contrat commun). Le modèle est chargé une
seule fois (paresseux) depuis ai/vae.pt — aucun entraînement au moment de la démo.
"""
import numpy as np
import torch

from config import WEIGHTS_PATH, BEAT_LEN, NUM_CLASSES, CLASS_NAMES
from vae import ConditionalVAE1D
from data_utils import load_beats
import metrics as _metrics
from tstr import run_tstr

_MODEL = None  # cache


def is_ready():
    """True si les poids entraînés existent (ai/vae.pt)."""
    return WEIGHTS_PATH.exists()


def load_model(device="cpu"):
    """Charge (et met en cache) le VAE entraîné. Erreur claire si pas entraîné."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    if not is_ready():
        raise FileNotFoundError(
            f"Modèle non entraîné ({WEIGHTS_PATH.name} absent). "
            f"Lance d'abord :  python ai/train.py"
        )
    ckpt = torch.load(WEIGHTS_PATH, map_location=device)
    model = ConditionalVAE1D(
        beat_len=ckpt.get("beat_len", BEAT_LEN),
        num_classes=ckpt.get("num_classes", NUM_CLASSES),
        latent_dim=ckpt["latent_dim"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    _MODEL = model
    return model


@torch.no_grad()
def generate(classe, n, device="cpu", seed=None):
    """
    Génère n battements de la classe demandée. Renvoie (n, 256) float32.
    On tire z ~ N(0,1) dans l'espace latent, puis on décode conditionné par la classe.
    """
    assert classe in CLASS_NAMES, f"classe inconnue : {classe}"
    model = load_model(device)
    if seed is not None:
        torch.manual_seed(seed)
    z = torch.randn(n, model.latent_dim, device=device)
    y = torch.full((n,), int(classe), dtype=torch.long, device=device)
    out = model.decode(z, y).squeeze(1)   # (n, 256)
    return out.cpu().numpy().astype(np.float32)


def metrics_vs_real(real_beats, classe=1, n=None):
    """
    Compare des battements générés d'une classe aux vrais de la même classe.
    (Par défaut la classe rare, c'est elle qui nous intéresse.)
    real_beats : (N,256) des VRAIS battements de cette classe.
    """
    n = n or len(real_beats)
    gen = generate(classe, n)
    return _metrics.all_metrics(real_beats, gen)


def tstr_report(rare_budget=None):
    """Lance le protocole TSTR sur les données réelles chargées.
    rare_budget=N simule la pénurie clinique (N battements rares réels max)."""
    beats, labels = load_beats()
    return run_tstr(beats, labels, generate_fn=generate, rare_budget=rare_budget)


# --------- smoke test : python ai/api.py ---------
def _smoke():
    print("=== SMOKE TEST pôle IA ===")
    if not is_ready():
        print("! vae.pt absent -> lance `python ai/train.py` d'abord.")
        return
    g = generate(1, 8, seed=0)
    print(f"generate(classe=1, n=8) -> shape {g.shape}, dtype {g.dtype}")

    beats, labels = load_beats()
    rare_real = beats[labels == 1]
    print("\nMétriques (classe rare, généré vs réel) :")
    for k, v in metrics_vs_real(rare_real, classe=1).items():
        print(f"  - {k}: {v}")

    print("\nTSTR (F1 de la classe rare) :")
    rep = tstr_report()
    ctx = rep.pop("_contexte")
    for k, v in rep.items():
        print(f"  - {k}: {v}")
    print(f"  (contexte : {ctx})")
    print("\nAttendu : condition C (réel+synthétique) >= condition A (réel seul).")


if __name__ == "__main__":
    _smoke()
