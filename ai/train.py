"""
Entraînement du VAE conditionnel -> sauvegarde des poids dans ai/vae.pt.
Lancer :  python ai/train.py
Le démo (app) rechargera ces poids, SANS réentraîner pendant la soutenance.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from config import (LATENT_DIM, LEARNING_RATE, EPOCHS, BATCH_SIZE, BETA, SEED,
                    WEIGHTS_PATH, NUM_CLASSES, BEAT_LEN)
from vae import ConditionalVAE1D, vae_loss
from data_utils import load_beats, to_tensors


def train():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] device = {device}")

    beats, labels = load_beats()
    x, y = to_tensors(beats, labels, device)
    loader = DataLoader(TensorDataset(x, y), batch_size=BATCH_SIZE, shuffle=True)

    model = ConditionalVAE1D().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    model.train()
    for epoch in range(1, EPOCHS + 1):
        tot = rec = kld = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            x_rec, mu, logvar = model(xb, yb)
            loss, recon, kl = vae_loss(xb, x_rec, mu, logvar, beta=BETA)
            loss.backward()
            opt.step()
            tot += loss.item(); rec += recon.item(); kld += kl.item()
        n = len(loader)
        if epoch % 5 == 0 or epoch == 1:
            print(f"[train] epoch {epoch:3d}/{EPOCHS}  "
                  f"loss={tot/n:.4f}  recon={rec/n:.4f}  kl={kld/n:.4f}")

    # On sauvegarde aussi la config du modèle -> rechargement sans surprise.
    torch.save({
        "state_dict": model.state_dict(),
        "latent_dim": LATENT_DIM,
        "num_classes": NUM_CLASSES,
        "beat_len": BEAT_LEN,
    }, WEIGHTS_PATH)
    print(f"[train] poids sauvegardés -> {WEIGHTS_PATH}")


if __name__ == "__main__":
    train()
