"""
VAE 1-D conditionnel pour battements ECG (longueur 256).

Idée :
  - L'ENCODEUR compresse un battement x (+ sa classe) en une distribution
    gaussienne dans l'espace latent : (mu, logvar).
  - On tire z ~ N(mu, sigma) par le "reparameterization trick" (z = mu + sigma*eps),
    ce qui garde le tirage dérivable pour l'entraînement.
  - Le DÉCODEUR reconstruit le battement à partir de z (+ la classe).
  - Conditionnement par la classe = on injecte le one-hot de la classe à l'entrée
    de l'encodeur ET du décodeur. => on pourra ensuite GÉNÉRER une classe choisie.

Perte = MSE(reconstruction) + beta * KL(N(mu,sigma) || N(0,1)).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import BEAT_LEN, NUM_CLASSES, LATENT_DIM, BETA


def one_hot(y, num_classes=NUM_CLASSES):
    """y : (B,) entiers de classe -> (B, num_classes) float."""
    return F.one_hot(y.long(), num_classes).float()


class ConditionalVAE1D(nn.Module):
    def __init__(self, beat_len=BEAT_LEN, num_classes=NUM_CLASSES, latent_dim=LATENT_DIM):
        super().__init__()
        self.beat_len = beat_len
        self.num_classes = num_classes
        self.latent_dim = latent_dim

        # --- Encodeur : Conv1d qui divise la longueur par 2 à chaque étage ---
        # 256 -> 128 -> 64 -> 32 -> 16, canaux 1 -> 16 -> 32 -> 64 -> 128
        # La classe est injectée comme un canal constant supplémentaire (num_classes canaux).
        self.enc = nn.Sequential(
            nn.Conv1d(1 + num_classes, 16, kernel_size=4, stride=2, padding=1), nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=4, stride=2, padding=1), nn.ReLU(),
        )
        self.enc_len = beat_len // 16           # 256 / 2^4 = 16
        self.flat_dim = 128 * self.enc_len      # 128 * 16 = 2048

        self.fc_mu = nn.Linear(self.flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flat_dim, latent_dim)

        # --- Décodeur : linéaire -> reshape -> ConvTranspose1d qui double la longueur ---
        self.fc_dec = nn.Linear(latent_dim + num_classes, self.flat_dim)
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose1d(32, 16, kernel_size=4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose1d(16, 1, kernel_size=4, stride=2, padding=1),   # -> (B, 1, 256)
        )

    # ---- encodage ----
    def encode(self, x, y):
        # x : (B, 1, L) ; y : (B,) classes
        B, _, L = x.shape
        c = one_hot(y, self.num_classes)                 # (B, num_classes)
        c_map = c.unsqueeze(-1).expand(B, self.num_classes, L)  # canaux constants
        h = torch.cat([x, c_map], dim=1)                 # (B, 1+num_classes, L)
        h = self.enc(h).flatten(1)                       # (B, flat_dim)
        return self.fc_mu(h), self.fc_logvar(h)

    # ---- reparameterization trick ----
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    # ---- décodage ----
    def decode(self, z, y):
        c = one_hot(y, self.num_classes)                 # (B, num_classes)
        h = self.fc_dec(torch.cat([z, c], dim=1))        # (B, flat_dim)
        h = h.view(-1, 128, self.enc_len)                # (B, 128, 16)
        return self.dec(h)                               # (B, 1, 256)

    def forward(self, x, y):
        mu, logvar = self.encode(x, y)
        z = self.reparameterize(mu, logvar)
        x_rec = self.decode(z, y)
        return x_rec, mu, logvar


def vae_loss(x, x_rec, mu, logvar, beta=BETA):
    """
    Perte VAE = reconstruction (MSE) + beta * KL.
    KL analytique entre N(mu,sigma^2) et N(0,1).
    Renvoie (total, recon, kl) -> pratique pour logguer chaque terme.
    """
    recon = F.mse_loss(x_rec, x, reduction="mean")
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon + beta * kl, recon, kl
