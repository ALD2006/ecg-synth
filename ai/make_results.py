"""
Produit les résultats + figures du pôle IA (pour le rapport et la démo).
Suppose que ai/vae.pt existe (sinon : python ai/train.py).
Sorties -> dossier results/ :
    - beats_real_vs_gen.png   : vrais battements rares vs générés
    - tstr.png                : F1 classe rare selon la pénurie (A vs C)
    - metrics.txt             : métriques + table TSTR en texte
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_utils import load_beats
import metrics as M
from api import generate, tstr_report

RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(exist_ok=True)

beats, labels = load_beats()
rare_real = beats[labels == 1]
rare_gen = generate(1, 200, seed=0)

# --- Figure 1 : vrais vs générés (classe rare) ---
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for b in rare_real[:40]:
    axes[0].plot(b, color="#15385c", alpha=0.25)
axes[0].set_title("Vrais battements rares (MIT-BIH)")
for b in rare_gen[:40]:
    axes[1].plot(b, color="#0e7a64", alpha=0.25)
axes[1].set_title("Battements rares générés (VAE)")
for ax in axes:
    ax.set_xlabel("temps (points, R centré ~128)")
axes[0].set_ylabel("amplitude normalisée")
fig.tight_layout()
fig.savefig(RESULTS / "beats_real_vs_gen.png", dpi=130)
plt.close(fig)

# --- Métriques ---
met = M.all_metrics(rare_real, rare_gen)

# --- TSTR selon la pénurie ---
budgets = [10, 20, 50, 100, None]
rows = []
for b in budgets:
    r = tstr_report(rare_budget=b)
    r.pop("_contexte")
    A = r["F1 rare — A. Réel seul"]
    C = r["F1 rare — C. Réel + synthétique (augmenté)"]
    Bq = r["F1 rare — B. Synthétique seul (TSTR)"]
    rows.append((b, A, Bq, C))

# --- Figure 2 : TSTR A vs C selon la pénurie ---
labs = [str(b) if b is not None else "tout" for b, *_ in rows]
A_vals = [a for _, a, _, _ in rows]
C_vals = [c for _, _, _, c in rows]
x = np.arange(len(labs)); w = 0.38
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(x - w/2, A_vals, w, label="A. Réel seul", color="#b06a00")
ax.bar(x + w/2, C_vals, w, label="C. Réel + généré", color="#0e7a64")
ax.set_xticks(x); ax.set_xticklabels(labs)
ax.set_xlabel("Nombre de battements rares RÉELS à l'entraînement")
ax.set_ylabel("F1 de la classe rare (test réel)")
ax.set_title("Apport des battements générés quand les rares sont peu nombreux")
ax.set_ylim(0.6, 1.0); ax.legend()
for i, (a, c) in enumerate(zip(A_vals, C_vals)):
    ax.text(i + w/2, c + 0.005, f"+{c-a:.3f}", ha="center", fontsize=8, color="#0e7a64")
fig.tight_layout()
fig.savefig(RESULTS / "tstr.png", dpi=130)
plt.close(fig)

# --- Texte ---
lines = ["=== MÉTRIQUES (classe rare, généré vs réel) ==="]
for k, v in met.items():
    lines.append(f"  {k}: {v}")
lines.append("\n=== TSTR — F1 de la classe rare (test toujours sur du réel) ===")
lines.append(f"  {'rares réels':>12} | {'A réel':>7} | {'B synth':>7} | {'C augmenté':>10} | {'gain C-A':>8}")
for b, A, Bq, C in rows:
    lab = str(b) if b is not None else "tout"
    lines.append(f"  {lab:>12} | {A:>7.3f} | {Bq:>7.3f} | {C:>10.3f} | {C-A:>+8.3f}")
txt = "\n".join(lines)
(RESULTS / "metrics.txt").write_text(txt, encoding="utf-8")
print(txt)
print(f"\nFigures -> {RESULTS}")
