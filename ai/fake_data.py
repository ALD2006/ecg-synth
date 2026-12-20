"""
Générateur de battements ECG FACTICES (longueur 256), au bon format du contrat commun.
But : permettre au pôle IA de tourner tout de suite, avant que le Pôle 2 livre
les vraies données MIT-BIH. On remplacera juste data/*.npy par les vrais ensuite.

Morphologie : somme de gaussiennes imitant P, Q, R, S, T, centrée sur R (indice 128).
- classe 0 (normal) : R haut, T franc, peu de variabilité.
- classe 1 (rare)   : QRS élargi/déformé, T aplati -> volontairement plus "pathologique".
On met un DÉSÉQUILIBRE (beaucoup de normaux, peu de rares) comme dans la vraie vie.
"""
import numpy as np

from config import BEAT_LEN, BEATS_PATH, LABELS_PATH, DATA_DIR, SEED


def _gauss(t, center, width, amp):
    return amp * np.exp(-0.5 * ((t - center) / width) ** 2)


def _one_beat(label, rng):
    """Fabrique un battement (256,) de la classe demandée, avec un peu de bruit."""
    t = np.arange(BEAT_LEN)
    r = BEAT_LEN // 2  # pic R centré

    if label == 0:  # normal
        beat = (
            _gauss(t, r - 45, 8, 0.12 + 0.02 * rng.standard_normal())   # P
            + _gauss(t, r - 12, 3, -0.18)                                # Q
            + _gauss(t, r, 4, 1.00 + 0.05 * rng.standard_normal())       # R
            + _gauss(t, r + 12, 3, -0.25)                                # S
            + _gauss(t, r + 50, 12, 0.30 + 0.04 * rng.standard_normal()) # T
        )
    else:           # rare / pathologique : QRS large, T aplati, R plus bas
        beat = (
            _gauss(t, r - 45, 10, 0.08)                                  # P faible
            + _gauss(t, r - 18, 6, -0.22)                                # Q large
            + _gauss(t, r, 8, 0.70 + 0.08 * rng.standard_normal())       # R élargi/bas
            + _gauss(t, r + 20, 7, -0.30)                                # S large décalé
            + _gauss(t, r + 55, 16, 0.12)                                # T aplati
        )

    beat += 0.02 * rng.standard_normal(BEAT_LEN)  # bruit de mesure
    return beat.astype(np.float32)


def make_fake_dataset(n_normal=900, n_rare=100, seed=SEED):
    """Renvoie (beats (N,256) float32, labels (N,) int64), mélangés."""
    rng = np.random.default_rng(seed)
    beats, labels = [], []
    for _ in range(n_normal):
        beats.append(_one_beat(0, rng)); labels.append(0)
    for _ in range(n_rare):
        beats.append(_one_beat(1, rng)); labels.append(1)
    beats = np.stack(beats)
    labels = np.array(labels, dtype=np.int64)
    perm = rng.permutation(len(labels))
    return beats[perm], labels[perm]


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    beats, labels = make_fake_dataset()
    np.save(BEATS_PATH, beats)
    np.save(LABELS_PATH, labels)
    print(f"[fake_data] {beats.shape[0]} battements factices -> {BEATS_PATH}")
    print(f"[fake_data] classes : normal={int((labels==0).sum())}, rare={int((labels==1).sum())}")


if __name__ == "__main__":
    main()
