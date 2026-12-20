"""
Construit les fichiers pivots du projet à partir de la vraie base MIT-BIH :
    data/beats_real.npy  (N, 256) float32  — battements centrés sur R
    data/labels.npy      (N,)     int       — 0 = normal, 1 = rare

Réutilise le prétraitement du Pôle 2 (passe-haut 0,5 Hz, réjecteur 60 Hz, passe-bas 40 Hz)
puis ajoute les 4 marches manquantes : découper autour du R (via annotations),
normaliser à 256 points, labelliser, sauvegarder.

Usage :
    python -I signal/make_dataset.py --db "CHEMIN/vers/mit-bih-arrhythmia-database-1.0.0"
"""
import argparse
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import butter, iirnotch, tf2sos, sosfiltfilt, resample

# ---- contrat commun ----
BEAT_LEN = 256          # points par battement
HALF = 130              # demi-fenêtre en échantillons autour du R (avant resample)

# ---- règle de labels (symboles d'annotation MIT-BIH) ----
NORMAL = set("NLRej")                 # battements normaux -> 0
RARE = set("VEAaJSF/fQ")              # ectopies / anormaux -> 1
# tout autre symbole (+, ~, |, !, ...) = non-battement -> ignoré

# enregistrements : quelques-uns riches en normaux + d'autres riches en arythmies
RECORDS = ["100", "101", "103", "119", "200", "208", "210", "221", "223", "233"]


def build_filters(fs):
    """Chaîne de filtres (identique au pipeline du Pôle 2), en SOS zéro-phase."""
    ph = butter(5, 0.5 / (fs / 2), btype="highpass", output="sos")
    num, den = iirnotch(60, 30, fs=fs)
    notch = tf2sos(num, den)
    pb = butter(5, 40 / (fs / 2), btype="lowpass", output="sos")
    return ph, notch, pb


def preprocess(sig, filters):
    ph, notch, pb = filters
    s = sosfiltfilt(ph, sig)
    s = sosfiltfilt(notch, s)
    s = sosfiltfilt(pb, s)
    return s


def label_of(symbol):
    if symbol in NORMAL:
        return 0
    if symbol in RARE:
        return 1
    return None  # non-battement -> on saute


def extract_beats(record_path):
    """Lit un enregistrement + ses annotations -> liste de (beat256, label)."""
    rec = wfdb.rdrecord(record_path)            # signaux
    ann = wfdb.rdann(record_path, "atr")        # annotations (positions R + symboles)
    fs = rec.fs
    sig = rec.p_signal[:, 0]                     # 1re dérivation
    sig = preprocess(sig, build_filters(fs))

    out = []
    for r, sym in zip(ann.sample, ann.symbol):
        lab = label_of(sym)
        if lab is None:
            continue
        a, b = r - HALF, r + HALF
        if a < 0 or b > len(sig):                # bord -> on saute
            continue
        beat = sig[a:b]
        beat = resample(beat, BEAT_LEN)          # -> 256 points
        beat = beat - beat.mean()
        beat = beat / (np.abs(beat).max() + 1e-8)  # R ~ ±1
        out.append((beat.astype(np.float32), lab))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", required=True, help="dossier contenant 100.dat, 100.atr, ...")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data"))
    args = p.parse_args()

    db = Path(args.db)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    beats, labels = [], []
    for name in RECORDS:
        rp = str(db / name)
        try:
            pairs = extract_beats(rp)
        except Exception as e:
            print(f"[skip] {name}: {e}")
            continue
        for beat, lab in pairs:
            beats.append(beat); labels.append(lab)
        n1 = sum(l for _, l in pairs)
        print(f"[ok] {name}: {len(pairs)} battements ({len(pairs)-n1} normaux, {n1} rares)")

    beats = np.stack(beats)
    labels = np.array(labels, dtype=np.int64)
    np.save(out_dir / "beats_real.npy", beats)
    np.save(out_dir / "labels.npy", labels)
    print(f"\nTOTAL : {len(beats)} battements -> {out_dir}")
    print(f"  normaux (0) : {(labels==0).sum()}")
    print(f"  rares   (1) : {(labels==1).sum()}")


if __name__ == "__main__":
    main()
