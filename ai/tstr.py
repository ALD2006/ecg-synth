"""
Protocole TSTR (Train on Synthetic, Test on Real).

Question du projet : les battements générés sont-ils UTILES, pas juste "jolis" ?
On mesure le F1 de la CLASSE RARE d'un classifieur testé TOUJOURS sur du réel,
mais entraîné dans 3 conditions :

  A. "Réel seul"            -> référence (souffre du déséquilibre).
  B. "Synthétique seul"     -> vrai TSTR : si ça marche, le VAE a capté la forme.
  C. "Réel + synthétique"   -> augmentation : on rééquilibre la classe rare avec
                               des battements générés. OBJECTIF = meilleur F1 rare
                               que la condition A.

generate_fn(classe, n) -> (n, 256) : fournie par api.py (le VAE entraîné).

Choix du classifieur : régression logistique (linéaire) plutôt qu'un RandomForest.
Un RF en ensemble est très robuste au déséquilibre et masque la pénurie de cas rares
(il tient un bon F1 même avec 20 rares) -> il ne laisse pas voir l'apport de la
génération. Un classifieur LINÉAIRE est sensible au manque de données, ce qui reflète
le régime "peu de cas rares annotés" visé par le projet : c'est là que l'augmentation
par battements générés montre sa valeur.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

from config import SEED


def _clf():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def _f1_rare(X_train, y_train, X_test, y_test):
    clf = _clf()
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    return float(f1_score(y_test, pred, pos_label=1, zero_division=0))


def run_tstr(beats, labels, generate_fn, test_size=0.3, seed=SEED, rare_budget=None):
    """
    Protocole TSTR. F1 de la classe rare, test TOUJOURS sur du réel.

    rare_budget : si fourni, on ne garde que ce nombre de battements rares RÉELS
    à l'entraînement, pour SIMULER LA PÉNURIE CLINIQUE (peu de cas rares annotés).
    C'est le scénario qui révèle l'intérêt de la génération. None = tout le réel.
    """
    Xtr, Xte, ytr, yte = train_test_split(
        beats, labels, test_size=test_size, stratify=labels, random_state=seed
    )

    # --- éventuelle pénurie : on bride le nombre de rares réels à l'entraînement ---
    if rare_budget is not None:
        rng = np.random.default_rng(seed)
        idx_norm = np.where(ytr == 0)[0]
        idx_rare = np.where(ytr == 1)[0]
        keep_rare = rng.choice(idx_rare, size=min(rare_budget, len(idx_rare)), replace=False)
        keep = np.concatenate([idx_norm, keep_rare])
        Xtr, ytr = Xtr[keep], ytr[keep]

    n_norm = int((ytr == 0).sum())
    n_rare = int((ytr == 1).sum())

    # --- A. Réel seul (souffre de la pénurie) ---
    f1_real = _f1_rare(Xtr, ytr, Xte, yte)

    # --- B. Synthétique seul (TSTR pur) ---
    Xs0 = generate_fn(0, n_norm)
    Xs1 = generate_fn(1, n_norm)                 # on génère autant de rares qu'on veut
    Xsyn = np.vstack([Xs0, Xs1])
    ysyn = np.concatenate([np.zeros(len(Xs0)), np.ones(len(Xs1))]).astype(int)
    f1_syn = _f1_rare(Xsyn, ysyn, Xte, yte)

    # --- C. Réel + synthétique : on rééquilibre la classe rare ---
    n_missing = max(0, n_norm - n_rare)
    Xextra = generate_fn(1, n_missing) if n_missing > 0 else np.empty((0, beats.shape[1]))
    Xaug = np.vstack([Xtr, Xextra])
    yaug = np.concatenate([ytr, np.ones(len(Xextra))]).astype(int)
    f1_aug = _f1_rare(Xaug, yaug, Xte, yte)

    return {
        "F1 rare — A. Réel seul": round(f1_real, 3),
        "F1 rare — B. Synthétique seul (TSTR)": round(f1_syn, 3),
        "F1 rare — C. Réel + synthétique (augmenté)": round(f1_aug, 3),
        "_contexte": {
            "train_normal": n_norm, "train_rare": n_rare,
            "rares_generes_pour_equilibrer": int(n_missing),
            "test_total": int(len(yte)),
            "rare_budget": rare_budget,
        },
    }
