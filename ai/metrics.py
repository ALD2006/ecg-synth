"""
Métriques pour juger les battements générés face aux vrais.

- fid(real, gen)           : "FID adapté" aux signaux 1-D. PLUS BAS = MIEUX.
                             Distance de Fréchet entre les gaussiennes (mu, cov)
                             des deux ensembles. 0 = distributions identiques.
- discriminabilite(r, g)   : précision d'un SVM qui tente de séparer réel/généré,
                             en validation croisée. ~0.5 = indistinguable (BIEN),
                             ~1.0 = le SVM voit tout de suite la différence (MAL).
- diversite(real, gen)     : détecte le "mode collapse". Compare la dispersion
                             interne des générés à celle des réels (ratio ~1 = BIEN,
                             proche de 0 = le VAE recrache toujours la même chose).

Rappel du mini-projet : un spectre fidèle n'est pas une forme fidèle -> on regarde
plusieurs angles, pas une seule note.
"""
import numpy as np
from scipy import linalg
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler


def _sqrtm(A):
    """Racine matricielle, compatible anciennes/nouvelles versions de scipy
    (l'argument `disp` a disparu en scipy 1.18). Renvoie toujours la matrice."""
    out = linalg.sqrtm(A)
    return out[0] if isinstance(out, tuple) else out


def fid(real, gen, eps=1e-6):
    """real, gen : (N,256). Distance de Fréchet. Plus bas = mieux."""
    mu_r, mu_g = real.mean(0), gen.mean(0)
    cov_r = np.cov(real, rowvar=False)
    cov_g = np.cov(gen, rowvar=False)

    diff = mu_r - mu_g
    covmean = _sqrtm(cov_r @ cov_g)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    # garde-fou numérique si sqrtm bave
    if not np.isfinite(covmean).all():
        offset = np.eye(cov_r.shape[0]) * eps
        covmean = _sqrtm((cov_r + offset) @ (cov_g + offset)).real

    return float(diff @ diff + np.trace(cov_r + cov_g - 2.0 * covmean))


def discriminabilite(real, gen, cv=5):
    """
    Précision moyenne d'un SVM réel-vs-généré (validation croisée).
    ~0.5 = indistinguable (objectif) ; vers 1.0 = facilement repéré.
    """
    X = np.vstack([real, gen])
    y = np.concatenate([np.ones(len(real)), np.zeros(len(gen))])
    X = StandardScaler().fit_transform(X)
    clf = SVC(kernel="rbf", C=1.0, gamma="scale")
    scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
    return float(scores.mean())


def _mean_pairwise_dist(a, max_n=400, seed=0):
    """Distance euclidienne moyenne entre paires (sous-échantillonne si gros)."""
    rng = np.random.default_rng(seed)
    if len(a) > max_n:
        a = a[rng.choice(len(a), max_n, replace=False)]
    d = np.linalg.norm(a[:, None, :] - a[None, :, :], axis=-1)
    iu = np.triu_indices(len(a), k=1)
    return float(d[iu].mean())


def diversite(real, gen):
    """
    Ratio dispersion(générés) / dispersion(réels).
    ~1 = diversité comparable (BIEN) ; proche de 0 = mode collapse (MAL).
    """
    disp_real = _mean_pairwise_dist(real)
    disp_gen = _mean_pairwise_dist(gen)
    ratio = disp_gen / (disp_real + 1e-8)
    return {"disp_real": disp_real, "disp_gen": disp_gen, "ratio": float(ratio)}


def all_metrics(real, gen):
    """Renvoie un dict prêt à afficher dans un tableau (app Pôle 3)."""
    return {
        "FID (bas=mieux)": round(fid(real, gen), 4),
        "Discriminabilité SVM (~0.5=mieux)": round(discriminabilite(real, gen), 3),
        "Diversité (ratio ~1=mieux)": round(diversite(real, gen)["ratio"], 3),
    }
