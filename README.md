# Projet ECG — Génération & augmentation de signaux (Projet matière TS, 2026-2027)

Approfondissement du Mini-Projet 14 : générer des battements ECG réalistes avec un
**VAE 1-D conditionnel** et prouver leur utilité via le protocole **TSTR**
(Train on Synthetic, Test on Real) sur une classe rare.

---

## ⚙️ Contrat commun (À NE PAS CHANGER sans se mettre d'accord)

C'est ce qui permet aux 3 pôles de bosser **en parallèle sans se bloquer**.

| Élément | Valeur figée |
|---|---|
| Unité d'échange | 1 battement = vecteur **numpy de longueur 256**, `float32`, centré sur le pic R |
| Fréquence de travail | `fs = 180 Hz` (après prétraitement) |
| Fichiers pivots | `data/beats_real.npy` (N×256) + `data/labels.npy` (N,) |
| Labels | `0 = normal`, `1 = rare` (arythmie) |
| Style de code | fonctions pures `numpy -> numpy`, testables seules |

Tant que ces règles tiennent, chacun avance de son côté.

## 📁 Structure

```
projet-ecg/
├── data/      # beats_real.npy, labels.npy       (produits par Pôle 2)
├── signal/    # classic.py, augment.py, preprocess.py   (Pôle 2)
├── ai/        # vae.py, train.py, api.py, vae.pt  (Pôle 1 — Amadou)
└── app/       # main.py (Streamlit)               (Pôle 3)
```

## 👥 Pôles

- **Pôle 1 — IA & évaluation** : VAE conditionnel, génération, métriques, TSTR. → `ai/`
- **Pôle 2 — Signal & données** : MIT-BIH, prétraitement, découpage battements, méthodes classiques. → `signal/`
- **Pôle 3 — Interface & livrables** : app Streamlit 7 onglets, démo vidéo, PPT, rapport. → `app/`

## 🚀 Démarrage

```bash
pip install -r requirements.txt

# Pôle IA — tout tourne sur données factices, sans attendre le Pôle 2 :
python ai/fake_data.py      # crée data/beats_real.npy + labels.npy factices
python ai/train.py          # entraîne le VAE -> ai/vae.pt
python ai/api.py            # smoke test : génère + métriques + TSTR
```

## ⚠️ À figer ensemble ce soir
`fs=180`, longueur `256`, noms des fichiers pivots, qui gère le repo. ✅
