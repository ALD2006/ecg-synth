"""
╔══════════════════════════════════════════════════════════════════════════╗
║  ECG-Synth · Studio de génération et d'augmentation de battements ECG      ║
║  Projet matière — Traitement du signal (EPT / GIT)                          ║
║                                                                             ║
║  Interface graphique du projet (Pôle 3), branchée EN DIRECT sur le pôle IA  ║
║  (ai/api.py + modèle VAE entraîné). Graphiques Plotly interactifs, jauges   ║
║  de métriques, et exploration de l'espace latent du VAE en temps réel.      ║
║                                                                             ║
║  Les briques du pôle Signal (prétraitement, génération classique,          ║
║  augmentation) sont fournies ici en version autonome (mêmes signatures,     ║
║  même contrat : battements numpy de 256 points) — remplaçables sans         ║
║  toucher au reste.                                                          ║
║                                                                             ║
║  Lancement :   streamlit run app/main.py                                    ║
╚══════════════════════════════════════════════════════════════════════════╝
"""
from __future__ import annotations

import sys
import pathlib
import io

import numpy as np
import streamlit as st
import plotly.graph_objects as go

# ─────────────────────────────────────────────────────────────────────────────
#  0.  Branchement sur le pôle IA  (contrat d'intégration — NE PAS modifier)
# ─────────────────────────────────────────────────────────────────────────────
#  api.py utilise des imports « à plat » (from config import ...).
#  Il FAUT donc ajouter ai/ au chemin et importer `from api import ...`
#  (surtout pas `from ai.api import ...`, qui planterait).
ROOT = pathlib.Path(__file__).resolve().parent.parent          # .../projet-ecg
AI_DIR = ROOT / "ai"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
if str(AI_DIR) not in sys.path:
    sys.path.insert(0, str(AI_DIR))

IA_IMPORT_ERROR = None
try:
    from api import generate, metrics_vs_real, tstr_report, is_ready, load_model  # noqa: E402
    from config import CLASS_NAMES, BEAT_LEN, FS                                   # noqa: E402
except Exception as exc:                                                           # pragma: no cover
    IA_IMPORT_ERROR = exc
    CLASS_NAMES = {0: "normal", 1: "rare"}
    BEAT_LEN, FS = 256, 180

# ─────────────────────────────────────────────────────────────────────────────
#  Palette & identité visuelle
# ─────────────────────────────────────────────────────────────────────────────
NAVY = "#15385c"; TEAL = "#0e7a64"; AMBER = "#b06a00"; CRIMSON = "#b0263a"
INK = "#1a2b3c"; PAPER = "#fbf9f6"; GRIDBG = "#fff5f4"; MUTED = "#5d6b7a"
GRID_MAJ = "#f3bdb5"; GRID_MIN = "#f9dbd6"; CARD = "#ffffff"

CLASS_COLOR = {0: TEAL, 1: CRIMSON}
CLASS_LABEL = {0: "Normal", 1: "Rare (arythmie)"}

st.set_page_config(
    page_title="ECG-Synth · Studio de génération ECG",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
#  CSS — look « haut de gamme »
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Spectral:wght@500;600;700&family=Public+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');

      html, body, [class*="css"], .stApp {{ font-family:'Public Sans',sans-serif; }}
      .stApp {{ background:
          radial-gradient(1200px 500px at 85% -10%, #eef4f1 0%, rgba(238,244,241,0) 60%),
          {PAPER}; }}
      .block-container {{ padding-top: 1.4rem; max-width: 1500px; }}

      /* En-tête */
      .hero {{
        background: linear-gradient(120deg, {NAVY} 0%, #114a52 62%, {TEAL} 140%);
        border-radius: 22px; padding: 30px 38px; color:#eaf1f8; position:relative;
        box-shadow: 0 18px 44px rgba(21,56,92,.26); overflow:hidden; margin-bottom:14px;
      }}
      .hero::after {{
        content:""; position:absolute; right:-40px; top:-60px; width:320px; height:320px;
        background: radial-gradient(circle, rgba(255,255,255,.10) 0%, rgba(255,255,255,0) 70%);
      }}
      .hero .tagline {{ color:#9fd3c4; font-size:.76rem; text-transform:uppercase;
        letter-spacing:.26em; margin-bottom:10px; font-weight:600; }}
      .hero h1 {{ font-family:'Spectral',serif; font-weight:700; font-size:2.1rem;
        margin:0 0 8px 0; color:#fff; line-height:1.12; }}
      .hero p {{ margin:0; color:#cfe0ef; font-size:1.02rem; max-width:980px; }}
      .chiprow {{ margin-top:16px; display:flex; gap:10px; flex-wrap:wrap; }}
      .chip {{ background:rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.22);
        color:#eaf1f8; border-radius:999px; padding:6px 14px; font-size:.82rem; font-weight:600;
        font-family:'IBM Plex Mono',monospace; backdrop-filter: blur(4px); }}
      .chip b {{ color:#fff; }}

      /* Sidebar */
      [data-testid="stSidebar"] {{ background: linear-gradient(180deg,{NAVY} 0%, #0f2a46 100%); }}
      [data-testid="stSidebar"] * {{ color:#dce7f2 !important; }}
      [data-testid="stSidebar"] h2 {{ font-family:'Spectral',serif; color:#fff !important; }}
      .sb-badge {{ display:inline-block; padding:5px 12px; border-radius:999px;
        font-family:'IBM Plex Mono',monospace; font-size:.74rem; font-weight:600; margin-top:6px; }}
      .sb-ok {{ background:rgba(14,122,100,.28); color:#8ff0d6 !important; border:1px solid #0e7a64; }}
      .sb-ko {{ background:rgba(176,38,58,.28); color:#ffb3bf !important; border:1px solid #b0263a; }}

      /* Onglets */
      .stTabs [role="tablist"] {{ gap:7px; border-bottom:2px solid #ece7df; }}
      .stTabs [data-testid="stTab"] {{ background:transparent; border:none; border-radius:10px 10px 0 0;
        padding:10px 17px; margin-bottom:-2px; }}
      .stTabs [data-testid="stTab"][aria-selected="true"] {{ border-bottom:3px solid {TEAL} !important; }}

      /* Cartes métriques natives */
      [data-testid="stMetric"] {{ background:{CARD}; border:1px solid #e9e3da; border-radius:14px;
        padding:16px 20px; box-shadow:0 3px 14px rgba(26,43,60,.06); }}
      [data-testid="stMetricValue"] {{ font-family:'IBM Plex Mono',monospace; color:{NAVY}; }}
      [data-testid="stMetricLabel"] {{ color:{MUTED}; font-weight:600; }}

      /* Boutons */
      .stButton > button, .stDownloadButton > button {{
        background:{TEAL}; color:#fff; border:none; border-radius:11px; padding:11px 24px;
        font-weight:600; transition:all .15s ease; box-shadow:0 4px 12px rgba(14,122,100,.22); }}
      .stButton > button:hover, .stDownloadButton > button:hover {{
        background:{NAVY}; transform:translateY(-1px); box-shadow:0 8px 20px rgba(21,56,92,.3); }}

      /* Bloc explication */
      .note {{ background:{CARD}; border:1px solid #e9e3da; border-left:4px solid {AMBER};
        border-radius:13px; padding:16px 20px; color:{INK}; line-height:1.55; font-size:.95rem;
        margin:6px 0 14px 0; box-shadow:0 3px 12px rgba(26,43,60,.05); }}
      .note b {{ color:{NAVY}; }}
      .pill {{ display:inline-block; padding:2px 10px; border-radius:999px; font-size:.78rem;
        font-weight:600; font-family:'IBM Plex Mono',monospace; }}
      h1,h2,h3,h4,h5,h6 {{ font-family:'Spectral',serif; }}
      /* Titres Streamlit (st.subheader/header/title) : forcer navy lisible */
      [data-testid="stHeading"] h1, [data-testid="stHeading"] h2,
      [data-testid="stHeading"] h3, [data-testid="stHeading"] h4,
      section[data-testid="stMain"] [data-testid="stMarkdownContainer"] > h1,
      section[data-testid="stMain"] [data-testid="stMarkdownContainer"] > h2,
      section[data-testid="stMain"] [data-testid="stMarkdownContainer"] > h3,
      section[data-testid="stMain"] [data-testid="stMarkdownContainer"] > h4 {{
        color:{NAVY} !important; -webkit-text-fill-color:{NAVY} !important; opacity:1 !important; }}
      hr {{ border:none; border-top:1px solid #e9e3da; margin:10px 0 18px 0; }}
      #MainMenu, footer {{ visibility:hidden; }}
      /* Correctif systémique : le remplissage du texte suit toujours `color`
         (Streamlit/baseweb forçaient un -webkit-text-fill-color clair sur titres & onglets). */
      .stApp *, [data-testid="stSidebar"] * {{ -webkit-text-fill-color: currentColor !important; }}
      /* Onglets : texte interne lisible (inactifs = gris foncé, actif = navy) */
      .stTabs [data-testid="stTab"], .stTabs [data-testid="stTab"] * {{
        color:#44525f !important; -webkit-text-fill-color:#44525f !important;
        opacity:1 !important; font-weight:600 !important; }}
      .stTabs [data-testid="stTab"]:hover, .stTabs [data-testid="stTab"]:hover * {{
        color:{NAVY} !important; -webkit-text-fill-color:{NAVY} !important; }}
      .stTabs [data-testid="stTab"][aria-selected="true"],
      .stTabs [data-testid="stTab"][aria-selected="true"] * {{
        color:{NAVY} !important; -webkit-text-fill-color:{NAVY} !important; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
#  Plotly — style « papier ECG »
# ─────────────────────────────────────────────────────────────────────────────
PLOT_CFG = {"displaylogo": False, "modeBarButtonsToRemove":
            ["select2d", "lasso2d", "autoScale2d"], "displayModeBar": True}


def ecg_fig(height=360, title=None):
    fig = go.Figure()
    fig.update_layout(
        height=height, title=dict(text=title or "", font=dict(size=15, color=NAVY,
                                  family="Spectral"), x=0.01, y=0.97),
        paper_bgcolor=PAPER, plot_bgcolor=GRIDBG, hovermode="x unified",
        margin=dict(l=46, r=20, t=42 if title else 14, b=36),
        font=dict(family="Public Sans", color=INK, size=12),
        legend=dict(bgcolor="rgba(255,255,255,.75)", bordercolor="#e9e3da",
                    borderwidth=1, orientation="h", yanchor="bottom", y=1.0, x=0),
    )
    axkw = dict(showgrid=True, gridcolor=GRID_MAJ, gridwidth=1, zeroline=False,
                linecolor="#e7c9c3", tickfont=dict(color=MUTED, size=10))
    fig.update_xaxes(dtick=32, minor=dict(showgrid=True, gridcolor=GRID_MIN, dtick=8),
                     title=dict(text="Échantillons", font=dict(color=MUTED, size=11)), **axkw)
    fig.update_yaxes(dtick=0.5, minor=dict(showgrid=True, gridcolor=GRID_MIN, dtick=0.1), **axkw)
    return fig


def trace_beats(fig, beats, color, name=None, width=1.2, opacity=0.5, maxn=40):
    beats = np.atleast_2d(beats)
    x = np.arange(beats.shape[1])
    for i, b in enumerate(beats[:maxn]):
        fig.add_trace(go.Scatter(
            x=x, y=b, mode="lines", line=dict(color=color, width=width),
            opacity=opacity, showlegend=False, hoverinfo="skip"))
    if name:  # trace légende fantôme
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines",
                      line=dict(color=color, width=2.4), name=name))
    return fig


def gauge(value, title, vmin, vmax, bar, ideal_text, steps):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value,
        number=dict(font=dict(size=40, color=NAVY, family="IBM Plex Mono")),
        title=dict(text=f"<b>{title}</b><br><span style='font-size:.8em;color:{MUTED}'>{ideal_text}</span>",
                   font=dict(size=15, color=NAVY, family="Spectral")),
        gauge=dict(axis=dict(range=[vmin, vmax], tickcolor=MUTED,
                             tickfont=dict(color=MUTED, size=9)),
                   bar=dict(color=bar, thickness=0.28),
                   bgcolor="#ffffff", borderwidth=1, bordercolor="#e9e3da",
                   steps=steps)))
    fig.update_layout(height=240, paper_bgcolor=CARD, margin=dict(l=24, r=24, t=58, b=10),
                      font=dict(family="Public Sans"))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
#  Accès données / modèle (cachés)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_real():
    beats = np.load(DATA_DIR / "beats_real.npy").astype(np.float32)
    labels = np.load(DATA_DIR / "labels.npy").astype(int)
    return beats, labels


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


def decode_z(z_vec, classe):
    """Décode un point latent PRÉCIS (choisi par l'utilisateur) → battement (256,)."""
    import torch
    m = get_model()
    z = torch.tensor(np.asarray(z_vec, dtype=np.float32)).reshape(1, -1)
    y = torch.tensor([int(classe)], dtype=torch.long)
    with torch.no_grad():
        return m.decode(z, y).squeeze().cpu().numpy()


def encode_mu(beat, classe):
    """Projette un vrai battement dans l'espace latent (moyenne μ)."""
    import torch
    m = get_model()
    x = torch.tensor(np.asarray(beat, dtype=np.float32)).reshape(1, 1, -1)
    y = torch.tensor([int(classe)], dtype=torch.long)
    with torch.no_grad():
        mu, _ = m.encode(x, y)
    return mu.squeeze().cpu().numpy()


@st.cache_data(show_spinner=False)
def cached_generate(classe, n, seed):
    return generate(classe, n, seed=seed)


@st.cache_data(show_spinner=True)
def cached_metrics(classe, n, seed):
    beats, labels = load_real()
    real = beats[labels == classe]
    rng = np.random.default_rng(seed)
    if len(real) > n:
        real = real[rng.choice(len(real), n, replace=False)]
    return metrics_vs_real(real, classe=classe, n=len(real))


@st.cache_data(show_spinner=True)
def cached_tstr(rare_budget):
    return tstr_report(rare_budget=rare_budget)


DATA_OK = (DATA_DIR / "beats_real.npy").exists() and (DATA_DIR / "labels.npy").exists()
IA_OK = (IA_IMPORT_ERROR is None) and is_ready() if IA_IMPORT_ERROR is None else False
LATENT_DIM = get_model().latent_dim if IA_OK else 16

# ─────────────────────────────────────────────────────────────────────────────
#  Briques « signal » autonomes (remplaçables par le pôle 2)
# ─────────────────────────────────────────────────────────────────────────────
def generate_classical(beats_class, n, order=10, seed=0):
    """Génération CLASSIQUE (modèle auto-régressif), sans réseau de neurones."""
    from scipy.signal import lfilter
    rng = np.random.default_rng(seed)
    mean_beat = beats_class.mean(0)
    resid = beats_class - mean_beat
    L = beats_class.shape[1]
    X, y = [], []
    for r in resid[: min(len(resid), 600)]:
        for t in range(order, L):
            X.append(r[t - order:t][::-1]); y.append(r[t])
    X, y = np.asarray(X), np.asarray(y)
    ar, *_ = np.linalg.lstsq(X, y, rcond=None)
    sigma = float(np.std(y - X @ ar)) + 1e-6
    out = np.zeros((n, L), dtype=np.float32)
    for i in range(n):
        e = rng.normal(0, sigma, size=L)
        synth = lfilter([1.0], np.concatenate([[1.0], -ar]), e)
        beat = mean_beat + synth.astype(np.float32)
        out[i] = beat / (np.max(np.abs(beat)) + 1e-8) * np.max(np.abs(mean_beat))
    return out


def corrupt_signal(beat, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(len(beat)) / FS
    return (beat + 0.6 * np.sin(2 * np.pi * 0.33 * t)
            + 0.25 * np.sin(2 * np.pi * 60 * t) + rng.normal(0, 0.08, len(beat)))


def preprocess(sig):
    from scipy.signal import butter, sosfiltfilt, iirnotch, tf2sos
    sos_hp = butter(2, 0.5, btype="highpass", fs=FS, output="sos")
    b_n, a_n = iirnotch(60, 30, fs=FS); sos_n = tf2sos(b_n, a_n)
    sos_lp = butter(4, 40, btype="lowpass", fs=FS, output="sos")
    return sosfiltfilt(sos_lp, sosfiltfilt(sos_n, sosfiltfilt(sos_hp, sig)))


def augment(beat, kind, amount, seed=0):
    rng = np.random.default_rng(seed); L = len(beat)
    if kind == "Bruit gaussien":
        return beat + rng.normal(0, amount, L)
    if kind == "Mise à l'échelle d'amplitude":
        return beat * (1.0 + amount)
    if kind == "Errance de ligne de base":
        t = np.arange(L) / FS
        return beat + amount * np.sin(2 * np.pi * 0.3 * t + rng.random() * 6.28)
    if kind == "Décalage temporel":
        return np.roll(beat, int(amount * L))
    if kind == "Déformation temporelle":
        from scipy.signal import resample
        nl = max(8, int(L * (1.0 + amount))); w = resample(beat, nl)
        if nl >= L:
            return w[:L]
        out = np.zeros(L); out[:nl] = w; return out
    return beat


# ═════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🫀 ECG-Synth")
    st.markdown("**Studio de génération & d'augmentation de battements ECG**")
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("**Projet matière — Traitement du signal**")
    st.caption("EPT · Génie Informatique & Télécommunications")
    st.caption("Encadrant : Pr N. F. Ngom · 2026–2027")
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        '<span class="sb-badge sb-ok">● modèle IA chargé</span>' if IA_OK
        else '<span class="sb-badge sb-ko">● modèle IA indisponible</span>',
        unsafe_allow_html=True)
    if DATA_OK:
        _b, _l = load_real()
        st.markdown(
            f'<br><span class="sb-badge sb-ok">● {len(_b):,} battements réels</span>'.replace(",", " "),
            unsafe_allow_html=True)
        st.markdown(
            f'<br><span class="sb-badge sb-ok">● espace latent · {LATENT_DIM}D</span>',
            unsafe_allow_html=True)
    st.markdown("<hr>", unsafe_allow_html=True)
    st.caption("Pôle IA (VAE) : Amadou L. Diagne\n\nPôle Signal · Pôle Interface & livrables")

# ═════════════════════════════════════════════════════════════════════════════
#  EN-TÊTE
# ═════════════════════════════════════════════════════════════════════════════
chips = ""
if DATA_OK:
    beats0, labels0 = load_real()
    nr = int((labels0 == 1).sum())
    chips = (f'<div class="chiprow">'
             f'<span class="chip"><b>{len(beats0):,}</b> battements</span>'
             f'<span class="chip"><b>{100*nr/len(labels0):.0f}%</b> cas rares</span>'
             f'<span class="chip">VAE conditionnel · <b>{LATENT_DIM}D</b></span>'
             f'<span class="chip">base <b>MIT-BIH</b></span></div>').replace(",", " ")
st.markdown(
    f"""
    <div class="hero">
      <div class="tagline">Traitement du signal · Génération de données physiologiques</div>
      <h1>Générer des battements ECG d'arythmies rares</h1>
      <p>Un VAE conditionnel entraîné sur la base MIT-BIH produit des battements synthétiques
      pour compenser la rareté des cas pathologiques annotés — et on vérifie qu'ils sont
      réellement <i>utiles</i> (protocole TSTR), pas seulement jolis.</p>
      {chips}
    </div>
    """,
    unsafe_allow_html=True,
)

if IA_IMPORT_ERROR is not None:
    st.error(f"⚠️ Le pôle IA n'a pas pu être importé : `{IA_IMPORT_ERROR}`. "
             "Vérifie `ai/vae.pt` et les dépendances (`pip install torch numpy scipy scikit-learn`).")
elif not IA_OK:
    st.warning("Le modèle `ai/vae.pt` est introuvable. Lance `python ai/train.py`. "
               "Les onglets Signal restent utilisables.")

tabs = st.tabs([
    "① Vue d'ensemble", "② Prétraitement", "③ Génération classique",
    "④ Génération IA (VAE)", "⑤ Augmentation", "⑥ Métriques & TSTR", "⑦ Export & À propos",
])

# ─────────────────────────────────────────────────────────────────────────────
#  ① VUE D'ENSEMBLE
# ─────────────────────────────────────────────────────────────────────────────
with tabs[0]:
    st.subheader("Le jeu de données et le problème")
    if not DATA_OK:
        st.error("Données introuvables (`data/beats_real.npy`). Lance `python signal/make_dataset.py`.")
    else:
        beats, labels = load_real()
        n_norm = int((labels == 0).sum()); n_rare = int((labels == 1).sum())
        pct = 100 * n_rare / len(labels)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Battements au total", f"{len(beats):,}".replace(",", " "))
        c2.metric("Battements normaux", f"{n_norm:,}".replace(",", " "))
        c3.metric("Battements rares", f"{n_rare:,}".replace(",", " "))
        c4.metric("Part de cas rares", f"{pct:.1f} %")
        st.markdown(
            f"""<div class="note">Le cœur du problème : seulement <b>{pct:.1f} %</b> des
            battements sont des arythmies. Un classifieur entraîné sur ce déséquilibre apprend
            très bien le « normal » et <b>rate les cas rares</b>, pourtant les plus importants.
            Notre réponse : <b>générer</b> des battements rares crédibles pour rééquilibrer.</div>""",
            unsafe_allow_html=True)
        colA, colB = st.columns([1, 1.25])
        with colA:
            f = go.Figure()
            f.add_trace(go.Bar(x=["Normaux", "Rares"], y=[n_norm, n_rare],
                        marker_color=[TEAL, CRIMSON], text=[f"{n_norm:,}".replace(",", " "),
                        f"{n_rare:,}".replace(",", " ")], textposition="outside",
                        textfont=dict(color=NAVY, size=14)))
            f.update_layout(height=360, paper_bgcolor=PAPER, plot_bgcolor=PAPER,
                            title=dict(text="Composition du jeu de données",
                                       font=dict(color=NAVY, family="Spectral", size=15)),
                            margin=dict(l=40, r=20, t=46, b=30),
                            font=dict(family="Public Sans", color=INK))
            f.update_yaxes(gridcolor="#ece7df", zeroline=False)
            st.plotly_chart(f, width="stretch", config=PLOT_CFG)
        with colB:
            rng = np.random.default_rng(0)
            fig = ecg_fig(360, "6 battements normaux réels")
            trace_beats(fig, beats[labels == 0][rng.choice(n_norm, 6, replace=False)],
                        TEAL, opacity=0.8, width=1.4)
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
        st.markdown(
            """<div class="note">Ces graphiques sont <b>interactifs</b> : survole pour lire les
            valeurs, zoome à la souris, double-clic pour réinitialiser. Parcours les onglets :
            ② filtrage · ③ génération classique · ④ génération IA · ⑤ augmentation ·
            ⑥ métriques & preuve d'utilité · ⑦ export.</div>""",
            unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  ② PRÉTRAITEMENT
# ─────────────────────────────────────────────────────────────────────────────
with tabs[1]:
    st.subheader("Du signal brut au battement propre")
    st.markdown(
        """<div class="note">Un ECG réel est pollué par trois bruits : l'<b>errance de ligne de
        base</b> (respiration, &lt;1 Hz), le <b>parasite secteur</b> (60 Hz) et le <b>bruit haute
        fréquence</b>. Le pôle Signal applique une chaîne à phase nulle :
        passe-haut 0,5 Hz → coupe-bande 60 Hz → passe-bas 40 Hz.</div>""",
        unsafe_allow_html=True)
    if DATA_OK:
        beats, labels = load_real()
        idx = st.slider("Battement réel à dégrader puis nettoyer", 0, len(beats) - 1, 1000, key="pp")
        clean = beats[idx]; noisy = corrupt_signal(clean, seed=idx)
        try:
            restored = preprocess(noisy)
            x = np.arange(len(clean))
            f1 = ecg_fig(300, "Signal brut bruité")
            f1.add_trace(go.Scatter(x=x, y=noisy, mode="lines",
                         line=dict(color=MUTED, width=1), name="brut"))
            st.plotly_chart(f1, width="stretch", config=PLOT_CFG)
            f2 = ecg_fig(300, "Après filtrage (vs battement d'origine)")
            f2.add_trace(go.Scatter(x=x, y=clean, mode="lines",
                         line=dict(color="#9fb0c0", width=3), name="origine"))
            f2.add_trace(go.Scatter(x=x, y=restored, mode="lines",
                         line=dict(color=TEAL, width=1.6), name="filtré"))
            st.plotly_chart(f2, width="stretch", config=PLOT_CFG)
            st.caption("Le filtrage retire la dérive lente, le 60 Hz et le grain HF, "
                       "tout en préservant la morphologie PQRST.")
        except Exception as exc:
            st.error(f"Filtrage indisponible : {exc}")
    else:
        st.info("Données requises.")

# ─────────────────────────────────────────────────────────────────────────────
#  ③ GÉNÉRATION CLASSIQUE
# ─────────────────────────────────────────────────────────────────────────────
with tabs[2]:
    st.subheader("Ligne de base : génération paramétrique (modèle AR)")
    st.markdown(
        """<div class="note">Avant l'IA, une méthode <b>classique</b> : un modèle
        <b>auto-régressif</b> ajusté sur les battements réels d'une classe — morphologie moyenne
        + variation réaliste, <b>sans réseau de neurones</b>. C'est la référence pour le VAE.</div>""",
        unsafe_allow_html=True)
    if DATA_OK:
        beats, labels = load_real()
        c1, c2, c3 = st.columns(3)
        classe = c1.selectbox("Classe", [0, 1], format_func=lambda k: CLASS_LABEL[k], key="clc")
        n = c2.slider("Nombre à générer", 4, 40, 12, key="cln")
        order = c3.slider("Ordre du modèle AR", 4, 20, 10, key="clo")
        if st.button("Générer (méthode classique)", key="clg"):
            real_c = beats[labels == classe]
            with st.spinner("Ajustement AR et synthèse…"):
                synth = generate_classical(real_c, n, order=order)
            a, b = st.columns(2)
            fr = ecg_fig(340, f"Réels — {CLASS_LABEL[classe]}")
            trace_beats(fr, real_c[:n], CLASS_COLOR[classe], opacity=0.45)
            fr.add_trace(go.Scatter(x=np.arange(256), y=real_c[:n].mean(0), mode="lines",
                         line=dict(color=NAVY, width=2.6), name="moyenne"))
            a.plotly_chart(fr, width="stretch", config=PLOT_CFG)
            fg = ecg_fig(340, "Générés (AR classique)")
            trace_beats(fg, synth, AMBER, opacity=0.45)
            fg.add_trace(go.Scatter(x=np.arange(256), y=synth.mean(0), mode="lines",
                         line=dict(color=NAVY, width=2.6), name="moyenne"))
            b.plotly_chart(fg, width="stretch", config=PLOT_CFG)
            st.caption("La méthode classique reproduit l'allure moyenne mais peine à capturer "
                       "la diversité fine des morphologies.")
    else:
        st.info("Données requises.")

# ─────────────────────────────────────────────────────────────────────────────
#  ④ GÉNÉRATION IA (VAE)
# ─────────────────────────────────────────────────────────────────────────────
with tabs[3]:
    st.subheader("Génération par IA — VAE conditionnel")
    if not IA_OK:
        st.warning("Modèle IA indisponible — voir le message en haut de page.")
    else:
        sub = st.tabs(["🎛️ Générer", "🧭 Explorer l'espace latent", "🔀 Interpoler"])

        # ---- 1) Générer ----
        with sub[0]:
            st.markdown(
                """<div class="note">On tire un point au hasard dans l'<b>espace latent</b>
                (z ~ 𝒩(0,1)) et on le <b>décode</b> en imposant la classe. On produit ainsi
                autant de battements <b>rares</b> qu'on veut — c'est ce qui compense la pénurie.</div>""",
                unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            classe = c1.selectbox("Classe", [0, 1], format_func=lambda k: CLASS_LABEL[k],
                                  index=1, key="iac")
            n = c2.slider("Nombre de battements", 4, 60, 16, key="ian")
            seed = c3.number_input("Graine", 0, 9999, 0, key="ias")
            overlay = st.checkbox("Superposer la moyenne des battements réels", value=True, key="iao")
            if st.button("⚡ Générer avec le VAE", key="iag"):
                with st.spinner("Décodage de l'espace latent…"):
                    gen = cached_generate(int(classe), int(n), int(seed))
                fig = ecg_fig(420, f"{n} battements générés — {CLASS_LABEL[classe]}")
                trace_beats(fig, gen, CLASS_COLOR[classe], opacity=0.4)
                fig.add_trace(go.Scatter(x=np.arange(256), y=gen.mean(0), mode="lines",
                              line=dict(color=NAVY, width=2.8), name="moyenne générée"))
                if overlay and DATA_OK:
                    beats, labels = load_real()
                    fig.add_trace(go.Scatter(x=np.arange(256),
                                  y=beats[labels == int(classe)].mean(0), mode="lines",
                                  line=dict(color="#000", width=2, dash="dash"),
                                  name="moyenne réelle"))
                st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
                st.session_state["last_gen"] = (int(classe), gen)
                st.success(f"{n} battements générés — forme (n, {gen.shape[1]}), "
                           f"type {gen.dtype}. Export dans l'onglet ⑦.")

        # ---- 2) Explorer l'espace latent ----
        with sub[1]:
            st.markdown(
                """<div class="note"><b>C'est ici qu'on voit le modèle « penser ».</b> Chaque
                curseur bouge <i>une dimension</i> de l'espace latent, et le battement est
                <b>décodé en direct</b>. On manipule donc la représentation interne du VAE
                à la main. Mets tout à zéro = le battement « moyen » de la classe.</div>""",
                unsafe_allow_html=True)
            classe = st.selectbox("Classe décodée", [0, 1],
                                  format_func=lambda k: CLASS_LABEL[k], index=1, key="lac")
            n_sliders = min(8, LATENT_DIM)
            st.caption(f"Les {n_sliders} premières dimensions latentes (les autres restent à 0).")
            cols = st.columns(4)
            zvals = np.zeros(LATENT_DIM, dtype=np.float32)
            for i in range(n_sliders):
                zvals[i] = cols[i % 4].slider(f"z{i+1}", -3.0, 3.0, 0.0, 0.1, key=f"z{i}")
            beat = decode_z(zvals, classe)
            fig = ecg_fig(380, "Battement décodé en direct")
            fig.add_trace(go.Scatter(x=np.arange(len(beat)), y=beat, mode="lines",
                          line=dict(color=CLASS_COLOR[classe], width=2.4), name="décodé",
                          fill="tozeroy", fillcolor="rgba(14,122,100,.06)"))
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG)

        # ---- 3) Interpoler ----
        with sub[2]:
            st.markdown(
                """<div class="note">On projette <b>deux vrais battements</b> dans l'espace
                latent, puis on se déplace en ligne droite de l'un à l'autre. Si la transition
                est <b>lisse et crédible</b>, c'est que le VAE a bien organisé son espace —
                il n'a pas juste mémorisé des exemples.</div>""",
                unsafe_allow_html=True)
            if DATA_OK:
                beats, labels = load_real()
                classe = st.selectbox("Classe", [0, 1], format_func=lambda k: CLASS_LABEL[k],
                                      index=1, key="itc")
                pool = np.where(labels == classe)[0]
                c1, c2 = st.columns(2)
                iA = c1.slider("Battement A", 0, len(pool) - 1, 0, key="ita")
                iB = c2.slider("Battement B", 0, len(pool) - 1, min(50, len(pool) - 1), key="itb")
                alpha = st.slider("Position A → B", 0.0, 1.0, 0.5, 0.05, key="italpha")
                zA = encode_mu(beats[pool[iA]], classe)
                zB = encode_mu(beats[pool[iB]], classe)
                beat = decode_z((1 - alpha) * zA + alpha * zB, classe)
                fig = ecg_fig(380, f"Interpolation latente ({int((1-alpha)*100)}% A / {int(alpha*100)}% B)")
                fig.add_trace(go.Scatter(x=np.arange(256), y=beats[pool[iA]], mode="lines",
                              line=dict(color="#9fb0c0", width=1.5, dash="dot"), name="A réel"))
                fig.add_trace(go.Scatter(x=np.arange(256), y=beats[pool[iB]], mode="lines",
                              line=dict(color="#c9b79f", width=1.5, dash="dot"), name="B réel"))
                fig.add_trace(go.Scatter(x=np.arange(256), y=beat, mode="lines",
                              line=dict(color=CLASS_COLOR[classe], width=2.8), name="interpolé"))
                st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
            else:
                st.info("Données requises.")

# ─────────────────────────────────────────────────────────────────────────────
#  ⑤ AUGMENTATION
# ─────────────────────────────────────────────────────────────────────────────
with tabs[4]:
    st.subheader("Augmentation de données")
    st.markdown(
        """<div class="note">L'<b>augmentation</b> part d'un battement <b>réel</b> et crée des
        variantes plausibles par transformations contrôlées. Complémentaire de la génération :
        on reste ancré sur de vraies données.</div>""",
        unsafe_allow_html=True)
    if DATA_OK:
        beats, labels = load_real()
        c1, c2 = st.columns(2)
        idx = c1.slider("Battement réel de départ", 0, len(beats) - 1, 1234, key="augi")
        kind = c2.selectbox("Transformation", ["Bruit gaussien", "Mise à l'échelle d'amplitude",
                            "Errance de ligne de base", "Décalage temporel",
                            "Déformation temporelle"], key="augk")
        defaults = {"Bruit gaussien": 0.05, "Mise à l'échelle d'amplitude": 0.2,
                    "Errance de ligne de base": 0.3, "Décalage temporel": 0.1,
                    "Déformation temporelle": 0.15}
        amount = st.slider("Intensité", 0.0, 0.6, defaults[kind], 0.01, key="auga")
        base = beats[idx]
        fig = ecg_fig(400, f"Battement #{idx} — original vs augmenté ({kind})")
        fig.add_trace(go.Scatter(x=np.arange(256), y=base, mode="lines",
                      line=dict(color="#9fb0c0", width=3), name="original"))
        for sidx in range(3):
            fig.add_trace(go.Scatter(x=np.arange(256), y=augment(base, kind, amount, seed=sidx),
                          mode="lines", line=dict(color=TEAL, width=1.3), opacity=0.7,
                          showlegend=(sidx == 0), name="variantes augmentées"))
        st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
    else:
        st.info("Données requises.")

# ─────────────────────────────────────────────────────────────────────────────
#  ⑥ MÉTRIQUES & TSTR
# ─────────────────────────────────────────────────────────────────────────────
with tabs[5]:
    st.subheader("Les battements générés sont-ils fidèles… et utiles ?")
    st.markdown("#### A · Fidélité (généré vs réel, classe rare)")
    st.markdown(
        """<div class="note">Trois angles. <b>FID</b> : distance entre distributions (bas = mieux).
        <b>Discriminabilité</b> : un SVM distingue-t-il vrai/généré ? (~0,5 = indistinguable).
        <b>Diversité</b> : le générateur varie-t-il ? (ratio ~1 = mieux).</div>""",
        unsafe_allow_html=True)
    if IA_OK and DATA_OK:
        n_cmp = st.select_slider("Taille de l'échantillon comparé", [100, 200, 300, 400],
                                 value=300, key="mn")
        if st.button("Calculer les métriques de fidélité", key="mg"):
            with st.spinner("Génération + calcul des 3 métriques…"):
                m = cached_metrics(1, int(n_cmp), 0)
            vals = list(m.values())
            g1, g2, g3 = st.columns(3)
            g1.plotly_chart(gauge(vals[0], "FID", 0, 20, TEAL, "bas = mieux",
                [dict(range=[0, 8], color="#e3f3ee"), dict(range=[8, 14], color="#fdf0da"),
                 dict(range=[14, 20], color="#f8e0e3")]), width="stretch", config={"displayModeBar": False})
            g2.plotly_chart(gauge(vals[1], "Discriminabilité SVM", 0.5, 1.0, CRIMSON, "~0,5 = idéal",
                [dict(range=[0.5, 0.65], color="#e3f3ee"), dict(range=[0.65, 0.85], color="#fdf0da"),
                 dict(range=[0.85, 1.0], color="#f8e0e3")]), width="stretch", config={"displayModeBar": False})
            g3.plotly_chart(gauge(vals[2], "Diversité", 0, 1.2, AMBER, "~1 = mieux",
                [dict(range=[0, 0.4], color="#f8e0e3"), dict(range=[0.4, 0.8], color="#fdf0da"),
                 dict(range=[0.8, 1.2], color="#e3f3ee")]), width="stretch", config={"displayModeBar": False})
            st.caption("Lecture honnête : FID bas (très bon) mais discriminabilité élevée — "
                       "les battements générés sont un peu trop lisses. Assumé dans le rapport.")
    else:
        st.info("Modèle IA et données requis.")

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("#### B · Utilité réelle (protocole TSTR)")
    st.markdown(
        """<div class="note">La vraie question : générer <b>aide-t-il à mieux détecter</b> les cas
        rares ? On mesure le <b>F1 de la classe rare</b>, <b>toujours testé sur du réel</b>, dans
        3 conditions : <span class="pill" style="background:#e7eef5;color:#15385c">A réel seul</span>
        <span class="pill" style="background:#fde7c7;color:#8a5200">B synthétique seul</span>
        <span class="pill" style="background:#e3f3ee;color:#0e7a64">C réel + généré</span>.
        Le <b>budget de rares</b> simule la pénurie clinique.</div>""",
        unsafe_allow_html=True)
    if IA_OK and DATA_OK:
        lab = st.select_slider("Budget de battements rares réels à l'entraînement",
                               ["10", "20", "50", "100", "tout le réel"], value="20", key="tb")
        budget = None if lab == "tout le réel" else int(lab)
        if st.button("Lancer le protocole TSTR", key="tg"):
            with st.spinner("Entraînement des classifieurs dans les 3 conditions…"):
                rep = cached_tstr(budget)
            ctx = rep.get("_contexte", {})
            A = rep["F1 rare — A. Réel seul"]
            B = rep["F1 rare — B. Synthétique seul (TSTR)"]
            Cc = rep["F1 rare — C. Réel + synthétique (augmenté)"]
            gain = Cc - A
            f = go.Figure()
            f.add_trace(go.Bar(x=["A · Réel seul", "B · Synthétique seul", "C · Réel + généré"],
                        y=[A, B, Cc], marker_color=[NAVY, AMBER, TEAL],
                        text=[f"{A:.3f}", f"{B:.3f}", f"{Cc:.3f}"], textposition="outside",
                        textfont=dict(color=NAVY, size=14)))
            f.update_layout(height=380, paper_bgcolor=PAPER, plot_bgcolor=PAPER,
                            title=dict(text=f"TSTR — gain C − A = {gain:+.3f}",
                                       font=dict(color=NAVY, family="Spectral", size=16)),
                            margin=dict(l=46, r=20, t=50, b=30),
                            font=dict(family="Public Sans", color=INK), yaxis_range=[0, 1])
            f.update_yaxes(title="F1 de la classe rare", gridcolor="#ece7df", zeroline=False)
            st.plotly_chart(f, width="stretch", config=PLOT_CFG)
            cc = st.columns(3)
            cc[0].metric("Rares réels utilisés", ctx.get("train_rare", "—"))
            cc[1].metric("Rares générés ajoutés", ctx.get("rares_generes_pour_equilibrer", "—"))
            cc[2].metric("Gain de F1 (C − A)", f"{gain:+.3f}")
            if gain > 0:
                st.success("La génération a **amélioré** la détection des cas rares. 🎯")
            else:
                st.info("À ce budget, le réel suffit déjà : le gain s'estompe quand les rares "
                        "sont abondants. C'est le message honnête du projet.")
        tstr_png = RESULTS_DIR / "tstr.png"
        if tstr_png.exists():
            st.markdown("**Synthèse pré-calculée — l'effet de la rareté**")
            st.image(str(tstr_png), caption="Moins de cas rares réels → plus la génération "
                     "apporte (gain max à 10 rares, nul avec tout le réel).")
    else:
        st.info("Modèle IA et données requis.")

# ─────────────────────────────────────────────────────────────────────────────
#  ⑦ EXPORT & À PROPOS
# ─────────────────────────────────────────────────────────────────────────────
with tabs[6]:
    st.subheader("Export des résultats")
    if "last_gen" in st.session_state:
        classe, gen = st.session_state["last_gen"]
        st.write(f"Dernier lot : **{len(gen)} battements** de classe **{CLASS_LABEL[classe]}** "
                 f"(forme {gen.shape}).")
        c1, c2 = st.columns(2)
        buf = io.BytesIO(); np.save(buf, gen)
        c1.download_button("⬇️ Télécharger (.npy)", buf.getvalue(),
                           file_name=f"generes_classe{classe}.npy")
        csv = "\n".join(",".join(f"{x:.5f}" for x in row) for row in gen)
        c2.download_button("⬇️ Télécharger (.csv)", csv.encode(),
                           file_name=f"generes_classe{classe}.csv")
    else:
        st.info("Génère d'abord un lot à l'onglet ④ pour l'exporter.")
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("### Figures du rapport")
    cols = st.columns(2)
    for col, (name, cap) in zip(cols, [("beats_real_vs_gen.png", "Battements réels vs générés"),
                                       ("tstr.png", "TSTR selon le budget de rares")]):
        p = RESULTS_DIR / name
        if p.exists():
            col.image(str(p), caption=cap)
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        """### À propos
        **ECG-Synth** — interface du *Projet matière* de Traitement du signal (EPT / GIT).

        - **Pôle IA** — VAE conditionnel 1-D (PyTorch), API, métriques, protocole TSTR.
        - **Pôle Signal** — acquisition MIT-BIH, filtrage, génération classique, augmentation.
        - **Pôle Interface & livrables** — cette application, démonstration, rapport.

        *Encadrant : Pr N. F. Ngom · 2026–2027.*
        """)
