"""
app.py : tableau de bord (BI) du simulateur de retour drone, piloté par les vols réels.

Chaîne de calcul :
  modele.py                -> puissance prédite (W) pour chaque mesure du vol
  data/Drone_dataset.csv   -> vols réels (vitesse, vent, altitude, batterie, signal, puissance)
  Données modifiables      -> altitude, vitesse, vent, batterie et signal éditables en direct
  Calibration              -> capacité de batterie estimée par régression (batterie vs énergie)
  Chemin parcouru (∫ v dt) -> distance volée depuis le décollage, pour estimer le coût du retour
  Interpolation PCHIP      -> puissance continue entre les mesures (Lagrange comparé en détail)
  Intégration trapèzes     -> énergie consommée au fil du vol
  resolution.py (Takwa)    -> instant de demi-tour, racine de f(t) = 0 (dichotomie)

Lancement : streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import BarycentricInterpolator, PchipInterpolator

st.set_page_config(page_title="Simulateur de retour drone", page_icon="🚁", layout="wide")

from modele import charger_modele  # noqa: E402  (après set_page_config)
from resolution import dichotomie  # noqa: E402

# ------------------------------------------------------------------ Constantes
RACINE = Path(__file__).resolve().parent.parent
CHEMIN_DONNEES = RACINE / "data" / "Drone_dataset.csv"
TARGET = "puissance_consommmee"
N_SCENARIOS = 200
GRILLE = 15                              # résolution de la carte de sensibilité

# Colonnes modifiables en direct : libellé, minimum, maximum, pas
EDITABLES = {
    "Altitude_m": ("Altitude (m)", 0.0, 500.0, 1.0),
    "Speed_m_s": ("Vitesse (m/s)", 0.0, 40.0, 0.1),
    "Wind_Speed_m_s": ("Vent (m/s)", 0.0, 30.0, 0.1),
    "Battery_pct": ("Batterie (%)", 0.0, 110.0, 0.5),
    "Signal_pct": ("Signal (%)", 0.0, 120.0, 0.5),
}

CARTE = "#ffffff"
TEXTE = "#0f172a"
TEXTE_DOUX = "#334155"
BLEU = "#1d5fb8"
BLEU_PALE = "rgba(29,95,184,0.12)"
CORAIL = "#c2410c"
VERT = "#2e9e63"
GRIS = "#475569"
ECHELLE_SENSIBILITE = [[0.0, "#f3a79c"], [0.5, "#f7e08a"], [1.0, "#8fd3a8"]]

CSS = """
<style>
.stApp { background: #fbfcfe; color: #1e293b; }
[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #e6ebf3; }
[data-testid="stSidebar"] * { color: #1e293b; }
[data-testid="stHeader"] { background: transparent; }
h1, h2, h3, h4 { color: #0f172a; letter-spacing: -0.01em; }

[data-baseweb="input"], [data-baseweb="base-input"] {
    background-color: #ffffff !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 10px !important;
}
[data-testid="stNumberInput"] input {
    background-color: #ffffff !important;
    color: #0f172a !important;
    font-weight: 500;
}
[data-testid="stNumberInput"] button { background-color: #f1f5f9 !important; color: #334155 !important; }
[data-testid="stNumberInput"] button:hover { background-color: #e3eefb !important; }
[data-testid="stSliderThumbValue"] { color: #0f172a !important; }

[data-testid="stMetric"] {
    background: #ffffff; border: 1px solid #e6ebf3; border-radius: 14px;
    padding: 14px 18px; box-shadow: 0 1px 3px rgba(15,23,42,0.06);
}
[data-testid="stMetricLabel"] p { color: #334155; font-size: 0.85rem; font-weight: 500; }
[data-testid="stMetricValue"] { color: #0f172a; }
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"], [data-testid="stDataEditor"] {
    background: #ffffff; border: 1px solid #e6ebf3; border-radius: 14px;
    padding: 6px; box-shadow: 0 1px 3px rgba(15,23,42,0.06);
}
[data-testid="stAlert"] { border-radius: 12px; }
.hero {
    background: linear-gradient(135deg, #ffffff 0%, #eef5fd 100%);
    border: 1px solid #e6ebf3; border-radius: 18px; padding: 22px 26px;
    margin-bottom: 12px; box-shadow: 0 1px 3px rgba(15,23,42,0.06);
}
.hero h1 { margin: 0; font-size: 1.9rem; color: #0f172a; }
.hero p { margin: 6px 0 0 0; color: #334155; font-size: 0.98rem; }
.tag {
    display: inline-block; background: #e3eefb; color: #1d4f91; border-radius: 999px;
    padding: 2px 10px; font-size: 0.78rem; font-weight: 500; margin-right: 6px; margin-top: 10px;
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# Zone d'en-tête (remplie à la fin du script, une fois les calculs faits)
entete = st.container()


def mise_en_forme(fig, titre, hauteur, x_unifie=False, legende=False):
    """Thème clair et contrasté commun à tous les graphiques."""
    fig.update_layout(
        template="plotly_white",
        title=dict(text=titre, font=dict(size=15, color=TEXTE)),
        height=hauteur,
        paper_bgcolor=CARTE, plot_bgcolor=CARTE,
        font=dict(color=TEXTE_DOUX, size=12),
        margin=dict(l=10, r=10, t=55, b=10),
        hovermode="x unified" if x_unifie else "closest",
        showlegend=legende,
        legend=dict(orientation="h", y=-0.22, font=dict(color=TEXTE_DOUX)),
    )
    fig.update_xaxes(gridcolor="#e6ebf3", linecolor="#94a3b8", tickfont=dict(color=TEXTE_DOUX),
                     title_font=dict(color=TEXTE_DOUX))
    fig.update_yaxes(gridcolor="#e6ebf3", linecolor="#94a3b8", tickfont=dict(color=TEXTE_DOUX),
                     title_font=dict(color=TEXTE_DOUX))
    return fig


def dessin_drone(statut, niveau_pct, legende):
    """Drone vu de dessus (SVG) : hélices animées, couleur selon le statut, barre de charge."""
    couleur = {"retour": "#1d5fb8", "tient": "#2e9e63", "impossible": "#c2410c"}.get(statut, "#1d5fb8")
    tourne = statut != "impossible"
    rotors = [(40, 40), (160, 40), (40, 160), (160, 160)]
    bras = "".join(
        f'<line x1="100" y1="100" x2="{x}" y2="{y}" stroke="#94a3b8" stroke-width="7" stroke-linecap="round"/>'
        for x, y in rotors
    )
    helices = ""
    for x, y in rotors:
        anim = (f'<animateTransform attributeName="transform" type="rotate" from="0 {x} {y}" '
                f'to="360 {x} {y}" dur="0.6s" repeatCount="indefinite"/>') if tourne else ""
        helices += (
            f'<circle cx="{x}" cy="{y}" r="26" fill="{couleur}" fill-opacity="0.12" '
            f'stroke="{couleur}" stroke-width="2"/>'
            f'<g>{anim}'
            f'<line x1="{x - 22}" y1="{y}" x2="{x + 22}" y2="{y}" stroke="{couleur}" '
            f'stroke-width="4" stroke-linecap="round"/>'
            f'<line x1="{x}" y1="{y - 22}" x2="{x}" y2="{y + 22}" stroke="{couleur}" '
            f'stroke-width="4" stroke-linecap="round"/></g>'
            f'<circle cx="{x}" cy="{y}" r="4" fill="{couleur}"/>'
        )
    corps = (
        f'<rect x="72" y="72" width="56" height="56" rx="16" fill="#ffffff" '
        f'stroke="{couleur}" stroke-width="3"/>'
        f'<polygon points="100,58 92,70 108,70" fill="{couleur}"/>'
    )
    svg = (f'<svg viewBox="0 0 200 200" width="100%" role="img" aria-label="Drone">'
           f'{bras}{helices}{corps}</svg>')
    niveau = max(0.0, min(100.0, niveau_pct))
    barre = (
        f'<div style="margin-top:6px;font-size:0.8rem;color:#334155;text-align:center">'
        f'{legende} : {niveau:.0f} %</div>'
        f'<div style="background:#e6ebf3;border-radius:999px;height:8px;overflow:hidden">'
        f'<div style="width:{niveau:.1f}%;height:8px;background:{couleur};border-radius:999px"></div></div>'
    )
    return (f'<div style="background:#ffffff;border:1px solid #e6ebf3;border-radius:18px;'
            f'padding:12px 16px;box-shadow:0 1px 3px rgba(15,23,42,0.06)">{svg}{barre}</div>')


def formater_duree(s):
    return "—" if s is None or not np.isfinite(s) else f"{int(s // 60)} min {int(s % 60):02d} s"


# ------------------------------------------------------------------ Modèle de prédiction
@st.cache_resource(show_spinner="Chargement du modèle de prédiction…")
def charger():
    model, features = charger_modele()
    features = list(features) if features else list(model.feature_names_in_)
    return model, features


try:
    MODELE, FEATURES = charger()
except Exception as e:
    st.error(f"Impossible de charger le modèle (modele.py / modele_ML_drone.joblib) : {e}")
    st.stop()

if not CHEMIN_DONNEES.exists():
    st.error(f"Fichier introuvable : {CHEMIN_DONNEES}. Placez Drone_dataset.csv dans le dossier data/.")
    st.stop()


# ------------------------------------------------------------------ Données réelles
@st.cache_data(show_spinner="Lecture des vols réels…")
def charger_donnees():
    df = pd.read_csv(CHEMIN_DONNEES, encoding="utf-8-sig", sep=";")
    manquantes = set(FEATURES + [TARGET, "Mission_ID", "Drone_ID", "Timestamp"]) - set(df.columns)
    if manquantes:
        raise ValueError(f"Colonnes absentes du jeu de données : {sorted(manquantes)}")
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values(["Mission_ID", "Timestamp"]).reset_index(drop=True)
    df["pred"] = MODELE.predict(df[FEATURES])
    df["ecart"] = df[TARGET] - df["pred"]
    return df


@st.cache_data(show_spinner="Calibration de la batterie sur les vols…")
def calibrer(df):
    """Capacité estimée : pente de la batterie (%) en fonction de l'énergie consommée (Wh)."""
    Es, Bs = [], []
    for _, g in df.groupby("Mission_ID"):
        t = (g["Timestamp"] - g["Timestamp"].iloc[0]).dt.total_seconds().to_numpy()
        Es.append(cumulative_trapezoid(g[TARGET].to_numpy(), t, initial=0) / 3600)
        Bs.append(g["Battery_pct"].to_numpy())
    E, B = np.concatenate(Es), np.concatenate(Bs)
    pente, _ = np.polyfit(E, B, 1)
    return {
        "capacite_wh": float(-100 / pente) if pente < 0 else float("nan"),
        "pente": float(pente),
        "r2": float(np.corrcoef(E, B)[0, 1] ** 2),
        "missions": int(df["Mission_ID"].nunique()),
    }


DF = charger_donnees()
CAL = calibrer(DF)
CAP_CAL = CAL["capacite_wh"] if np.isfinite(CAL["capacite_wh"]) else 50.0

PROFILS = DF.groupby("Drone_ID").agg(
    missions=("Mission_ID", "nunique"),
    ecart=("ecart", "mean"),
    batterie=("Battery_pct", "mean"),
    puissance=(TARGET, "mean"),
).reset_index()
PROFIL = PROFILS.set_index("Drone_ID")
DEBUT = DF.groupby("Mission_ID")["Timestamp"].min()


# ------------------------------------------------------------------ Vols et prédictions
def mesures_mission(mid):
    """Mesures d'un vol : données, temps (s) et durée d'un cycle (s)."""
    g = DF[DF["Mission_ID"] == mid].reset_index(drop=True)
    t = (g["Timestamp"] - g["Timestamp"].iloc[0]).dt.total_seconds().to_numpy()
    T = float(t[-1] + (t[-1] - t[-2])) if len(t) > 1 else 10.0
    return g, t, T


def predire_scenarios(g, dv, dw, correction):
    """
    Puissance (W) prédite par le modèle de prédiction pour chaque mesure du vol,
    avec un décalage de vitesse dv et de vent dw par scénario.
    Renvoie un tableau (mesures, scénarios).
    """
    dv = np.atleast_1d(np.asarray(dv, float))
    dw = np.atleast_1d(np.asarray(dw, float))
    k, n = len(dv), len(g)
    base = np.tile(g[FEATURES].to_numpy(dtype=float), (k, 1))
    idx = {f: i for i, f in enumerate(FEATURES)}
    base[:, idx["Speed_m_s"]] = np.clip(g["Speed_m_s"].to_numpy()[None, :] + dv[:, None], 0, None).ravel()
    base[:, idx["Wind_Speed_m_s"]] = np.clip(g["Wind_Speed_m_s"].to_numpy()[None, :] + dw[:, None], 0, None).ravel()
    p = MODELE.predict(pd.DataFrame(base, columns=FEATURES)) + correction
    return np.maximum(p, 0.0).reshape(k, n).T


def energie_profil(Y, t, T, R):
    """
    Interpolation PCHIP de la puissance sur un cycle, répété R fois, puis intégration des trapèzes.
    Renvoie (instants 1 s, puissance interpolée, énergie consommée en Wh).
    """
    tf = np.arange(0, R * T + 1.0, 1.0)
    t_ext = np.append(t, T)
    Y_ext = np.vstack([Y, Y[:1]])
    Pf = PchipInterpolator(t_ext, Y_ext, axis=0)(tf % T)
    Ef = cumulative_trapezoid(Pf, tf, axis=0, initial=0) / 3600
    return tf, Pf, Ef


# ------------------------------------------------------------------ Barre latérale
st.sidebar.markdown("### 🛸 Drone et vol réel")
drones = PROFILS["Drone_ID"].tolist()
drone_id = st.sidebar.selectbox(
    "Drone", drones,
    format_func=lambda i: f"{i} · {int(PROFIL.loc[i, 'missions'])} missions",
)
missions = sorted(DF.loc[DF["Drone_ID"] == drone_id, "Mission_ID"].unique())
mid = st.sidebar.selectbox(
    "Mission réelle", missions,
    format_func=lambda m: f"{m} · {DEBUT[m]:%d/%m/%Y %H:%M}",
)
g, t, T = mesures_mission(mid)
use_corr = st.sidebar.checkbox("Correction propre au drone", value=True,
                               help="Écart moyen mesure − modèle pour ce drone.")
correction = float(PROFIL.loc[drone_id, "ecart"]) if use_corr else 0.0

st.sidebar.divider()
st.sidebar.markdown("### ✈️ Décalages globaux du vol")
dv_user = st.sidebar.slider("Décalage de vitesse (m/s)", -5.0, 5.0, 0.0, 0.1)
dw_user = st.sidebar.slider("Décalage de vent (m/s)", -5.0, 5.0, 0.0, 0.1)

st.sidebar.divider()
st.sidebar.markdown("### 🔋 Batterie et retour")
manuel = st.sidebar.checkbox("Saisir la capacité manuellement", value=False)
if manuel:
    cap = st.sidebar.number_input("Capacité (Wh)", 1.0, 1000.0, float(round(CAP_CAL, 1)), 0.5)
else:
    cap = CAP_CAL
    st.sidebar.caption(
        f"Capacité estimée sur les {CAL['missions']} missions : {cap:.1f} Wh "
        f"(R² = {CAL['r2']:.2f})."
    )
reserve_pct = st.sidebar.slider(
    "Marge de sécurité sur le retour (%)", 0, 100, 20,
    help="Ajoutée à l'énergie du retour, qui dépend du chemin parcouru par le drone.",
)
v_retour = st.sidebar.slider(
    "Vitesse de retour (m/s)", 1.0, 25.0, float(round(g["Speed_m_s"].mean(), 1)), 0.5,
    key=f"vret_{mid}",
    help="Vitesse supposée pendant le retour vers le point de départ.",
)
repetitions = st.sidebar.slider("Répétitions du vol réel", 1, 10, 1,
                                help="Rejoue le même profil de vol plusieurs fois à la suite.")
H = T * repetitions

st.sidebar.markdown("**Position affichée sur le drone**")
position = st.sidebar.radio(
    "Position affichée sur le drone", ["Au demi-tour", "Instant choisi"],
    horizontal=True, label_visibility="collapsed",
)
instant = st.sidebar.slider("Instant choisi (s)", 0.0, float(H), 0.0, 1.0,
                            help="Utilisé uniquement si « Instant choisi » est sélectionné.")

st.sidebar.divider()
st.sidebar.markdown("### 🎲 Robustesse")
sigma_vent = st.sidebar.slider("Incertitude du vent (écart-type, m/s)", 0.0, 4.0, 1.5, 0.1)
seuil_alerte = st.sidebar.slider("Alerte si demi-tour dans moins de (min)", 0.5, 10.0, 2.0, 0.5)

# ------------------------------------------------------------------ Données du drone (modifiables en direct)
st.markdown("#### 🛠️ Données du drone pendant le vol")
st.caption("Modifiez une cellule : le chemin parcouru, la puissance, la réserve et le demi-tour "
           "se recalculent immédiatement. Le temps ne se modifie pas.")
tableau = pd.DataFrame({"Temps (s)": t})
for col in EDITABLES:
    tableau[col] = g[col].to_numpy(dtype=float)
edite = st.data_editor(
    tableau,
    key=f"edition_{mid}",
    hide_index=True,
    use_container_width=True,
    disabled=["Temps (s)"],
    column_config={
        col: st.column_config.NumberColumn(libelle, min_value=lo, max_value=hi, step=pas)
        for col, (libelle, lo, hi, pas) in EDITABLES.items()
    },
)
for col in EDITABLES:
    g[col] = edite[col].to_numpy(dtype=float)

# Chemin parcouru depuis le décollage, recalculé à partir des vitesses modifiées
d_mes = cumulative_trapezoid(g["Speed_m_s"].to_numpy(), t, initial=0)

st.markdown(f"#### 📍 État du drone {drone_id} sur le vol {mid}")
r1 = st.columns(4)
r1[0].metric("Chemin parcouru", f"{d_mes[-1]:.0f} m")
r1[1].metric("Altitude moyenne", f"{g['Altitude_m'].mean():.0f} m",
             f"max {g['Altitude_m'].max():.0f} m", delta_color="off")
r1[2].metric("Vitesse moyenne", f"{g['Speed_m_s'].mean():.1f} m/s")
r1[3].metric("Vent moyen", f"{g['Wind_Speed_m_s'].mean():.1f} m/s")
r2 = st.columns(4)
r2[0].metric("Batterie au départ", f"{g['Battery_pct'].iloc[0]:.0f} %")
r2[1].metric("Batterie à la fin", f"{g['Battery_pct'].iloc[-1]:.0f} %")
r2[2].metric("Signal moyen", f"{g['Signal_pct'].mean():.0f} %")
r2[3].metric("Durée d'un cycle", f"{T:.0f} s")

# ------------------------------------------------------------------ Calculs principaux
coef_retour = 1 + reserve_pct / 100      # réserve = énergie du retour × (1 + marge)
Y = predire_scenarios(g, [dv_user], [dw_user], correction)          # (mesures, 1)
tf, Pf, Ef = energie_profil(Y, t, T, repetitions)
P_f0, E0 = Pf[:, 0], Ef[:, 0]
P_moy = float(Y.mean())

# Chemin parcouru à chaque seconde, et énergie nécessaire pour rentrer
# (puissance moyenne × temps de retour = chemin / vitesse de retour).
d_cycle = d_mes[-1] + float(g["Speed_m_s"].iloc[-1]) * (T - t[-1])   # distance d'un cycle complet
D_f = np.interp(tf % T, np.append(t, T), np.append(d_mes, d_cycle)) + (tf // T) * d_cycle                                  # chemin parcouru (m)
E_ret_f = P_moy * D_f / v_retour / 3600                            # Wh pour rentrer


def f_restante(s):
    """f(s) = capacité − énergie consommée − (1 + marge) × énergie du retour, en Wh."""
    d_s = np.interp(s, tf, D_f)
    return cap - np.interp(s, tf, E0) - coef_retour * P_moy * d_s / v_retour / 3600


f_grille = cap - E0 - coef_retour * E_ret_f
if f_grille[0] < 0:
    t_retour, statut = None, "impossible"
elif f_grille.min() >= 0:
    t_retour, statut = None, "tient"
else:
    # Premier passage sous zéro sur la grille de 1 s, puis dichotomie entre les deux instants.
    i = int(np.argmax(f_grille < 0))
    t_retour = dichotomie(f_restante, float(tf[i - 1]), float(tf[i]))
    statut = "retour"

if statut == "retour":
    d_retour = float(np.interp(t_retour, tf, D_f))
    E_ret_retour = P_moy * d_retour / v_retour / 3600
    reserve_retour = coef_retour * E_ret_retour
    temps_retour = d_retour / v_retour
else:
    d_retour = E_ret_retour = reserve_retour = temps_retour = None

# Position affichée sur le drone : au demi-tour par défaut, ou à l'instant choisi
if position == "Au demi-tour":
    if statut == "retour":
        t_affiche, legende_drone = t_retour, f"Charge au demi-tour (à {t_retour:.0f} s)"
    elif statut == "tient":
        t_affiche, legende_drone = H, f"Charge en fin de vol simulé ({H:.0f} s)"
    else:
        t_affiche, legende_drone = 0.0, "Charge au décollage"
else:
    t_affiche, legende_drone = instant, f"Charge à {instant:.0f} s"
niveau_drone = max(0.0, (cap - float(np.interp(t_affiche, tf, E0))) / cap * 100)

# ------------------------------------------------------------------ Robustesse
rng = np.random.default_rng(0)
dv_s = dv_user + rng.normal(0, 1.0, N_SCENARIOS)
dw_s = dw_user + rng.normal(0, sigma_vent, N_SCENARIOS)
Ys = predire_scenarios(g, dv_s, dw_s, correction)
tf_s, _, Es = energie_profil(Ys, t, T, repetitions)
P_s = Ys.mean(axis=0)                                              # puissance moyenne par scénario
t_ref = t_retour if statut == "retour" else H
E_ref = np.array([np.interp(t_ref, tf_s, Es[:, i]) for i in range(N_SCENARIOS)])
E_ret_ref = P_s * float(np.interp(t_ref, tf, D_f)) / v_retour / 3600
marge_s = cap - E_ref - coef_retour * E_ret_ref
taux_ok = 0.0 if statut == "impossible" else float(np.mean(marge_s >= 0))

# ------------------------------------------------------------------ En-tête (zone réservée en haut de page)
with entete:
    c_drone, c_hero = st.columns([1, 3])
    with c_drone:
        st.markdown(dessin_drone(statut, niveau_drone, legende_drone), unsafe_allow_html=True)
    with c_hero:
        st.markdown(
            f"""
            <div class="hero">
                <h1>🚁 Simulateur de retour drone · {drone_id}</h1>
                <p>Mission réelle {mid} · À quel moment faire demi-tour pour rentrer avec la réserve de sécurité ?</p>
                <span class="tag">Modèle IA</span>
                <span class="tag">Capacité calibrée sur {CAL['missions']} missions</span>
                <span class="tag">Chemin parcouru</span>
                <span class="tag">Interpolation PCHIP</span>
                <span class="tag">Dichotomie f(t) = 0</span>
                <span class="tag">Intégration des trapèzes</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if statut == "impossible":
        st.error("Mission impossible : la batterie ne couvre pas même le début du vol avec la réserve. "
                 "Réduisez le décalage de vitesse ou de vent, ou vérifiez la capacité.")
    elif statut == "tient":
        st.success(f"La batterie tient toute la durée simulée ({formater_duree(H)}) : "
                   "pas de demi-tour nécessaire.")
    elif t_retour / 60 < seuil_alerte:
        st.warning(f"Demi-tour dans moins de {seuil_alerte:.1f} min : préparez le retour.")
    else:
        st.success(f"Demi-tour recommandé dans {formater_duree(t_retour)}.")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Demi-tour recommandé", formater_duree(t_retour) if statut == "retour" else "—",
              f"à {t_retour:.0f} s" if statut == "retour" else None)
    k2.metric("Chemin parcouru au demi-tour", f"{d_retour:.0f} m" if statut == "retour" else "—",
              f"retour estimé {formater_duree(temps_retour)}" if statut == "retour" else None,
              delta_color="off")
    k3.metric("Capacité batterie", f"{cap:.1f} Wh",
              f"utile après réserve : {cap - reserve_retour:.1f} Wh" if statut == "retour" else None)
    k4.metric("Réserve retour + marge",
              f"{reserve_retour:.1f} Wh" if statut == "retour" else "—",
              f"dont retour seul {E_ret_retour:.1f} Wh" if statut == "retour" else None,
              delta_color="off")

# ------------------------------------------------------------------ Vol réel : puissance et conditions
st.subheader("Vol réel : puissance et conditions")
fig_vol = make_subplots(rows=1, cols=2,
                        subplot_titles=("Puissance au fil du vol (W)", "Vitesse et vent (m/s)"))
fig_vol.add_trace(go.Scatter(x=tf, y=P_f0, mode="lines", line=dict(color=BLEU, width=2),
                             name="Interpolation PCHIP"), row=1, col=1)
fig_vol.add_trace(go.Scatter(x=t, y=Y[:, 0], mode="markers", marker=dict(color=TEXTE, size=7),
                             name="Prédiction du modèle"), row=1, col=1)
fig_vol.add_trace(go.Scatter(x=t, y=g[TARGET], mode="markers",
                             marker=dict(color=GRIS, size=7, symbol="circle-open"),
                             name="Mesure réelle"), row=1, col=1)
fig_vol.add_trace(go.Scatter(x=t, y=g["Speed_m_s"] + dv_user, mode="lines+markers",
                             line=dict(color=BLEU), name="Vitesse"), row=1, col=2)
fig_vol.add_trace(go.Scatter(x=t, y=g["Wind_Speed_m_s"] + dw_user, mode="lines+markers",
                             line=dict(color=CORAIL), name="Vent"), row=1, col=2)
mise_en_forme(fig_vol, "", 360, x_unifie=True, legende=True)
fig_vol.update_xaxes(title_text="Temps dans le cycle (s)")
st.plotly_chart(fig_vol, width="stretch")

# ------------------------------------------------------------------ Énergie + robustesse
utile = f_grille
col_a, col_b = st.columns([3, 2])

with col_a:
    fig_e = go.Figure()
    fig_e.add_trace(go.Scatter(x=tf, y=utile, name="Énergie disponible pour continuer",
                               line=dict(width=3, color=BLEU), fill="tozeroy", fillcolor=BLEU_PALE,
                               hovertemplate="%{x:.0f} s · %{y:.1f} Wh<extra></extra>"))
    fig_e.add_hline(y=0, line_dash="dot", line_color=GRIS)
    if statut == "retour":
        fig_e.add_vline(x=t_retour, line_dash="dash", line_color=CORAIL,
                        annotation_text="Demi-tour", annotation_position="top",
                        annotation_font_color=CORAIL)
    mise_en_forme(fig_e, "Énergie disponible après réserve et retour (zéro = demi-tour)", 340, x_unifie=True)
    fig_e.update_xaxes(title_text="Temps (s)")
    fig_e.update_yaxes(title_text="Wh")
    st.plotly_chart(fig_e, width="stretch")

with col_b:
    fig_h = go.Figure(go.Histogram(x=marge_s, nbinsx=40, marker_color=BLEU, opacity=0.85))
    fig_h.add_vline(x=0, line_dash="dash", line_color=CORAIL)
    mise_en_forme(fig_h, f"Robustesse : {taux_ok * 100:.0f} % des scénarios tiennent", 340)
    fig_h.update_xaxes(title_text="Énergie restante à l'instant de référence (Wh)")
    fig_h.update_yaxes(title_text="Scénarios")
    st.plotly_chart(fig_h, width="stretch")

# ------------------------------------------------------------------ Chemin parcouru
fig_d = go.Figure(go.Scatter(x=tf, y=D_f, mode="lines", line=dict(color=BLEU, width=2),
                             fill="tozeroy", fillcolor=BLEU_PALE, name="Chemin parcouru",
                             hovertemplate="%{x:.0f} s · %{y:.0f} m<extra></extra>"))
if statut == "retour":
    fig_d.add_vline(x=t_retour, line_dash="dash", line_color=CORAIL,
                    annotation_text="Demi-tour", annotation_position="top",
                    annotation_font_color=CORAIL)
mise_en_forme(fig_d, "Chemin parcouru depuis le décollage (∫ vitesse dt)", 300, x_unifie=True)
fig_d.update_xaxes(title_text="Temps (s)")
fig_d.update_yaxes(title_text="Mètres")
st.plotly_chart(fig_d, width="stretch")

# ------------------------------------------------------------------ Carte de sensibilité (vol réel)
st.subheader("Demi-tour selon le décalage de vitesse et de vent du vol réel")
dv_g = np.linspace(-5, 5, GRILLE)
dw_g = np.linspace(-5, 5, GRILLE)
DV, DW = np.meshgrid(dv_g, dw_g)
Yg = predire_scenarios(g, DV.ravel(), DW.ravel(), correction)
tf_g, _, Eg = energie_profil(Yg, t, T, repetitions)
P_g = Yg.mean(axis=0)
E_ret_g = P_g[None, :] * D_f[:, None] / v_retour / 3600
manque = (cap - Eg - coef_retour * E_ret_g) < 0
a_manque = manque.any(axis=0)
premier = manque.argmax(axis=0)
t_cellule = np.where(a_manque, tf_g[premier], H)
t_cellule = np.where(a_manque & (premier == 0), 0.0, t_cellule)   # impossible dès le départ
Zg = (t_cellule / 60).reshape(DV.shape)

fig_m = go.Figure(go.Heatmap(x=dv_g, y=dw_g, z=Zg, colorscale=ECHELLE_SENSIBILITE,
                             colorbar=dict(title="min", thickness=14, tickfont=dict(color=TEXTE_DOUX))))
fig_m.add_trace(go.Scatter(x=[dv_user], y=[dw_user], mode="markers",
                           marker=dict(size=14, color=TEXTE, symbol="x"),
                           name="Décalage choisi", hovertemplate="Décalage choisi<extra></extra>"))
mise_en_forme(fig_m, "Temps de demi-tour (min) selon le décalage de vitesse et de vent", 380)
fig_m.update_xaxes(title_text="Décalage de vitesse (m/s)")
fig_m.update_yaxes(title_text="Décalage de vent (m/s)")
st.plotly_chart(fig_m, width="stretch")
st.caption("Vert : la batterie tient longtemps · rouge : demi-tour rapide. "
           "Les valeurs sont plafonnées à la durée simulée.")

# ------------------------------------------------------------------ Méthodes, calibration, flotte
with st.expander("Méthodes numériques, calibration et flotte"):
    tt = np.linspace(t[0], t[-1], 400)
    lagrange_pts = BarycentricInterpolator(t, Y[:, 0])(tt)
    pchip_pts = PchipInterpolator(t, Y[:, 0])(tt)
    ecart_max = float(np.max(np.abs(lagrange_pts - pchip_pts)))
    st.write(
        f"**Interpolation** : sur ce vol, l'écart maximal entre le polynôme de Lagrange "
        f"(forme barycentrique) et PCHIP est de **{ecart_max:.1f} W**. Avec peu de mesures bruitées, "
        "Lagrange oscille entre les points (phénomène de Runge) : PCHIP, une interpolation polynomiale "
        "par morceaux, reste stable."
    )
    st.write(
        f"**Calibration** : pente batterie = {CAL['pente']:.3f} % par Wh, R² = {CAL['r2']:.2f}, "
        f"soit une capacité estimée de {CAP_CAL:.1f} Wh sur {CAL['missions']} missions."
    )
    st.write(
        "**Retour** : le chemin parcouru est l'intégrale de la vitesse (∫ v dt), donc il change "
        "quand on modifie la vitesse dans le tableau. Le temps de retour est ce chemin divisé par la "
        "vitesse de retour ; l'énergie de retour est la puissance moyenne multipliée par ce temps. "
        "La réserve est cette énergie augmentée de la marge choisie. C'est une borne haute : le retour "
        "direct est toujours plus court que le chemin déjà parcouru."
    )
    if statut == "retour":
        i_avant = max(int(np.argmax(f_grille < 0)) - 1, 0)
        st.write(
            f"**Dichotomie** : t = {t_retour:.3f} s, racine de f(t) entre "
            f"{tf[i_avant]:.0f} s et {tf[i_avant + 1]:.0f} s. "
            "f(t) = capacité − E(t) − (1 + marge) × énergie du retour(t)."
        )
    flotte = PROFILS.rename(columns={
        "Drone_ID": "Drone", "missions": "Missions", "ecart": "Écart modèle (W)",
        "batterie": "Batterie moyenne (%)", "puissance": "Puissance mesurée moyenne (W)"}).round(1)
    st.dataframe(flotte, hide_index=True, use_container_width=True, height=420)
    export = pd.DataFrame({
        "Temps (s)": tf,
        "Puissance interpolée (W)": P_f0,
        "Énergie consommée (Wh)": E0,
        "Chemin parcouru (m)": D_f,
        "Réserve retour + marge (Wh)": coef_retour * E_ret_f,
        "Énergie disponible (Wh)": f_grille,
    })
    st.download_button("Télécharger le vol simulé (CSV)", export.to_csv(index=False).encode("utf-8"),
                       file_name=f"retour_{mid}.csv", mime="text/csv")