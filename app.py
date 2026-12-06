# app.py : interface Streamlit du simulateur drone (Mohamed)
# Intègre : IA (Asser) + Lagrange/Simpson (Fadhel) + Dichotomie (Takwa)
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from calculator import (CAPACITE_WH, DUREE_MAX_S, RESERVE_WH, analyser_missions,
                        calculer_etat_mission)
from data_loader import (est_simulation, extraire_mission, get_df_mission,
                         liste_missions, pas_mesure)
from methodes_numeriques import energie_wh, interpoler, lagrange

try:
    from modele import predire_puissance          # modèle d'Asser
except Exception:                                  # modele.py absent
    predire_puissance = None

RACINE = Path(__file__).resolve().parent
TARGET = "puissance_consommmee"                    # nom exact dans le CSV d'Asser

st.set_page_config(page_title="Simulateur Drone", layout="wide")
st.title("🚁 Simulateur Drone - Mohamed")
st.markdown("Interface intégrant **IA (Asser)**, **Lagrange + Simpson (Fadhel)** "
            "et **Dichotomie (Takwa)**")


# ------------------------------------------------------------------ IA (Asser)
def formule_secours(df):
    """Loi de puissance utilisée par Asser pour fabriquer le dataset."""
    v, w, h = df["Speed_m_s"], df["Wind_Speed_m_s"], df["Altitude_m"]
    return (120 + 1.8 * v + 0.45 * v ** 2 + 2.2 * w + 0.02 * h).clip(50, 600).to_numpy(float)


def predire(df_m):
    """Renvoie (puissances en W, message, modèle_ok)."""
    if predire_puissance is not None:
        for chemin in (RACINE / "modele_ML_drone.joblib",
                       RACINE / "models" / "modele_ML_drone.joblib"):
            if chemin.exists():
                try:
                    p = predire_puissance(df_m, chemin_joblib=chemin).to_numpy(float)
                    # même plage physique que le dataset d'Asser (50 à 600 W)
                    return np.clip(p, 50, 600), "✅ Modèle IA d'Asser chargé", True
                except Exception as e:
                    return formule_secours(df_m), f"⚠️ Modèle illisible ({e}) : mode secours", False
    return formule_secours(df_m), "⚠️ Modèle IA introuvable : mode secours", False


# ------------------------------------------------------------------ DONNÉES
df = get_df_mission()
if est_simulation(df):
    st.sidebar.warning("⚠️ Dataset d'Asser introuvable : données simulées")

st.sidebar.header("⚙️ Paramètres")
mission_id = st.sidebar.selectbox("Mission (un vol)", liste_missions(df))
df_m = extraire_mission(df, mission_id)
pas = pas_mesure(df_m)

p_mes, msg_ia, modele_ok = predire(df_m)
(st.sidebar.success if modele_ok else st.sidebar.warning)(msg_ia)

duree_mission = int((len(p_mes) - 1) * pas)
d_max = max(DUREE_MAX_S, duree_mission + pas)
capacite = st.sidebar.slider("Capacité batterie (Wh)", 10.0, 100.0, float(CAPACITE_WH), 1.0)
reserve = st.sidebar.slider("Réserve de sécurité (Wh)", 0.0, 30.0, float(RESERVE_WH), 1.0)
duree = st.sidebar.slider("Durée simulée (s)", duree_mission, d_max,
                          min(DUREE_MAX_S, d_max), pas)
st.sidebar.caption(f"La mission dure {duree_mission} s ({len(p_mes)} mesures, 1 toutes les "
                   f"{pas} s) : son profil est répété pour simuler un vol de {duree} s.")

res = calculer_etat_mission(p_mes, pas_s=pas, capacite_wh=capacite,
                            reserve_wh=reserve, duree_s=duree)
retour = res["instant_retour"]

# ------------------------------------------------------------------ MÉTRIQUES
c1, c2, c3, c4 = st.columns(4)
c1.metric("⏱️ Demi-tour", "—" if retour is None else f"{retour:.1f} s")
c2.metric("🔋 Énergie consommée", f"{res['energie_totale_wh']:.2f} Wh")
c3.metric("⚡ Puissance max", f"{res['puissance_max']:.1f} W")
autonomie = res["autonomie_s"]
c4.metric("🪫 Batterie vide à", f"{autonomie:.0f} s" if autonomie else "jamais")

if retour is None:
    st.success("✅ Mission réalisable sur toute la durée : la réserve n'est jamais entamée")
elif retour == 0:
    st.error("⚠️ La capacité de la batterie est inférieure à la réserve de sécurité")
else:
    st.error(f"⚠️ ALERTE ! Retour impératif avant {retour:.1f} s ({retour / 60:.1f} min)")

tab_sim, tab_bi, tab_ia, tab_fadhel, tab_takwa = st.tabs([
    "🎥 Simulation", "📊 BI (toutes les missions)", "🤖 IA (Asser)",
    "📐 Lagrange & Simpson (Fadhel)", "🎯 Dichotomie (Takwa)"])


# ------------------------------------------------------------------ ONGLET SIMULATION
def dessiner(fin):
    """Dessine batterie et puissance jusqu'à l'indice `fin` (axes fixes)."""
    t = res["temps"]
    fig, ax1 = plt.subplots(figsize=(12, 5))
    ax2 = ax1.twinx()
    ax1.plot(t[:fin], res["batterie_pct"][:fin], "b-", linewidth=2, label="Batterie (%)")
    ax2.plot(t[:fin], res["puissance_interp"][:fin], color="orange", alpha=0.6,
             label="Puissance interpolée (W)")
    ax1.axhline(res["seuil_pct"], color="r", linestyle="--",
                label=f"Réserve ({res['seuil_pct']:.1f} %)")
    if retour is not None:
        ax1.axvline(retour, color="green", linestyle=":", label=f"Demi-tour ({retour:.0f} s)")
    ax1.set_xlim(0, t[-1])
    ax1.set_ylim(0, 105)
    pmin, pmax = res["puissance_interp"].min(), res["puissance_interp"].max()
    ax2.set_ylim(pmin - 30, pmax + 30)
    ax1.set_xlabel("Temps (s)")
    ax1.set_ylabel("Batterie (%)", color="b")
    ax2.set_ylabel("Puissance (W)", color="orange")
    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)
    return fig


def message_statut(t_actuel):
    """Messages inspirés de la démo 'dernier virage' de Takwa."""
    if retour is None or t_actuel < retour - 30:
        return st.info, "Batterie confortable"
    if t_actuel < retour:
        return st.warning, "Préparez le retour"
    return st.error, "DEMI-TOUR MAINTENANT"


with tab_sim:
    st.subheader("Simulation dynamique")
    col_a, col_b = st.columns([1, 2])
    nb_frames = col_a.slider("Nombre d'images (plus = plus fluide)", 30, 200, 80)
    pause = col_b.slider("Délai entre images (s)", 0.0, 0.3, 0.05)
    lancer = st.button("▶️ Lancer la simulation")
    statut = st.empty()
    zone = st.empty()

    if lancer:
        n = len(res["temps"])
        for fin in np.linspace(2, n, nb_frames).astype(int):
            fig = dessiner(fin)
            zone.pyplot(fig)
            plt.close(fig)
            afficher, texte = message_statut(res["temps"][fin - 1])
            with statut.container():
                afficher(f"t = {res['temps'][fin - 1]:.0f} s : {texte}")
            time.sleep(pause)
        st.caption("✅ Simulation terminée")
    else:
        fig = dessiner(2)
        zone.pyplot(fig)
        plt.close(fig)
        st.caption("Clique sur ▶️ pour voir les courbes se dessiner en temps réel")


# ------------------------------------------------------------------ ONGLET BI
@st.cache_data(show_spinner="Analyse des missions...")
def tableau_bi(capacite_wh, reserve_wh, duree_s, pas_s):
    """Moteur appliqué à toutes les missions du dataset d'Asser."""
    df_tout = get_df_mission()
    p_tout, _, _ = predire(df_tout)
    return analyser_missions(df_tout, p_tout, pas_s=pas_s, capacite_wh=capacite_wh,
                             reserve_wh=reserve_wh, duree_s=duree_s)


with tab_bi:
    st.subheader("Tableau de bord BI : toutes les missions du dataset")
    st.caption(f"Mêmes paramètres que la barre latérale (batterie {capacite:.0f} Wh, "
               f"réserve {reserve:.0f} Wh, vol de {duree} s).")
    bi = tableau_bi(capacite, reserve, duree, pas)

    if bi.empty:
        st.info("Aucune mission exploitable.")
    else:
        # --- KPI globaux
        nb = len(bi)
        nb_retour = int(bi["Demi_tour_necessaire"].sum())
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Missions analysées", nb)
        k2.metric("Énergie moyenne", f"{bi['Energie_Wh'].mean():.1f} Wh")
        k3.metric("Missions avec demi-tour", f"{nb_retour}/{nb}", f"{100 * nb_retour / nb:.0f} %",
                  delta_color="off")
        k4.metric("Demi-tour moyen",
                  "—" if nb_retour == 0 else f"{bi['Demi_tour_s'].mean():.0f} s")
        gourmande = bi.loc[bi["Puissance_moy_W"].idxmax()]
        econome = bi.loc[bi["Puissance_moy_W"].idxmin()]
        st.write(f"🔺 Mission la plus gourmande : **{gourmande['Mission_ID']}** "
                 f"({gourmande['Puissance_moy_W']:.0f} W en moyenne)  \n"
                 f"🔻 Mission la plus économe : **{econome['Mission_ID']}** "
                 f"({econome['Puissance_moy_W']:.0f} W en moyenne)")

        # --- Demi-tour par mission
        fig, ax = plt.subplots(figsize=(12, 4))
        valeurs = bi["Demi_tour_s"].fillna(duree)
        couleurs = ["#257de0" if n else "#9c9c9c" for n in bi["Demi_tour_necessaire"]]
        ax.bar(bi["Mission_ID"], valeurs, color=couleurs)
        ax.set_ylabel("Demi-tour (s)")
        ax.set_title("Instant de demi-tour par mission (gris = batterie suffisante)")
        ax.tick_params(axis="x", rotation=90, labelsize=7)
        ax.grid(True, axis="y", alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)

        # --- Comparaison par drone et par opérateur
        for colonne, titre in (("Drone_ID", "drone"), ("Operator_ID", "opérateur")):
            if colonne in bi.columns and bi[colonne].nunique() > 1:
                st.markdown(f"**Comparaison par {titre}**")
                groupe = bi.groupby(colonne).agg(
                    Missions=("Mission_ID", "count"),
                    Puissance_moy_W=("Puissance_moy_W", "mean"),
                    Energie_Wh=("Energie_Wh", "mean"),
                    Pct_demi_tour=("Demi_tour_necessaire", lambda x: 100 * x.mean()),
                ).round(1)
                st.dataframe(groupe)

        # --- Tableau détaillé + export
        st.markdown("**Détail de chaque mission** (clique sur une colonne pour trier)")
        st.dataframe(bi.round(2), hide_index=True)
        st.download_button("⬇️ Exporter en CSV",
                           data=bi.round(2).to_csv(index=False, sep=";").encode("utf-8-sig"),
                           file_name="bilan_missions.csv", mime="text/csv")


# ------------------------------------------------------------------ ONGLET IA (ASSER)
with tab_ia:
    st.subheader("Prédiction de la puissance par le modèle d'Asser")
    st.caption("Régression linéaire sur 7 variables. Performances annoncées par Asser "
               "(jeu de test) : R² = 0,848 ; MAE = 38,2 W ; RMSE = 46,8 W.")
    t_mes = np.arange(len(p_mes)) * pas
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(t_mes, p_mes, "o-", color="orange", label="Puissance prédite (IA)")
    if TARGET in df_m.columns:
        reel = df_m[TARGET].to_numpy(float)
        ax.plot(t_mes, reel, "s--", color="gray", label="Puissance réelle (dataset)")
        mae = float(np.mean(np.abs(reel - p_mes)))
        rmse = float(np.sqrt(np.mean((reel - p_mes) ** 2)))
        m1, m2 = st.columns(2)
        m1.metric("MAE sur cette mission", f"{mae:.1f} W")
        m2.metric("RMSE sur cette mission", f"{rmse:.1f} W")
    ax.set_xlabel("Temps (s)")
    ax.set_ylabel("Puissance (W)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)
    with st.expander("Données de la mission utilisées par l'IA"):
        st.dataframe(df_m)


# ------------------------------------------------------------------ ONGLET FADHEL
def trouver_figure(*noms):
    for nom in noms:
        for dossier in (RACINE, RACINE / "figures", RACINE / "data"):
            if (dossier / nom).exists():
                return dossier / nom
    return None


@st.cache_data(show_spinner=False)
def tableau_scenarios():
    """Les 3 scénarios de scenarios_fadhel.py (analyser affiche du texte : on le masque)."""
    from scenarios_fadhel import SCENARIOS, analyser
    lignes = []
    for nom, params in SCENARIOS.items():
        with redirect_stdout(StringIO()):
            r = analyser(nom, params)
        lignes.append({
            "Scénario": nom,
            "Énergie vraie (Wh)": round(r["e_vrai"], 3),
            "Énergie Fadhel (Wh)": round(r["e_fadhel"], 3),
            "Énergie SciPy (Wh)": round(r["e_scipy"], 3),
            "Écart interpolation max (W)": round(r["err_interp"], 3),
            "Demi-tour (s)": "pas nécessaire" if r["t_retour"] is None else int(r["t_retour"]),
        })
    return pd.DataFrame(lignes)


with tab_fadhel:
    st.subheader("1. Lagrange global ou par morceaux ? (phénomène de Runge)")
    t_mes = np.arange(len(p_mes)) * pas
    t_fin, p_morceaux = interpoler(t_mes, p_mes)
    p_global = np.array([lagrange(t_mes, p_mes, ti) for ti in t_fin])
    ecart_runge = float(np.max(np.abs(p_global - p_morceaux)))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t_fin, p_global, color="#f47230", label=f"Lagrange global (degré {len(p_mes) - 1})")
    ax.plot(t_fin, p_morceaux, color="#257de0", linewidth=2, label="Lagrange par morceaux (degré 3)")
    ax.scatter(t_mes, p_mes, color="black", zorder=5, label=f"Mesures d'Asser (toutes les {pas} s)")
    ax.set_ylim(p_mes.min() - 80, p_mes.max() + 80)
    ax.set_xlabel("Temps (s)")
    ax.set_ylabel("Puissance (W)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    st.pyplot(fig)
    plt.close(fig)
    st.caption(f"Écart maximum entre les deux méthodes : {ecart_runge:,.0f} W. Le polynôme "
               "global oscille près des bords : c'est pourquoi l'application utilise "
               "le Lagrange par morceaux.".replace(",", " "))

    st.subheader("2. Énergie : Simpson (Fadhel) contre SciPy et trapèzes")
    e_fadhel = energie_wh(p_morceaux, t_fin)
    e_trap = float(np.sum((p_morceaux[1:] + p_morceaux[:-1]) / 2.0) / 3600.0)
    lignes = [{"Méthode": "Simpson (Fadhel)", "Énergie (Wh)": round(e_fadhel, 5)},
              {"Méthode": "Trapèzes", "Énergie (Wh)": round(e_trap, 5)}]
    try:
        from scipy.integrate import simpson as simpson_scipy
        lignes.append({"Méthode": "SciPy (référence)",
                       "Énergie (Wh)": round(float(simpson_scipy(p_morceaux, dx=1.0)) / 3600.0, 5)})
    except ImportError:
        pass
    st.dataframe(pd.DataFrame(lignes), hide_index=True)

    st.subheader("3. Figures du rapport de Fadhel")
    cols = st.columns(2)
    for col, (titre, noms) in zip(cols, [
            ("Phénomène de Runge", ("figure_runge_fadhel.png", "figure_runge.png")),
            ("Énergie restante et demi-tour", ("figure_energie_fadhel.png", "figure_energie.png"))]):
        chemin = trouver_figure(*noms)
        if chemin:
            col.image(str(chemin), caption=titre)
        else:
            col.info(f"Figure « {titre} » introuvable (lancer figures_fadhel.py)")

    with st.expander("4. Les 3 scénarios de Fadhel (vol normal, vent fort, batterie presque vide)"):
        try:
            st.dataframe(tableau_scenarios(), hide_index=True)
        except Exception as e:
            st.warning(f"scenarios_fadhel.py indisponible : {e}")


# ------------------------------------------------------------------ ONGLET TAKWA
with tab_takwa:
    st.subheader("Recherche du demi-tour par dichotomie")
    st.caption("On cherche l'instant t où : énergie restante − réserve = 0.")
    journal = res["journal_dichotomie"]
    if retour is None or not journal:
        st.info("Aucun demi-tour nécessaire avec ces paramètres : la dichotomie n'a pas été lancée.")
    else:
        t = res["temps"]
        f_vals = res["capacite_wh"] - res["energie_cumulee_wh"] - res["reserve_wh"]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(t, f_vals, color="#257de0", label="Énergie restante − réserve (Wh)")
        ax.axhline(0, color="gray", linewidth=1)
        ax.scatter([j[0] for j in journal], [j[1] for j in journal], color="orange",
                   zorder=5, label="Points testés par la dichotomie")
        ax.axvline(retour, color="green", linestyle=":", label=f"Demi-tour : {retour:.1f} s")
        ax.set_xlabel("Temps (s)")
        ax.set_ylabel("Wh")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
        st.pyplot(fig)
        plt.close(fig)
        k1, k2 = st.columns(2)
        k1.metric("Évaluations de f", len(journal))
        k2.metric("Instant de demi-tour", f"{retour:.2f} s")
        with st.expander("Détail des itérations"):
            st.dataframe(pd.DataFrame(journal, columns=["t (s)", "f(t) (Wh)"]).round(4))
