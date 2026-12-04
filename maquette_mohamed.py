import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import joblib

# --- IMPORTS DES FONCTIONS DE TES AMIS ---
try:
    from methodes_numeriques import energie_wh
except ImportError:
    st.error("❌ Erreur: methodes_numeriques.py manquant ou incomplet.")
    st.stop()

try:
    from resolution import dichotomie
except ImportError:
    dichotomie = None

st.set_page_config(page_title="Drone Battery", layout="wide")
st.title("🚁 Simulateur Drone - Mohammed")
st.markdown("Interface intégrant IA (Asser), Simpson (Fadhel) et Dichotomie (Takwa)")

# --- DONNÉES SIMULÉES ---
@st.cache_data
def generer_donnees_test():
    t = np.arange(0, 1801, 10)
    return pd.DataFrame({
        "Altitude_m": 50 + 200 * np.sin(t/500)**2,
        "Speed_m_s": 15 + 10 * np.cos(t/300),
        "Wind_Speed_m_s": 5 + 5 * np.random.rand(len(t)),
        "Battery_pct": np.linspace(100, 10, len(t)),
        "Signal_pct": np.random.uniform(70, 100, len(t)),
        "Latitude": 0, "Longitude": 0, "Timestamp": t
    })

df_mission = generer_donnees_test()

# --- CHARGEMENT MODÈLE IA (ASSER) ---
try:
    from modele import predire_puissance
    racine = Path(__file__).resolve().parent
    chemin_modele = racine / "modele_ML_drone.joblib"
    
    if chemin_modele.exists():
        bundle = joblib.load(chemin_modele)
        model = bundle.get("model") if isinstance(bundle, dict) else bundle
        
        if model is not None:
            df_mission["puissance_predite_W"] = predire_puissance(df_mission)
            st.sidebar.success("✅ Modèle IA chargé")
        else:
            raise ValueError("Modèle vide")
    else:
        raise FileNotFoundError("Joblib manquant")
        
except Exception as e:
    st.sidebar.warning(f"⚠️ Mode simulation ({e})")
    alt = df_mission["Altitude_m"]
    spd = df_mission["Speed_m_s"]
    wind = df_mission["Wind_Speed_m_s"]
    df_mission["puissance_predite_W"] = (120 + 1.8*spd + 0.45*(spd**2) + 2.2*wind + 0.02*alt).clip(50, 600)

# --- CALCULS NUMÉRIQUES (FADHEL & TAKWA) ---
p_interp = df_mission["puissance_predite_W"].values
t_interp = np.arange(len(p_interp), dtype=float) * 10 

# 1. Simpson (Fadhel)
try:
    energie_totale_wh = energie_wh(p_interp, t_interp)
except Exception as e:
    # Fallback si Simpson plante (ex: pas assez de points)
    energie_totale_wh = np.trapz(p_interp, dx=10) / 3600.0

# 2. Batterie
capacite_totale_wh = 500.0
batterie_initiale = 100.0
batterie_finale = batterie_initiale - (energie_totale_wh / capacite_totale_wh * 100)
# Calcul cumulatif réel de la batterie seconde par seconde
conso_cumulee_wh = np.cumsum(p_interp) * (10 / 3600.0)
batterie_estimee = batterie_initiale - (conso_cumulee_wh / capacite_totale_wh * 100)

# 3. DICHOTOMIE (Takwa) - VERSION ROBUSTE
seuil_securite = 20.0
instant_retour_sec = 1800  # Par défaut : mission OK

try:
    from resolution import dichotomie
    
    def f_bat(t):
        conso_moy = energie_totale_wh / (1800 / 3600)
        conso_t = (conso_moy * t / 3600) / capacite_totale_wh * 100
        return batterie_initiale - conso_t - seuil_securite

    # Vérifier si f(1800) < 0 (batterie sous seuil à la fin)
    if f_bat(1800) < 0:
        # La batterie descend sous 20%, on cherche l'instant exact
        instant_retour_sec = dichotomie(f_bat, 0.1, 1800.0)
    else:
        # La batterie reste au-dessus de 20% toute la mission
        instant_retour_sec = 1800  # Mission OK
        
except Exception as e:
    st.warning(f"Dichotomie: {e}")
    instant_retour_sec = 1800

# --- AFFICHAGE BI ---
col1, col2, col3 = st.columns(3)
col1.metric("⏱️ Retour", f"{instant_retour_sec:.1f} s")
col2.metric("🔋 Énergie", f"{energie_totale_wh:.2f} Wh")
col3.metric("⚡ Puissance max", f"{max(p_interp):.1f} W")

if instant_retour_sec < 1800:
    st.error(f"⚠️ ALERTE ! Retour avant {instant_retour_sec:.1f} s")
else:
    st.success("✅ Mission OK")

fig, ax1 = plt.subplots(figsize=(12, 6))
ax1.plot(t_interp, batterie_estimee, 'b-', linewidth=2, label='Batterie (%)')
ax1.axhline(y=seuil_securite, color='r', linestyle='--', label=f'Seuil {seuil_securite}%')
ax1.axvline(x=instant_retour_sec, color='orange', linestyle=':', label='Retour')
ax1.set_xlabel('Temps (s)')
ax1.set_ylabel('Batterie (%)', color='b')
ax1.legend(loc='upper left')

ax2 = ax1.twinx()
ax2.plot(t_interp, p_interp, color='orange', alpha=0.6, label='Puissance (W)')
ax2.set_ylabel('Puissance (W)', color='orange')
ax2.legend(loc='upper right')

st.pyplot(fig)