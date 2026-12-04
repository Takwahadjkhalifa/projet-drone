import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(page_title="Drone Battery", layout="wide")
st.title("🚁 Simulateur Drone - Mohammed")
st.markdown("Interface de test et d'assemblage")

# --- DONNÉES SIMULÉES (Fonctionne toujours) ---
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

# --- TENTATIVE DE CHARGEMENT DU VRAI MODÈLE ---
model_loaded = False
try:
    import joblib
    from modele import predire_puissance
    
    racine = Path(__file__).resolve().parent
    chemin_modele = racine / "modele_ML_drone.joblib"
    
    if chemin_modele.exists():
        bundle = joblib.load(chemin_modele)
        model = bundle.get("model") if isinstance(bundle, dict) else bundle
        
        if model is not None:
            df_mission["puissance_predite_W"] = predire_puissance(df_mission)
            model_loaded = True
            st.sidebar.success("✅ Vrai modèle IA chargé")
        else:
            raise ValueError("Modèle vide")
    else:
        raise FileNotFoundError("Fichier .joblib manquant")
        
except Exception as e:
    st.sidebar.warning(f"⚠️ Modèle IA indisponible. Mode simulation activé.")
    
    alt = df_mission["Altitude_m"]
    spd = df_mission["Speed_m_s"]
    wind = df_mission["Wind_Speed_m_s"]
    
    df_mission["puissance_predite_W"] = (
        120 + 
        1.8 * spd + 0.45 * (spd ** 2) + 
        2.2 * wind + 0.02 * alt
    ).clip(50, 600)

# --- CALCULS NUMÉRIQUES ---
p_mes = df_mission["puissance_predite_W"].values
t_interp = np.arange(len(p_mes), dtype=float)
p_interp = p_mes

energie_cumulee_wh = np.cumsum(p_interp) * (10 / 3600.0)

capacite_totale_wh = 500.0
batterie_initiale = 100.0
batterie_estimee = batterie_initiale - (energie_cumulee_wh / capacite_totale_wh * 100)

seuil_securite = 20.0
idx_retour = np.where(batterie_estimee <= seuil_securite)[0]
instant_retour_sec = int(idx_retour[0] * 10) if len(idx_retour) > 0 else 1800

# --- AFFICHAGE BI ---
col1, col2, col3 = st.columns(3)
col1.metric("⏱️ Retour conseillé", f"{instant_retour_sec} s")
col2.metric("🔋 Batterie fin", f"{max(batterie_estimee[-1], 0):.1f}%")
col3.metric("⚡ Puissance max", f"{max(p_interp):.1f} W")

if len(idx_retour) > 0:
    st.error(f"⚠️ ALERTE ! Retour impératif avant {instant_retour_sec} s")
else:
    st.success("✅ Mission réalisable avec marge")

fig, ax1 = plt.subplots(figsize=(12, 6))
ax1.plot(t_interp*10, batterie_estimee, 'b-', linewidth=2, label='Batterie (%)')
ax1.axhline(y=seuil_securite, color='r', linestyle='--', label=f'Seuil {seuil_securite}%')
ax1.axvline(x=instant_retour_sec, color='orange', linestyle=':', label='Retour')
ax1.set_xlabel('Temps (s)')
ax1.set_ylabel('Batterie (%)', color='b')
ax1.legend(loc='upper left')
ax1.tick_params(axis='y', labelcolor='b')

ax2 = ax1.twinx()
ax2.plot(t_interp*10, p_interp, color='orange', alpha=0.6, label='Puissance (W)')
ax2.set_ylabel('Puissance (W)', color='orange')
ax2.legend(loc='upper right')
ax2.tick_params(axis='y', labelcolor='orange')

st.pyplot(fig)