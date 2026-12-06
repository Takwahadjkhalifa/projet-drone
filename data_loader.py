# data_loader.py : source de données du simulateur (Mohamed)
import numpy as np
import pandas as pd
from pathlib import Path

RACINE = Path(__file__).resolve().parent


def charger_donnees_simulation():
    """Génère une mission simulée si le CSV réel d'Asser est absent."""
    rng = np.random.default_rng(0)
    t = np.arange(0, 191, 10)
    return pd.DataFrame({
        "Mission_ID": "SIMULATION",
        "Timestamp": t,
        "Latitude": 0.0,
        "Longitude": 0.0,
        "Altitude_m": 50 + 200 * np.sin(t / 120) ** 2,
        "Speed_m_s": 15 + 10 * np.cos(t / 80),
        "Battery_pct": np.linspace(100, 70, len(t)),
        "Signal_pct": rng.uniform(70, 100, len(t)),
        "Wind_Speed_m_s": 5 + 5 * rng.random(len(t)),
    })


def charger_donnees_reelles(chemin_csv="data/Drone_dataset.csv"):
    """Charge le dataset d'Asser (séparateur ';') s'il existe."""
    p = RACINE / chemin_csv
    if p.exists():
        try:
            return pd.read_csv(p, sep=";", encoding="utf-8-sig")
        except Exception:
            return None
    return None


def get_df_mission():
    """Retourne le DataFrame principal (réel d'Asser, sinon simulé)."""
    df = charger_donnees_reelles()
    if df is None:
        print("⚠️ Dataset réel introuvable, utilisation du mode simulation.")
        df = charger_donnees_simulation()
    return df


def est_simulation(df):
    """True si le DataFrame vient du mode simulation (CSV d'Asser absent)."""
    return "Mission_ID" in df.columns and set(df["Mission_ID"].unique()) == {"SIMULATION"}


def liste_missions(df):
    """Liste des identifiants de mission (ex. M_0001 ... M_0040)."""
    if "Mission_ID" not in df.columns:
        return ["Mission unique"]
    return sorted(df["Mission_ID"].dropna().unique().tolist())


def extraire_mission(df, mission_id):
    """UNE seule mission, triée dans le temps (une mission = un vol)."""
    if "Mission_ID" not in df.columns:
        return df.reset_index(drop=True)
    sous_df = df[df["Mission_ID"] == mission_id]
    return sous_df.sort_values("Timestamp").reset_index(drop=True)


def pas_mesure(df_mission, defaut=10):
    """Pas de temps (s) entre deux mesures, lu dans la colonne Timestamp."""
    try:
        ts = df_mission["Timestamp"]
        if pd.api.types.is_numeric_dtype(ts):
            ecarts = pd.Series(ts.to_numpy(dtype=float)).diff().dropna()
        else:
            ecarts = pd.to_datetime(ts).diff().dt.total_seconds().dropna()
        ecarts = ecarts[ecarts > 0]
        return max(1, int(round(float(ecarts.median())))) if len(ecarts) else defaut
    except Exception:
        return defaut
