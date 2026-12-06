"""
moteur_retour.py : moteur de la version finale du simulateur de retour.

Il fusionne le travail de l'équipe :
  - IA (Asser)            : puissance prédite par régression linéaire
  - Lagrange / Simpson    : conservés pour la comparaison et la validation
  - PCHIP + trapèzes      : interpolation et intégration utilisées pour le vol réel
  - Dichotomie (Takwa)    : instant de demi-tour, racine de f(t) = 0

Aucun affichage ici : uniquement des calculs, testés dans tests/test_moteur_retour.py.

Modèle de retour :
    chemin(t)    = intégrale de la vitesse (trapèzes)
    E(t)         = énergie consommée depuis le décollage (trapèzes sur la puissance)
    E_retour(t)  = P_moy(t) x (chemin(t) / v_retour)      [Wh]
    f(t)         = capacité - E(t) - (1 + marge) x E_retour(t)
Le demi-tour est la racine de f (dichotomie). C'est une borne haute : le retour
direct est toujours plus court que le chemin déjà parcouru.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from methodes_numeriques import energie_wh, lagrange
from modele import TARGET, charger_modele
from resolution import dichotomie

PAS_S = 10                 # une mesure toutes les 10 s
P_MIN_W = 50.0             # plancher physique de la puissance (dataset d'Asser)
MARGE_DEFAUT = 0.20
SEED = 42


# --------------------------------------------------------------------- utilitaires
def cumul_trapezes(y, dx=1.0):
    """Intégrale cumulée par trapèzes (même taille que y, commence à 0)."""
    y = np.asarray(y, dtype=float)
    return np.concatenate([[0.0], np.cumsum((y[1:] + y[:-1]) / 2.0 * dx)])


def predire_df(df, d_vitesse=0.0, d_vent=0.0):
    """Puissance prédite par l'IA, après décalage global de vitesse et de vent."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        modele, features = charger_modele()
    x = df.copy()
    x["Speed_m_s"] = x["Speed_m_s"] + d_vitesse
    x["Wind_Speed_m_s"] = x["Wind_Speed_m_s"] + d_vent
    x["Wind_Speed_m_s"] = x["Wind_Speed_m_s"].clip(lower=0.0)
    return np.clip(modele.predict(x[features].fillna(0.0)), P_MIN_W, None)


# --------------------------------------------------------------------- calibration
def calibrer_capacite(df):
    """
    Capacité de la batterie estimée sur TOUTES les missions.

    Pour chaque mesure, on met en regard l'énergie déjà consommée (trapèzes sur
    la puissance mesurée, en Wh) et le pourcentage de batterie. La pente de la
    droite est en % par Wh : capacité = 100 / |pente|.
    Renvoie (capacite_wh, pente_pct_par_wh, r2, nb_missions).
    """
    e_tout, b_tout = [], []
    for _, g in df.groupby("Mission_ID"):
        g = g.sort_values("Timestamp")
        e_tout += list(cumul_trapezes(g[TARGET].to_numpy(float), PAS_S) / 3600.0)
        b_tout += list(g["Battery_pct"].to_numpy(float))
    e, b = np.array(e_tout), np.array(b_tout)
    pente, ordonnee = np.polyfit(e, b, 1)
    r2 = float(np.corrcoef(e, b)[0, 1] ** 2)
    return float(100.0 / abs(pente)), float(pente), r2, int(df["Mission_ID"].nunique())


def ecarts_par_drone(df):
    """
    Tableau de la flotte : écart moyen du modèle (mesuré - prédit) par drone.
    La « correction propre au drone » ajoute cet écart à la prédiction.
    """
    d = df.copy()
    d["pred"] = predire_df(d)
    d["ecart"] = d[TARGET] - d["pred"]
    return (d.groupby("Drone_ID")
              .agg(Missions=("Mission_ID", "nunique"),
                   Ecart_modele_W=("ecart", "mean"),
                   Batterie_moy_pct=("Battery_pct", "mean"),
                   Puissance_mesuree_moy_W=(TARGET, "mean"))
              .round(1)
              .reset_index())


# --------------------------------------------------------------------- simulation
def _profil_vol(g, reps):
    """Répète le cycle de la mission `reps` fois (le dernier point sert à fermer le cycle)."""
    n = len(g)
    return np.tile(np.arange(n), reps)  # indices dans le cycle


def simuler_vol(g, capacite_wh, d_vitesse=0.0, d_vent=0.0, correction_wh=0.0,
                marge=MARGE_DEFAUT, v_retour=None, reps=1, ecart_w=0.0,
                p_mesures_w=None, vitesses=None):
    """
    Simule un vol réel (une mission g, triée dans le temps).

    g          : DataFrame d'une mission (colonnes du dataset d'Asser)
    ecart_w    : écart moyen du modèle pour ce drone (mesuré - prédit, en W), ajouté si correction voulue
    p_mesures_w: puissances à utiliser à la place de l'IA (utile pour les tests)
    vitesses   : vitesses (m/s) à utiliser à la place de la colonne Speed_m_s
                 (le tableau modifiable de l'interface)
    Renvoie un dictionnaire de courbes (une valeur par seconde) et de résultats.
    """
    g = g.reset_index(drop=True)
    n = len(g)
    if n < 4:
        raise ValueError("Il faut au moins 4 mesures")
    cycle_s = n * PAS_S

    if p_mesures_w is None:
        p_cycle = predire_df(g, d_vitesse, d_vent) + ecart_w
    else:
        p_cycle = np.asarray(p_mesures_w, dtype=float) + ecart_w
    p_cycle = np.clip(p_cycle, P_MIN_W, None)
    v_cycle = np.asarray(g["Speed_m_s"] if vitesses is None else vitesses, dtype=float)
    w_cycle = g["Wind_Speed_m_s"].to_numpy(float)

    # profil répété : l'instant 0 de chaque nouveau cycle suit la dernière mesure
    p_mes = np.tile(p_cycle, reps)
    v_mes = np.tile(v_cycle, reps)
    w_mes = np.tile(w_cycle, reps)
    t_mes = np.arange(len(p_mes)) * float(PAS_S)
    t = np.arange(0, int(t_mes[-1]) + 1, dtype=float)      # 1 point par seconde

    # interpolation PCHIP : monotone par morceaux, pas d'oscillation de Runge
    p = PchipInterpolator(t_mes, p_mes)(t)
    v = PchipInterpolator(t_mes, v_mes)(t)

    e_cum = cumul_trapezes(p) / 3600.0            # Wh consommés depuis le décollage
    chemin = cumul_trapezes(v)                    # m, intégrale de la vitesse
    if v_retour is None:
        v_retour = float(np.mean(v_cycle))
    v_retour = max(float(v_retour), 0.1)

    # énergie du retour : puissance moyenne depuis le décollage x temps de retour
    p_moy = np.where(t > 0, e_cum * 3600.0 / np.maximum(t, 1.0), p[0])
    t_retour = chemin / v_retour
    e_retour = p_moy * t_retour / 3600.0
    f = capacite_wh - e_cum - (1.0 + marge) * e_retour

    def f_t(instant):
        return float(np.interp(instant, t, f))

    journal = []

    def f_journalisee(instant):
        valeur = f_t(instant)
        journal.append((float(instant), valeur))
        return valeur

    t_fin = float(t[-1])
    if f_t(t_fin) >= 0:
        demi_tour = None                 # la batterie tient tout le vol
    elif f_t(1.0) <= 0:
        demi_tour = 0.0                  # la réserve est déjà entamée au départ
    else:
        demi_tour = float(dichotomie(f_journalisee, 1.0, t_fin, tol=1e-3))

    res = {
        "t": t, "t_mesures": t_mes, "p_mesures_modele": p_mes, "v_mesures": v_mes,
        "w_mesures": w_mes, "puissance": p, "vitesse": v, "vent": np.interp(t, t_mes, w_mes),
        "energie_wh": e_cum, "chemin_m": chemin, "energie_retour_wh": e_retour,
        "temps_retour_s": t_retour, "f": f, "demi_tour_s": demi_tour,
        "journal": journal, "capacite_wh": capacite_wh, "marge": marge,
        "v_retour": v_retour, "cycle_s": cycle_s, "reps": reps,
        "batterie_pct": np.clip(100.0 * (capacite_wh - e_cum) / capacite_wh, 0.0, 100.0),
    }
    if demi_tour is not None:
        res["energie_au_demi_tour"] = f_t_interp(t, e_cum, demi_tour)
        res["chemin_au_demi_tour"] = f_t_interp(t, chemin, demi_tour)
        res["retour_seul_wh"] = f_t_interp(t, e_retour, demi_tour)
        res["retour_marge_wh"] = (1.0 + marge) * res["retour_seul_wh"]
        res["temps_retour_au_demi_tour"] = f_t_interp(t, t_retour, demi_tour)
    return res


def f_t_interp(t, y, instant):
    return float(np.interp(instant, t, y))


def demi_tour_min(g, capacite_wh, d_vitesse, d_vent, **kw):
    """Temps de demi-tour en minutes (None si la batterie tient tout le vol)."""
    r = simuler_vol(g, capacite_wh, d_vitesse=d_vitesse, d_vent=d_vent, **kw)
    return None if r["demi_tour_s"] is None else r["demi_tour_s"] / 60.0


def grille_demi_tour(g, capacite_wh, pas_v=1.0, pas_w=1.0, bornes=5.0, **kw):
    """
    Temps de demi-tour (min) pour une grille de décalages de vitesse et de vent.
    Si la batterie tient tout le vol, la valeur est plafonnée à la durée simulée.
    """
    vs = np.arange(-bornes, bornes + 1e-9, pas_v)
    ws = np.arange(-bornes, bornes + 1e-9, pas_w)
    z = np.zeros((len(ws), len(vs)))
    for j, dw in enumerate(ws):
        for i, dv in enumerate(vs):
            r = simuler_vol(g, capacite_wh, d_vitesse=dv, d_vent=dw, **kw)
            z[j, i] = (r["t"][-1] if r["demi_tour_s"] is None else r["demi_tour_s"]) / 60.0
    return vs, ws, z


# --------------------------------------------------------------------- robustesse
def robustesse(g, capacite_wh, instant_ref_s, sigma_vent, d_vitesse=0.0, d_vent=0.0,
               n=200, seed=SEED, **kw):
    """
    Monte Carlo : le vent réel s'écarte du vent prévu (loi normale d'écart-type sigma).
    Pour chaque scénario, on mesure l'énergie restante à l'instant de référence,
    après réserve et retour : f(t_ref). Positive = le drone rentre à temps.
    Renvoie (liste des f(t_ref), part des scénarios qui tiennent).
    """
    rng = np.random.default_rng(seed)
    valeurs = []
    for _ in range(n):
        dw = d_vent + rng.normal(0.0, sigma_vent)
        r = simuler_vol(g, capacite_wh, d_vitesse=d_vitesse, d_vent=dw, **kw)
        valeurs.append(float(np.interp(instant_ref_s, r["t"], r["f"])))
    valeurs = np.array(valeurs)
    return valeurs, float(np.mean(valeurs >= 0.0))


# --------------------------------------------------------------------- validation
def comparaison_methodes(res):
    """
    Compare les méthodes du cours sur le vol simulé :
      - écart maximal Lagrange global / PCHIP (phénomène de Runge)
      - énergie totale : trapèzes, Simpson (Fadhel)
    """
    t_m, p_m = res["t_mesures"], res["p_mesures_modele"]
    p_pchip = res["puissance"]
    # Lagrange global sur toutes les mesures du vol (un seul polynôme)
    p_lag = np.array([lagrange(t_m, p_m, ti) for ti in res["t"]])
    ecart_runge = float(np.max(np.abs(p_lag - p_pchip)))

    p = res["puissance"]
    e_trap = float(cumul_trapezes(p)[-1] / 3600.0)
    # Simpson exige un nombre impair de points : energie_wh s'en occupe
    e_simp = float(energie_wh(p, res["t"]))
    return {"ecart_runge_w": ecart_runge, "energie_trapezes_wh": e_trap,
            "energie_simpson_wh": e_simp, "ecart_energie_wh": abs(e_trap - e_simp)}


def resume_flotte(df):
    """Nombre de drones et de missions (pour les libellés de l'interface)."""
    return (df.groupby("Drone_ID")["Mission_ID"].nunique()
              .rename("Missions").reset_index())


# --------------------------------------------------------------------- BI
def bilan_missions(df, capacite_wh, marge=MARGE_DEFAUT, d_vitesse=0.0, d_vent=0.0,
                   correction=False, ecarts=None):
    """
    BI : applique le moteur à CHAQUE mission du dataset (une ligne par mission).
    ecarts : Series Drone_ID -> écart du modèle (W), utilisée si correction=True.
    """
    lignes = []
    for mission_id, g in df.groupby("Mission_ID", sort=True):
        g = g.sort_values("Timestamp").reset_index(drop=True)
        drone = g["Drone_ID"].iloc[0]
        ec = float(ecarts.get(drone, 0.0)) if (correction and ecarts is not None) else 0.0
        r = simuler_vol(g, capacite_wh, d_vitesse=d_vitesse, d_vent=d_vent,
                        marge=marge, ecart_w=ec)
        dt = r["demi_tour_s"]
        lignes.append({
            "Mission_ID": mission_id,
            "Drone_ID": drone,
            "Operator_ID": g["Operator_ID"].iloc[0],
            "Puissance_moy_W": float(r["puissance"].mean()),
            "Puissance_max_W": float(r["puissance"].max()),
            "Energie_Wh": float(r["energie_wh"][-1]),
            "Chemin_m": float(r["chemin_m"][-1]),
            "Demi_tour_necessaire": dt is not None,
            "Demi_tour_s": np.nan if dt is None else dt,
        })
    return pd.DataFrame(lignes)
