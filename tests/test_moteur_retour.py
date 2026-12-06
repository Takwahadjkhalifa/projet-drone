"""Tests du moteur de la version finale (moteur_retour.py). Lancer : pytest"""
import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")

from moteur_retour import (bilan_missions, calibrer_capacite, comparaison_methodes,
                           cumul_trapezes, ecarts_par_drone, grille_demi_tour,
                           robustesse, simuler_vol)

CSV = "data/Drone_dataset.csv"


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(CSV, sep=";", encoding="utf-8-sig")


@pytest.fixture(scope="module")
def mission(df):
    return df[df["Mission_ID"] == "M_0017"].sort_values("Timestamp").reset_index(drop=True)


def test_trapezes_exacts_sur_une_droite():
    # intégrale de y = 2x sur [0, 10] = 100
    y = 2 * np.arange(0, 11, dtype=float)
    assert abs(cumul_trapezes(y)[-1] - 100.0) < 1e-12


def test_calibration_capacite(df):
    cap, pente, r2, nb = calibrer_capacite(df)
    assert nb == 40
    assert abs(pente + 3.011) < 0.01          # -3,011 % par Wh
    assert abs(cap - 33.2) < 0.1
    assert abs(r2 - 0.68) < 0.01


def test_vol_puissance_constante_demi_tour_exact(mission):
    """Puissance 360 W et vitesse 10 m/s constantes : on connait la solution.
    E(t) = 0,1 t Wh ; chemin = 10 t ; retour = 360 x (10 t / 10) / 3600 = 0,1 t.
    f(t) = 30 - 0,1 t - 1,2 x 0,1 t = 0  ->  t = 30 / 0,22 = 136,36 s."""
    g = mission.copy()
    n = len(g)
    r = simuler_vol(g, capacite_wh=30.0, marge=0.2, v_retour=10.0,
                    p_mesures_w=np.full(n, 360.0), vitesses=np.full(n, 10.0))
    assert abs(r["demi_tour_s"] - 30.0 / 0.22) < 0.05


def test_chemin_croissant_et_sans_retombee(mission):
    r = simuler_vol(mission, 33.2, reps=3)
    assert np.all(np.diff(r["chemin_m"]) >= 0)
    assert np.all(np.diff(r["energie_wh"]) >= 0)


def test_pas_de_demi_tour_si_batterie_enorme(mission):
    assert simuler_vol(mission, 500.0)["demi_tour_s"] is None


def test_demi_tour_zero_si_batterie_minuscule(mission):
    assert simuler_vol(mission, 0.01)["demi_tour_s"] == 0.0


def test_plus_de_vitesse_demi_tour_plus_tot(mission):
    lent = simuler_vol(mission, 33.2, d_vitesse=-4.0)["demi_tour_s"]
    rapide = simuler_vol(mission, 33.2, d_vitesse=4.0)["demi_tour_s"]
    assert lent is None or rapide < lent    # lent : la batterie peut tenir tout le vol


def test_plus_de_marge_demi_tour_plus_tot(mission):
    a = simuler_vol(mission, 33.2, marge=0.0)["demi_tour_s"]
    b = simuler_vol(mission, 33.2, marge=0.5)["demi_tour_s"]
    assert b < a


def test_f_change_de_signe_au_demi_tour(mission):
    r = simuler_vol(mission, 33.2)
    t0 = r["demi_tour_s"]
    assert np.interp(t0 - 5, r["t"], r["f"]) > 0 > np.interp(t0 + 5, r["t"], r["f"])


def test_resultat_proche_de_l_interface(mission, df):
    """Valeurs de l'interface de référence (DRN_0050, M_0017, +4,7 m/s)."""
    cap = calibrer_capacite(df)[0]
    ec = float(ecarts_par_drone(df).set_index("Drone_ID").loc["DRN_0050", "Ecart_modele_W"])
    r = simuler_vol(mission, cap, d_vitesse=4.7, ecart_w=ec)
    assert abs(r["demi_tour_s"] - 134) < 4
    assert abs(r["chemin_au_demi_tour"] - 2141) < 40
    assert abs(r["chemin_m"][-1] - 3420) < 20


def test_simpson_et_trapezes_concordent(mission):
    c = comparaison_methodes(simuler_vol(mission, 33.2))
    assert c["ecart_energie_wh"] < 0.01
    assert c["ecart_runge_w"] > 1000          # Lagrange global oscille (Runge)


def test_robustesse_reproductible_et_dans_0_1(mission):
    r = simuler_vol(mission, 33.2)
    v1, p1 = robustesse(mission, 33.2, r["demi_tour_s"], 1.5, n=40)
    v2, p2 = robustesse(mission, 33.2, r["demi_tour_s"], 1.5, n=40)
    assert p1 == p2 and 0.0 <= p1 <= 1.0
    # sans incertitude sur le vent, tous les scénarios sont identiques
    v0, p0 = robustesse(mission, 33.2, r["demi_tour_s"], 0.0, n=5)
    assert np.allclose(v0, v0[0])


def test_grille_heatmap(mission):
    vs, ws, z = grille_demi_tour(mission, 33.2, pas_v=5.0, pas_w=5.0)
    assert z.shape == (len(ws), len(vs)) and np.all(z > 0)


def test_bilan_40_missions(df):
    b = bilan_missions(df, 33.2)
    assert len(b) == 40 and b["Demi_tour_necessaire"].all()
