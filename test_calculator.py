"""Tests de calculator.py (Mohamed). Lancer : pytest  (ou : python test_calculator.py)"""
import numpy as np

from calculator import calculer_etat_mission, etendre_profil
from methodes_numeriques import energie_wh


def test_energie_puissance_constante():
    # 360 W pendant 1800 s = 0,1 Wh/s -> 180 Wh (Simpson exact sur une constante)
    t = np.arange(0, 1801)
    assert abs(energie_wh(np.full(len(t), 360.0), t) - 180.0) < 1e-9


def test_energie_nombre_pair_de_points_ne_perd_rien():
    t = np.arange(0, 10)            # 10 points -> 9 s
    assert abs(energie_wh(np.full(10, 360.0), t) - 0.9) < 1e-9


def test_retour_exact_puissance_constante():
    # 60 - 0,1*t - 10 = 0  ->  t = 500 s
    res = calculer_etat_mission(np.full(20, 360.0), pas_s=10, capacite_wh=60,
                                reserve_wh=10, duree_s=1800)
    assert abs(res["instant_retour"] - 500.0) < 1.0


def test_pas_de_retour_si_batterie_suffisante():
    res = calculer_etat_mission(np.full(20, 100.0), capacite_wh=100,
                                reserve_wh=10, duree_s=1800)
    assert res["instant_retour"] is None


def test_retour_immediat_si_capacite_inferieure_a_la_reserve():
    res = calculer_etat_mission(np.full(20, 300.0), capacite_wh=8, reserve_wh=10)
    assert res["instant_retour"] == 0.0


def test_batterie_jamais_negative_ni_au_dessus_de_100():
    res = calculer_etat_mission(np.full(20, 500.0), capacite_wh=20, reserve_wh=5)
    assert res["batterie_pct"].min() >= 0.0
    assert res["batterie_pct"].max() <= 100.0 + 1e-9
    assert res["autonomie_s"] is not None


def test_etendre_profil_repete_la_mission():
    p = np.arange(5, dtype=float)
    ext = etendre_profil(p, duree_s=100, pas_s=10)
    assert len(ext) == 11 and ext[5] == p[0]


def test_analyser_missions_une_ligne_par_mission():
    import pandas as pd
    from calculator import analyser_missions
    df = pd.DataFrame({
        "Mission_ID": ["A"] * 20 + ["B"] * 20,
        "Drone_ID": ["D1"] * 20 + ["D2"] * 20,
        "Operator_ID": ["O1"] * 40,
        "Timestamp": list(range(0, 200, 10)) * 2,
    })
    p = np.array([360.0] * 20 + [100.0] * 20)      # A gourmande, B économe
    tab = analyser_missions(df, p, pas_s=10, capacite_wh=60, reserve_wh=10, duree_s=1800)
    assert list(tab["Mission_ID"]) == ["A", "B"]
    assert bool(tab.loc[0, "Demi_tour_necessaire"]) and not bool(tab.loc[1, "Demi_tour_necessaire"])
    assert abs(tab.loc[0, "Demi_tour_s"] - 500.0) < 1.0


if __name__ == "__main__":
    for nom, fonction in list(globals().items()):
        if nom.startswith("test_"):
            fonction()
            print("OK ", nom)
    print("Tous les tests sont passés.")
