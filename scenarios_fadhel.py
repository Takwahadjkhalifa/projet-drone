"""
Jour 5 (Fadhel) : vérifier les méthodes numériques sur trois scénarios.

    python scenarios_fadhel.py

Pour chaque scénario :
  1. on simule la "vraie" puissance seconde par seconde ;
  2. on ne garde qu'une mesure toutes les 30 s (comme le drone) ;
  3. on reconstruit la puissance avec interpoler() (Lagrange par morceaux) ;
  4. on calcule l'énergie avec energie_wh() (Simpson) et on la compare
     à l'énergie "vraie" et à SciPy ;
  5. on cherche l'instant où l'énergie restante atteint la réserve
     (dichotomie simple, pour contrôler le résultat de Takwa).

La loi de puissance est celle de donnees.py (Asser) :
    puissance = 100 + 5*vent + 40*charge + 0.3*altitude
Quand le modèle d'Asser est prêt, remplacer puissance_vraie() par
predire_puissance(modele, vent, charge, altitude).
"""

import numpy as np
from scipy.integrate import simpson as simpson_scipy

from methodes_numeriques_fadhel import interpoler, energie_wh

DUREE_S = 1800        # 30 min de vol maximum
PAS_MESURE_S = 30     # une mesure toutes les 30 s

SCENARIOS = {
    "Vol normal":             dict(vent=3.0, rafale=1.0, charge=1.0, altitude=50, batterie_wh=60, reserve_wh=10),
    "Vent fort":              dict(vent=9.0, rafale=3.0, charge=1.0, altitude=50, batterie_wh=60, reserve_wh=10),
    "Batterie presque vide":  dict(vent=3.0, rafale=1.0, charge=1.0, altitude=50, batterie_wh=20, reserve_wh=10),
}


def puissance_vraie(t, vent, rafale, charge, altitude, **_):
    """Puissance (W) à l'instant t, avec un vent qui varie (rafales)."""
    vent_t = vent + rafale * np.sin(2 * np.pi * t / 600) + 0.5 * rafale * np.sin(2 * np.pi * t / 170)
    return 100 + 5 * vent_t + 40 * charge + 0.3 * altitude


def energie_jusqua(p, t, k):
    """Énergie (Wh) consommée de 0 à k secondes (Simpson veut k pair)."""
    k = int(k) - int(k) % 2
    return 0.0 if k == 0 else energie_wh(p[:k + 1], t[:k + 1])


def instant_reserve(p, t, batterie_wh, reserve_wh):
    """Dichotomie : premier instant (s) où l'énergie restante = réserve."""
    f = lambda k: batterie_wh - energie_jusqua(p, t, k) - reserve_wh
    a, b = 0, len(t) - 1
    if f(b) > 0:
        return None                  # la batterie tient tout le vol
    while b - a > 2:
        c = (a + b) // 2
        if f(c) > 0:
            a = c
        else:
            b = c
    return a


def analyser(nom, params):
    t = np.arange(0, DUREE_S + 1)
    p_vrai = puissance_vraie(t, **params)

    t_mes = np.arange(0, DUREE_S + 1, PAS_MESURE_S)
    p_mes = puissance_vraie(t_mes, **params)
    t_int, p_int = interpoler(t_mes, p_mes)

    e_vrai = simpson_scipy(p_vrai, dx=1.0) / 3600
    e_fadhel = energie_wh(p_int, t_int)
    e_scipy = simpson_scipy(p_int, dx=1.0) / 3600
    err_interp = np.max(np.abs(p_int - p_vrai))
    t_ret = instant_reserve(p_int, t_int, params["batterie_wh"], params["reserve_wh"])

    print(f"\n=== {nom} ===")
    print(f"  Puissance moyenne            : {p_vrai.mean():7.1f} W")
    print(f"  Écart max interpolation      : {err_interp:7.3f} W")
    print(f"  Énergie sur 30 min (vraie)   : {e_vrai:7.3f} Wh")
    print(f"  Énergie sur 30 min (Fadhel)  : {e_fadhel:7.3f} Wh   écart {abs(e_fadhel - e_vrai):.4f} Wh")
    print(f"  Énergie sur 30 min (SciPy)   : {e_scipy:7.3f} Wh   écart {abs(e_fadhel - e_scipy):.1e} Wh")
    if t_ret is None:
        print("  Demi-tour                    : pas nécessaire sur 30 min")
    else:
        print(f"  Demi-tour (énergie = réserve): {t_ret} s  ({t_ret / 60:.1f} min)")
    return dict(nom=nom, e_vrai=e_vrai, e_fadhel=e_fadhel, e_scipy=e_scipy,
                err_interp=err_interp, t_retour=t_ret)


if __name__ == "__main__":
    resultats = [analyser(nom, params) for nom, params in SCENARIOS.items()]
    ok = all(abs(r["e_fadhel"] - r["e_scipy"]) < 1e-9 and
             abs(r["e_fadhel"] - r["e_vrai"]) < 0.01 for r in resultats)
    print("\nBilan :", "OK, les trois scénarios sont cohérents" if ok else "PROBLÈME à examiner")
