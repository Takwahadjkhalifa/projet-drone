"""
Méthodes numériques du projet drone (Fadhel).

- lagrange        : polynôme de Lagrange passant par des points
- interpoler      : puissance à chaque seconde, par Lagrange PAR MORCEAUX
                    (évite le phénomène de Runge quand il y a beaucoup de mesures)
- simpson         : intégrale par la méthode de Simpson composite
- energie_wh      : énergie consommée (Wh) à partir de la puissance (W)

SciPy n'est utilisé que dans les tests, pour vérifier les résultats.
"""

import numpy as np


def lagrange(x_points, y_points, x):
    """Évalue en x le polynôme de Lagrange passant par (x_points, y_points)."""
    n = len(x_points)
    resultat = 0.0
    for i in range(n):
        terme = y_points[i]
        for j in range(n):
            if j != i:
                terme *= (x - x_points[j]) / (x_points[i] - x_points[j])
        resultat += terme
    return resultat


def interpoler(t_mesures, p_mesures, t_fin=None, degre=3):
    """
    Renvoie (t, p) : la puissance estimée à chaque seconde entre 0 et t_fin.

    Lagrange par morceaux : pour chaque instant, on utilise seulement les
    (degre + 1) mesures les plus proches. Un seul polynôme sur toutes les
    mesures oscillerait fortement près des bords (phénomène de Runge).

    t_fin : par défaut, la dernière mesure.
    degre : degré des petits polynômes (3 = cubique).
    """
    t_mesures = np.asarray(t_mesures, dtype=float)
    p_mesures = np.asarray(p_mesures, dtype=float)
    if len(t_mesures) != len(p_mesures):
        raise ValueError("t_mesures et p_mesures doivent avoir la même taille")
    if t_fin is None:
        t_fin = int(t_mesures[-1])

    n = len(t_mesures)
    k = min(degre + 1, n)            
    t = np.arange(0, t_fin + 1)
    p = np.empty(len(t))

    for idx, ti in enumerate(t):
        i = np.searchsorted(t_mesures, ti, side="right") - 1
        debut = int(np.clip(i - (k - 1) // 2, 0, n - k))
        fenetre = slice(debut, debut + k)
        p[idx] = lagrange(t_mesures[fenetre], p_mesures[fenetre], ti)
    return t, p


def simpson(y, h=1.0):
    """Intégrale par Simpson composite. Il faut un nombre IMPAIR de points."""
    y = np.asarray(y, dtype=float)
    n = len(y) - 1                  
    if n < 2 or n % 2 == 1:
        raise ValueError("Il faut un nombre impair de points (au moins 3)")
    s = y[0] + y[-1]
    s += 4 * np.sum(y[1:-1:2])
    s += 2 * np.sum(y[2:-1:2])
    return s * h / 3


def energie_wh(puissance_w, temps_s):
    """Énergie (Wh) consommée : intégrale de la puissance (W) sur le temps (s)."""
    return simpson(puissance_w, h=temps_s[1] - temps_s[0]) / 3600
