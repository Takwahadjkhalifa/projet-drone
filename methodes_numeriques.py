"""
Méthodes numériques du projet drone (Fadhel).

- lagrange   : polynôme de Lagrange passant par des points
- interpoler : puissance à chaque seconde, par Lagrange PAR MORCEAUX
               (évite le phénomène de Runge quand il y a beaucoup de mesures)
- simpson    : intégrale par la méthode de Simpson composite
- energie_wh : énergie consommée (Wh) à partir de la puissance (W)
"""

import numpy as np


def _trapeze(y, dx):
    """Trapèzes (compatible NumPy 1.x et 2.x : np.trapz a été supprimé en 2.x)."""
    y = np.asarray(y, dtype=float)
    return float(np.sum((y[1:] + y[:-1]) / 2.0) * dx)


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
    (degre + 1) mesures les plus proches (évite le phénomène de Runge).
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
    """
    Énergie (Wh) consommée : intégrale de la puissance (W) sur le temps (s).
    - nombre impair de points  -> Simpson pur
    - nombre pair de points    -> Simpson sur les n-1 premiers points
                                  + un trapèze sur le dernier intervalle
                                  (aucune donnée n'est perdue)
    - moins de 3 points        -> trapèze
    """
    p = np.asarray(puissance_w, dtype=float)
    t = np.asarray(temps_s, dtype=float)
    if len(p) != len(t):
        raise ValueError("puissance_w et temps_s doivent avoir la même taille")
    if len(p) < 2:
        return 0.0
    h = t[1] - t[0]
    if len(p) < 3:
        return _trapeze(p, h) / 3600.0
    if len(p) % 2 == 1:
        return simpson(p, h=h) / 3600.0
    e_simpson = simpson(p[:-1], h=h) if len(p) - 1 >= 3 else _trapeze(p[:-1], h)
    e_dernier = (p[-2] + p[-1]) / 2.0 * h
    return (e_simpson + e_dernier) / 3600.0
