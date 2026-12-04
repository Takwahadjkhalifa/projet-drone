"""
Méthodes numériques du projet drone (Fadhel).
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
    """Interpolation par morceaux de Lagrange."""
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
    """Intégrale par Simpson composite. Nombre IMPAIR de points requis."""
    y = np.asarray(y, dtype=float)
    n = len(y) - 1                  
    if n < 2 or n % 2 == 1:
        raise ValueError("Il faut un nombre impair de points (au moins 3)")
    s = y[0] + y[-1]
    s += 4 * np.sum(y[1:-1:2])
    s += 2 * np.sum(y[2:-1:2])
    return s * h / 3

def energie_wh(puissance_w, temps_s):
    """Énergie (Wh) consommée via Simpson."""
    # On s'assure d'avoir un nombre impair de points pour Simpson
    if len(puissance_w) % 2 == 0:
        puissance_w = puissance_w[:-1] 
        temps_s = temps_s[:-1]
        
    if len(puissance_w) < 3:
        return np.trapz(puissance_w, dx=temps_s[1]-temps_s[0]) / 3600
        
    return simpson(puissance_w, h=temps_s[1] - temps_s[0]) / 3600