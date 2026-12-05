"""
calculator.py : moteur de calcul du simulateur (Mohamed).

Ce fichier ne fait QUE des calculs (aucun affichage). Il assemble le travail
de l'équipe :
  - Asser  : la puissance prédite par l'IA (reçue en entrée, p_mes)
  - Fadhel : interpoler() (Lagrange par morceaux) + energie_wh() (Simpson)
  - Takwa  : instant_retour() (dichotomie) sur l'énergie restante réelle
"""

import numpy as np

from methodes_numeriques import energie_wh, interpoler
from resolution import instant_retour

# Mêmes valeurs que les scénarios de Fadhel et la démo de Takwa
PAS_MESURE_S = 10      # une mesure toutes les 10 s dans le dataset d'Asser
CAPACITE_WH = 60.0     # batterie (Wh)
RESERVE_WH = 10.0      # énergie à garder pour rentrer à la base (Wh)
DUREE_MAX_S = 1800     # 30 min de vol maximum


def etendre_profil(p_mes, duree_s, pas_s=PAS_MESURE_S):
    """
    Une mission du dataset ne dure que ~190 s. Pour simuler un vol de
    `duree_s` secondes, on répète son profil de puissance en boucle.
    """
    p_mes = np.asarray(p_mes, dtype=float)
    n_pts = int(duree_s // pas_s) + 1
    n_pts = max(n_pts, len(p_mes))
    repetitions = int(np.ceil(n_pts / len(p_mes)))
    return np.tile(p_mes, repetitions)[:n_pts]


def energie_cumulee(p, t):
    """
    Énergie consommée (Wh) de 0 à chaque seconde, calculée par Simpson
    (Fadhel) : Simpson exige un nombre impair de points, donc on le calcule
    aux instants pairs puis on relie linéairement les instants impairs.
    """
    p = np.asarray(p, dtype=float)
    t = np.asarray(t, dtype=float)
    ks = np.arange(0, len(p), 2)
    e_pairs = np.zeros(len(ks))
    for i, k in enumerate(ks[1:], start=1):
        e_pairs[i] = energie_wh(p[: k + 1], t[: k + 1])
    return np.interp(np.arange(len(p)), ks, e_pairs)


def calculer_etat_mission(
    p_mes,
    pas_s=PAS_MESURE_S,
    capacite_wh=CAPACITE_WH,
    reserve_wh=RESERVE_WH,
    duree_s=DUREE_MAX_S,
):
    """
    p_mes : puissances (W) prédites par l'IA d'Asser, une toutes les `pas_s` s.
    Renvoie un dictionnaire avec toutes les courbes et résultats.
    """
    p_mes = np.asarray(p_mes, dtype=float)
    if len(p_mes) < 4:
        raise ValueError("Il faut au moins 4 mesures de puissance")
    pas_s = int(pas_s)

    # 1. Profil de puissance sur toute la durée simulée
    p_ext = etendre_profil(p_mes, duree_s, pas_s)
    t_ext = np.arange(len(p_ext)) * pas_s

    # 2. Fadhel : puissance à chaque seconde (Lagrange par morceaux)
    t, p_int = interpoler(t_ext, p_ext)
    p_int = np.clip(p_int, 0.0, None)  # une puissance ne peut pas être négative

    # 3. Fadhel : énergie cumulée par Simpson, puis batterie restante
    e_cum = energie_cumulee(p_int, t)
    restante_wh = np.clip(capacite_wh - e_cum, 0.0, None)
    batterie_pct = 100.0 * restante_wh / capacite_wh
    seuil_pct = 100.0 * reserve_wh / capacite_wh

    # 4. Takwa : instant de demi-tour par dichotomie sur la VRAIE énergie
    #    f(t) = énergie restante - réserve  (positive au départ, négative à la fin)
    def f_brute(instant):
        return capacite_wh - float(np.interp(instant, t, e_cum)) - reserve_wh

    journal = []

    def f_journalisee(instant):
        valeur = f_brute(instant)
        journal.append((float(instant), float(valeur)))
        return valeur

    duree_reelle = float(t[-1])
    if f_brute(duree_reelle) >= 0:
        retour = None      # la batterie tient tout le vol : pas de demi-tour
    elif f_brute(1.0) <= 0:
        retour = 0.0       # la réserve est déjà entamée dès le départ
    else:
        retour = float(instant_retour(f_journalisee, duree_max_s=duree_reelle))

    # 5. Instant où la batterie serait totalement vide (si ça arrive)
    autonomie = None
    if np.any(e_cum >= capacite_wh):
        autonomie = float(t[int(np.argmax(e_cum >= capacite_wh))])

    return {
        "t_mesures": t_ext,
        "puissance_mesures": p_ext,
        "temps": t,
        "puissance_interp": p_int,
        "energie_cumulee_wh": e_cum,
        "energie_totale_wh": float(e_cum[-1]),
        "batterie_pct": batterie_pct,
        "seuil_pct": seuil_pct,
        "instant_retour": retour,
        "autonomie_s": autonomie,
        "puissance_max": float(p_mes.max()),
        "journal_dichotomie": journal,
        "capacite_wh": capacite_wh,
        "reserve_wh": reserve_wh,
    }
