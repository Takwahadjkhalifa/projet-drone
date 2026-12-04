"""Graphiques pour le rapport (Fadhel). Lancer : python figures_fadhel.py"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from methodes_numeriques_fadhel import lagrange, interpoler, energie_wh
from scenarios_fadhel import SCENARIOS, puissance_vraie, energie_jusqua, instant_reserve

BLEU, ORANGE, GRIS, TEXTE, TEXTE2 = "#257de0", "#f47230", "#9c9c9c", "#1f1f1f", "#6b6b6b"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXTE2,
    "xtick.color": TEXTE2, "ytick.color": TEXTE2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
    "grid.linewidth": 0.8, "legend.frameon": False,
})

# ---------- Figure 1 : phénomène de Runge ----------
params = SCENARIOS["Vent fort"]
DUREE = 600
t = np.arange(0, DUREE + 1)
p_vrai = puissance_vraie(t, **params)
t_mes = np.arange(0, DUREE + 1, 30)                 # 21 mesures
rng = np.random.default_rng(0)
p_mes = puissance_vraie(t_mes, **params) + rng.normal(0, 2, len(t_mes))   # bruit capteur simulé ±2 W
p_global = np.array([lagrange(t_mes, p_mes, ti) for ti in t])
_, p_morceaux = interpoler(t_mes, p_mes)

fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
ax.plot(t, p_vrai, color=GRIS, lw=4, alpha=0.5, label="Puissance réelle", zorder=1)
ax.plot(t, p_global, color=ORANGE, lw=2, label="Lagrange global (21 points, degré 20)", zorder=2)
ax.plot(t, p_morceaux, color=BLEU, lw=2, label="Lagrange par morceaux (degré 3)", zorder=3)
ax.scatter(t_mes, p_mes, s=36, color=TEXTE, edgecolor="white", linewidth=1.5, zorder=4, label="Mesures toutes les 30 s (bruit capteur simulé ±2 W)")
ymin, ymax = p_vrai.min() - 30, p_vrai.max() + 30
ax.set_ylim(ymin, ymax)
ax.set_xlim(0, DUREE)
ax.set_xlabel("Temps (s)")
ax.set_ylabel("Puissance (W)")
pic = np.max(np.abs(p_global - p_vrai))
ax.annotate(f"Écart jusqu'à {pic:,.0f} W\n(la courbe sort du cadre)".replace(",", " "),
            xy=(12, ymin + 2), xytext=(60, ymin + 12), color=TEXTE, fontsize=10,
            arrowprops=dict(arrowstyle="-", color=TEXTE2, lw=1))
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=9.5)
ax.set_title("Phénomène de Runge : avec 21 mesures bruitées, un seul polynôme explose aux bords", loc="left", color=TEXTE, fontsize=12)
fig.tight_layout()
fig.savefig("figure_runge.png")
print(f"figure_runge.png  (écart max global {pic:.0f} W, par morceaux {np.max(np.abs(p_morceaux - p_vrai)):.2f} W)")

# ---------- Figure 2 : énergie restante et demi-tour ----------
fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
couleurs = {"Vol normal": BLEU, "Vent fort": ORANGE}
for nom, c in couleurs.items():
    prm = SCENARIOS[nom]
    t2 = np.arange(0, 1801)
    t_m = np.arange(0, 1801, 30)
    t_i, p_i = interpoler(t_m, puissance_vraie(t_m, **prm))
    ks = np.arange(0, 1801, 2)
    restante = [prm["batterie_wh"] - energie_jusqua(p_i, t_i, k) for k in ks]
    ax.plot(ks / 60, restante, color=c, lw=2, label=nom)
    t_ret = instant_reserve(p_i, t_i, prm["batterie_wh"], prm["reserve_wh"])
    ax.scatter([t_ret / 60], [prm["reserve_wh"]], s=64, color=c, edgecolor="white", linewidth=2, zorder=5)
    ax.annotate(f"{nom} : demi-tour à {t_ret / 60:.1f} min", xy=(t_ret / 60, prm["reserve_wh"]),
                xytext=(t_ret / 60 + 1, prm["reserve_wh"] + (8 if nom == "Vol normal" else 16)),
                color=TEXTE, fontsize=10, arrowprops=dict(arrowstyle="-", color=TEXTE2, lw=1))
ax.axhline(10, color=TEXTE2, lw=1, ls="--")
ax.text(24.7, 11, "Réserve de sécurité : 10 Wh", ha="right", color=TEXTE2, fontsize=9.5)
ax.set_xlim(0, 25); ax.set_ylim(0, 62)
ax.set_xlabel("Temps de vol (min)")
ax.set_ylabel("Énergie restante (Wh)")
ax.legend(loc="upper right", fontsize=9.5)
ax.set_title("Énergie restante (batterie 60 Wh), calculée par Simpson", loc="left", color=TEXTE, fontsize=12)
fig.tight_layout()
fig.savefig("figure_energie.png")
print("figure_energie.png")
