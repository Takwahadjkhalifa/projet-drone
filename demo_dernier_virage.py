import time
from resolution import instant_retour

BATTERIE_WH = 60.0
ENERGIE_CONSO = lambda t: 0.2 * t  # 60 Wh consommés en 300 s
def energie_restante(t):
    return BATTERIE_WH - ENERGIE_CONSO(t) - 10  # 10 Wh de réserve pour rentrer

def barre(niveau, largeur=30):
    rempli = int(max(0, niveau) / BATTERIE_WH * largeur)
    return "[" + "█" * rempli + "·" * (largeur - rempli) + "]"

t_retour = instant_retour(energie_restante, duree_max_s=300)
print(f"\n🚁 Mission lancée. Demi-tour calculé à {t_retour:.1f} s\n")

for t in range(0, 301, 10):
    niveau = energie_restante(t)
    message = "Batterie confortable" if t < t_retour - 30 else \
              "Préparez le retour" if t < t_retour else \
              "DEMI-TOUR MAINTENANT"
    print(f"t={t:3d}s {barre(niveau)} {message}")
    time.sleep(0.2)

print("\n✅ Drone rentré à la base.")