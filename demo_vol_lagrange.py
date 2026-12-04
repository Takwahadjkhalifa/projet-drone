import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import lagrange
from resolution import instant_retour

t_mesures = np.arange(0, 301, 30)
p_mesures = 150 + 0.05 * t_mesures + 10 * np.sin(t_mesures / 40)

poly = lagrange(t_mesures, p_mesures)
t = np.linspace(0, 300, 500)

t_retour = instant_retour(lambda s: 165 - poly(s), duree_max_s=300)

plt.plot(t, poly(t), label="Polynôme de Lagrange")
plt.scatter(t_mesures, p_mesures, color="black", label="Mesures")
plt.axvline(t_retour, color="red", linestyle="--", label=f"Demi-tour {t_retour:.0f} s")
plt.xlabel("Temps (s)")
plt.ylabel("Puissance (W)")
plt.legend()
plt.show()