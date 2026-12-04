import numpy as np
import matplotlib.pyplot as plt
from resolution import instant_retour

energie = lambda t: 50 - 0.2 * t
t_retour = instant_retour(energie, duree_max_s=300)
print(f"Instant de retour : {t_retour:.1f} s")

t = np.linspace(0, 300, 200)
plt.plot(t, energie(t), label="Énergie restante")
plt.axvline(t_retour, color="red", linestyle="--", label="Demi-tour")
plt.xlabel("Temps (s)")
plt.ylabel("Énergie (Wh)")
plt.legend()
plt.show()