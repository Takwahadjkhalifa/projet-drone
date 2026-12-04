def dichotomie(f, a, b, tol=1e-3, max_iter=100):
    """
    Cherche t tel que f(t) = 0 dans l'intervalle [a, b].
    Condition : f(a) et f(b) doivent être de signes opposés.
    """
    fa = f(a)
    fb = f(b)
    if fa * fb > 0:
        raise ValueError("f doit changer de signe entre a et b")

    for _ in range(max_iter):
        c = (a + b) / 2
        fc = f(c)

        # Arrêt : soit f(c) est presque nul, soit l'intervalle est assez petit
        if abs(fc) < tol or (b - a) / 2 < tol:
            return c

        # On garde la moitié de l'intervalle où f change de signe
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc

    return (a + b) / 2


def instant_retour(energie_restante, duree_max_s=300):
    """
    Renvoie l'instant t (en secondes) où l'énergie restante s'annule.
    energie_restante(t) doit être positive au début et négative à la fin.
    """
    return dichotomie(energie_restante, 1, duree_max_s)