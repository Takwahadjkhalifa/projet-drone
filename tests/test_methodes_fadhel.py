import numpy as np
import pytest
from scipy.integrate import simpson as simpson_scipy
from scipy.interpolate import BarycentricInterpolator

from methodes_numeriques_fadhel import lagrange, interpoler, simpson, energie_wh


# ---------- Lagrange ----------

def test_lagrange_passe_par_les_points():
    x = [0, 30, 60, 90]
    y = [200, 210, 205, 220]
    for xi, yi in zip(x, y):
        assert abs(lagrange(x, y, xi) - yi) < 1e-9


def test_lagrange_compare_scipy():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([1.0, 3.0, 2.0, 5.0])
    poly = BarycentricInterpolator(x, y)   # même polynôme que Lagrange
    for xi in [0.5, 1.7, 2.9]:
        assert abs(lagrange(x, y, xi) - poly(xi)) < 1e-9


# ---------- Interpolation par morceaux ----------

def test_interpoler_taille_et_points_mesures():
    t_mes = np.arange(0, 301, 30)
    p_mes = 200 + 10 * np.sin(t_mes / 60)
    t, p = interpoler(t_mes, p_mes)
    assert len(t) == 301
    assert np.allclose(p[t_mes], p_mes)       # repasse par les mesures


def test_interpoler_puissance_constante():
    t_mes = np.arange(0, 1801, 30)
    t, p = interpoler(t_mes, np.full(len(t_mes), 205.0))
    assert np.allclose(p, 205.0)


def test_pas_de_runge_sur_longue_duree():
    # 61 mesures : un seul polynôme de Lagrange exploserait aux bords
    t_mes = np.arange(0, 1801, 30)
    p_mes = 200 + 20 / (1 + ((t_mes - 900) / 200) ** 2)
    t, p = interpoler(t_mes, p_mes)
    assert p.min() > 190 and p.max() < 230


# ---------- Simpson ----------

def test_simpson_compare_scipy():
    y = np.array([1.0, 4.0, 9.0, 16.0, 25.0])   # y = (x+1)^2 sur [0, 4]
    assert abs(simpson(y, h=1.0) - simpson_scipy(y, dx=1.0)) < 1e-9


def test_simpson_exact_pour_polynome_degre_3():
    x = np.linspace(0, 2, 11)
    assert abs(simpson(x**3, h=x[1] - x[0]) - 4.0) < 1e-12   # ∫0^2 x^3 = 4


def test_simpson_refuse_nombre_pair_de_points():
    with pytest.raises(ValueError):
        simpson([1.0, 2.0])
    with pytest.raises(ValueError):
        simpson([1.0, 2.0, 3.0, 4.0])


# ---------- Énergie ----------

def test_energie_puissance_constante():
    # 200 W pendant 1800 s = 100 Wh
    t = np.arange(0, 1801)
    assert abs(energie_wh(np.full(len(t), 200.0), t) - 100.0) < 1e-9
