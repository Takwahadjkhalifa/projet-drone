import pytest
from resolution import dichotomie, instant_retour


def test_racine_connue():
    # t² - 4 = 0 a pour racine t = 2
    assert abs(dichotomie(lambda t: t**2 - 4, 0, 5) - 2.0) < 1e-2


def test_racine_fonction_lineaire():
    # 3t - 6 = 0 a pour racine t = 2
    assert abs(dichotomie(lambda t: 3 * t - 6, 0, 10) - 2.0) < 1e-2


def test_pas_de_changement_de_signe():
    # t² + 1 est toujours positif : pas de racine, il doit y avoir une erreur
    with pytest.raises(ValueError):
        dichotomie(lambda t: t**2 + 1, 0, 5)


def test_instant_retour_decroissant():
    # Énergie qui baisse linéairement : elle s'annule à t = 150 s
    energie = lambda t: 100 - (100 / 300) * t * 2
    t = instant_retour(energie, duree_max_s=300)
    assert 0 < t < 300
    assert abs(energie(t)) < 1e-2