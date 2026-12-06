# Simulateur d'autonomie d'un drone

Estimation de la batterie d'un drone avec IA et méthodes numériques (Algorithmes numériques, IRM 1-1).

**Problématique :** comment estimer l'autonomie d'un drone et trouver l'instant limite de demi-tour avant que la batterie n'atteigne sa réserve de sécurité ?

## Chaîne de calcul

1. **Données** : 40 missions, 800 mesures (une toutes les 10 s) dans `data/Drone_dataset.csv`.
2. **IA** : régression linéaire qui prédit la puissance consommée (W) → `modele.py`, `modele_ML_drone.joblib`.
3. **Interpolation de Lagrange par morceaux** : puissance à chaque seconde → `methodes_numeriques.py`.
4. **Intégration de Simpson** : énergie consommée (Wh) et batterie restante → `methodes_numeriques.py`.
5. **Dichotomie** : résolution de f(t) = énergie restante − réserve = 0, soit l'instant de demi-tour → `resolution.py`.
6. **Interface Streamlit** : `app.py` (5 onglets : simulation, BI, IA, Lagrange et Simpson, dichotomie)
7. **Tableau de bord de Takwa** : `pages/1_Tableau_de_bord_Takwa.py` (deuxième page de l'application) : capacité calibrée sur les vols, réserve calculée avec le chemin parcouru, carte de sensibilité vitesse/vent, robustesse sur 200 scénarios, données modifiables en direct (PCHIP et trapèzes).

Paramètres par défaut : batterie 60 Wh, réserve 10 Wh, vol de 1800 s (le profil d'une mission de 190 s est répété).

## Installation et lancement

```
pip install -r requirements.txt
python -m streamlit run app.py
```

Test rapide sans interface : `python main.py test`

## Tests

```
pytest
```

## Fichiers

| Fichier | Rôle |
|---|---|
| `app.py` | interface Streamlit (page principale) |
| `pages/1_Tableau_de_bord_Takwa.py` | tableau de bord de Takwa (page supplémentaire, utilise plotly) |
| `figures_fadhel.py` | génération des figures du rapport |
| `calculator.py` | moteur de calcul (assemble IA, Lagrange, Simpson, dichotomie) et analyse BI des 40 missions |
| `data_loader.py` | chargement du dataset, choix d'une mission |
| `donnees.py`, `ML_prediction.ipynb` | préparation des données et entraînement du modèle |
| `modele.py` | chargement du modèle et prédiction de la puissance |
| `methodes_numeriques.py` | Lagrange, Simpson, énergie (version utilisée par l'application) |
| `methodes_numeriques_fadhel.py`, `scenarios_fadhel.py` | version d'origine des méthodes et 3 scénarios de validation |
| `resolution.py` | dichotomie et instant de retour |
| `demo_*.py` | démonstrations de la résolution de f(t) = 0 |
| `figures/` | figures du rapport (phénomène de Runge, énergie restante) |
| `tests/`, `test_calculator.py` | tests automatiques |
