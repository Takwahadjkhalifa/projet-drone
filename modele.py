from pathlib import Path
import joblib
import pandas as pd

RACINE = Path(__file__).resolve().parent
CHEMIN_JOBLIB = RACINE / "modele_ML_drone.joblib"
TARGET = "puissance_consommmee"
COLS_EXCLUES = ["Drone_ID", "Mission_ID", "Operator_ID", "Timestamp", TARGET]


def charger_modele(chemin_joblib: Path = CHEMIN_JOBLIB):
    """Charge directement modele_ML_drone.joblib sans le réentraîner."""
    if not chemin_joblib.exists():
        raise FileNotFoundError(f"Fichier modèle introuvable : {chemin_joblib}")

    objet = joblib.load(chemin_joblib)

    if isinstance(objet, dict) and "model" in objet:
        return objet["model"], objet.get("features")

    return objet, None


def _preparer_features(df_entree: pd.DataFrame, features: list[str] | None) -> pd.DataFrame:
    """Sélectionne les variables numériques attendues en excluant les identifiants."""
    if features is not None:
        colonnes_valides = [c for c in features if c in df_entree.columns]
    else:
        colonnes_valides = [
            c for c in df_entree.columns
            if c not in COLS_EXCLUES and pd.api.types.is_numeric_dtype(df_entree[c])
        ]

    return df_entree[colonnes_valides].fillna(0.0)


def predire_puissance(
    df_entree: pd.DataFrame,
    chemin_joblib: Path = CHEMIN_JOBLIB,
) -> pd.Series:
    """Prédit puissance_consommmee (en W) à partir de modele_ML_drone.joblib."""
    modele, features = charger_modele(chemin_joblib)
    X_pred = _preparer_features(df_entree, features)
    predictions = modele.predict(X_pred)
    return pd.Series(predictions, index=df_entree.index, name="puissance_predite_W")


if __name__ == "__main__":
    csv_lecture = RACINE / "data" / "vols.csv"
    if not csv_lecture.exists():
        csv_lecture = CSV_SOURCE = RACINE / "data" / "Drone_dataset.csv"

    df_sample = pd.read_csv(csv_lecture, encoding="utf-8-sig", sep=";")
    preds = predire_puissance(df_sample.head(5))
    print(preds)