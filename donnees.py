from pathlib import Path
import pandas as pd

RACINE = Path(__file__).resolve().parent
CSV_SOURCE = RACINE / "data" / "Drone_dataset.csv"
CSV_VOLS = RACINE / "data" / "vols.csv"


def charger_vols(
    csv_source: Path = CSV_SOURCE,
    csv_sortie: Path = CSV_VOLS,
    exporter_vols: bool = False,
) -> pd.DataFrame:
    """Charge data/Drone_dataset.csv sans le modifier ; exporte data/vols.csv si demandé."""
    if not csv_source.exists():
        raise FileNotFoundError(f"Fichier introuvable : {csv_source}")

    df = pd.read_csv(csv_source, encoding="utf-8-sig", sep=";")

    if exporter_vols:
        csv_sortie.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_sortie, index=False, encoding="utf-8-sig", sep=";")

    return df


if __name__ == "__main__":
    df_vols = charger_vols(exporter_vols=True)
    print(f"Dataset chargé depuis {CSV_SOURCE} ({len(df_vols)} lignes) -> exporté vers {CSV_VOLS}")