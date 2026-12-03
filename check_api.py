"""
Vérification rapide de l'API éCO2mix avant de lancer le dashboard.

    python check_api.py

Affiche, pour chaque jeu ODRÉ, le nombre de lignes reçues sur 7 jours, les colonnes
reconnues et la dernière heure de consommation réalisée.
"""
from datetime import date, timedelta

from src.data import DATASET_DEF, DATASET_TR, NUMERIC_COLUMNS, fetch_dataset, normalize_columns, to_hourly

if __name__ == "__main__":
    for dataset, end in [(DATASET_TR, date.today() + timedelta(days=1)),
                         (DATASET_DEF, date(date.today().year - 1, 12, 31))]:
        start = end - timedelta(days=7)
        print(f"\n=== {dataset} ({start} → {end})")
        try:
            raw = fetch_dataset(dataset, start, end)
        except Exception as exc:
            print(f"  ÉCHEC : {exc}")
            continue
        print(f"  {len(raw)} lignes, colonnes brutes : {list(raw.columns)[:12]} …")
        if raw.empty:
            print("  Aucune ligne : vérifier la période couverte par ce jeu.")
            continue
        df = normalize_columns(raw)
        print(f"  Colonnes reconnues : {[c for c in NUMERIC_COLUMNS if c in df.columns]}")
        df["date_heure"] = __import__("pandas").to_datetime(df["date_heure"], utc=True)
        hourly = to_hourly(df.dropna(subset=["consommation"]))
        print(f"  Dernière consommation réalisée : {hourly.index.max()} (UTC), {len(hourly)} heures")
