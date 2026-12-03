"""
Chargement des données éCO2mix (RTE) depuis l'API ODRÉ ou un CSV, puis passage au pas horaire.

Deux jeux de données ODRÉ sont combinés :
- eco2mix-national-cons-def : historique consolidé / définitif (pas 30 min)
- eco2mix-national-tr       : temps réel des derniers mois (pas 15 min)
Sur la période où les deux se recouvrent, on garde la version consolidée.
"""
from __future__ import annotations

import io
from datetime import date

import pandas as pd
import requests

API_BASE = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets"
DATASET_TR = "eco2mix-national-tr"
DATASET_DEF = "eco2mix-national-cons-def"
TZ = "Europe/Paris"

# Noms canoniques utilisés partout dans l'application.
# Clés : noms renvoyés par l'API ODRÉ ou libellés des exports CSV éCO2mix.
COLUMN_MAP = {
    "date_heure": "date_heure",
    "Date - Heure": "date_heure",
    "consommation": "consommation",
    "Consommation (MW)": "consommation",
    "prevision_j1": "prevision_j1",
    "Prévision J-1 (MW)": "prevision_j1",
    "prevision_j": "prevision_j",
    "Prévision J (MW)": "prevision_j",
    "nucleaire": "nucleaire",
    "Nucléaire (MW)": "nucleaire",
    "gaz": "gaz",
    "Gaz (MW)": "gaz",
    "charbon": "charbon",
    "Charbon (MW)": "charbon",
    "fioul": "fioul",
    "Fioul (MW)": "fioul",
    "eolien": "eolien",
    "Eolien (MW)": "eolien",
    "solaire": "solaire",
    "Solaire (MW)": "solaire",
    "hydraulique": "hydraulique",
    "Hydraulique (MW)": "hydraulique",
    "bioenergies": "bioenergies",
    "Bioénergies (MW)": "bioenergies",
    "taux_co2": "taux_co2",
    "Taux de CO2 (g/kWh)": "taux_co2",
}

NUMERIC_COLUMNS = [
    "consommation", "prevision_j1", "prevision_j", "nucleaire", "gaz", "charbon",
    "fioul", "eolien", "solaire", "hydraulique", "bioenergies", "taux_co2",
]


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Renomme les colonnes connues vers les noms canoniques et ignore les autres."""
    df = df.rename(columns={k: v for k, v in COLUMN_MAP.items() if k in df.columns})
    keep = ["date_heure"] + [c for c in NUMERIC_COLUMNS if c in df.columns]
    if "date_heure" not in df.columns or "consommation" not in df.columns:
        raise ValueError(
            "Colonnes 'date_heure' et 'consommation' introuvables. "
            f"Colonnes reçues : {list(df.columns)[:15]}"
        )
    return df[keep]


def fetch_dataset(dataset: str, start: date, end: date, timeout: int = 120) -> pd.DataFrame:
    """Télécharge un jeu éCO2mix entre deux dates via l'endpoint d'export (pas de pagination)."""
    url = f"{API_BASE}/{dataset}/exports/csv"
    params = {
        # Syntaxe ODSQL : littéraux de date date'AAAA-MM-JJ'
        "where": f"date_heure >= date'{start.isoformat()}' AND date_heure < date'{end.isoformat()}'",
        "timezone": "UTC",
        "delimiter": ";",
    }
    resp = requests.get(url, params=params, timeout=timeout)
    resp.raise_for_status()
    if not resp.text.strip():
        return pd.DataFrame()
    return pd.read_csv(io.StringIO(resp.text), sep=";")


def load_from_api(start: date, end: date) -> pd.DataFrame:
    """Combine consolidé + temps réel ; le consolidé est prioritaire sur le recouvrement."""
    frames = []
    for dataset in (DATASET_DEF, DATASET_TR):
        raw = fetch_dataset(dataset, start, end)
        if raw.empty:
            continue
        part = normalize_columns(raw)
        part["source"] = dataset
        frames.append(part)
    if not frames:
        raise RuntimeError("Aucune donnée renvoyée par l'API ODRÉ sur cette période.")
    df = pd.concat(frames, ignore_index=True)
    df["date_heure"] = pd.to_datetime(df["date_heure"], utc=True)
    df = df.dropna(subset=["consommation"])
    # Le consolidé (DEF) passe avant le temps réel (TR) pour un même horodatage.
    df["prio"] = (df["source"] == DATASET_TR).astype(int)
    df = df.sort_values(["date_heure", "prio"]).drop_duplicates("date_heure", keep="first")
    return df.drop(columns=["prio", "source"])


def load_from_csv(file) -> pd.DataFrame:
    """CSV éCO2mix (séparateur ';' ou ','), horodatages locaux ou avec fuseau."""
    raw = pd.read_csv(file, sep=None, engine="python")
    df = normalize_columns(raw)
    ts = pd.to_datetime(df["date_heure"], utc=False)
    if ts.dt.tz is None:
        # Heures locales sans fuseau : on les localise (heure d'été/hiver gérée).
        ts = ts.dt.tz_localize(TZ, ambiguous="NaT", nonexistent="NaT")
    df["date_heure"] = ts.dt.tz_convert("UTC")
    return df.dropna(subset=["date_heure", "consommation"])


def to_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """
    Agrège au pas horaire en UTC.

    Travailler en UTC évite les heures en double ou manquantes aux changements
    d'heure ; l'heure locale n'est utilisée que pour les variables calendaires.
    """
    out = (
        df.set_index("date_heure")
        .sort_index()
        .resample("h")
        .mean(numeric_only=True)
    )
    # Trous courts (≤ 2 h) interpolés ; les trous plus longs restent NaN.
    out["consommation"] = out["consommation"].interpolate(limit=2, limit_area="inside")
    return out.dropna(subset=["consommation"])
