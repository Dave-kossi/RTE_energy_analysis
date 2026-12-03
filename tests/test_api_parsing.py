"""Chemin API testé avec une réponse simulée au format de l'export CSV ODRÉ."""
from datetime import date
from unittest.mock import patch

import pandas as pd

from src import data as D
from src.synthetic import make_synthetic


def odre_csv(start, end, freq):
    """Réponse type de /exports/csv : colonnes snake_case, ';', horodatage ISO avec fuseau."""
    syn = make_synthetic(start=start, end=end, anomalies=False).resample(freq).interpolate()
    out = syn.reset_index(names="date_heure")
    out["date_heure"] = out["date_heure"].dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    out["perimetre"] = "France"
    out["nature"] = "Données temps réel"
    out.loc[out.index[-8:], "consommation"] = None  # lignes futures sans réalisé, comme l'API
    return out.to_csv(sep=";", index=False)


class FakeResp:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


def fake_get(url, params, timeout):
    if D.DATASET_DEF in url:
        return FakeResp(odre_csv("2025-06-01", "2026-06-01", "30min"))
    return FakeResp(odre_csv("2026-05-01", "2026-12-02", "15min"))


def test_load_from_api_combines_and_prefers_consolidated():
    with patch.object(D.requests, "get", side_effect=fake_get):
        raw = D.load_from_api(date(2025, 6, 1), date(2026, 12, 2))
    assert raw["date_heure"].is_unique
    hourly = D.to_hourly(raw)
    assert str(hourly.index.tz) == "UTC"
    assert hourly.index.to_series().diff().dropna().max() == pd.Timedelta(hours=1)
    assert {"consommation", "prevision_j1", "nucleaire", "taux_co2"} <= set(hourly.columns)
