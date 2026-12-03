"""Tests du pipeline sur données synthétiques (aucun accès réseau nécessaire)."""
import numpy as np
import pandas as pd
import pytest

from src.anomalies import detect_anomalies
from src.backtest import complete_local_days, emission_time, forecast_next_day, rolling_backtest
from src.data import load_from_csv, to_hourly
from src.features import FEATURES, guard_leakage, make_features
from src.synthetic import make_synthetic


@pytest.fixture(scope="module")
def data():
    return make_synthetic(start="2025-01-01", end="2026-04-01")


def test_features_have_no_leakage(data):
    """Modifier le futur (t ≥ émission) ne doit changer aucune variable du jour prévu."""
    t0 = emission_time("2026-02-10")
    day = (data.index >= t0) & (data.index < t0 + pd.Timedelta(hours=24))
    base = guard_leakage(make_features(data)[FEATURES], t0)[day]
    altered = data.copy()
    altered.loc[altered.index >= t0, "consommation"] += 1e6
    after = guard_leakage(make_features(altered)[FEATURES], t0)[day]
    pd.testing.assert_frame_equal(base, after)


def test_dst_autumn_day_is_guarded(data):
    """Journée de 25 h (26/10/2025) : la dernière heure ne doit pas lire la journée prévue."""
    t0 = emission_time("2025-10-26")
    t1 = emission_time("2025-10-27")
    X = guard_leakage(make_features(data)[FEATURES], t0)
    day = X[(X.index >= t0) & (X.index < t1)]
    assert len(day) == 25
    assert np.isnan(day["lag_24"].iloc[-1])


def test_complete_days_handle_dst(data):
    days = complete_local_days(data.index)
    assert pd.Timestamp("2025-03-30").date() in days  # journée de 23 h
    assert pd.Timestamp("2025-10-26").date() in days  # journée de 25 h


def test_backtest_and_quantile_order(data):
    bt = rolling_backtest(data, n_days=7, retrain_every=7)
    assert len(bt) >= 7 * 23
    assert (bt["q10"] <= bt["q50"]).all() and (bt["q50"] <= bt["q90"]).all()
    assert bt["reel"].notna().all()


def test_forecast_next_day_shape(data):
    day, pred, _ = forecast_next_day(data)
    assert pred.index.min() == emission_time(day)
    assert len(pred) in (23, 24, 25)
    assert pred[["q10", "q50", "q90"]].notna().all().all()


def test_anomaly_detection_finds_spike():
    bt = pd.DataFrame({"reel": 50000.0, "q50": 50000.0}, index=range(500))
    bt["reel"] += np.random.default_rng(0).normal(0, 500, 500)
    bt.loc[250, "reel"] += 10000
    flagged = detect_anomalies(bt)
    assert flagged.loc[250, "anomalie"]
    assert flagged["anomalie"].sum() <= 3


def test_csv_local_times_are_converted(tmp_path):
    csv = tmp_path / "eco2mix.csv"
    csv.write_text(
        "Date - Heure;Consommation (MW);Prévision J-1 (MW)\n"
        "2026-01-15 10:00;60000;59500\n2026-01-15 10:30;60200;59800\n"
        "2026-01-15 11:00;61000;60500\n"
    )
    hourly = to_hourly(load_from_csv(csv))
    assert str(hourly.index.tz) == "UTC"
    assert hourly.index[0] == pd.Timestamp("2026-01-15 09:00", tz="UTC")
    assert hourly["consommation"].iloc[0] == pytest.approx(60100)
