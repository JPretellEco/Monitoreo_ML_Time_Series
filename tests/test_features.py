import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import src.serve as serve_module
from src.features import (
    FEATURE_COLS,
    HORIZON_MIN,
    build_features,
    fetch_market_data,
)


@pytest.fixture
def synthetic_market_df() -> pd.DataFrame:
    """Genera 120 minutos sintéticos de USD/PEN y Cobre con zona horaria de Lima."""
    rng = np.random.default_rng(seed=42)
    n = 120
    index = pd.date_range("2026-12-15 09:30:00", periods=n, freq="1min", tz="America/Lima")

    pen_close = 3.4700 + np.cumsum(rng.normal(0, 0.0004, size=n))
    pen_high = pen_close + np.abs(rng.normal(0.0002, 0.0001, size=n))
    pen_low = pen_close - np.abs(rng.normal(0.0002, 0.0001, size=n))
    hg_close = 4.2500 + np.cumsum(rng.normal(0, 0.005, size=n))

    return pd.DataFrame(
        {
            "pen_close": pen_close,
            "pen_high": pen_high,
            "pen_low": pen_low,
            "hg_close": hg_close,
        },
        index=index,
    )


def test_no_look_ahead_bias_perturbation(synthetic_market_df: pd.DataFrame):
    """
    Prueba causal de perturbación futura:
    Alterar drásticamente los precios después de t_cutoff no debe modificar
    ningún feature calculado en t <= t_cutoff durante la inferencia.
    """
    baseline_feats = build_features(synthetic_market_df, is_training=False)

    cutoff_idx = 80
    cutoff_ts = synthetic_market_df.index[cutoff_idx]

    perturbed_df = synthetic_market_df.copy()
    future_mask = perturbed_df.index > cutoff_ts
    perturbed_df.loc[future_mask, ["pen_close", "pen_high", "pen_low"]] *= 5.0
    perturbed_df.loc[future_mask, "hg_close"] *= 0.2

    perturbed_feats = build_features(perturbed_df, is_training=False)

    base_past = baseline_feats.loc[baseline_feats.index <= cutoff_ts, FEATURE_COLS]
    pert_past = perturbed_feats.loc[perturbed_feats.index <= cutoff_ts, FEATURE_COLS]

    assert not base_past.empty
    pd.testing.assert_frame_equal(base_past, pert_past, check_exact=True)


def test_training_serving_feature_parity(synthetic_market_df: pd.DataFrame):
    """
    Garantiza que las variables calculadas en entrenamiento (is_training=True)
    y en inferencia (is_training=False) sean idénticas en las filas compartidas,
    y que inferencia conserve las últimas HORIZON_MIN velas sin exigir target.
    """
    train_df = build_features(synthetic_market_df, is_training=True)
    infer_df = build_features(synthetic_market_df, is_training=False)

    assert "target_ret_5m" in train_df.columns
    assert "target_ret_5m" not in infer_df.columns
    assert len(infer_df) == len(train_df) + HORIZON_MIN

    common_index = train_df.index
    pd.testing.assert_frame_equal(
        train_df.loc[common_index, FEATURE_COLS],
        infer_df.loc[common_index, FEATURE_COLS],
        check_exact=True,
    )


def test_feature_schema_and_numerical_integrity(synthetic_market_df: pd.DataFrame):
    """Valida presencia de columnas, ausencia de NaN/Inf y norma trigonométrica."""
    feat_df = build_features(synthetic_market_df, is_training=True)

    missing_cols = set(FEATURE_COLS) - set(feat_df.columns)
    assert not missing_cols, f"Faltan columnas requeridas: {missing_cols}"

    X = feat_df[FEATURE_COLS]
    assert not X.isna().any().any(), "Existen valores NaN en la matriz de features."
    assert np.isfinite(X.to_numpy()).all(), "Existen valores infinitos en los features."

    trig_norm = X["time_sin"] ** 2 + X["time_cos"] ** 2
    np.testing.assert_allclose(trig_norm, 1.0, rtol=1e-6)


def test_target_and_return_calculation_exactness():
    """Verifica con una serie determinista el cálculo de retornos logarítmicos."""
    index = pd.date_range("2026-12-15 10:00:00", periods=45, freq="1min", tz="America/Lima")
    prices = np.linspace(3.40, 3.50, num=45)
    df = pd.DataFrame(
        {
            "pen_close": prices,
            "pen_high": prices + 0.001,
            "pen_low": prices - 0.001,
            "hg_close": np.full(45, 4.20),
        },
        index=index,
    )

    feat_df = build_features(df, is_training=True)
    first_ts = feat_df.index[0]
    pos = df.index.get_loc(first_ts)

    expected_ret_1m = np.log(df["pen_close"].iloc[pos] / df["pen_close"].iloc[pos - 1])
    expected_target_5m = np.log(df["pen_close"].iloc[pos + HORIZON_MIN] / df["pen_close"].iloc[pos])

    assert np.isclose(feat_df["pen_ret_1m"].iloc[0], expected_ret_1m, atol=1e-12)
    assert np.isclose(feat_df["target_ret_5m"].iloc[0], expected_target_5m, atol=1e-12)


def test_fetch_market_data_fallback_on_yfinance_failure(tmp_path, monkeypatch):
    """Comprueba que fetch_market_data active el fallback HTTP si yf.download falla."""
    monkeypatch.chdir(tmp_path)

    idx = pd.date_range("2026-12-15 14:00:00", periods=5, freq="1min", tz="UTC")
    mock_pen = pd.DataFrame(
        {"open": [3.47] * 5, "high": [3.48] * 5, "low": [3.46] * 5, "close": [3.475] * 5},
        index=idx,
    )
    mock_hg = pd.DataFrame(
        {"open": [4.20] * 5, "high": [4.21] * 5, "low": [4.19] * 5, "close": [4.205] * 5},
        index=idx,
    )

    with patch("src.features.yf.download", side_effect=RuntimeError("Rate limited")), patch(
        "src.features._fetch_chart_direct", side_effect=[mock_pen, mock_hg]
    ) as mock_direct:
        df = fetch_market_data(period="1d", interval="1m", cache_ttl_sec=60)

        assert mock_direct.call_count == 2
        assert list(df.columns) == ["pen_close", "pen_high", "pen_low", "hg_close"]
        assert str(df.index.tz) == "America/Lima"
        assert len(df) == 5


def test_predict_endpoint_contract_and_idempotency(
    synthetic_market_df: pd.DataFrame, tmp_path, monkeypatch
):
    """Valida el endpoint POST /predict y el control de no duplicación de velas."""

    class DummyModel:
        def predict(self, X: pd.DataFrame) -> np.ndarray:
            assert list(X.columns) == FEATURE_COLS
            return np.full(len(X), 0.0005)

    log_file = tmp_path / "predictions_log.jsonl"
    monkeypatch.setattr(serve_module, "model", DummyModel())
    monkeypatch.setattr(serve_module, "LOG_PATH", str(log_file))
    monkeypatch.setattr(serve_module, "fetch_market_data", lambda **kwargs: synthetic_market_df)

    client = TestClient(serve_module.app)

    # Primera llamada sobre una vela nueva -> debe registrar en el log
    resp1 = client.post("/predict")
    assert resp1.status_code == 200
    body1 = resp1.json()
    assert body1["logged_new_candle"] is True
    assert "forecast_usd_pen_5m" in body1

    # Segunda llamada sobre la misma vela -> idempotente (no duplica fila)
    resp2 = client.post("/predict")
    assert resp2.status_code == 200
    assert resp2.json()["logged_new_candle"] is False

    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1