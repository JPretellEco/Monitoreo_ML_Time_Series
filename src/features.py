import os
import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf

HORIZON_MIN = 5


def _fetch_chart_direct(symbol: str, period: str = "5d", interval: str = "1m") -> pd.DataFrame:
    """Fallback directo al endpoint v8/finance/chart de Yahoo Finance."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    params = {"range": period, "interval": interval}
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        )
    }
    resp = requests.get(url, params=params, headers=headers, timeout=15)
    resp.raise_for_status()

    results = resp.json().get("chart", {}).get("result") or []
    if not results or not results[0].get("timestamp"):
        raise ValueError(f"Sin barras intradía disponibles para {symbol} (range={period}).")

    payload = results[0]
    timestamps = pd.to_datetime(payload["timestamp"], unit="s", utc=True)
    quote = payload["indicators"]["quote"][0]
    df = pd.DataFrame(quote, index=timestamps)
    return df[["open", "high", "low", "close"]].dropna(how="all")


def fetch_market_data(
    period: str = "5d", interval: str = "1m", cache_ttl_sec: int = 45
) -> pd.DataFrame:
    """Descarga y alinea series intradía de USD/PEN y Cobre con caché TTL y fallback."""
    os.makedirs("artifacts", exist_ok=True)
    effective_period = "5d" if period == "1d" else period
    cache_path = f"artifacts/market_cache_{effective_period}_{interval}.parquet"

    if (
        os.path.exists(cache_path)
        and (time.time() - os.path.getmtime(cache_path)) < cache_ttl_sec
    ):
        return pd.read_parquet(cache_path)

    try:
        try:
            raw = yf.download(
                tickers=["PEN=X", "HG=F"],
                period=effective_period,
                interval=interval,
                group_by="ticker",
                auto_adjust=False,
                progress=False,
                threads=False,
            )
            if raw.empty:
                raise ValueError("Respuesta vacía desde yfinance.")

            pen = raw["PEN=X"][["Close", "High", "Low"]].rename(
                columns={"Close": "pen_close", "High": "pen_high", "Low": "pen_low"}
            )
            hg = raw["HG=F"][["Close"]].rename(columns={"Close": "hg_close"})
            if pen.dropna(how="all").empty:
                raise ValueError("Serie PEN=X vacía en yfinance.")
        except (
            yf.exceptions.YFException,
            requests.RequestException,
            KeyError,
            ValueError,
            TypeError,
            RuntimeError,
            OSError,
        ):
            time.sleep(2)
            pen_raw = _fetch_chart_direct("PEN=X", period=effective_period, interval=interval)
            time.sleep(1)
            hg_raw = _fetch_chart_direct("HG=F", period=effective_period, interval=interval)

            pen = pen_raw[["close", "high", "low"]].rename(
                columns={"close": "pen_close", "high": "pen_high", "low": "pen_low"}
            )
            hg = hg_raw[["close"]].rename(columns={"close": "hg_close"})

        df = pen.join(hg, how="left")
        df["hg_close"] = df["hg_close"].ffill()
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        df.index = df.index.tz_convert("America/Lima")
        df = df.dropna()

        if df.empty:
            raise ValueError("DataFrame alineado vacío tras eliminar nulos.")

        df.to_parquet(cache_path)
        return df

    except Exception:
        if os.path.exists(cache_path):
            return pd.read_parquet(cache_path)
        raise


def build_features(df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
    """Calcula variables estrictamente causales (solo información disponible hasta t)."""
    data = df.copy()

    data["pen_ret_1m"] = np.log(data["pen_close"] / data["pen_close"].shift(1))
    data["hg_ret_1m"] = np.log(data["hg_close"] / data["hg_close"].shift(1))

    for lag in [1, 2, 3, 5, 10, 15]:
        data[f"pen_ret_lag_{lag}"] = data["pen_ret_1m"].shift(lag)
        data[f"hg_ret_lag_{lag}"] = data["hg_ret_1m"].shift(lag)

    data["pen_vol_15m"] = data["pen_ret_1m"].rolling(15).std()
    data["pen_vol_30m"] = data["pen_ret_1m"].rolling(30).std()
    data["hg_vol_15m"] = data["hg_ret_1m"].rolling(15).std()
    data["pen_spread_norm"] = (data["pen_high"] - data["pen_low"]) / data["pen_close"]

    minute_of_day = data.index.hour * 60 + data.index.minute
    data["time_sin"] = np.sin(2 * np.pi * minute_of_day / 1440.0)
    data["time_cos"] = np.cos(2 * np.pi * minute_of_day / 1440.0)

    if is_training:
        data["target_ret_5m"] = np.log(data["pen_close"].shift(-HORIZON_MIN) / data["pen_close"])
        return data.dropna()

    return data.dropna()


FEATURE_COLS = [
    "pen_ret_1m",
    "hg_ret_1m",
    "pen_ret_lag_1",
    "pen_ret_lag_2",
    "pen_ret_lag_3",
    "pen_ret_lag_5",
    "pen_ret_lag_10",
    "pen_ret_lag_15",
    "hg_ret_lag_1",
    "hg_ret_lag_2",
    "hg_ret_lag_3",
    "hg_ret_lag_5",
    "hg_ret_lag_10",
    "hg_ret_lag_15",
    "pen_vol_15m",
    "pen_vol_30m",
    "hg_vol_15m",
    "pen_spread_norm",
    "time_sin",
    "time_cos",
]
