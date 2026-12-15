import json
import os
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

from src.features import FEATURE_COLS, fetch_market_data
from src.train import train_and_register

LOG_PATH = "artifacts/predictions_log.jsonl"
REF_PATH = "artifacts/reference_data.parquet"
RELOAD_URL = os.getenv("INFERENCE_RELOAD_URL", "http://localhost:8000/reload-model")


def trigger_retrain_and_reload():
    print("Iniciando ciclo de reentrenamiento automático...")
    train_and_register()
    try:
        req = urllib.request.Request(RELOAD_URL, method="POST")
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = resp.read().decode("utf-8")
            print(f"Modelo recargado en caliente: {payload}")
    except (urllib.error.URLError, OSError) as exc:
        print(f"Entrenamiento completado, pero falló el hot-reload en {RELOAD_URL}: {exc}")


def run_monitoring(auto_retrain: bool = True):
    if not os.path.exists(LOG_PATH):
        print(f"No existe {LOG_PATH}. Ejecuta primero peticiones a /predict.")
        return

    with open(LOG_PATH, "r", encoding="utf-8") as f:
        logs = [json.loads(line) for line in f if line.strip()]

    df_logs = pd.DataFrame(logs)
    df_unique = df_logs.drop_duplicates(subset=["timestamp_utc"]).copy()
    df_unique["target_ts"] = pd.to_datetime(df_unique["target_timestamp_utc"], utc=True)
    df_unique = df_unique.sort_values("target_ts")

    # 1. Reconciliación temporal causal (merge_asof backward)
    actuals = fetch_market_data(period="1d", interval="1m")[["pen_close"]].copy()
    actuals.index = actuals.index.tz_convert("UTC")
    actuals = actuals.sort_index()
    latest_market_ts = actuals.index.max()

    elapsed = df_unique[df_unique["target_ts"] <= latest_market_ts].copy()
    performance_degraded = False

    if not elapsed.empty:
        merged = pd.merge_asof(
            elapsed,
            actuals,
            left_on="target_ts",
            right_index=True,
            direction="backward",
            tolerance=pd.Timedelta("30min"),
        ).dropna(subset=["pen_close"])

        merged["actual_log_ret"] = np.log(merged["pen_close"] / merged["current_pen"])
        merged["abs_error_pen"] = (merged["predicted_pen_5m"] - merged["pen_close"]).abs()
        merged["naive_error_pen"] = (merged["current_pen"] - merged["pen_close"]).abs()
        merged["direction_hit"] = (
            np.sign(merged["predicted_log_return"]) == np.sign(merged["actual_log_ret"])
        )

        champion_mae = float(merged["abs_error_pen"].mean())
        naive_mae = float(merged["naive_error_pen"].mean())
        hit_rate = float(merged["direction_hit"].mean() * 100)

        print(f"Velas únicas evaluadas: {len(merged)} (de {len(df_logs)} llamadas totales)")
        print(f"MAE Modelo @champion (S/): {champion_mae:.5f}")
        print(f"MAE Benchmark Naive  (S/): {naive_mae:.5f}")
        print(f"Hit Rate Direccional:      {hit_rate:.2f}%")

        if len(merged) >= 10 and champion_mae > naive_mae:
            performance_degraded = True
    else:
        print("Aún no existen velas de mercado posteriores al horizonte objetivo.")

    # 2. Auditoría de Data Drift con Evidently
    if len(df_unique) < 5:
        print(f"Solo hay {len(df_unique)} velas únicas; se requieren al menos 5 para evaluar drift.")
        return

    ref_df = pd.read_parquet(REF_PATH)[FEATURE_COLS]
    curr_df = pd.DataFrame(df_unique["features"].tolist())[FEATURE_COLS]

    report = Report(metrics=[DataDriftPreset(stattest_threshold=0.05)])
    report.run(reference_data=ref_df, current_data=curr_df)
    report.save_html("artifacts/drift_report.html")

    drift_detected = bool(report.as_dict()["metrics"][0]["result"]["dataset_drift"])
    print(f"Dataset Drift Detectado: {drift_detected} | Reporte: artifacts/drift_report.html")

    if auto_retrain and (drift_detected or performance_degraded):
        reason = "Data Drift" if drift_detected else "Degradación de MAE frente a Naive"
        print(f"Alerta activada ({reason}). Ejecutando remediación automática...")
        trigger_retrain_and_reload()


if __name__ == "__main__":
    run_monitoring(auto_retrain=True)