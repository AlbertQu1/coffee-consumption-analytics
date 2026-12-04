"""Exporta los KPIs del reporte (main.py) como JSON a coffee_analytics.kpi_snapshots,
para que Coffee Logger los muestre en su pestana KPIs.

Corre el mismo pipeline que main.py pero NO registra predicciones en bag_predictions
(eso sigue siendo trabajo de main.py), para que recalcular seguido no ensucie la
tabla con la que se mide la precision del modelo.

Uso:
    python source/export_kpis.py            # calcula y guarda un snapshot nuevo
    python source/export_kpis.py --dry-run  # solo imprime el JSON
"""

import json
import math
import sys
from datetime import date, datetime

import numpy as np
import pandas as pd
from sqlalchemy import text

from config import load_config
from data_loader import (
    get_connection,
    fetch_bags,
    fetch_preparation,
    fetch_maintenance,
    fetch_waste,
    fetch_benchmark,
    fetch_weather_data,
    fetch_cetes_rate,
    fetch_bag_predictions,
    fetch_ical_events,
    fetch_vacation_trips,
)
from cleaning import clean_bags, clean_preparations, bags_with_preparations
from calculations import (
    add_season_columns,
    add_cycle_days,
    add_closed_day_info,
    add_cost_metrics,
    add_weather_metrics,
    spending_summary,
    estimate_active_inventory,
    add_bag_eta,
    last_five_bags_performance,
    monthly_consumption,
    seasonal_consumption,
    season_name,
    climate_season,
    savings_vs_cafeteria,
    calculate_npv_irr,
    cup_size_breakdown,
    top_coffees,
    rank_efficiency,
    same_month_last_year,
    forecast_active_bag_completion,
    maintenance_alerts,
    purchases_by_location,
    weather_consumption_correlation,
    consumption_trend,
    prediction_accuracy,
    flag_atypical_months,
    add_vacation_days_metric,
    add_visit_days_metric,
    add_recent_cup_size_metric,
    add_cycle_avg_cup_grams_metric,
    bag_status_counts,
    cost_per_cup_by_year,
)
from modeling import (
    train_best_model,
    predict_rows,
    historical_rate_baseline_mae,
    _confidence_level,
)
from params import CUP_FEATURES, DURATION_FEATURES, MODEL_VERSION, COEF_THRESHOLD

DEFAULT_CETES_RATE = 0.10
SNAPSHOTS_TO_KEEP = 30


def to_py(value):
    """Convierte tipos de numpy/pandas a algo que json.dumps entienda."""
    if isinstance(value, dict):
        return {str(k): to_py(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_py(v) for v in value]
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, pd.Period):
        return str(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return None if math.isnan(f) or math.isinf(f) else f
    return value


def records(df: pd.DataFrame, columns: list[str]) -> list[dict]:
    if df.empty:
        return []
    present = [c for c in columns if c in df.columns]
    return [to_py(row) for row in df[present].to_dict(orient="records")]


def model_summary(result) -> dict:
    model, _, mae, winner, coefs, bench, meta = result
    if model is None:
        return {"winner": None, "mae": None}
    active = [
        {"feature": f, "coef": c} for f, c in coefs.items() if abs(c) >= COEF_THRESHOLD
    ][:5]
    return {
        "winner": winner,
        "mae": mae,
        "benchmark": bench,
        "coffee_name_helped": meta.get("coffee_name_helped"),
        "active_coefs": active,
    }


def build_snapshot(cfg, conn) -> dict:
    df_bags = clean_bags(fetch_bags(conn))
    df_prep = fetch_preparation(conn)
    prep_summary = clean_preparations(df_prep)
    df_clean = bags_with_preparations(df_bags, prep_summary)
    df_maintenance = fetch_maintenance(conn)
    df_benchmark = fetch_benchmark(conn)

    df_clean = add_season_columns(df_clean)
    df_clean = add_cycle_days(df_clean)
    df_clean = add_closed_day_info(df_clean)
    df_clean = add_cost_metrics(df_clean)

    fecha_inicio = df_clean["opened_date"].min().strftime("%Y-%m-%d")
    fecha_fin = min(df_clean["closed_date"].max(), pd.Timestamp.today()).strftime(
        "%Y-%m-%d"
    )
    df_clima = fetch_weather_data(cfg.latitude, cfg.longitude, fecha_inicio, fecha_fin)
    df_clean = add_weather_metrics(df_clean, df_clima)
    df_vacations = fetch_vacation_trips(cfg)
    df_clean = add_vacation_days_metric(df_clean, df_vacations)
    df_visits = fetch_ical_events(cfg.visits_calendar_url)
    df_clean = add_visit_days_metric(df_clean, df_visits)
    df_clean = add_recent_cup_size_metric(df_clean, df_prep)
    df_clean = add_cycle_avg_cup_grams_metric(df_clean, df_prep)

    # Resumen ejecutivo
    spending = spending_summary(df_clean)
    bags_for_count = df_clean[df_clean["roaster"] != "Anual"]
    status_counts = bag_status_counts(bags_for_count)
    resumen = {
        "bags_total": len(bags_for_count),
        "bags_closed": status_counts.get("CLOSED", 0),
        "bags_active": status_counts.get("ACTIVE", 0),
        "bags_pending": status_counts.get("PENDING", 0),
        "total_cups": df_clean["total_cups"].sum(),
        "total_grams": df_clean["consumed_grams"].sum(),
        "active_inventory_grams": estimate_active_inventory(df_clean),
        "total_spent": spending["total_spent"],
        "avg_cost_per_cup": spending["avg_cost_per_cup"],
        "avg_price_per_bag": spending["avg_price_per_bag"],
        "avg_cost_per_250g": spending["avg_cost_per_250g"],
        "cost_per_cup_by_year": cost_per_cup_by_year(df_clean),
    }

    # Modelos y bolsa actual
    cups_result = train_best_model(df_clean, "total_cups", CUP_FEATURES)
    duration_result = train_best_model(df_clean, "cycle_days", DURATION_FEATURES)
    df_to_predict = df_clean[df_clean["opened_date"].notna()].copy()
    df_predicted = predict_rows(
        cups_result[0], cups_result[1], df_to_predict, "predicted_total_cups", CUP_FEATURES
    )
    df_predicted = predict_rows(
        duration_result[0],
        duration_result[1],
        df_predicted,
        "predicted_cycle_days",
        DURATION_FEATURES,
    )
    active_bag_eta = add_bag_eta(
        df_predicted[df_predicted["status"] == "ACTIVE"], "predicted_cycle_days", df_vacations
    )

    monthly = monthly_consumption(df_prep, df_vacations)
    monthly = flag_atypical_months(monthly, df_vacations, df_visits)
    forecast = same_month_last_year(monthly)
    active_forecast = forecast_active_bag_completion(active_bag_eta, forecast, df_vacations)

    bolsa_actual = None
    if not active_forecast.empty:
        row = active_forecast.iloc[0]
        model_close = row["opened_date"] + pd.Timedelta(days=round(row["predicted_cycle_days"]))
        bolsa_actual = to_py(
            {
                "coffee_name": row["coffee_name"],
                "roaster": row["roaster"],
                "opened_date": row["opened_date"],
                "weight_grams": row["weight_grams"],
                "remaining_grams": row["remaining_grams"],
                "cups_so_far": row["total_cups"],
                "predicted_total_cups": row["predicted_total_cups"],
                "rate_remaining_days": row["remaining_days"],
                "rate_close_date": row["estimated_close_date"],
                "season_remaining_days": row["forecast_remaining_days"],
                "season_close_date": row["forecast_completion_date"],
                "model_close_date": model_close,
                "model_remaining_days": (model_close - pd.Timestamp(date.today())).days,
            }
        )

    # Patrones de consumo
    monthly_out = monthly.reset_index()
    monthly_out["month_period"] = monthly_out["month_period"].astype(str)
    seasonal = seasonal_consumption(monthly, season_name).reset_index()
    seasonal_climate = seasonal_consumption(monthly, climate_season).reset_index()

    # Dinero
    savings = savings_vs_cafeteria(df_prep, df_clean, df_benchmark, cfg)
    if cfg.banxico_token:
        tasa = fetch_cetes_rate(cfg.banxico_token)
        tasa_fuente = "banxico"
    else:
        tasa = DEFAULT_CETES_RATE
        tasa_fuente = "default"
    van_tir = calculate_npv_irr(
        cfg.machine_cost,
        savings["monthly_savings"],
        int(savings["months_since_purchase"]),
        tasa,
    )

    # Confiabilidad del modelo
    n_closed = len(
        df_clean[(df_clean["status"] == "CLOSED") & (df_clean["roaster"] != "Anual")]
    )
    last_five = last_five_bags_performance(
        df_predicted, cups_result[2], duration_result[2]
    )
    accuracy = prediction_accuracy(df_clean, fetch_bag_predictions(conn))

    ranking = rank_efficiency(df_clean).reset_index()

    snapshot = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model_version": MODEL_VERSION,
        "resumen": resumen,
        "mantenimiento": maintenance_alerts(df_prep, df_maintenance),
        "bolsa_actual": bolsa_actual,
        "mensual": records(
            monthly_out,
            ["month_period", "total_cups", "active_days", "cups_per_day", "on_vacation", "had_visitors"],
        ),
        "temporadas": records(seasonal, ["season", "total_cups", "active_days", "cups_per_day"]),
        "temporadas_clima": records(
            seasonal_climate, ["season", "total_cups", "active_days", "cups_per_day"]
        ),
        "tazas_por_tamano": cup_size_breakdown(df_prep).to_dict(),
        "clima": weather_consumption_correlation(df_clean),
        "tendencia": consumption_trend(monthly),
        "pronostico_mes": forecast,
        "dinero": {
            **savings,
            "machine_cost": cfg.machine_cost,
            "purchase_date": cfg.purchase_date,
            "npv": van_tir["npv"],
            "annual_irr": van_tir["annual_irr"],
            "discount_rate": van_tir["discount_rate"],
            "discount_rate_source": tasa_fuente,
        },
        "modelo": {
            "n_closed": n_closed,
            "confidence": _confidence_level(n_closed),
            "ritmo_mae": historical_rate_baseline_mae(df_clean),
            "duracion": model_summary(duration_result),
            "tazas": model_summary(cups_result),
        },
        "ultimas_bolsas": records(
            last_five,
            [
                "closed_date", "coffee_name", "roaster", "total_cups", "predicted_total_cups",
                "cycle_days", "predicted_cycle_days", "waste_pct", "cups_per_day",
            ],
        ),
        "precision": records(
            accuracy,
            [
                "coffee_name", "prediction_date", "predicted_total_cups", "total_cups",
                "cups_error", "predicted_cycle_days", "cycle_days", "days_error",
            ],
        ),
        "top_cafes": [
            {"coffee": k, "purchases": v} for k, v in top_coffees(df_clean).items()
        ],
        "ranking_eficiencia": records(
            ranking, ["coffee_label", "cost_per_cup", "total_cups", "purchases", "waste_pct"]
        ),
        "origen_compras": [
            {"location": k, "bags": v} for k, v in purchases_by_location(df_clean).items()
        ],
    }
    return to_py(snapshot)


def save_snapshot(conn, snapshot: dict) -> int:
    with conn.begin() as c:
        new_id = c.execute(
            text(
                "INSERT INTO kpi_snapshots (model_version, payload) "
                "VALUES (:model_version, CAST(:payload AS jsonb)) RETURNING id"
            ),
            {"model_version": snapshot["model_version"], "payload": json.dumps(snapshot)},
        ).scalar_one()
        # La app solo lee el ultimo; se guardan unos cuantos para comparar en el tiempo.
        c.execute(
            text(
                "DELETE FROM kpi_snapshots WHERE id NOT IN "
                "(SELECT id FROM kpi_snapshots ORDER BY id DESC LIMIT :keep)"
            ),
            {"keep": SNAPSHOTS_TO_KEEP},
        )
    return new_id


def main():
    cfg = load_config()
    conn = get_connection(cfg)
    snapshot = build_snapshot(cfg, conn)
    if "--dry-run" in sys.argv:
        print(json.dumps(snapshot, ensure_ascii=False, indent=2))
        return
    new_id = save_snapshot(conn, snapshot)
    print(f"✅ Snapshot de KPIs #{new_id} guardado ({snapshot['generated_at']})")


if __name__ == "__main__":
    main()
