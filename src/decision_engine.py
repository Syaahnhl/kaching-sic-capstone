"""
Decision Engine (SPK) for Kaching POS SIC Capstone.
Converts H=3 day menu demand forecasts into actionable raw material purchase
recommendations using:
  - Bill of Materials (BOM) conversion
  - Safety Stock: SS = z * sigma_d * sqrt(lead_time)
  - Reorder Point: ROP = (avg_daily_demand * lead_time) + SS
  - Pack-size rounding (ceil to supplier pack_size)
  - Urgency classification: MENDESAK / PANTAU / AMAN
Also runs Policy Simulation E7 on the 7-day blind test comparing:
  - Kebijakan A: Manual Konstan P80 (tanpa forecast dinamis)
  - Kebijakan B: Sistem Cerdas (Forecast + Safety Stock z=1.65)
"""
from __future__ import annotations

import json
import math
import pickle
import sqlite3
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from config import (
    DB_PATH,
    DEFAULT_SERVICE_LEVEL_Z,
    FEATURE_COLS,
    FORECAST_HORIZON_DAYS,
    MODELS_DIR,
    PROCESSED_DIR,
    RAW_DIR,
)


def load_model_artifact() -> dict:
    with open(MODELS_DIR / "best_model.pkl", "rb") as f:
        return pickle.load(f)


def generate_recursive_forecasts(
    panel: pd.DataFrame,
    artifact: dict,
    horizon: int = FORECAST_HORIZON_DAYS,
) -> pd.DataFrame:
    model = artifact["model"]
    residual_std = float(artifact["residual_std"])
    history = panel.sort_values(["menu_id", "tanggal"]).copy()
    last_date = pd.to_datetime(history["tanggal"].max())

    menus_meta = (
        history[["menu_id", "menu_id_num", "menu_name", "category", "price", "price_norm"]]
        .drop_duplicates("menu_id")
        .reset_index(drop=True)
    )

    forecast_rows = []
    # Recursive multi-step forecast (each step feeds into lag_1 / rolling_mean_7d)
    for h in range(1, horizon + 1):
        target_dt = last_date + timedelta(days=h)
        target_str = target_dt.strftime("%Y-%m-%d")
        dow = target_dt.weekday()
        is_weekend = int(dow >= 5)
        is_payday = int(target_dt.day >= 25 or target_dt.day <= 3)

        step_rows = []
        for _, m in menus_meta.iterrows():
            m_hist = history.loc[history["menu_id"] == m["menu_id"]].sort_values("tanggal")
            qty_vals = m_hist["sum_qty"].to_numpy(dtype=float)
            lag_1 = float(qty_vals[-1])
            lag_7 = float(qty_vals[-7]) if len(qty_vals) >= 7 else float(np.mean(qty_vals))
            recent_7 = qty_vals[-7:] if len(qty_vals) >= 7 else qty_vals
            rm7 = float(np.mean(recent_7))
            rs7 = float(np.std(recent_7, ddof=1)) if len(recent_7) >= 2 else 0.0

            step_rows.append({
                "tanggal": target_str,
                "menu_id": m["menu_id"],
                "menu_id_num": m["menu_id_num"],
                "menu_name": m["menu_name"],
                "category": m["category"],
                "price_norm": m["price_norm"],
                "day_of_week": dow,
                "is_weekend": is_weekend,
                "is_payday_window": is_payday,
                "qty_lag_1": lag_1,
                "qty_lag_7": lag_7,
                "rolling_mean_7d": rm7,
                "rolling_std_7d": rs7,
            })

        step_df = pd.DataFrame(step_rows)
        y_pred = np.clip(model.predict(step_df[FEATURE_COLS]), 0.0, None)
        # 80% prediction interval (~1.28 * sigma * sqrt(1 + 0.08*(h-1)))
        width = 1.28 * residual_std * math.sqrt(1.0 + 0.08 * (h - 1))

        step_df["y_pred"] = np.round(y_pred, 2)
        step_df["y_lower"] = np.round(np.clip(y_pred - width, 0.0, None), 2)
        step_df["y_upper"] = np.round(y_pred + width, 2)
        step_df["model_name"] = artifact["model_name"]
        step_df["sum_qty"] = step_df["y_pred"]

        forecast_rows.append(step_df)
        history = pd.concat([history, step_df], ignore_index=True)

    return pd.concat(forecast_rows, ignore_index=True)


def compute_recommendations(
    forecasts: pd.DataFrame,
    ingredients: pd.DataFrame,
    bom: pd.DataFrame,
    service_level_z: float = DEFAULT_SERVICE_LEVEL_Z,
    stock_override: dict[str, float] | None = None,
) -> pd.DataFrame:
    # Map menu forecasts to ingredient demand per day
    fc_bom = forecasts[["tanggal", "menu_id", "y_pred", "y_upper"]].merge(
        bom, on="menu_id", how="inner"
    )
    fc_bom["ing_demand_day"] = fc_bom["y_pred"] * fc_bom["qty_per_porsi"]
    fc_bom["ing_upper_day"] = fc_bom["y_upper"] * fc_bom["qty_per_porsi"]

    daily_ing = (
        fc_bom.groupby(["ingredient_id", "tanggal"], as_index=False)
        .agg(demand=("ing_demand_day", "sum"), upper=("ing_upper_day", "sum"))
    )

    recs = []
    for _, ing in ingredients.iterrows():
        iid = ing["ingredient_id"]
        sub = daily_ing.loc[daily_ing["ingredient_id"] == iid]
        demand_3d = float(sub["demand"].sum())
        avg_daily = float(sub["demand"].mean()) if len(sub) > 0 else 0.0
        # Approximate daily sigma from 80% interval half-width (z=1.28)
        if len(sub) > 0:
            avg_sigma = float(((sub["upper"] - sub["demand"]) / 1.28).mean())
        else:
            avg_sigma = 0.0

        lead_time = int(ing["lead_time_hari"])
        pack_size = float(ing["pack_size"])
        unit_cost = float(ing["unit_cost"])
        current_stock = float(
            stock_override[iid] if stock_override and iid in stock_override else ing["current_stock"]
        )

        safety_stock = service_level_z * avg_sigma * math.sqrt(max(lead_time, 1))
        rop = avg_daily * lead_time + safety_stock

        target_stock = demand_3d + safety_stock
        order_raw = max(0.0, target_stock - current_stock)
        order_pack = math.ceil(order_raw / pack_size) * pack_size if order_raw > 0 else 0.0

        if current_stock < rop:
            status = "MENDESAK"
            reason = f"Stok ({current_stock:.1f}) di bawah ROP ({rop:.1f}); risiko stockout sebelum pengiriman ({lead_time} hari)."
        elif current_stock < target_stock:
            status = "PANTAU"
            reason = f"Stok cukup untuk ROP ({rop:.1f}), namun di bawah kebutuhan {len(sub)} hari + SS ({target_stock:.1f})."
        else:
            status = "AMAN"
            reason = f"Stok ({current_stock:.1f}) mencukupi kebutuhan {len(sub)} hari + Safety Stock ({target_stock:.1f})."

        recs.append({
            "ingredient_id": iid,
            "ingredient_name": ing["ingredient_name"],
            "unit": ing["unit"],
            "lead_time_hari": lead_time,
            "shelf_life_hari": int(ing["shelf_life_hari"]),
            "current_stock": round(current_stock, 2),
            "demand_3d": round(demand_3d, 2),
            "avg_daily_demand": round(avg_daily, 2),
            "safety_stock": round(safety_stock, 2),
            "rop": round(rop, 2),
            "order_qty_raw": round(order_raw, 2),
            "order_qty_pack": round(order_pack, 2),
            "pack_size": pack_size,
            "estimated_cost": round(order_pack * unit_cost, 0),
            "status_urgent": status,
            "reason": reason,
        })

    priority = {"MENDESAK": 0, "PANTAU": 1, "AMAN": 2}
    rec_df = pd.DataFrame(recs)
    rec_df["_prio"] = rec_df["status_urgent"].map(priority)
    rec_df = rec_df.sort_values(["_prio", "estimated_cost"], ascending=[True, False]).drop(columns=["_prio"]).reset_index(drop=True)
    return rec_df


def run_policy_simulation(
    panel: pd.DataFrame,
    blind_preds: pd.DataFrame,
    ingredients: pd.DataFrame,
    bom: pd.DataFrame,
    selected_model: str,
    service_level_z: float = DEFAULT_SERVICE_LEVEL_Z,
) -> dict:
    """Compare Policy A (static P80 constant order) vs Policy B (ML forecast + SS) on 7-day blind test."""
    test_dates = sorted(blind_preds["tanggal"].unique())
    train_panel = panel.loc[~panel["tanggal"].isin(test_dates)]
    pred_sel = blind_preds.loc[blind_preds["model_name"] == selected_model]

    # Actual ingredient demand on blind test days
    act_ing = (
        panel.loc[panel["tanggal"].isin(test_dates), ["tanggal", "menu_id", "sum_qty"]]
        .merge(bom, on="menu_id", how="inner")
        .assign(qty=lambda d: d["sum_qty"] * d["qty_per_porsi"])
        .groupby(["ingredient_id", "tanggal"], as_index=False)["qty"].sum()
    )
    # Train historical daily ingredient demand (for static P80 baseline)
    tr_ing = (
        train_panel[["tanggal", "menu_id", "sum_qty"]]
        .merge(bom, on="menu_id", how="inner")
        .assign(qty=lambda d: d["sum_qty"] * d["qty_per_porsi"])
        .groupby(["ingredient_id", "tanggal"], as_index=False)["qty"].sum()
    )
    # Predicted ingredient demand from ML model
    fc_ing = (
        pred_sel[["tanggal", "menu_id", "y_pred"]]
        .merge(bom, on="menu_id", how="inner")
        .assign(qty=lambda d: d["y_pred"] * d["qty_per_porsi"])
        .groupby(["ingredient_id", "tanggal"], as_index=False)["qty"].sum()
    )

    sigma_map = {}
    for _, ing in ingredients.iterrows():
        iid = ing["ingredient_id"]
        vals = tr_ing.loc[tr_ing["ingredient_id"] == iid, "qty"]
        sigma_map[iid] = float(vals.std(ddof=1)) if len(vals) >= 2 else 0.0

    stats = {"A": {"stockouts": 0, "waste_cost": 0.0, "obs": 0},
             "B": {"stockouts": 0, "waste_cost": 0.0, "obs": 0}}

    for _, ing in ingredients.iterrows():
        iid = ing["ingredient_id"]
        cost = float(ing["unit_cost"])
        shelf_life = int(ing["shelf_life_hari"])
        is_perishable = shelf_life <= 5
        hist_vals = tr_ing.loc[tr_ing["ingredient_id"] == iid, "qty"]
        p80_level = float(hist_vals.quantile(0.80)) if len(hist_vals) > 0 else 0.0
        ss = service_level_z * sigma_map[iid] * 0.5

        for dt in test_dates:
            act_row = act_ing.loc[(act_ing["ingredient_id"] == iid) & (act_ing["tanggal"] == dt), "qty"]
            fc_row = fc_ing.loc[(fc_ing["ingredient_id"] == iid) & (fc_ing["tanggal"] == dt), "qty"]
            act_q = float(act_row.iloc[0]) if len(act_row) else 0.0
            fc_q = float(fc_row.iloc[0]) if len(fc_row) else p80_level

            # Policy A: static P80 daily stock
            stock_a = p80_level
            stats["A"]["obs"] += 1
            if act_q > stock_a:
                stats["A"]["stockouts"] += 1
            elif is_perishable:
                stats["A"]["waste_cost"] += (stock_a - act_q) * cost * 0.35

            # Policy B: dynamic ML forecast + safety stock
            stock_b = fc_q + ss
            stats["B"]["obs"] += 1
            if act_q > stock_b:
                stats["B"]["stockouts"] += 1
            elif is_perishable:
                stats["B"]["waste_cost"] += (stock_b - act_q) * cost * 0.35

    so_a = stats["A"]["stockouts"] / max(stats["A"]["obs"], 1) * 100.0
    so_b = stats["B"]["stockouts"] / max(stats["B"]["obs"], 1) * 100.0
    waste_a = stats["A"]["waste_cost"]
    waste_b = stats["B"]["waste_cost"]

    return {
        "n_obs": stats["A"]["obs"],
        "service_level_z": service_level_z,
        "policy_a_stockout_pct": round(so_a, 2),
        "policy_b_stockout_pct": round(so_b, 2),
        "stockout_rel_change_pct": round((so_b - so_a) / so_a * 100.0, 1) if so_a > 0 else 0.0,
        "policy_a_waste_rp": round(waste_a, 0),
        "policy_b_waste_rp": round(waste_b, 0),
        "waste_rel_change_pct": round((waste_b - waste_a) / waste_a * 100.0, 1) if waste_a > 0 else 0.0,
    }


def run_decision_engine(service_level_z: float = DEFAULT_SERVICE_LEVEL_Z) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    panel = pd.read_csv(PROCESSED_DIR / "daily_panel.csv")
    ingredients = pd.read_csv(RAW_DIR / "ingredients.csv")
    bom = pd.read_csv(RAW_DIR / "bom.csv")
    blind_preds = pd.read_csv(MODELS_DIR / "blind_test_predictions.csv")
    artifact = load_model_artifact()

    forecasts = generate_recursive_forecasts(panel, artifact, horizon=FORECAST_HORIZON_DAYS)
    rec_df = compute_recommendations(forecasts, ingredients, bom, service_level_z=service_level_z)
    sim_e7 = run_policy_simulation(
        panel, blind_preds, ingredients, bom, artifact["model_name"], service_level_z=service_level_z
    )

    forecasts.to_csv(PROCESSED_DIR / "forecasts_h3.csv", index=False)
    rec_df.to_csv(PROCESSED_DIR / "recommendations.csv", index=False)
    (MODELS_DIR / "simulation_e7.json").write_text(json.dumps(sim_e7, indent=2), encoding="utf-8")

    # Persist to SQLite
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute("SELECT run_id FROM model_run WHERE is_selected = 1 ORDER BY run_id DESC LIMIT 1").fetchone()
        run_id = int(row[0]) if row else 1

        conn.execute("DELETE FROM forecast")
        for _, f in forecasts.iterrows():
            conn.execute(
                """INSERT INTO forecast (run_id, tanggal, menu_id, menu_name, y_pred, y_lower, y_upper, model_name)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (run_id, f["tanggal"], f["menu_id"], f["menu_name"], f["y_pred"], f["y_lower"], f["y_upper"], f["model_name"]),
            )

        conn.execute("DELETE FROM recommendation")
        for _, r in rec_df.iterrows():
            conn.execute(
                """INSERT INTO recommendation
                   (run_id, ingredient_id, ingredient_name, unit, current_stock, demand_3d,
                    safety_stock, rop, order_qty_raw, order_qty_pack, pack_size, estimated_cost,
                    status_urgent, reason, approved)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)""",
                (
                    run_id, r["ingredient_id"], r["ingredient_name"], r["unit"],
                    r["current_stock"], r["demand_3d"], r["safety_stock"], r["rop"],
                    r["order_qty_raw"], r["order_qty_pack"], r["pack_size"], r["estimated_cost"],
                    r["status_urgent"], r["reason"],
                ),
            )
        conn.commit()

    print(
        f"Decision Engine complete ({datetime.now().strftime('%H:%M:%S')}): "
        f"{len(forecasts)} forecast rows, {len(rec_df)} recommendations "
        f"({(rec_df['status_urgent'] == 'MENDESAK').sum()} MENDESAK), "
        f"E7 stockout {sim_e7['policy_a_stockout_pct']}% -> {sim_e7['policy_b_stockout_pct']}%"
    )
    return forecasts, rec_df, sim_e7


if __name__ == "__main__":
    run_decision_engine()
