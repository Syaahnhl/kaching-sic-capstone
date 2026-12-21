"""
ETL Pipeline & SQLite Data Mart Builder for Kaching POS SIC Capstone.
Performs:
1. Raw data audit (duplicates, missing values, invalid amounts, canceled orders).
2. Deterministic deduplication by app_uuid (keeping earliest transaction_id).
3. Zero-padded daily panel construction (Top-30 menus x 30 days = 900 rows).
4. Strictly leakage-free feature engineering (all lags/rolling use .shift(1)).
5. SQLite Data Mart creation (10 tables) in data/kaching_analytics.db.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from config import DB_PATH, PROCESSED_DIR, RAW_DIR


def run_etl(raw_dir: Path = RAW_DIR, db_path: Path = DB_PATH) -> dict:
    menus = pd.read_csv(raw_dir / "menus.csv")
    ingredients = pd.read_csv(raw_dir / "ingredients.csv")
    bom = pd.read_csv(raw_dir / "bom.csv")
    tx_raw = pd.read_csv(raw_dir / "transactions_raw.csv")
    items_raw = pd.read_csv(raw_dir / "transaction_items_raw.csv")

    n_raw = len(tx_raw)
    n_dup_uuid = int(tx_raw.duplicated(subset=["app_uuid"], keep="first").sum())
    n_missing_payment = int(tx_raw["payment_method"].isna().sum())
    n_invalid_amount = int((tx_raw["total_amount"] <= 0).sum())
    n_batal = int((tx_raw["status"] == "Batal").sum())

    # 1. Deduplicate by app_uuid deterministically
    tx_dedup = (
        tx_raw.sort_values("transaction_id")
        .drop_duplicates(subset=["app_uuid"], keep="first")
        .copy()
    )

    # 2. Audit & clean missing values + invalid rows
    tx_dedup["payment_method"] = tx_dedup["payment_method"].fillna("Tidak Diketahui")
    tx_clean = tx_dedup.loc[
        (tx_dedup["status"] == "Selesai") & (tx_dedup["total_amount"] > 0)
    ].copy()
    tx_clean["created_at_device"] = pd.to_datetime(tx_clean["created_at_device"])
    tx_clean["hour"] = tx_clean["created_at_device"].dt.hour

    # Filter items belonging to valid transactions only
    valid_tx_ids = set(tx_clean["transaction_id"].tolist())
    items_clean = items_raw.loc[items_raw["transaction_id"].isin(valid_tx_ids)].copy()

    # 3. Aggregate daily menu sales (zero-padded panel)
    all_dates = pd.date_range(
        tx_clean["tanggal"].min(), tx_clean["tanggal"].max(), freq="D"
    ).strftime("%Y-%m-%d")
    all_menus = menus["menu_id"].tolist()

    panel_index = pd.MultiIndex.from_product(
        [all_dates, all_menus], names=["tanggal", "menu_id"]
    )
    panel = pd.DataFrame(index=panel_index).reset_index()

    merged_items = items_clean.merge(
        tx_clean[["transaction_id", "tanggal"]], on="transaction_id", how="inner"
    )
    daily_agg = (
        merged_items.groupby(["tanggal", "menu_id"], as_index=False)
        .agg(sum_qty=("quantity", "sum"), sum_sales=("subtotal", "sum"))
    )

    panel = panel.merge(daily_agg, on=["tanggal", "menu_id"], how="left")
    panel["sum_qty"] = panel["sum_qty"].fillna(0).astype(int)
    panel["sum_sales"] = panel["sum_sales"].fillna(0.0).astype(float)

    # Join menu metadata
    panel = panel.merge(
        menus[["menu_id", "menu_id_num", "menu_name", "category", "price", "hpp"]],
        on="menu_id",
        how="left",
    )

    # 4. Calendar & strictly causal (shift-1) features -> NO DATA LEAKAGE
    dt = pd.to_datetime(panel["tanggal"])
    panel["day_of_week"] = dt.dt.weekday
    panel["day_name"] = dt.dt.day_name()
    panel["is_weekend"] = (panel["day_of_week"] >= 5).astype(int)
    panel["is_payday_window"] = ((dt.dt.day >= 25) | (dt.dt.day <= 3)).astype(int)
    panel["price_norm"] = (panel["price"] - panel["price"].mean()) / panel["price"].std(ddof=0)

    panel = panel.sort_values(["menu_id", "tanggal"]).reset_index(drop=True)
    grp = panel.groupby("menu_id")["sum_qty"]

    panel["qty_lag_1"] = grp.shift(1)
    panel["qty_lag_7"] = grp.shift(7)
    panel["rolling_mean_7d"] = grp.transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    panel["rolling_std_7d"] = grp.transform(lambda s: s.shift(1).rolling(7, min_periods=2).std()).fillna(0.0)

    # Outlier flag for large catering orders (> menu median + 2.5 * IQR, strictly informative)
    med = grp.transform("median")
    q75 = grp.transform(lambda s: s.quantile(0.75))
    q25 = grp.transform(lambda s: s.quantile(0.25))
    iqr = (q75 - q25).clip(lower=1.0)
    panel["is_large_order"] = (panel["sum_qty"] > med + 2.5 * iqr).astype(int)

    # Fill cold-start lags with causal prior menu mean (fallback to lag_1 or 0)
    # Note: for rows where lag_7 is NaN (first 7 days), use rolling_mean_7d (strictly past)
    panel["qty_lag_1"] = panel["qty_lag_1"].fillna(panel["rolling_mean_7d"]).fillna(0.0)
    panel["qty_lag_7"] = panel["qty_lag_7"].fillna(panel["rolling_mean_7d"]).fillna(0.0)
    panel["rolling_mean_7d"] = panel["rolling_mean_7d"].fillna(panel["qty_lag_1"]).fillna(0.0)

    # Save processed CSVs
    panel.to_csv(PROCESSED_DIR / "daily_panel.csv", index=False)
    tx_clean.to_csv(PROCESSED_DIR / "transactions_clean.csv", index=False)
    items_clean.to_csv(PROCESSED_DIR / "transaction_items_clean.csv", index=False)

    # Audit log rows
    audit_rows = [
        {"tahap": "Total Baris Transaksi Mentah", "sebelum": n_raw, "sesudah": len(tx_clean), "keterangan": "Hanya transaksi status Selesai & total_amount > 0"},
        {"tahap": "Duplikasi app_uuid", "sebelum": n_dup_uuid, "sesudah": 0, "keterangan": "Deduplikasi deterministik keep='first'"},
        {"tahap": "Missing payment_method", "sebelum": n_missing_payment, "sesudah": 0, "keterangan": "Imputasi kategori 'Tidak Diketahui'"},
        {"tahap": "Nilai Tidak Valid (<= 0)", "sebelum": n_invalid_amount, "sesudah": 0, "keterangan": "Dikeluarkan dari analitik & dicatat di audit_log"},
        {"tahap": "Transaksi Batal", "sebelum": n_batal, "sesudah": 0, "keterangan": "Dikecualikan agar tidak membiaskan prediksi demand"},
        {"tahap": "Panel Harian Top-30 (Zero-Padded)", "sebelum": len(daily_agg), "sesudah": len(panel), "keterangan": f"{len(all_menus)} menu x {len(all_dates)} hari"},
    ]
    summary = {
        "n_raw_transactions": n_raw,
        "n_clean_transactions": len(tx_clean),
        "n_clean_items": len(items_clean),
        "total_qty_sold": int(panel["sum_qty"].sum()),
        "total_revenue": float(panel["sum_sales"].sum()),
        "n_menus": len(all_menus),
        "n_days": len(all_dates),
        "date_min": str(all_dates[0]),
        "date_max": str(all_dates[-1]),
        "n_dup_uuid": n_dup_uuid,
        "n_missing_payment": n_missing_payment,
        "n_invalid_amount": n_invalid_amount,
        "n_batal": n_batal,
        "n_large_order_days": int(panel["is_large_order"].sum()),
        "n_panel_rows": len(panel),
        "audit_table": audit_rows,
    }
    (PROCESSED_DIR / "etl_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # 5. Populate SQLite Data Mart (10 tables)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        menus.to_sql("menus", conn, if_exists="replace", index=False)
        ingredients.to_sql("ingredients", conn, if_exists="replace", index=False)
        bom.to_sql("bom", conn, if_exists="replace", index=False)
        tx_clean.to_sql("transactions", conn, if_exists="replace", index=False)
        items_clean.to_sql("transaction_items", conn, if_exists="replace", index=False)
        panel.to_sql("daily_menu_sales", conn, if_exists="replace", index=False)
        pd.DataFrame(audit_rows).to_sql("etl_audit_log", conn, if_exists="replace", index=False)

        # Initialize downstream tables (populated by train_evaluate.py & decision_engine.py)
        conn.execute(
            """CREATE TABLE IF NOT EXISTS model_run (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT,
                created_at TEXT,
                mape_blind7 REAL,
                wape_blind7 REAL,
                mae_blind7 REAL,
                rmse_blind7 REAL,
                bias_blind7 REAL,
                is_selected INTEGER
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS forecast (
                forecast_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER,
                tanggal TEXT,
                menu_id TEXT,
                menu_name TEXT,
                y_pred REAL,
                y_lower REAL,
                y_upper REAL,
                model_name TEXT
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS recommendation (
                rec_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER,
                ingredient_id TEXT,
                ingredient_name TEXT,
                unit TEXT,
                current_stock REAL,
                demand_3d REAL,
                safety_stock REAL,
                rop REAL,
                order_qty_raw REAL,
                order_qty_pack REAL,
                pack_size REAL,
                estimated_cost REAL,
                status_urgent TEXT,
                reason TEXT,
                approved INTEGER DEFAULT 0
            )"""
        )
        conn.commit()

    print(
        f"ETL complete: {n_raw} raw tx -> {len(tx_clean)} clean tx, "
        f"{len(items_clean)} clean items, {len(panel)} panel rows -> {db_path}"
    )
    return summary


if __name__ == "__main__":
    run_etl()
