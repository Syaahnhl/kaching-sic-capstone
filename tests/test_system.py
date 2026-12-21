"""Automated unit and integration tests for the Kaching POS SIC Capstone prototype."""
from __future__ import annotations

import json
import sqlite3
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from config import DB_PATH, DEFAULT_TARGET_MAPE, MODELS_DIR, PROCESSED_DIR, RAW_DIR
from decision_engine import compute_recommendations


class TestKachingSicPrototype(unittest.TestCase):
    def test_etl_integrity_and_no_leakage(self):
        panel = pd.read_csv(PROCESSED_DIR / "daily_panel.csv")
        etl = json.loads((PROCESSED_DIR / "etl_summary.json").read_text(encoding="utf-8"))

        self.assertEqual(len(panel), 900, "Panel harus Top-30 menu x 30 hari = 900 baris")
        self.assertEqual(etl["n_dup_uuid"], 14, "Harus mendeteksi 14 duplikasi retry app_uuid")
        self.assertFalse(panel["qty_lag_1"].isna().any(), "Tidak boleh ada NaN pada qty_lag_1")
        self.assertFalse(panel["rolling_mean_7d"].isna().any(), "Tidak boleh ada NaN pada rolling_mean_7d")

        # Anti-leakage check: lag_1 on day t must equal sum_qty on day t-1 for same menu
        sample = panel.loc[panel["menu_id"] == "MNU-01"].sort_values("tanggal").reset_index(drop=True)
        for i in range(1, len(sample)):
            self.assertAlmostEqual(sample.loc[i, "qty_lag_1"], sample.loc[i - 1, "sum_qty"], places=4)

    def test_model_evaluation_meets_kpi(self):
        exp = json.loads((MODELS_DIR / "experiment_results.json").read_text(encoding="utf-8"))
        sel_name = exp["selected_model"]
        sel = next(m for m in exp["models"] if m["model_name"] == sel_name)
        self.assertLessEqual(
            sel["mape_blind7"],
            DEFAULT_TARGET_MAPE,
            f"Model {sel_name} harus memenuhi target MAPE <= {DEFAULT_TARGET_MAPE}%",
        )
        self.assertTrue((MODELS_DIR / "best_model.pkl").exists())

    def test_decision_engine_pack_size_rounding(self):
        forecasts = pd.read_csv(PROCESSED_DIR / "forecasts_h3.csv")
        ingredients = pd.read_csv(RAW_DIR / "ingredients.csv")
        bom = pd.read_csv(RAW_DIR / "bom.csv")

        recs = compute_recommendations(forecasts, ingredients, bom, service_level_z=1.65)
        self.assertEqual(len(recs), len(ingredients))
        for _, r in recs.iterrows():
            if r["order_qty_raw"] > 0:
                rem = r["order_qty_pack"] % r["pack_size"]
                self.assertAlmostEqual(min(rem, r["pack_size"] - rem), 0.0, places=4)
                self.assertGreaterEqual(r["order_qty_pack"], r["order_qty_raw"])
            self.assertIn(r["status_urgent"], ("MENDESAK", "PANTAU", "AMAN"))

    def test_sqlite_data_mart_tables(self):
        self.assertTrue(DB_PATH.exists(), "Database SQLite harus tersedia")
        with sqlite3.connect(DB_PATH) as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            }
        expected = {
            "menus", "ingredients", "bom", "transactions", "transaction_items",
            "daily_menu_sales", "etl_audit_log", "model_run", "forecast", "recommendation",
        }
        self.assertTrue(expected.issubset(tables), f"Tabel hilang: {expected - tables}")


if __name__ == "__main__":
    unittest.main()
