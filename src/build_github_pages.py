"""
Export the real Python ETL, model evaluation, forecast, and Decision Engine
outputs into a standalone, interactive GitHub Pages dashboard at docs/index.html.
Uses Plotly.js CDN + client-side JS Decision Engine (Service Level z & What-If
stock overrides recalculate Safety Stock, ROP, pack size rounding, urgency,
CSV PO export, and WhatsApp draft links in real time).
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

from config import BASE_DIR, DB_PATH, MODELS_DIR, PROCESSED_DIR, RAW_DIR

DOCS_DIR = BASE_DIR / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def build_payload() -> dict:
    panel = pd.read_csv(PROCESSED_DIR / "daily_panel.csv")
    tx = pd.read_csv(PROCESSED_DIR / "transactions_clean.csv")
    etl = json.loads((PROCESSED_DIR / "etl_summary.json").read_text(encoding="utf-8"))
    forecasts = pd.read_csv(PROCESSED_DIR / "forecasts_h3.csv")
    ingredients = pd.read_csv(RAW_DIR / "ingredients.csv")
    bom = pd.read_csv(RAW_DIR / "bom.csv")
    exp = json.loads((MODELS_DIR / "experiment_results.json").read_text(encoding="utf-8"))
    blind = pd.read_csv(MODELS_DIR / "blind_test_predictions.csv")
    fi = pd.read_csv(MODELS_DIR / "feature_importance.csv")
    sim_e7 = json.loads((MODELS_DIR / "simulation_e7.json").read_text(encoding="utf-8"))

    # Historical daily totals
    hist_daily = (
        panel.groupby("tanggal", as_index=False)["sum_qty"].sum()
        .sort_values("tanggal")
    )
    fc_daily = (
        forecasts.groupby("tanggal", as_index=False)
        .agg(qty=("y_pred", "sum"), lower=("y_lower", "sum"), upper=("y_upper", "sum"))
        .sort_values("tanggal")
    )

    # Day of week average
    day_en_id = {
        "Monday": "Senin", "Tuesday": "Selasa", "Wednesday": "Rabu",
        "Thursday": "Kamis", "Friday": "Jumat", "Saturday": "Sabtu", "Sunday": "Minggu",
    }
    dow_df = panel.copy()
    dow_df["hari"] = dow_df["day_name"].map(day_en_id)
    dow_agg = dow_df.groupby(["day_of_week", "hari"], as_index=False)["sum_qty"].sum()
    n_days = dow_df.groupby("hari")["tanggal"].nunique().reset_index(name="n_hari")
    dow_agg = dow_agg.merge(n_days, on="hari")
    dow_agg["rata_porsi"] = (dow_agg["sum_qty"] / dow_agg["n_hari"]).round(1)
    dow_agg = dow_agg.sort_values("day_of_week")

    # Per-menu series (compact)
    menu_series = {}
    for _, m in panel[["menu_id", "menu_name", "category"]].drop_duplicates().iterrows():
        mid = m["menu_id"]
        mh = panel.loc[panel["menu_id"] == mid].sort_values("tanggal")
        mf = forecasts.loc[forecasts["menu_id"] == mid].sort_values("tanggal")
        menu_series[mid] = {
            "name": m["menu_name"],
            "category": m["category"],
            "hist_dates": mh["tanggal"].tolist(),
            "hist_qty": mh["sum_qty"].astype(int).tolist(),
            "fc_dates": mf["tanggal"].tolist(),
            "fc_qty": [round(float(x), 2) for x in mf["y_pred"]],
            "fc_lower": [round(float(x), 2) for x in mf["y_lower"]],
            "fc_upper": [round(float(x), 2) for x in mf["y_upper"]],
        }

    # Pre-aggregate ingredient daily forecast demand & sigma for client-side Decision Engine
    fc_bom = forecasts[["tanggal", "menu_id", "y_pred", "y_upper"]].merge(bom, on="menu_id", how="inner")
    fc_bom["demand_d"] = fc_bom["y_pred"] * fc_bom["qty_per_porsi"]
    fc_bom["upper_d"] = fc_bom["y_upper"] * fc_bom["qty_per_porsi"]
    daily_ing = (
        fc_bom.groupby(["ingredient_id", "tanggal"], as_index=False)
        .agg(demand=("demand_d", "sum"), upper=("upper_d", "sum"))
    )

    ing_payload = []
    for _, row in ingredients.iterrows():
        iid = row["ingredient_id"]
        sub = daily_ing.loc[daily_ing["ingredient_id"] == iid]
        demand_3d = float(sub["demand"].sum())
        avg_daily = float(sub["demand"].mean()) if len(sub) > 0 else 0.0
        avg_sigma = float(((sub["upper"] - sub["demand"]) / 1.28).mean()) if len(sub) > 0 else 0.0
        ing_payload.append({
            "id": iid,
            "name": row["ingredient_name"],
            "unit": row["unit"],
            "lead_time": int(row["lead_time_hari"]),
            "shelf_life": int(row["shelf_life_hari"]),
            "pack_size": float(row["pack_size"]),
            "unit_cost": float(row["unit_cost"]),
            "current_stock": float(row["current_stock"]),
            "demand_3d": round(demand_3d, 3),
            "avg_daily": round(avg_daily, 3),
            "avg_sigma": round(avg_sigma, 3),
        })

    # Blind test daily vs actual for selected model
    sel_name = exp["selected_model"]
    b_sel = blind.loc[blind["model_name"] == sel_name].copy()
    b_daily = b_sel.groupby("tanggal", as_index=False).agg(act=("sum_qty", "sum"), pred=("y_pred", "sum")).sort_values("tanggal")
    b_sel["error"] = (b_sel["y_pred"] - b_sel["sum_qty"]).round(2)
    b_sel["abs_error"] = b_sel["error"].abs().round(2)
    top_errors = b_sel.sort_values("abs_error", ascending=False).head(10)[
        ["tanggal", "menu_name", "sum_qty", "y_pred", "error", "abs_error"]
    ].to_dict(orient="records")

    # Hourly & payment distributions
    hr_df = tx.groupby("hour", as_index=False)["transaction_id"].count().sort_values("hour")
    pay_df = tx["payment_method"].value_counts()

    # SQLite table counts
    sqlite_tables = []
    if DB_PATH.exists():
        with sqlite3.connect(DB_PATH) as conn:
            names = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            for (tname,) in names:
                cnt = conn.execute(f"SELECT COUNT(*) FROM {tname}").fetchone()[0]
                sqlite_tables.append({"table": tname, "rows": int(cnt)})

    # Policy simulation per ingredient for dynamic z recalculation in JS
    test_dates = sorted(blind["tanggal"].unique())
    train_panel = panel.loc[~panel["tanggal"].isin(test_dates)]
    act_ing = (
        panel.loc[panel["tanggal"].isin(test_dates), ["tanggal", "menu_id", "sum_qty"]]
        .merge(bom, on="menu_id", how="inner")
        .assign(qty=lambda d: d["sum_qty"] * d["qty_per_porsi"])
        .groupby(["ingredient_id", "tanggal"], as_index=False)["qty"].sum()
    )
    tr_ing = (
        train_panel[["tanggal", "menu_id", "sum_qty"]]
        .merge(bom, on="menu_id", how="inner")
        .assign(qty=lambda d: d["sum_qty"] * d["qty_per_porsi"])
        .groupby(["ingredient_id", "tanggal"], as_index=False)["qty"].sum()
    )
    fc_ing = (
        b_sel[["tanggal", "menu_id", "y_pred"]]
        .merge(bom, on="menu_id", how="inner")
        .assign(qty=lambda d: d["y_pred"] * d["qty_per_porsi"])
        .groupby(["ingredient_id", "tanggal"], as_index=False)["qty"].sum()
    )
    sim_rows = []
    for _, ing in ingredients.iterrows():
        iid = ing["ingredient_id"]
        cost = float(ing["unit_cost"])
        is_perish = int(ing["shelf_life_hari"]) <= 5
        hv = tr_ing.loc[tr_ing["ingredient_id"] == iid, "qty"]
        p80 = float(hv.quantile(0.80)) if len(hv) else 0.0
        sig = float(hv.std(ddof=1)) if len(hv) >= 2 else 0.0
        for dt in test_dates:
            ar = act_ing.loc[(act_ing["ingredient_id"] == iid) & (act_ing["tanggal"] == dt), "qty"]
            fr = fc_ing.loc[(fc_ing["ingredient_id"] == iid) & (fc_ing["tanggal"] == dt), "qty"]
            sim_rows.append({
                "act": round(float(ar.iloc[0]) if len(ar) else 0.0, 3),
                "fc": round(float(fr.iloc[0]) if len(fr) else p80, 3),
                "p80": round(p80, 3),
                "sig": round(sig, 3),
                "cost": cost,
                "perish": is_perish,
            })

    return {
        "etl": etl,
        "exp": exp,
        "sim_e7_default": sim_e7,
        "sim_rows": sim_rows,
        "hist_daily": {
            "dates": hist_daily["tanggal"].tolist(),
            "qty": hist_daily["sum_qty"].astype(int).tolist(),
        },
        "fc_daily": {
            "dates": fc_daily["tanggal"].tolist(),
            "qty": [round(float(x), 1) for x in fc_daily["qty"]],
            "lower": [round(float(x), 1) for x in fc_daily["lower"]],
            "upper": [round(float(x), 1) for x in fc_daily["upper"]],
        },
        "dow": {
            "labels": dow_agg["hari"].tolist(),
            "dow_idx": dow_agg["day_of_week"].astype(int).tolist(),
            "avg_qty": dow_agg["rata_porsi"].tolist(),
        },
        "menus": menu_series,
        "ingredients": ing_payload,
        "feature_importance": fi.to_dict(orient="records"),
        "blind_daily": {
            "dates": b_daily["tanggal"].tolist(),
            "act": [round(float(x), 1) for x in b_daily["act"]],
            "pred": [round(float(x), 1) for x in b_daily["pred"]],
        },
        "top_errors": top_errors,
        "hourly": {
            "hours": hr_df["hour"].astype(int).tolist(),
            "counts": hr_df["transaction_id"].astype(int).tolist(),
        },
        "payments": {
            "labels": pay_df.index.tolist(),
            "counts": [int(x) for x in pay_df.values],
        },
        "sqlite_tables": sqlite_tables,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Kaching SIC — Demand Forecast & Smart Restock Dashboard</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet" />
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {
      --bg: #f8fafc;
      --surface: #ffffff;
      --border: #e2e8f0;
      --border-strong: #cbd5e1;
      --text: #0f172a;
      --text-secondary: #475569;
      --muted: #64748b;

      --sb-bg: #ffffff;
      --sb-surface: #f8fafc;
      --sb-border: #e2e8f0;
      --sb-text: #0f172a;
      --sb-muted: #64748b;
      --sb-hover: #f1f5f9;
      --sb-active-bg: #eff6ff;
      --sb-active-fg: #2563eb;
      --sb-width: 268px;
      --sb-mini: 74px;

      --primary: #2563eb;
      --primary-dark: #1d4ed8;
      --primary-soft: #eff6ff;
      --primary-border: #bfdbfe;
      --sky: #38bdf8;
      --emerald: #059669;
      --emerald-bg: #ecfdf5;
      --amber: #d97706;
      --amber-bg: #fffbeb;
      --rose: #dc2626;
      --rose-bg: #fef2f2;

      --radius: 14px;
      --radius-sm: 9px;
      --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04);
      --shadow-md: 0 4px 12px rgba(37, 99, 235, 0.07);
    }

    * { box-sizing: border-box; }
    html, body { height: 100%; }
    body {
      margin: 0;
      font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      display: flex;
      -webkit-font-smoothing: antialiased;
    }

    /* ── SIDEBAR ───────────────────────────────────────────── */
    .sidebar {
      width: var(--sb-width);
      background: var(--sb-bg);
      color: var(--sb-text);
      display: flex;
      flex-direction: column;
      position: fixed;
      top: 0; left: 0; bottom: 0;
      z-index: 50;
      border-right: 1px solid var(--sb-border);
      transition: width 0.22s cubic-bezier(.4,0,.2,1), transform 0.22s cubic-bezier(.4,0,.2,1);
      overflow: hidden;
    }
    .sidebar.collapsed { width: var(--sb-mini); }

    .sb-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 18px 16px 14px;
      border-bottom: 1px solid var(--sb-border);
      min-height: 72px;
      gap: 10px;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 11px;
      min-width: 0;
      text-decoration: none;
      color: inherit;
    }
    .brand-logo {
      width: 36px; height: 36px; flex-shrink: 0;
      border-radius: 10px;
      background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
      display: grid; place-items: center;
      box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
    }
    .brand-text { min-width: 0; transition: opacity 0.15s; }
    .brand-title {
      font-size: 0.98rem; font-weight: 700; letter-spacing: -0.02em;
      color: var(--text); white-space: nowrap; display: flex; align-items: center; gap: 6px;
    }
    .brand-pill {
      font-size: 0.62rem; font-weight: 700; padding: 1px 6px; border-radius: 999px;
      background: var(--primary-soft); color: var(--primary); border: 1px solid var(--primary-border); letter-spacing: 0.02em;
    }
    .brand-sub {
      font-size: 0.72rem; color: var(--sb-muted); white-space: nowrap;
      overflow: hidden; text-overflow: ellipsis; margin-top: 1px;
    }
    .collapse-btn {
      width: 28px; height: 28px; flex-shrink: 0;
      border-radius: 7px; border: 1px solid var(--sb-border);
      background: #fff; color: var(--sb-muted);
      display: grid; place-items: center; cursor: pointer; transition: 0.15s;
    }
    .collapse-btn:hover { background: var(--sb-hover); color: var(--primary); border-color: var(--primary-border); }
    .sidebar.collapsed .brand-text,
    .sidebar.collapsed .nav-section-label,
    .sidebar.collapsed .nav-label,
    .sidebar.collapsed .nav-badge,
    .sidebar.collapsed .sb-controls,
    .sidebar.collapsed .sb-footer-text { display: none; }
    .sidebar.collapsed .sb-head { justify-content: center; padding: 18px 8px 14px; }
    .sidebar.collapsed .collapse-btn { display: none; }
    .sidebar.collapsed .brand { cursor: pointer; }

    .sb-nav {
      flex: 1;
      overflow-y: auto;
      padding: 14px 12px;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .sb-nav::-webkit-scrollbar { width: 4px; }
    .sb-nav::-webkit-scrollbar-thumb { background: rgba(148,163,184,0.2); border-radius: 99px; }

    .nav-section-label {
      font-size: 0.66rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: #94a3b8;
      padding: 10px 10px 4px;
      margin-top: 4px;
    }
    .nav-section-label:first-child { margin-top: 0; padding-top: 2px; }

    .nav-btn {
      width: 100%;
      display: flex;
      align-items: center;
      gap: 11px;
      padding: 9px 11px;
      border-radius: 9px;
      border: 1px solid transparent;
      background: transparent;
      color: var(--text-secondary);
      font-family: inherit;
      font-size: 0.855rem;
      font-weight: 500;
      cursor: pointer;
      text-align: left;
      transition: all 0.14s ease;
      position: relative;
      white-space: nowrap;
    }
    .nav-btn svg { width: 18px; height: 18px; flex-shrink: 0; stroke-width: 1.9; color: #64748b; }
    .nav-btn:hover { background: var(--sb-hover); color: var(--text); }
    .nav-btn:hover svg { color: var(--primary); }
    .nav-btn.active {
      background: var(--sb-active-bg);
      border-color: var(--primary-border);
      color: var(--sb-active-fg);
      font-weight: 600;
    }
    .nav-btn.active::before {
      content: "";
      position: absolute;
      left: -12px; top: 8px; bottom: 8px;
      width: 3px; border-radius: 0 3px 3px 0;
      background: var(--primary);
    }
    .nav-btn.active svg { color: var(--primary); }
    .nav-label { flex: 1; overflow: hidden; text-overflow: ellipsis; }
    .nav-badge {
      font-size: 0.68rem; font-weight: 700; padding: 1px 7px; border-radius: 999px;
      background: var(--rose-bg); color: var(--rose); border: 1px solid #fecaca;
      font-variant-numeric: tabular-nums;
    }
    .nav-badge.ok { background: var(--primary-soft); color: var(--primary); border-color: var(--primary-border); }
    .sidebar.collapsed .nav-btn { justify-content: center; padding: 10px 0; }
    .sidebar.collapsed .nav-btn.active::before { left: -12px; }

    /* Sidebar SPK Segmented Control */
    .sb-controls {
      margin: 0 12px 12px;
      padding: 12px;
      border-radius: 11px;
      background: var(--sb-surface);
      border: 1px solid var(--sb-border);
    }
    .sb-ctrl-head {
      display: flex; justify-content: space-between; align-items: center;
      font-size: 0.72rem; font-weight: 600; color: var(--text-secondary); margin-bottom: 8px;
    }
    .sb-ctrl-val { color: var(--primary); font-weight: 700; font-variant-numeric: tabular-nums; }
    .seg-group {
      display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px;
      background: #e2e8f0; padding: 3px; border-radius: 8px;
    }
    .seg-btn {
      border: none; background: transparent; color: var(--text-secondary);
      font-family: inherit; font-size: 0.74rem; font-weight: 600;
      padding: 6px 0; border-radius: 6px; cursor: pointer; transition: 0.15s;
      font-variant-numeric: tabular-nums;
    }
    .seg-btn:hover { color: var(--text); }
    .seg-btn.active { background: var(--primary); color: #fff; box-shadow: 0 1px 4px rgba(37,99,235,0.3); }
    .sb-ctrl-hint { font-size: 0.69rem; color: var(--sb-muted); margin-top: 7px; line-height: 1.35; }

    .sb-footer {
      padding: 12px 14px;
      border-top: 1px solid var(--sb-border);
      display: flex; align-items: center; gap: 10px;
      background: #f8fafc;
    }
    .sb-status-dot {
      width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0;
      background: #10b981; box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.16);
    }
    .sb-footer-text { font-size: 0.72rem; color: var(--sb-muted); line-height: 1.35; min-width: 0; }
    .sb-footer-text strong { color: var(--text); display: block; font-size: 0.75rem; }
    .sb-footer-text a { color: var(--primary); text-decoration: none; font-weight: 500; }
    .sb-footer-text a:hover { text-decoration: underline; }
    .sidebar.collapsed .sb-footer { justify-content: center; padding: 14px 0; }

    /* Expand handle shown only when collapsed on desktop */
    .expand-fab {
      display: none;
      position: fixed; left: calc(var(--sb-mini) - 12px); top: 58px; z-index: 60;
      width: 24px; height: 24px; border-radius: 50%;
      background: var(--primary); color: #fff; border: 2px solid var(--bg);
      align-items: center; justify-content: center; cursor: pointer;
      box-shadow: var(--shadow-md);
    }
    .sidebar.collapsed + .expand-fab { display: flex; }

    /* Mobile backdrop */
    .backdrop {
      display: none; position: fixed; inset: 0;
      background: rgba(15, 23, 42, 0.45); backdrop-filter: blur(2px); z-index: 40;
    }
    .backdrop.show { display: block; }

    /* ── MAIN WORKSPACE ────────────────────────────────────── */
    .workspace {
      flex: 1;
      margin-left: var(--sb-width);
      min-width: 0;
      display: flex;
      flex-direction: column;
      transition: margin-left 0.22s cubic-bezier(.4,0,.2,1);
    }
    .sidebar.collapsed ~ .workspace { margin-left: var(--sb-mini); }

    .topbar {
      position: sticky; top: 0; z-index: 30;
      height: 60px;
      background: rgba(255, 255, 255, 0.88);
      backdrop-filter: blur(10px);
      border-bottom: 1px solid var(--border);
      padding: 0 28px;
      display: flex; align-items: center; justify-content: space-between; gap: 12px;
    }
    .topbar-left { display: flex; align-items: center; gap: 12px; min-width: 0; }
    .menu-toggle {
      display: none; width: 34px; height: 34px; border-radius: 8px;
      border: 1px solid var(--border); background: #fff; color: var(--text);
      align-items: center; justify-content: center; cursor: pointer;
    }
    .breadcrumb {
      font-size: 0.84rem; color: var(--muted); white-space: nowrap;
      overflow: hidden; text-overflow: ellipsis;
    }
    .breadcrumb strong { color: var(--text); font-weight: 600; }
    .topbar-right { display: flex; align-items: center; gap: 10px; flex-shrink: 0; }
    .chip {
      display: inline-flex; align-items: center; gap: 6px;
      padding: 5px 10px; border-radius: 999px;
      font-size: 0.74rem; font-weight: 600; white-space: nowrap;
      border: 1px solid var(--border); background: #fff; color: var(--text-secondary);
      font-variant-numeric: tabular-nums;
    }
    .chip.live { background: var(--emerald-bg); border-color: #a7f3d0; color: #047857; }
    .chip.live .dot { width: 6px; height: 6px; border-radius: 50%; background: #10b981; }
    .chip.demo { background: var(--amber-bg); border-color: #fde68a; color: #b45309; }

    main {
      padding: 24px 28px 40px;
      max-width: 1320px;
      width: 100%;
      margin: 0 auto;
    }
    .page { display: none; animation: fadeIn 0.18s ease; }
    .page.active { display: block; }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }

    .page-head { margin-bottom: 20px; display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; flex-wrap: wrap; }
    .page-head h2 { margin: 0 0 4px; font-size: 1.5rem; font-weight: 700; letter-spacing: -0.025em; }
    .page-head p { margin: 0; color: var(--muted); font-size: 0.88rem; }

    /* KPI CARDS */
    .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 18px; }
    .kpi {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: var(--radius); padding: 16px 18px;
      box-shadow: var(--shadow-sm); transition: border-color 0.15s, box-shadow 0.15s;
    }
    .kpi:hover { border-color: var(--border-strong); box-shadow: var(--shadow-md); }
    .kpi-top { display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; }
    .kpi .label { font-size: 0.77rem; color: var(--muted); font-weight: 600; }
    .kpi-icon {
      width: 30px; height: 30px; border-radius: 8px; display: grid; place-items: center;
      background: var(--primary-soft); color: var(--primary);
    }
    .kpi-icon.green { background: var(--emerald-bg); color: var(--emerald); }
    .kpi-icon.amber { background: var(--amber-bg); color: var(--amber); }
    .kpi-icon.red { background: var(--rose-bg); color: var(--rose); }
    .kpi-icon svg { width: 16px; height: 16px; }
    .kpi .value { font-size: 1.48rem; font-weight: 700; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; margin-bottom: 6px; }
    .kpi .delta {
      display: inline-flex; align-items: center; gap: 4px;
      font-size: 0.73rem; font-weight: 600; padding: 2px 8px; border-radius: 999px;
      background: var(--emerald-bg); color: #047857;
    }
    .kpi .delta.warn { background: var(--rose-bg); color: #b91c1c; }
    .kpi .delta.neutral { background: #f1f5f9; color: var(--text-secondary); }

    /* CARDS & GRIDS */
    .grid-2 { display: grid; grid-template-columns: 1.38fr 1fr; gap: 16px; margin-bottom: 16px; }
    .grid-eq { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 16px; }
    .card {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: var(--radius); padding: 18px 20px; margin-bottom: 16px;
      box-shadow: var(--shadow-sm);
    }
    .card-head {
      display: flex; align-items: center; justify-content: space-between;
      margin-bottom: 12px; gap: 12px; flex-wrap: wrap;
    }
    .card h3 { margin: 0; font-size: 0.96rem; font-weight: 700; letter-spacing: -0.01em; }
    .card-sub { font-size: 0.77rem; color: var(--muted); }

    /* CONTROLS */
    .controls { display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 14px; align-items: flex-end; }
    .ctrl label { display: block; font-size: 0.73rem; color: var(--muted); font-weight: 600; margin-bottom: 5px; }
    .ctrl select, .ctrl input {
      padding: 8px 11px; border: 1px solid var(--border-strong); border-radius: var(--radius-sm);
      font-family: inherit; font-size: 0.84rem; background: #fff; color: var(--text); outline: none;
      transition: border-color 0.15s, box-shadow 0.15s;
    }
    .ctrl select:focus, .ctrl input:focus { border-color: var(--primary); box-shadow: 0 0 0 3px rgba(37,99,235,0.12); }

    /* TABLES */
    .table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 10px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.82rem; font-variant-numeric: tabular-nums; }
    th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); vertical-align: middle; }
    th {
      background: #f8fafc; font-weight: 600; color: var(--text-secondary);
      font-size: 0.73rem; text-transform: uppercase; letter-spacing: 0.04em;
      white-space: nowrap; position: sticky; top: 0;
    }
    tbody tr:last-child td { border-bottom: none; }
    tbody tr:hover { background: #f8fafc; }
    .num { text-align: right; white-space: nowrap; }

    .badge {
      display: inline-flex; align-items: center; gap: 5px;
      padding: 3px 9px; border-radius: 999px; font-weight: 700; font-size: 0.71rem; white-space: nowrap;
    }
    .MENDESAK { background: var(--rose-bg); color: #b91c1c; border: 1px solid #fecaca; }
    .PANTAU { background: var(--amber-bg); color: #b45309; border: 1px solid #fde68a; }
    .AMAN { background: var(--emerald-bg); color: #047857; border: 1px solid #a7f3d0; }

    .btn {
      display: inline-flex; align-items: center; gap: 7px;
      background: var(--primary); color: #fff; border: none;
      padding: 9px 15px; border-radius: var(--radius-sm);
      font-family: inherit; font-weight: 600; font-size: 0.83rem;
      cursor: pointer; text-decoration: none; transition: background 0.15s, transform 0.1s;
    }
    .btn:hover { background: var(--primary-dark); }
    .btn:active { transform: translateY(1px); }
    .btn.green { background: #059669; }
    .btn.green:hover { background: #047857; }
    .btn.ghost { background: #fff; color: var(--text); border: 1px solid var(--border-strong); }
    .btn.ghost:hover { background: #f8fafc; }
    .btn svg { width: 15px; height: 15px; }

    /* WHAT-IF PANEL */
    details.whatif summary {
      cursor: pointer; font-weight: 600; font-size: 0.88rem; color: var(--primary);
      list-style: none; display: flex; align-items: center; justify-content: space-between;
    }
    details.whatif summary::-webkit-details-marker { display: none; }
    .whatif-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(195px, 1fr)); gap: 10px; margin-top: 12px; }
    .whatif-item label { font-size: 0.74rem; color: var(--text-secondary); font-weight: 500; display: block; margin-bottom: 4px; }
    .whatif-item input {
      width: 100%; padding: 6px 9px; border: 1px solid var(--border-strong);
      border-radius: 7px; font-family: inherit; font-size: 0.83rem; font-variant-numeric: tabular-nums;
    }
    .small { font-size: 0.78rem; color: var(--muted); line-height: 1.45; }

    /* RESPONSIVE */
    @media (max-width: 1024px) {
      .grid-2, .grid-eq { grid-template-columns: 1fr; }
    }
    @media (max-width: 820px) {
      .sidebar { transform: translateX(-100%); width: var(--sb-width) !important; }
      .sidebar.open { transform: translateX(0); box-shadow: 0 20px 50px rgba(0,0,0,0.4); }
      .expand-fab, .collapse-btn { display: none !important; }
      .workspace { margin-left: 0 !important; }
      .menu-toggle { display: inline-flex; }
      .topbar { padding: 0 16px; }
      main { padding: 16px 16px 32px; }
      .chip.demo { display: none; }
    }
  </style>
</head>
<body>
  <!-- MOBILE BACKDROP -->
  <div class="backdrop" id="backdrop" onclick="closeMobileNav()"></div>

  <!-- SIDEBAR -->
  <aside class="sidebar" id="sidebar">
    <div class="sb-head">
      <div class="brand" onclick="if(document.getElementById('sidebar').classList.contains('collapsed')) toggleCollapse();" title="Kaching SIC">
        <div class="brand-logo">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M3 3v18h18"/><path d="m7 14 4-4 4 3 5-6"/>
          </svg>
        </div>
        <div class="brand-text">
          <div class="brand-title">Kaching SIC <span class="brand-pill">v1.0</span></div>
          <div class="brand-sub">Restoran Bukit Padangan</div>
        </div>
      </div>
      <button class="collapse-btn" onclick="toggleCollapse()" title="Ciutkan sidebar">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="m15 18-6-6 6-6"/>
        </svg>
      </button>
    </div>

    <nav class="sb-nav">
      <div class="nav-section-label">Overview</div>
      <button class="nav-btn active" data-page="p1" data-title="Ringkasan Eksekutif" onclick="showPage('p1', this)" title="Ringkasan Eksekutif">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="9" rx="1"/><rect x="14" y="3" width="7" height="5" rx="1"/><rect x="14" y="12" width="7" height="9" rx="1"/><rect x="3" y="16" width="7" height="5" rx="1"/></svg>
        <span class="nav-label">Ringkasan Eksekutif</span>
      </button>

      <div class="nav-section-label">Analitik &amp; SPK</div>
      <button class="nav-btn" data-page="p2" data-title="Prediksi per Menu (H=3)" onclick="showPage('p2', this)" title="Prediksi per Menu (H=3)">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg>
        <span class="nav-label">Prediksi per Menu</span>
        <span class="nav-badge ok">H=3</span>
      </button>
      <button class="nav-btn" data-page="p3" data-title="Rekomendasi Belanja (SPK)" onclick="showPage('p3', this)" title="Rekomendasi Belanja (SPK)">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><circle cx="9" cy="21" r="1"/><circle cx="20" cy="21" r="1"/><path d="M1 1h4l2.68 13.39a2 2 0 0 0 2 1.61h9.72a2 2 0 0 0 2-1.61L23 6H6"/></svg>
        <span class="nav-label">Rekomendasi Belanja</span>
        <span class="nav-badge" id="nav-urgent-badge">0</span>
      </button>
      <button class="nav-btn" data-page="p4" data-title="Evaluasi Model & Eksperimen" onclick="showPage('p4', this)" title="Evaluasi Model & Eksperimen">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20V10"/><path d="M18 20V4"/><path d="M6 20v-4"/></svg>
        <span class="nav-label">Evaluasi Model</span>
      </button>

      <div class="nav-section-label">Sistem &amp; Data</div>
      <button class="nav-btn" data-page="p5" data-title="Kualitas Data & ETL Audit" onclick="showPage('p5', this)" title="Kualitas Data & ETL Audit">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/></svg>
        <span class="nav-label">Kualitas Data &amp; ETL</span>
      </button>
      <button class="nav-btn" data-page="p6" data-title="Tentang & Batasan Sistem" onclick="showPage('p6', this)" title="Tentang & Batasan Sistem">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg>
        <span class="nav-label">Tentang &amp; Batasan</span>
      </button>
    </nav>

    <div class="sb-controls">
      <div class="sb-ctrl-head">
        <span>Target Service Level</span>
        <span class="sb-ctrl-val" id="sb-z-label">95% (z=1.65)</span>
      </div>
      <div class="seg-group">
        <button class="seg-btn" data-z="1.28" onclick="setServiceLevel(1.28, this)">90%</button>
        <button class="seg-btn active" data-z="1.65" onclick="setServiceLevel(1.65, this)">95%</button>
        <button class="seg-btn" data-z="2.05" onclick="setServiceLevel(2.05, this)">98%</button>
      </div>
      <div class="sb-ctrl-hint" id="sb-z-hint">Seimbang antara efisiensi stok &amp; pencegahan stockout.</div>
    </div>

    <div class="sb-footer">
      <span class="sb-status-dot" title="Pipeline aktif"></span>
      <div class="sb-footer-text">
        <strong id="sb-model-name">Model Aktif</strong>
        Data sampel simulasi &bull; <a href="https://github.com/Syaahnhl/kaching-sic-capstone" target="_blank" rel="noopener">GitHub</a>
      </div>
    </div>
  </aside>

  <button class="expand-fab" onclick="toggleCollapse()" title="Perluas sidebar">
    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
      <path d="m9 18 6-6-6-6"/>
    </svg>
  </button>

  <!-- WORKSPACE -->
  <div class="workspace">
    <header class="topbar">
      <div class="topbar-left">
        <button class="menu-toggle" onclick="openMobileNav()" aria-label="Buka menu">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 6h16M4 12h16M4 18h16"/></svg>
        </button>
        <div class="breadcrumb">Kaching SIC &nbsp;/&nbsp; <strong id="top-crumb">Ringkasan Eksekutif</strong></div>
      </div>
      <div class="topbar-right">
        <span class="chip demo">Data Sampel Simulasi</span>
        <span class="chip live"><span class="dot"></span><span id="top-model-chip">Model Aktif</span></span>
      </div>
    </header>

    <main>
      <!-- PAGE 1 -->
      <section id="p1" class="page active">
        <div class="page-head">
          <div>
            <h2>Ringkasan Eksekutif</h2>
            <p id="p1-sub"></p>
          </div>
          <button class="btn" onclick="goToProcurement()">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="9" cy="21" r="1"/><circle cx="20" cy="21" r="1"/><path d="M1 1h4l2.68 13.39a2 2 0 0 0 2 1.61h9.72a2 2 0 0 0 2-1.61L23 6H6"/></svg>
            Lihat Rekomendasi Belanja
          </button>
        </div>
        <div class="kpi-grid" id="p1-kpis"></div>
        <div class="grid-2">
          <div class="card">
            <div class="card-head">
              <div>
                <h3>Tren Penjualan Harian &amp; Proyeksi H=3</h3>
                <div class="card-sub">Aktual 30 hari + ramalan rekursif dengan selang kepercayaan 80%</div>
              </div>
            </div>
            <div id="chart-trend" style="height:330px;"></div>
          </div>
          <div class="card">
            <div class="card-head">
              <div>
                <h3>Efek Hari Operasional</h3>
                <div class="card-sub">Rata-rata porsi terjual per hari (Jumat–Minggu lebih tinggi)</div>
              </div>
            </div>
            <div id="chart-dow" style="height:330px;"></div>
          </div>
        </div>
        <div class="card">
          <div class="card-head">
            <div>
              <h3>Dampak Kebijakan SPK — Simulasi Blind Test 7 Hari (E7)</h3>
              <div class="card-sub">Perbandingan kebijakan manual konstan (P80) vs sistem cerdas dinamis</div>
            </div>
          </div>
          <div class="kpi-grid" id="p1-e7" style="margin-bottom:8px;"></div>
          <p class="small" style="margin:0;">Proksi waste menghitung sisa stok harian bahan mudah busuk (shelf life ≤ 5 hari) × 35% biaya satuan. Merupakan simulasi historis, bukan pencatatan limbah dapur aktual.</p>
        </div>
      </section>

      <!-- PAGE 2 -->
      <section id="p2" class="page">
        <div class="page-head">
          <div>
            <h2>Prediksi Permintaan per Menu (Horizon H=3)</h2>
            <p>Dihasilkan secara rekursif oleh model terpilih dengan selang prediksi 80%.</p>
          </div>
        </div>
        <div class="card">
          <div class="card-head" style="margin-bottom:14px;">
            <div>
              <h3 id="menu-chart-title">Historis &amp; Proyeksi Menu</h3>
              <div class="card-sub">Aktual 30 hari &amp; proyeksi 3 hari ke depan dengan selang kepercayaan 80%</div>
            </div>
          </div>
          <div class="controls">
            <div class="ctrl">
              <label for="catFilter">Filter Kategori</label>
              <select id="catFilter" onchange="populateMenuOptions(); renderMenuPage();"></select>
            </div>
            <div class="ctrl">
              <label for="menuFilter">Pilih Menu</label>
              <select id="menuFilter" onchange="renderMenuPage();"></select>
            </div>
          </div>
          <div id="chart-menu" style="height:360px;"></div>
        </div>
        <div class="card">
          <div class="card-head">
            <h3>Tabel Proyeksi Semua Menu</h3>
            <span class="card-sub">Diurutkan berdasarkan total kebutuhan 3 hari tertinggi</span>
          </div>
          <div class="table-wrap" id="menu-table"></div>
        </div>
      </section>

      <!-- PAGE 3 -->
      <section id="p3" class="page">
        <div class="page-head">
          <div>
            <h2>Rekomendasi Pengadaan Bahan Baku (SPK)</h2>
            <p>Konversi prediksi menu H=3 ke kebutuhan bahan via BOM, Safety Stock (<code>z × σ × √LT</code>), ROP, dan pembulatan pack size.</p>
          </div>
          <div>
            <button class="btn" onclick="downloadPO()">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
              Unduh PO (CSV)
            </button>
            <a id="wa-btn" class="btn green" target="_blank" rel="noopener">Draf WhatsApp</a>
          </div>
        </div>
        <div class="card">
          <details class="whatif">
            <summary>
              <span>Simulasi What-If: Ubah Stok Dapur Saat Ini</span>
              <span class="card-sub">Klik untuk buka/tutup ▾</span>
            </summary>
            <p class="small">Ubah nilai stok aktual di bawah ini untuk menghitung ulang ROP, saran pesan, dan estimasi biaya secara instan:</p>
            <div class="whatif-grid" id="whatif-inputs"></div>
            <div style="margin-top:12px;">
              <button class="btn ghost" onclick="resetStocks()">Reset ke Stok Awal</button>
            </div>
          </details>
        </div>
        <div class="kpi-grid" id="p3-kpis"></div>
        <div class="card">
          <div class="card-head">
            <h3>Perbandingan Stok Kini vs ROP vs Kebutuhan 3H + SS</h3>
            <div class="ctrl" style="margin:0;">
              <select id="statusFilter" onchange="recomputeAll()">
                <option value="ALL">Semua Status</option>
                <option value="MENDESAK">MENDESAK saja</option>
                <option value="PANTAU">PANTAU saja</option>
                <option value="AMAN">AMAN saja</option>
              </select>
            </div>
          </div>
          <div id="chart-rec" style="height:350px;"></div>
        </div>
        <div class="card">
          <div class="card-head">
            <h3>Daftar Rekomendasi &amp; Dasar Keputusan (Traceable)</h3>
          </div>
          <div class="table-wrap" id="rec-table"></div>
        </div>
      </section>

      <!-- PAGE 4 -->
      <section id="p4" class="page">
        <div class="page-head">
          <div>
            <h2>Evaluasi Model &amp; Perbandingan Eksperimen</h2>
            <p id="p4-sub"></p>
          </div>
        </div>
        <div class="card">
          <div class="card-head"><h3>Tabel Perbandingan Baseline vs Kandidat Model</h3></div>
          <div class="table-wrap" id="model-table"></div>
        </div>
        <div class="grid-eq">
          <div class="card">
            <div class="card-head"><h3>MAPE &amp; WAPE Blind Test (%)</h3></div>
            <div id="chart-models" style="height:320px;"></div>
          </div>
          <div class="card">
            <div class="card-head"><h3 id="fi-title">Feature Importance</h3></div>
            <div id="chart-fi" style="height:320px;"></div>
          </div>
        </div>
        <div class="card">
          <div class="card-head"><h3 id="blind-title">Prediksi vs Aktual Blind Test 7 Hari</h3></div>
          <div id="chart-blind" style="height:300px;"></div>
        </div>
        <div class="card">
          <div class="card-head"><h3>Analisis Kesalahan (Top-10 Deviasi Terbesar)</h3></div>
          <div class="table-wrap" id="error-table"></div>
        </div>
      </section>

      <!-- PAGE 5 -->
      <section id="p5" class="page">
        <div class="page-head">
          <div>
            <h2>Kualitas Data, ETL Audit &amp; SQLite Data Mart</h2>
            <p>Bukti pembersihan data, pencegahan data leakage, dan struktur 10 tabel SQLite (<code>data/kaching_analytics.db</code>).</p>
          </div>
        </div>
        <div class="card">
          <div class="card-head"><h3>Ringkasan Perubahan Sebelum vs Sesudah ETL</h3></div>
          <div class="table-wrap" id="etl-table"></div>
        </div>
        <div class="grid-eq">
          <div class="card">
            <div class="card-head"><h3>Distribusi Jam Sibuk Operasional</h3></div>
            <div id="chart-hour" style="height:300px;"></div>
          </div>
          <div class="card">
            <div class="card-head"><h3>Distribusi Metode Pembayaran</h3></div>
            <div id="chart-pay" style="height:300px;"></div>
          </div>
        </div>
        <div class="card">
          <div class="card-head"><h3>Status Tabel SQLite Data Mart</h3></div>
          <div class="table-wrap" id="sqlite-table"></div>
        </div>
      </section>

      <!-- PAGE 6 -->
      <section id="p6" class="page">
        <div class="page-head">
          <div>
            <h2>Tentang Sistem, Arsitektur &amp; Batasan</h2>
            <p>Capstone Project Sistem Informasi Cerdas &bull; Universitas Dian Nuswantoro</p>
          </div>
        </div>
        <div class="card">
          <div class="card-head"><h3>Arsitektur End-to-End (5 Lapis)</h3></div>
          <ol style="line-height:1.8; font-size:0.89rem; color:var(--text-secondary); padding-left:20px; margin-top:4px;">
            <li><strong>Sumber Data (Sampel Teranonimisasi):</strong> <code>data/raw/*.csv</code> — bebas PII, patuh UU PDP No. 27 Tahun 2022.</li>
            <li><strong>Pipeline ETL &amp; Feature Engineering:</strong> <code>src/etl_pipeline.py</code> — deduplikasi <code>app_uuid</code>, pembersihan nilai tidak valid, <em>zero-padded daily panel</em> (900 baris), dan fitur lag/rolling berbasis <code>.shift(1)</code> (bebas data leakage).</li>
            <li><strong>Penyimpanan Analitik:</strong> <code>data/kaching_analytics.db</code> (SQLite, 10 tabel).</li>
            <li><strong>Pemodelan &amp; Evaluasi:</strong> <code>src/train_evaluate.py</code> — membandingkan <code>B1_SeasonalNaive</code>, <code>B2_MovingAvg7</code>, <code>E2_GLMPoisson</code>, <code>E3_LightGBM</code>, dan <code>E4_CatBoost</code> pada rolling-origin CV 16 fold &amp; blind test 7 hari.</li>
            <li><strong>Decision Engine &amp; Dashboard:</strong> <code>src/decision_engine.py</code>, Streamlit (<code>app.py</code>), dan versi web statis interaktif GitHub Pages (<code>docs/index.html</code>) yang membaca langsung keluaran pipeline.</li>
          </ol>
        </div>
        <div class="card">
          <div class="card-head"><h3>Batasan &amp; Penanganan Risiko</h3></div>
          <ul style="line-height:1.8; font-size:0.89rem; color:var(--text-secondary); padding-left:20px; margin-top:4px;">
            <li><strong>Data sampel simulasi:</strong> Transaksi dibuat sintetis realistis agar aman dipublikasikan tanpa menyentuh sistem produksi Kaching POS maupun data pribadi pelanggan.</li>
            <li><strong>Periode 30 hari:</strong> Belum menangkap siklus musiman tahunan (mis. Lebaran, Natal, libur panjang).</li>
            <li><strong>Human-in-the-loop:</strong> Sistem menghasilkan rekomendasi &amp; draf PO/WhatsApp; keputusan akhir pembelian tetap pada pemilik/manajer.</li>
            <li><strong>Repositori Kode:</strong> <a href="https://github.com/Syaahnhl/kaching-sic-capstone" target="_blank" rel="noopener">github.com/Syaahnhl/kaching-sic-capstone</a></li>
          </ul>
        </div>
      </section>
    </main>
  </div>

  <script>
    const DATA = __PAYLOAD_JSON__;
    const stockState = {};
    DATA.ingredients.forEach(i => { stockState[i.id] = i.current_stock; });
    let currentZ = 1.65;
    let lastRecs = [];

    const Z_HINTS = {
      "1.28": "Hemat modal & minim sisa stok bahan segar (risiko stockout lebih tinggi).",
      "1.65": "Seimbang antara efisiensi stok & pencegahan stockout.",
      "2.05": "Prioritas anti-stockout di jam sibuk & akhir pekan.",
    };

    const PLOT_CFG = { responsive: true, displayModeBar: false };
    const PLOT_FONT = { family: "Inter, -apple-system, sans-serif", size: 11.5, color: "#475569" };

    function rupiah(x) {
      return "Rp " + Math.round(x).toLocaleString("id-ID");
    }

    function resizeCharts() {
      document.querySelectorAll(".js-plotly-plot").forEach(el => {
        try { Plotly.Plots.resize(el); } catch (_) {}
      });
    }

    function toggleCollapse() {
      document.getElementById("sidebar").classList.toggle("collapsed");
      setTimeout(resizeCharts, 250);
    }

    function openMobileNav() {
      document.getElementById("sidebar").classList.add("open");
      document.getElementById("backdrop").classList.add("show");
    }

    function closeMobileNav() {
      document.getElementById("sidebar").classList.remove("open");
      document.getElementById("backdrop").classList.remove("show");
    }

    function showPage(id, btn) {
      document.querySelectorAll(".page").forEach(p => p.classList.remove("active"));
      document.querySelectorAll(".nav-btn").forEach(b => b.classList.remove("active"));
      document.getElementById(id).classList.add("active");
      btn.classList.add("active");
      document.getElementById("top-crumb").textContent = btn.dataset.title || btn.textContent.trim();
      closeMobileNav();
      setTimeout(resizeCharts, 60);
    }

    function goToProcurement() {
      const btn = document.querySelector('.nav-btn[data-page="p3"]');
      if (btn) showPage("p3", btn);
    }

    function setServiceLevel(z, btn) {
      currentZ = z;
      document.querySelectorAll(".seg-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      const pct = z === 1.28 ? "90%" : z === 1.65 ? "95%" : "98%";
      document.getElementById("sb-z-label").textContent = `${pct} (z=${z.toFixed(2)})`;
      document.getElementById("sb-z-hint").textContent = Z_HINTS[z.toFixed(2)] || "";
      recomputeAll();
    }

    function resetStocks() {
      DATA.ingredients.forEach(i => {
        stockState[i.id] = i.current_stock;
        const el = document.getElementById(`wi_${i.id}`);
        if (el) el.value = i.current_stock;
      });
      recomputeAll();
    }

    function computeRecs(z) {
      const recs = DATA.ingredients.map(i => {
        const cur = Number(stockState[i.id] ?? i.current_stock);
        const ss = z * i.avg_sigma * Math.sqrt(Math.max(i.lead_time, 1));
        const rop = i.avg_daily * i.lead_time + ss;
        const target = i.demand_3d + ss;
        const rawOrder = Math.max(0, target - cur);
        const packOrder = rawOrder > 0 ? Math.ceil(rawOrder / i.pack_size) * i.pack_size : 0;
        let status = "AMAN", reason = "";
        if (cur < rop) {
          status = "MENDESAK";
          reason = `Stok (${cur.toFixed(1)}) < ROP (${rop.toFixed(1)}); risiko stockout sebelum pengiriman (${i.lead_time} hari).`;
        } else if (cur < target) {
          status = "PANTAU";
          reason = `Stok cukup untuk ROP (${rop.toFixed(1)}), namun < kebutuhan 3H + SS (${target.toFixed(1)}).`;
        } else {
          reason = `Stok (${cur.toFixed(1)}) mencukupi kebutuhan 3H + SS (${target.toFixed(1)}).`;
        }
        return {
          ...i, current_stock: cur,
          safety_stock: Number(ss.toFixed(2)),
          rop: Number(rop.toFixed(2)),
          order_qty_raw: Number(rawOrder.toFixed(2)),
          order_qty_pack: Number(packOrder.toFixed(2)),
          estimated_cost: Math.round(packOrder * i.unit_cost),
          status_urgent: status,
          reason
        };
      });
      const prio = { MENDESAK: 0, PANTAU: 1, AMAN: 2 };
      recs.sort((a, b) => (prio[a.status_urgent] - prio[b.status_urgent]) || (b.estimated_cost - a.estimated_cost));
      return recs;
    }

    function computeSimE7(z) {
      let soA = 0, soB = 0, wA = 0, wB = 0;
      const n = DATA.sim_rows.length;
      DATA.sim_rows.forEach(r => {
        const ss = z * r.sig * 0.5;
        if (r.act > r.p80) soA++;
        else if (r.perish) wA += (r.p80 - r.act) * r.cost * 0.35;
        const sb = r.fc + ss;
        if (r.act > sb) soB++;
        else if (r.perish) wB += (sb - r.act) * r.cost * 0.35;
      });
      const soAPct = soA / Math.max(n, 1) * 100;
      const soBPct = soB / Math.max(n, 1) * 100;
      return {
        n, soAPct, soBPct,
        soChg: soAPct > 0 ? ((soBPct - soAPct) / soAPct * 100) : 0,
        wA, wB,
        wChg: wA > 0 ? ((wB - wA) / wA * 100) : 0,
      };
    }

    function recomputeAll() {
      const z = currentZ;
      const recs = computeRecs(z);
      lastRecs = recs;
      const sim = computeSimE7(z);
      const selName = DATA.exp.selected_model;
      const sel = DATA.exp.models.find(m => m.model_name === selName);
      const urgentCount = recs.filter(r => r.status_urgent === "MENDESAK").length;
      const totalPO = recs.reduce((s, r) => s + r.estimated_cost, 0);

      // Update sidebar & topbar badges
      const uBadge = document.getElementById("nav-urgent-badge");
      uBadge.textContent = urgentCount;
      uBadge.className = "nav-badge" + (urgentCount === 0 ? " ok" : "");
      document.getElementById("sb-model-name").textContent = `${selName} • MAPE ${sel.mape_blind7.toFixed(2)}%`;
      document.getElementById("top-model-chip").textContent = `${selName} • MAPE ${sel.mape_blind7.toFixed(2)}%`;

      // Page 1 KPIs
      document.getElementById("p1-sub").textContent =
        `Periode ${DATA.etl.date_min} s.d. ${DATA.etl.date_max} (${DATA.etl.n_days} hari) • Horizon H=3 hari • Service Level z=${z.toFixed(2)}`;
      document.getElementById("p1-kpis").innerHTML = `
        <div class="kpi">
          <div class="kpi-top"><span class="label">Transaksi Valid (ETL)</span><span class="kpi-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 11l3 3L22 4"/><path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11"/></svg></span></div>
          <div class="value">${DATA.etl.n_clean_transactions.toLocaleString("id-ID")}</div>
          <span class="delta neutral">-${DATA.etl.n_raw_transactions - DATA.etl.n_clean_transactions} duplikat/batal/invalid</span>
        </div>
        <div class="kpi">
          <div class="kpi-top"><span class="label">Total Omzet 30 Hari</span><span class="kpi-icon green"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="12" y1="1" x2="12" y2="23"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg></span></div>
          <div class="value">${rupiah(DATA.etl.total_revenue)}</div>
          <span class="delta">${DATA.etl.total_qty_sold.toLocaleString("id-ID")} porsi terjual</span>
        </div>
        <div class="kpi">
          <div class="kpi-top"><span class="label">MAPE Blind Test</span><span class="kpi-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/></svg></span></div>
          <div class="value">${sel.mape_blind7.toFixed(2)}%</div>
          <span class="delta ${sel.meets_kpi_mape ? "" : "warn"}">${sel.meets_kpi_mape ? "Lulus KPI ≤ 15%" : "Perlu evaluasi"}</span>
        </div>
        <div class="kpi">
          <div class="kpi-top"><span class="label">Bahan Status MENDESAK</span><span class="kpi-icon red"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg></span></div>
          <div class="value">${urgentCount} / ${recs.length}</div>
          <span class="delta ${urgentCount > 0 ? "warn" : ""}">Est. PO: ${rupiah(totalPO)}</span>
        </div>
      `;

      document.getElementById("p1-e7").innerHTML = `
        <div class="kpi">
          <div class="kpi-top"><span class="label">Stockout: Manual (P80)</span></div>
          <div class="value">${sim.soAPct.toFixed(2)}%</div>
          <span class="delta neutral">${sim.n} observasi bahan-hari</span>
        </div>
        <div class="kpi">
          <div class="kpi-top"><span class="label">Stockout: Sistem Cerdas (z=${z.toFixed(2)})</span></div>
          <div class="value">${sim.soBPct.toFixed(2)}%</div>
          <span class="delta ${sim.soChg <= 0 ? "" : "warn"}">${sim.soChg > 0 ? "+" : ""}${sim.soChg.toFixed(1)}% relatif</span>
        </div>
        <div class="kpi">
          <div class="kpi-top"><span class="label">Proksi Waste Bahan Segar</span></div>
          <div class="value">${rupiah(sim.wB)}</div>
          <span class="delta neutral">vs Manual ${rupiah(sim.wA)} (${sim.wChg > 0 ? "+" : ""}${sim.wChg.toFixed(1)}%)</span>
        </div>
      `;

      // Page 3 KPIs + table + chart
      const stFilter = document.getElementById("statusFilter").value;
      const filtered = stFilter === "ALL" ? recs : recs.filter(r => r.status_urgent === stFilter);
      document.getElementById("p3-kpis").innerHTML = `
        <div class="kpi"><div class="kpi-top"><span class="label">MENDESAK (Order Segera)</span></div><div class="value" style="color:#b91c1c;">${recs.filter(r => r.status_urgent === "MENDESAK").length}</div></div>
        <div class="kpi"><div class="kpi-top"><span class="label">PANTAU</span></div><div class="value" style="color:#b45309;">${recs.filter(r => r.status_urgent === "PANTAU").length}</div></div>
        <div class="kpi"><div class="kpi-top"><span class="label">AMAN</span></div><div class="value" style="color:#047857;">${recs.filter(r => r.status_urgent === "AMAN").length}</div></div>
        <div class="kpi"><div class="kpi-top"><span class="label">Total Estimasi Belanja</span></div><div class="value">${rupiah(totalPO)}</div></div>
      `;

      Plotly.newPlot("chart-rec", [
        { type: "bar", name: "Stok Saat Ini", x: filtered.map(r => r.name), y: filtered.map(r => r.current_stock), marker: { color: "#10b981" } },
        { type: "bar", name: "Reorder Point (ROP)", x: filtered.map(r => r.name), y: filtered.map(r => r.rop), marker: { color: "#f59e0b" } },
        { type: "bar", name: "Kebutuhan 3H + SS", x: filtered.map(r => r.name), y: filtered.map(r => Number((r.demand_3d + r.safety_stock).toFixed(2))), marker: { color: "#2563eb" } },
      ], {
        font: PLOT_FONT, paper_bgcolor: "transparent", plot_bgcolor: "transparent",
        barmode: "group", margin: { l: 48, r: 12, t: 44, b: 96 },
        xaxis: { tickangle: -24, gridcolor: "#f1f5f9" }, yaxis: { title: "Kuantitas", gridcolor: "#e2e8f0" },
        legend: { orientation: "h", x: 0, xanchor: "left", y: 1.03, yanchor: "bottom" }
      }, PLOT_CFG);

      document.getElementById("rec-table").innerHTML = `
        <table><thead><tr>
          <th>ID</th><th>Bahan Baku</th><th>Satuan</th><th class="num">Stok Kini</th><th class="num">Keb. 3H</th>
          <th class="num">Safety Stock</th><th class="num">ROP</th><th class="num">Saran Pesan</th><th class="num">Est. Biaya</th><th>Status</th><th>Dasar Rekomendasi</th>
        </tr></thead><tbody>
        ${filtered.map(r => `<tr>
          <td><code>${r.id}</code></td><td><strong>${r.name}</strong></td><td>${r.unit}</td>
          <td class="num">${r.current_stock.toFixed(1)}</td><td class="num">${r.demand_3d.toFixed(2)}</td>
          <td class="num">${r.safety_stock.toFixed(2)}</td><td class="num">${r.rop.toFixed(2)}</td>
          <td class="num"><strong>${r.order_qty_pack.toFixed(1)}</strong> <span class="small">(p:${r.pack_size})</span></td>
          <td class="num">${rupiah(r.estimated_cost)}</td>
          <td><span class="badge ${r.status_urgent}">${r.status_urgent}</span></td>
          <td class="small">${r.reason}</td>
        </tr>`).join("")}
        </tbody></table>
      `;

      const poRows = filtered.filter(r => r.order_qty_pack > 0);
      const waBtn = document.getElementById("wa-btn");
      if (poRows.length > 0) {
        const lines = ["Halo Supplier, mohon konfirmasi ketersediaan pesanan bahan berikut (Restoran Bukit Padangan):"];
        poRows.forEach(r => lines.push(`- ${r.name}: ${r.order_qty_pack.toFixed(1)} ${r.unit} (${r.status_urgent})`));
        lines.push(`Estimasi total: ${rupiah(poRows.reduce((s, r) => s + r.estimated_cost, 0))}. Terima kasih.`);
        waBtn.href = "https://wa.me/?text=" + encodeURIComponent(lines.join("\n"));
        waBtn.style.display = "inline-flex";
      } else {
        waBtn.style.display = "none";
      }
    }

    function downloadPO() {
      const po = lastRecs.filter(r => r.order_qty_pack > 0);
      if (!po.length) return;
      const header = "ingredient_id,ingredient_name,unit,current_stock,demand_3d,safety_stock,rop,order_qty_pack,estimated_cost,status_urgent,reason\n";
      const rows = po.map(r => [
        r.id, `"${r.name}"`, r.unit, r.current_stock, r.demand_3d, r.safety_stock, r.rop, r.order_qty_pack, r.estimated_cost, r.status_urgent, `"${r.reason}"`
      ].join(",")).join("\n");
      const blob = new Blob([header + rows], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url; a.download = "draf_po_kaching_sic.csv"; a.click();
      URL.revokeObjectURL(url);
    }

    function populateMenuOptions() {
      const cat = document.getElementById("catFilter").value;
      const menuSel = document.getElementById("menuFilter");
      const entries = Object.entries(DATA.menus).filter(([_, m]) => cat === "ALL" || m.category === cat);
      menuSel.innerHTML = entries.map(([id, m]) => `<option value="${id}">${m.name}</option>`).join("");
    }

    function renderMenuPage() {
      const cat = document.getElementById("catFilter").value;
      const mid = document.getElementById("menuFilter").value;
      const m = DATA.menus[mid];
      if (!m) return;
      document.getElementById("menu-chart-title").textContent = `${m.name} (${m.category})`;
      Plotly.newPlot("chart-menu", [
        { type: "scatter", mode: "lines+markers", name: "Aktual (30 Hari)", x: m.hist_dates, y: m.hist_qty, line: { color: "#2563eb", width: 2.3 }, marker: { size: 5 } },
        { type: "scatter", mode: "lines+markers", name: "Prediksi (H=3)", x: m.fc_dates, y: m.fc_qty, line: { color: "#38bdf8", width: 2.5, dash: "dash" }, marker: { size: 6 } },
        {
          type: "scatter", fill: "toself", fillcolor: "rgba(56,189,248,0.18)",
          line: { color: "rgba(0,0,0,0)" }, name: "Selang 80%",
          x: [...m.fc_dates, ...[...m.fc_dates].reverse()],
          y: [...m.fc_upper, ...[...m.fc_lower].reverse()]
        }
      ], {
        font: PLOT_FONT, paper_bgcolor: "transparent", plot_bgcolor: "transparent",
        margin: { l: 48, r: 12, t: 44, b: 42 },
        xaxis: { gridcolor: "#f1f5f9" }, yaxis: { title: "Porsi / Hari", gridcolor: "#e2e8f0" },
        legend: { orientation: "h", x: 0, xanchor: "left", y: 1.03, yanchor: "bottom" }
      }, PLOT_CFG);

      const rows = Object.entries(DATA.menus)
        .filter(([_, x]) => cat === "ALL" || x.category === cat)
        .map(([id, x]) => ({
          id, name: x.name, category: x.category,
          d1: x.fc_qty[0], d2: x.fc_qty[1], d3: x.fc_qty[2],
          tot: x.fc_qty.reduce((a, b) => a + b, 0)
        }))
        .sort((a, b) => b.tot - a.tot);
      const fcDates = DATA.fc_daily.dates;
      document.getElementById("menu-table").innerHTML = `
        <table><thead><tr><th>ID</th><th>Menu</th><th>Kategori</th><th class="num">${fcDates[0]}</th><th class="num">${fcDates[1]}</th><th class="num">${fcDates[2]}</th><th class="num">Total 3H</th></tr></thead><tbody>
        ${rows.map(r => `<tr><td><code>${r.id}</code></td><td><strong>${r.name}</strong></td><td>${r.category}</td><td class="num">${r.d1.toFixed(1)}</td><td class="num">${r.d2.toFixed(1)}</td><td class="num">${r.d3.toFixed(1)}</td><td class="num"><strong>${r.tot.toFixed(1)}</strong></td></tr>`).join("")}
        </tbody></table>
      `;
    }

    function initStaticCharts() {
      Plotly.newPlot("chart-trend", [
        { type: "scatter", mode: "lines+markers", name: "Aktual", x: DATA.hist_daily.dates, y: DATA.hist_daily.qty, line: { color: "#2563eb", width: 2.4 }, marker: { size: 5 } },
        { type: "scatter", mode: "lines+markers", name: `Prediksi (${DATA.exp.selected_model})`, x: DATA.fc_daily.dates, y: DATA.fc_daily.qty, line: { color: "#38bdf8", width: 2.5, dash: "dash" }, marker: { size: 6 } },
        {
          type: "scatter", fill: "toself", fillcolor: "rgba(56,189,248,0.18)",
          line: { color: "rgba(0,0,0,0)" }, name: "Selang 80%",
          x: [...DATA.fc_daily.dates, ...[...DATA.fc_daily.dates].reverse()],
          y: [...DATA.fc_daily.upper, ...[...DATA.fc_daily.lower].reverse()]
        }
      ], {
        font: PLOT_FONT, paper_bgcolor: "transparent", plot_bgcolor: "transparent",
        margin: { l: 50, r: 12, t: 44, b: 42 },
        xaxis: { gridcolor: "#f1f5f9" }, yaxis: { title: "Total Porsi / Hari", gridcolor: "#e2e8f0" },
        legend: { orientation: "h", x: 0, xanchor: "left", y: 1.03, yanchor: "bottom" }
      }, PLOT_CFG);

      Plotly.newPlot("chart-dow", [{
        type: "bar", x: DATA.dow.labels, y: DATA.dow.avg_qty, text: DATA.dow.avg_qty, textposition: "outside", cliponaxis: false,
        marker: { color: DATA.dow.dow_idx.map(d => d >= 4 ? "#2563eb" : "#bfdbfe"), line: { width: 0 } }
      }], {
        font: PLOT_FONT, paper_bgcolor: "transparent", plot_bgcolor: "transparent",
        margin: { l: 48, r: 12, t: 32, b: 38 },
        xaxis: { gridcolor: "transparent" }, yaxis: { title: "Rata-rata Porsi / Hari", gridcolor: "#e2e8f0" }
      }, PLOT_CFG);

      const cats = ["ALL", ...new Set(Object.values(DATA.menus).map(m => m.category))].sort();
      document.getElementById("catFilter").innerHTML = cats.map(c => `<option value="${c}">${c === "ALL" ? "Semua Kategori" : c}</option>`).join("");
      populateMenuOptions();
      renderMenuPage();

      document.getElementById("whatif-inputs").innerHTML = DATA.ingredients.map(i => `
        <div class="whatif-item">
          <label for="wi_${i.id}">${i.name} (${i.unit})</label>
          <input id="wi_${i.id}" type="number" step="0.5" min="0" value="${i.current_stock}"
            oninput="stockState['${i.id}'] = Math.max(0, parseFloat(this.value) || 0); recomputeAll();" />
        </div>
      `).join("");

      document.getElementById("p4-sub").textContent =
        `Periode Latih: ${DATA.exp.train_period} • Blind Test (7H): ${DATA.exp.blind_test_period} • Rolling-Origin CV: ${DATA.exp.cv_folds} fold`;
      const models = [...DATA.exp.models].sort((a, b) => a.wape_blind7 - b.wape_blind7);
      document.getElementById("model-table").innerHTML = `
        <table><thead><tr>
          <th>Model</th><th class="num">MAPE 16F</th><th class="num">WAPE 16F</th><th class="num">MAPE Blind7</th><th class="num">WAPE Blind7</th><th class="num">MAE</th><th class="num">RMSE</th><th class="num">Bias</th><th class="num">Menang</th><th>KPI ≤15%</th>
        </tr></thead><tbody>
        ${models.map(m => `<tr style="${m.model_name === DATA.exp.selected_model ? "background:#eff6ff;font-weight:600;" : ""}">
          <td>${m.model_name}${m.model_name === DATA.exp.selected_model ? ' <span class="badge AMAN" style="margin-left:4px;">TERPILIH</span>' : ""}</td>
          <td class="num">${m.mape_16f.toFixed(2)}%</td><td class="num">${m.wape_16f.toFixed(2)}%</td>
          <td class="num">${m.mape_blind7.toFixed(2)}%</td><td class="num">${m.wape_blind7.toFixed(2)}%</td>
          <td class="num">${m.mae_blind7.toFixed(3)}</td><td class="num">${m.rmse_blind7.toFixed(3)}</td>
          <td class="num">${m.bias_blind7.toFixed(3)}</td><td class="num">${m.wins_vs_baseline}</td>
          <td>${m.meets_kpi_mape ? '<span class="badge AMAN">Lulus</span>' : '<span class="badge MENDESAK">Belum</span>'}</td>
        </tr>`).join("")}
        </tbody></table>
      `;

      Plotly.newPlot("chart-models", [
        { type: "bar", name: "MAPE Blind7 (%)", x: models.map(m => m.model_name), y: models.map(m => m.mape_blind7), marker: { color: "#38bdf8" } },
        { type: "bar", name: "WAPE Blind7 (%)", x: models.map(m => m.model_name), y: models.map(m => m.wape_blind7), marker: { color: "#2563eb" } },
      ], {
        font: PLOT_FONT, paper_bgcolor: "transparent", plot_bgcolor: "transparent",
        barmode: "group", margin: { l: 44, r: 12, t: 44, b: 68 },
        yaxis: { gridcolor: "#e2e8f0" },
        shapes: [{ type: "line", x0: 0, x1: 1, xref: "paper", y0: 15, y1: 15, line: { color: "#dc2626", dash: "dash", width: 1.8 } }],
        annotations: [{ x: 1, xref: "paper", xanchor: "right", y: 15, text: "Target KPI ≤15%", showarrow: false, yshift: 10, font: { color: "#dc2626", size: 11 } }],
        legend: { orientation: "h", x: 0, xanchor: "left", y: 1.03, yanchor: "bottom" }
      }, PLOT_CFG);

      document.getElementById("fi-title").textContent = `Feature Importance (${DATA.exp.selected_model})`;
      const fiRev = [...DATA.feature_importance].reverse();
      Plotly.newPlot("chart-fi", [{
        type: "bar", orientation: "h",
        x: fiRev.map(f => f.norm_importance), y: fiRev.map(f => f.feature),
        text: fiRev.map(f => f.norm_importance.toFixed(1) + "%"), textposition: "outside", cliponaxis: false,
        marker: { color: "#2563eb" }
      }], {
        font: PLOT_FONT, paper_bgcolor: "transparent", plot_bgcolor: "transparent",
        margin: { l: 124, r: 46, t: 16, b: 38 },
        xaxis: { title: "Kontribusi Relatif (%)", gridcolor: "#e2e8f0" }
      }, PLOT_CFG);

      document.getElementById("blind-title").textContent = `Prediksi vs Aktual Blind Test 7 Hari — ${DATA.exp.selected_model}`;
      Plotly.newPlot("chart-blind", [
        { type: "scatter", mode: "lines+markers", name: "Aktual", x: DATA.blind_daily.dates, y: DATA.blind_daily.act, line: { color: "#2563eb", width: 2.5 } },
        { type: "scatter", mode: "lines+markers", name: "Prediksi", x: DATA.blind_daily.dates, y: DATA.blind_daily.pred, line: { color: "#38bdf8", width: 2.5, dash: "dash" } },
      ], {
        font: PLOT_FONT, paper_bgcolor: "transparent", plot_bgcolor: "transparent",
        margin: { l: 50, r: 12, t: 44, b: 38 },
        xaxis: { gridcolor: "#f1f5f9" }, yaxis: { title: "Total Porsi / Hari", gridcolor: "#e2e8f0" },
        legend: { orientation: "h", x: 0, xanchor: "left", y: 1.03, yanchor: "bottom" }
      }, PLOT_CFG);

      document.getElementById("error-table").innerHTML = `
        <table><thead><tr><th>Tanggal</th><th>Menu</th><th class="num">Aktual</th><th class="num">Prediksi</th><th class="num">Selisih</th><th class="num">Abs Error</th></tr></thead><tbody>
        ${DATA.top_errors.map(e => `<tr><td>${e.tanggal}</td><td><strong>${e.menu_name}</strong></td><td class="num">${e.sum_qty}</td><td class="num">${e.y_pred}</td><td class="num">${e.error}</td><td class="num">${e.abs_error}</td></tr>`).join("")}
        </tbody></table>
      `;

      document.getElementById("etl-table").innerHTML = `
        <table><thead><tr><th>Tahap Audit</th><th class="num">Sebelum</th><th class="num">Sesudah</th><th>Keterangan</th></tr></thead><tbody>
        ${DATA.etl.audit_table.map(a => `<tr><td><strong>${a.tahap}</strong></td><td class="num">${a.sebelum.toLocaleString("id-ID")}</td><td class="num">${a.sesudah.toLocaleString("id-ID")}</td><td class="small">${a.keterangan}</td></tr>`).join("")}
        </tbody></table>
      `;

      Plotly.newPlot("chart-hour", [{
        type: "bar", x: DATA.hourly.hours.map(h => h + ":00"), y: DATA.hourly.counts,
        text: DATA.hourly.counts, textposition: "outside", cliponaxis: false, marker: { color: "#2563eb" }
      }], {
        font: PLOT_FONT, paper_bgcolor: "transparent", plot_bgcolor: "transparent",
        margin: { l: 48, r: 12, t: 32, b: 42 }, yaxis: { title: "Transaksi", gridcolor: "#e2e8f0" }
      }, PLOT_CFG);

      Plotly.newPlot("chart-pay", [{
        type: "pie", labels: DATA.payments.labels, values: DATA.payments.counts, hole: 0.52,
        marker: { colors: ["#2563eb", "#10b981", "#f59e0b", "#64748b", "#94a3b8"] }
      }], {
        font: PLOT_FONT, paper_bgcolor: "transparent", margin: { l: 10, r: 10, t: 10, b: 10 }
      }, PLOT_CFG);

      document.getElementById("sqlite-table").innerHTML = `
        <table><thead><tr><th>Tabel SQLite</th><th class="num">Jumlah Baris</th></tr></thead><tbody>
        ${DATA.sqlite_tables.map(t => `<tr><td><code>${t.table}</code></td><td class="num">${t.rows.toLocaleString("id-ID")}</td></tr>`).join("")}
        </tbody></table>
      `;
    }

    initStaticCharts();
    recomputeAll();
  </script>
</body>
</html>
"""


def main() -> None:
    payload = build_payload()
    payload_json = json.dumps(payload, ensure_ascii=False)
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)
    out = DOCS_DIR / "index.html"
    out.write_text(html, encoding="utf-8")
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")
    print(f"Built GitHub Pages dashboard: {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
