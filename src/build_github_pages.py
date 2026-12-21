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
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {
      --bg: #f8fafc;
      --card: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --primary: #1e3a8a;
      --accent: #0ea5e9;
      --urgent-bg: #fee2e2; --urgent-fg: #991b1b;
      --watch-bg: #fef3c7;  --watch-fg: #92400e;
      --safe-bg: #dcfce7;   --safe-fg: #166534;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text); display: flex; min-height: 100vh;
    }
    aside {
      width: 265px; background: #0f172a; color: #f8fafc; padding: 20px 16px;
      display: flex; flex-direction: column; gap: 12px; position: sticky; top: 0; height: 100vh; overflow-y: auto;
    }
    aside h1 { font-size: 1.25rem; margin: 0; letter-spacing: -0.02em; }
    aside .sub { font-size: 0.78rem; color: #94a3b8; margin-top: 2px; line-height: 1.35; }
    .nav-btn {
      width: 100%; text-align: left; background: transparent; border: 1px solid transparent;
      color: #cbd5e1; padding: 9px 12px; border-radius: 8px; cursor: pointer; font-size: 0.88rem; transition: 0.15s;
    }
    .nav-btn:hover { background: #1e293b; color: #fff; }
    .nav-btn.active { background: #1d4ed8; color: #fff; font-weight: 600; }
    .side-box { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 12px; font-size: 0.8rem; }
    .side-box label { display: block; color: #cbd5e1; font-weight: 600; margin-bottom: 6px; }
    .side-box select { width: 100%; padding: 7px 8px; border-radius: 6px; border: none; font-size: 0.82rem; }
    .side-note { font-size: 0.74rem; color: #94a3b8; line-height: 1.4; margin-top: auto; border-top: 1px solid #334155; padding-top: 10px; }
    main { flex: 1; padding: 24px 28px; max-width: 1280px; width: 100%; overflow-x: hidden; }
    .header h2 { margin: 0 0 4px; font-size: 1.55rem; }
    .header p { margin: 0 0 18px; color: var(--muted); font-size: 0.9rem; }
    .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 18px; }
    .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }
    .kpi .label { font-size: 0.78rem; color: var(--muted); font-weight: 600; }
    .kpi .value { font-size: 1.45rem; font-weight: 700; margin: 4px 0; color: var(--text); }
    .kpi .delta { font-size: 0.78rem; color: #166534; font-weight: 600; }
    .kpi .delta.warn { color: #b91c1c; }
    .grid-2 { display: grid; grid-template-columns: 1.35fr 1fr; gap: 16px; margin-bottom: 18px; }
    .grid-eq { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 18px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 16px; }
    .card h3 { margin: 0 0 10px; font-size: 1.02rem; }
    .controls { display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 14px; align-items: end; }
    .ctrl label { display: block; font-size: 0.76rem; color: var(--muted); font-weight: 600; margin-bottom: 4px; }
    .ctrl select, .ctrl input { padding: 7px 10px; border: 1px solid var(--border); border-radius: 7px; font-size: 0.86rem; background: #fff; }
    table { width: 100%; border-collapse: collapse; font-size: 0.83rem; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
    th { background: #f1f5f9; font-weight: 600; position: sticky; top: 0; }
    .table-wrap { overflow-x: auto; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: 0.73rem; white-space: nowrap; }
    .MENDESAK { background: var(--urgent-bg); color: var(--urgent-fg); }
    .PANTAU { background: var(--watch-bg); color: var(--watch-fg); }
    .AMAN { background: var(--safe-bg); color: var(--safe-fg); }
    .btn { display: inline-block; background: var(--primary); color: #fff; border: none; padding: 9px 14px; border-radius: 8px; font-weight: 600; font-size: 0.84rem; cursor: pointer; text-decoration: none; margin-right: 8px; }
    .btn.green { background: #16a34a; }
    .page { display: none; }
    .page.active { display: block; }
    .whatif-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(195px, 1fr)); gap: 10px; margin-top: 10px; }
    .whatif-item label { font-size: 0.75rem; color: var(--muted); display: block; margin-bottom: 2px; }
    .whatif-item input { width: 100%; padding: 5px 8px; border: 1px solid var(--border); border-radius: 6px; font-size: 0.84rem; }
    .small { font-size: 0.8rem; color: var(--muted); line-height: 1.45; }
    @media (max-width: 900px) {
      body { flex-direction: column; }
      aside { width: 100%; height: auto; position: static; }
      .grid-2, .grid-eq { grid-template-columns: 1fr; }
      main { padding: 16px; }
    }
  </style>
</head>
<body>
  <aside>
    <div>
      <h1>Kaching SIC</h1>
      <div class="sub">Prototipe Sistem Informasi Cerdas<br>Restoran Bukit Padangan, Pati</div>
    </div>
    <button class="nav-btn active" onclick="showPage('p1', this)">1. Ringkasan Eksekutif</button>
    <button class="nav-btn" onclick="showPage('p2', this)">2. Prediksi per Menu (H=3)</button>
    <button class="nav-btn" onclick="showPage('p3', this)">3. Rekomendasi Belanja (SPK)</button>
    <button class="nav-btn" onclick="showPage('p4', this)">4. Evaluasi Model & Eksperimen</button>
    <button class="nav-btn" onclick="showPage('p5', this)">5. Kualitas Data & ETL Audit</button>
    <button class="nav-btn" onclick="showPage('p6', this)">6. Tentang & Batasan Sistem</button>

    <div class="side-box">
      <label for="serviceLevel">Target Service Level (SPK)</label>
      <select id="serviceLevel" onchange="recomputeAll()">
        <option value="1.28">90% (z = 1,28) — Hemat Stok</option>
        <option value="1.65" selected>95% (z = 1,65) — Seimbang</option>
        <option value="2.05">98% (z = 2,05) — Anti-Stockout</option>
      </select>
    </div>

    <div class="side-note">
      <strong>Transparansi:</strong> Output dihitung dari pipeline Python nyata (<code>E3_LightGBM</code>, <code>E4_CatBoost</code>, <code>E2_GLMPoisson</code>, SQLite 10 tabel) memakai <strong>dataset sampel simulasi</strong> teranonimisasi — terpisah penuh dari produksi Kaching POS.
    </div>
  </aside>

  <main>
    <!-- PAGE 1 -->
    <section id="p1" class="page active">
      <div class="header">
        <h2>Ringkasan Eksekutif — Peramalan & Pengadaan Cerdas</h2>
        <p id="p1-sub"></p>
      </div>
      <div class="kpi-grid" id="p1-kpis"></div>
      <div class="grid-2">
        <div class="card">
          <h3>Tren Penjualan Harian & Proyeksi 3 Hari ke Depan</h3>
          <div id="chart-trend" style="height:330px;"></div>
        </div>
        <div class="card">
          <h3>Efek Hari Operasional (Day-of-Week)</h3>
          <div id="chart-dow" style="height:330px;"></div>
        </div>
      </div>
      <div class="card">
        <h3>Dampak Kebijakan SPK — Simulasi Blind Test 7 Hari (E7)</h3>
        <div class="kpi-grid" id="p1-e7"></div>
        <p class="small">Proksi waste menghitung sisa stok harian bahan mudah busuk (shelf life ≤ 5 hari) × 35% biaya satuan. Ini merupakan simulasi keputusan berbasis data historis, bukan pencatatan limbah dapur aktual.</p>
      </div>
    </section>

    <!-- PAGE 2 -->
    <section id="p2" class="page">
      <div class="header">
        <h2>Prediksi Permintaan per Menu (Horizon H = 3 Hari)</h2>
        <p>Dihasilkan secara rekursif oleh model terpilih dengan selang prediksi 80%.</p>
      </div>
      <div class="card">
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
        <h3>Tabel Proyeksi Semua Menu</h3>
        <div class="table-wrap" id="menu-table"></div>
      </div>
    </section>

    <!-- PAGE 3 -->
    <section id="p3" class="page">
      <div class="header">
        <h2>Rekomendasi Pengadaan Bahan Baku (Decision Engine)</h2>
        <p>Konversi prediksi menu H=3 ke kebutuhan bahan melalui Bill of Materials (BOM), Safety Stock (<code>z × σ × √LT</code>), Reorder Point, dan pembulatan pack size supplier.</p>
      </div>
      <div class="card">
        <details>
          <summary style="cursor:pointer;font-weight:600;color:#1e3a8a;">Simulasi Perubahan Stok Saat Ini (What-If) — klik untuk membuka</summary>
          <p class="small">Ubah stok aktual dapur di bawah ini untuk menghitung ulang ROP, saran pesan, dan estimasi biaya secara langsung di browser:</p>
          <div class="whatif-grid" id="whatif-inputs"></div>
        </details>
      </div>
      <div class="kpi-grid" id="p3-kpis"></div>
      <div class="card">
        <div class="controls">
          <div class="ctrl">
            <label for="statusFilter">Filter Status Prioritas</label>
            <select id="statusFilter" onchange="recomputeAll()">
              <option value="ALL">Semua Status</option>
              <option value="MENDESAK">MENDESAK</option>
              <option value="PANTAU">PANTAU</option>
              <option value="AMAN">AMAN</option>
            </select>
          </div>
        </div>
        <div id="chart-rec" style="height:350px;"></div>
      </div>
      <div class="card">
        <h3>Daftar Rekomendasi & Dasar Keputusan (Traceable)</h3>
        <div class="table-wrap" id="rec-table"></div>
        <div style="margin-top:14px;">
          <button class="btn" onclick="downloadPO()">Unduh Draf Purchase Order (CSV)</button>
          <a id="wa-btn" class="btn green" target="_blank" rel="noopener">Buka Draf Pesan WhatsApp</a>
        </div>
      </div>
    </section>

    <!-- PAGE 4 -->
    <section id="p4" class="page">
      <div class="header">
        <h2>Evaluasi Model & Perbandingan Eksperimen</h2>
        <p id="p4-sub"></p>
      </div>
      <div class="card">
        <h3>Tabel Perbandingan Baseline vs Kandidat Model</h3>
        <div class="table-wrap" id="model-table"></div>
      </div>
      <div class="grid-eq">
        <div class="card">
          <h3>Perbandingan MAPE & WAPE Blind Test (%)</h3>
          <div id="chart-models" style="height:320px;"></div>
        </div>
        <div class="card">
          <h3 id="fi-title">Feature Importance</h3>
          <div id="chart-fi" style="height:320px;"></div>
        </div>
      </div>
      <div class="card">
        <h3 id="blind-title">Prediksi vs Aktual Blind Test 7 Hari</h3>
        <div id="chart-blind" style="height:300px;"></div>
      </div>
      <div class="card">
        <h3>Analisis Kesalahan (Top-10 Deviasi Terbesar)</h3>
        <div class="table-wrap" id="error-table"></div>
      </div>
    </section>

    <!-- PAGE 5 -->
    <section id="p5" class="page">
      <div class="header">
        <h2>Kualitas Data, ETL Audit & SQLite Data Mart</h2>
        <p>Bukti pembersihan data, pencegahan data leakage, dan struktur 10 tabel SQLite (<code>data/kaching_analytics.db</code>).</p>
      </div>
      <div class="card">
        <h3>Ringkasan Perubahan Sebelum vs Sesudah ETL</h3>
        <div class="table-wrap" id="etl-table"></div>
      </div>
      <div class="grid-eq">
        <div class="card">
          <h3>Distribusi Jam Sibuk Operasional</h3>
          <div id="chart-hour" style="height:300px;"></div>
        </div>
        <div class="card">
          <h3>Distribusi Metode Pembayaran</h3>
          <div id="chart-pay" style="height:300px;"></div>
        </div>
      </div>
      <div class="card">
        <h3>Status Tabel SQLite Data Mart</h3>
        <div class="table-wrap" id="sqlite-table"></div>
      </div>
    </section>

    <!-- PAGE 6 -->
    <section id="p6" class="page">
      <div class="header">
        <h2>Tentang Sistem, Arsitektur & Batasan</h2>
        <p>Capstone Project Sistem Informasi Cerdas — Universitas Dian Nuswantoro</p>
      </div>
      <div class="card">
        <h3>Arsitektur End-to-End (5 Lapis)</h3>
        <ol style="line-height:1.7; font-size:0.9rem;">
          <li><strong>Sumber Data (Sampel Teranonimisasi):</strong> <code>data/raw/*.csv</code> — bebas PII, patuh UU PDP No. 27 Tahun 2022.</li>
          <li><strong>Pipeline ETL & Feature Engineering:</strong> <code>src/etl_pipeline.py</code> — deduplikasi <code>app_uuid</code>, pembersihan nilai tidak valid, <em>zero-padded daily panel</em> (900 baris), dan fitur lag/rolling berbasis <code>.shift(1)</code> (bebas data leakage).</li>
          <li><strong>Penyimpanan Analitik:</strong> <code>data/kaching_analytics.db</code> (SQLite, 10 tabel).</li>
          <li><strong>Pemodelan & Evaluasi:</strong> <code>src/train_evaluate.py</code> — membandingkan <code>B1_SeasonalNaive</code>, <code>B2_MovingAvg7</code>, <code>E2_GLMPoisson</code>, <code>E3_LightGBM</code>, dan <code>E4_CatBoost</code> pada rolling-origin CV 16 fold & blind test 7 hari.</li>
          <li><strong>Decision Engine & Dashboard:</strong> <code>src/decision_engine.py</code>, Streamlit (<code>app.py</code>), serta versi statis interaktif GitHub Pages (<code>docs/index.html</code>) yang membaca langsung keluaran pipeline.</li>
        </ol>
        <h3>Batasan & Penanganan Risiko</h3>
        <ul style="line-height:1.7; font-size:0.9rem;">
          <li><strong>Data sampel simulasi:</strong> Transaksi dibuat sintetis realistis agar aman dipublikasikan ke repo publik tanpa menyentuh data riil gerai Kaching POS.</li>
          <li><strong>Periode 30 hari:</strong> Belum menangkap siklus musiman tahunan (mis. Lebaran, Natal, libur panjang).</li>
          <li><strong>Human-in-the-loop:</strong> Sistem menghasilkan rekomendasi & draf PO/WhatsApp; keputusan pembelian tetap pada pemilik/manajer.</li>
          <li><strong>Source Code:</strong> <a href="https://github.com/Syaahnhl/kaching-sic-capstone" target="_blank" rel="noopener">github.com/Syaahnhl/kaching-sic-capstone</a></li>
        </ul>
      </div>
    </section>
  </main>

  <script>
    const DATA = __PAYLOAD_JSON__;
    const stockState = {};
    DATA.ingredients.forEach(i => { stockState[i.id] = i.current_stock; });
    let lastRecs = [];

    function rupiah(x) {
      return "Rp " + Math.round(x).toLocaleString("id-ID");
    }

    function showPage(id, btn) {
      document.querySelectorAll(".page").forEach(p => p.classList.remove("active"));
      document.querySelectorAll(".nav-btn").forEach(b => b.classList.remove("active"));
      document.getElementById(id).classList.add("active");
      btn.classList.add("active");
      setTimeout(() => {
        window.dispatchEvent(new Event("resize"));
      }, 60);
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
          reason = `Stok (${cur.toFixed(1)}) di bawah ROP (${rop.toFixed(1)}); risiko stockout sebelum pengiriman (${i.lead_time} hari).`;
        } else if (cur < target) {
          status = "PANTAU";
          reason = `Stok cukup untuk ROP (${rop.toFixed(1)}), namun di bawah kebutuhan 3H + SS (${target.toFixed(1)}).`;
        } else {
          reason = `Stok (${cur.toFixed(1)}) mencukupi kebutuhan 3H + Safety Stock (${target.toFixed(1)}).`;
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
      const z = parseFloat(document.getElementById("serviceLevel").value);
      const recs = computeRecs(z);
      lastRecs = recs;
      const sim = computeSimE7(z);
      const selName = DATA.exp.selected_model;
      const sel = DATA.exp.models.find(m => m.model_name === selName);
      const urgentCount = recs.filter(r => r.status_urgent === "MENDESAK").length;
      const totalPO = recs.reduce((s, r) => s + r.estimated_cost, 0);

      // Page 1 KPIs
      document.getElementById("p1-sub").textContent =
        `Periode Data: ${DATA.etl.date_min} s.d. ${DATA.etl.date_max} (${DATA.etl.n_days} hari) | Model Aktif: ${selName} | Horizon: H=3 hari | z=${z.toFixed(2)}`;
      document.getElementById("p1-kpis").innerHTML = `
        <div class="kpi"><div class="label">Transaksi Valid (ETL)</div><div class="value">${DATA.etl.n_clean_transactions.toLocaleString("id-ID")}</div><div class="delta">-${DATA.etl.n_raw_transactions - DATA.etl.n_clean_transactions} duplikat/batal/invalid</div></div>
        <div class="kpi"><div class="label">Total Omzet 30 Hari</div><div class="value">${rupiah(DATA.etl.total_revenue)}</div><div class="delta">${DATA.etl.total_qty_sold.toLocaleString("id-ID")} porsi terjual</div></div>
        <div class="kpi"><div class="label">MAPE Blind Test (${selName})</div><div class="value">${sel.mape_blind7.toFixed(2)}%</div><div class="delta ${sel.meets_kpi_mape ? "" : "warn"}">${sel.meets_kpi_mape ? "Lulus KPI ≤ 15%" : "Perlu evaluasi"}</div></div>
        <div class="kpi"><div class="label">Bahan Berstatus MENDESAK</div><div class="value">${urgentCount} / ${recs.length} bahan</div><div class="delta warn">Est. PO: ${rupiah(totalPO)}</div></div>
      `;

      document.getElementById("p1-e7").innerHTML = `
        <div class="kpi"><div class="label">Stockout Rate: Manual (P80)</div><div class="value">${sim.soAPct.toFixed(2)}%</div><div class="delta">${sim.n} observasi bahan-hari</div></div>
        <div class="kpi"><div class="label">Stockout Rate: Sistem Cerdas (z=${z.toFixed(2)})</div><div class="value">${sim.soBPct.toFixed(2)}%</div><div class="delta">${sim.soChg > 0 ? "+" : ""}${sim.soChg.toFixed(1)}% relatif</div></div>
        <div class="kpi"><div class="label">Proksi Waste Bahan Segar</div><div class="value">${rupiah(sim.wB)}</div><div class="delta">vs Manual ${rupiah(sim.wA)} (${sim.wChg > 0 ? "+" : ""}${sim.wChg.toFixed(1)}%)</div></div>
      `;

      // Page 3 KPIs + table + chart
      const stFilter = document.getElementById("statusFilter").value;
      const filtered = stFilter === "ALL" ? recs : recs.filter(r => r.status_urgent === stFilter);
      document.getElementById("p3-kpis").innerHTML = `
        <div class="kpi"><div class="label">MENDESAK (Order Segera)</div><div class="value">${recs.filter(r => r.status_urgent === "MENDESAK").length}</div></div>
        <div class="kpi"><div class="label">PANTAU</div><div class="value">${recs.filter(r => r.status_urgent === "PANTAU").length}</div></div>
        <div class="kpi"><div class="label">AMAN</div><div class="value">${recs.filter(r => r.status_urgent === "AMAN").length}</div></div>
        <div class="kpi"><div class="label">Total Estimasi Belanja</div><div class="value">${rupiah(totalPO)}</div></div>
      `;

      Plotly.newPlot("chart-rec", [
        { type: "bar", name: "Stok Saat Ini", x: filtered.map(r => r.name), y: filtered.map(r => r.current_stock), marker: { color: "#16a34a" } },
        { type: "bar", name: "Reorder Point (ROP)", x: filtered.map(r => r.name), y: filtered.map(r => r.rop), marker: { color: "#f59e0b" } },
        { type: "bar", name: "Kebutuhan 3H + SS", x: filtered.map(r => r.name), y: filtered.map(r => Number((r.demand_3d + r.safety_stock).toFixed(2))), marker: { color: "#1e3a8a" } },
      ], {
        barmode: "group", margin: { l: 45, r: 10, t: 15, b: 90 },
        xaxis: { tickangle: -25 }, yaxis: { title: "Kuantitas" },
        legend: { orientation: "h", y: 1.12 }
      }, { responsive: true });

      document.getElementById("rec-table").innerHTML = `
        <table><thead><tr>
          <th>ID</th><th>Bahan Baku</th><th>Satuan</th><th>Stok Kini</th><th>Kebutuhan 3H</th>
          <th>Safety Stock</th><th>ROP</th><th>Saran Pesan</th><th>Est. Biaya</th><th>Status</th><th>Dasar Rekomendasi</th>
        </tr></thead><tbody>
        ${filtered.map(r => `<tr>
          <td>${r.id}</td><td><strong>${r.name}</strong></td><td>${r.unit}</td>
          <td>${r.current_stock.toFixed(1)}</td><td>${r.demand_3d.toFixed(2)}</td>
          <td>${r.safety_stock.toFixed(2)}</td><td>${r.rop.toFixed(2)}</td>
          <td><strong>${r.order_qty_pack.toFixed(1)}</strong> <span class="small">(pack ${r.pack_size})</span></td>
          <td>${rupiah(r.estimated_cost)}</td>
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
        waBtn.style.display = "inline-block";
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
      Plotly.newPlot("chart-menu", [
        { type: "scatter", mode: "lines+markers", name: "Aktual (30 Hari)", x: m.hist_dates, y: m.hist_qty, line: { color: "#1e3a8a", width: 2.3 } },
        { type: "scatter", mode: "lines+markers", name: "Prediksi (H=3)", x: m.fc_dates, y: m.fc_qty, line: { color: "#0ea5e9", width: 2.5, dash: "dash" } },
        {
          type: "scatter", fill: "toself", fillcolor: "rgba(14,165,233,0.18)",
          line: { color: "rgba(0,0,0,0)" }, name: "Selang 80%",
          x: [...m.fc_dates, ...[...m.fc_dates].reverse()],
          y: [...m.fc_upper, ...[...m.fc_lower].reverse()]
        }
      ], {
        margin: { l: 45, r: 10, t: 30, b: 40 },
        title: { text: `Historis & Proyeksi — ${m.name}`, font: { size: 14 } },
        yaxis: { title: "Porsi / Hari" }, legend: { orientation: "h", y: 1.12 }
      }, { responsive: true });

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
        <table><thead><tr><th>ID</th><th>Menu</th><th>Kategori</th><th>${fcDates[0]}</th><th>${fcDates[1]}</th><th>${fcDates[2]}</th><th>Total 3H</th></tr></thead><tbody>
        ${rows.map(r => `<tr><td>${r.id}</td><td><strong>${r.name}</strong></td><td>${r.category}</td><td>${r.d1.toFixed(1)}</td><td>${r.d2.toFixed(1)}</td><td>${r.d3.toFixed(1)}</td><td><strong>${r.tot.toFixed(1)}</strong></td></tr>`).join("")}
        </tbody></table>
      `;
    }

    function initStaticCharts() {
      // Page 1 Trend
      Plotly.newPlot("chart-trend", [
        { type: "scatter", mode: "lines+markers", name: "Aktual", x: DATA.hist_daily.dates, y: DATA.hist_daily.qty, line: { color: "#1e3a8a", width: 2.4 } },
        { type: "scatter", mode: "lines+markers", name: `Prediksi (${DATA.exp.selected_model})`, x: DATA.fc_daily.dates, y: DATA.fc_daily.qty, line: { color: "#0ea5e9", width: 2.5, dash: "dash" } },
        {
          type: "scatter", fill: "toself", fillcolor: "rgba(14,165,233,0.18)",
          line: { color: "rgba(0,0,0,0)" }, name: "Selang 80%",
          x: [...DATA.fc_daily.dates, ...[...DATA.fc_daily.dates].reverse()],
          y: [...DATA.fc_daily.upper, ...[...DATA.fc_daily.lower].reverse()]
        }
      ], { margin: { l: 45, r: 10, t: 10, b: 40 }, yaxis: { title: "Total Porsi / Hari" }, legend: { orientation: "h", y: 1.14 } }, { responsive: true });

      // Page 1 DOW
      Plotly.newPlot("chart-dow", [{
        type: "bar", x: DATA.dow.labels, y: DATA.dow.avg_qty, text: DATA.dow.avg_qty, textposition: "outside",
        marker: { color: DATA.dow.dow_idx.map(d => d >= 4 ? "#1d4ed8" : "#93c5fd") }
      }], { margin: { l: 45, r: 10, t: 15, b: 35 }, yaxis: { title: "Rata-rata Porsi / Hari" } }, { responsive: true });

      // Page 2 Filters
      const cats = ["ALL", ...new Set(Object.values(DATA.menus).map(m => m.category))].sort();
      document.getElementById("catFilter").innerHTML = cats.map(c => `<option value="${c}">${c === "ALL" ? "Semua Kategori" : c}</option>`).join("");
      populateMenuOptions();
      renderMenuPage();

      // Page 3 What-If inputs
      document.getElementById("whatif-inputs").innerHTML = DATA.ingredients.map(i => `
        <div class="whatif-item">
          <label for="wi_${i.id}">${i.name} (${i.unit})</label>
          <input id="wi_${i.id}" type="number" step="0.5" min="0" value="${i.current_stock}"
            oninput="stockState['${i.id}'] = Math.max(0, parseFloat(this.value) || 0); recomputeAll();" />
        </div>
      `).join("");

      // Page 4 Models
      document.getElementById("p4-sub").textContent =
        `Periode Latih: ${DATA.exp.train_period} | Blind Test (7H): ${DATA.exp.blind_test_period} | Rolling-Origin CV: ${DATA.exp.cv_folds} fold`;
      const models = [...DATA.exp.models].sort((a, b) => a.wape_blind7 - b.wape_blind7);
      document.getElementById("model-table").innerHTML = `
        <table><thead><tr>
          <th>Model</th><th>MAPE 16F</th><th>WAPE 16F</th><th>MAPE Blind7</th><th>WAPE Blind7</th><th>MAE</th><th>RMSE</th><th>Bias</th><th>Menang vs Baseline</th><th>KPI ≤15%</th>
        </tr></thead><tbody>
        ${models.map(m => `<tr style="${m.model_name === DATA.exp.selected_model ? "background:#eff6ff;font-weight:600;" : ""}">
          <td>${m.model_name}${m.model_name === DATA.exp.selected_model ? " ✅" : ""}</td>
          <td>${m.mape_16f.toFixed(2)}%</td><td>${m.wape_16f.toFixed(2)}%</td>
          <td>${m.mape_blind7.toFixed(2)}%</td><td>${m.wape_blind7.toFixed(2)}%</td>
          <td>${m.mae_blind7.toFixed(3)}</td><td>${m.rmse_blind7.toFixed(3)}</td>
          <td>${m.bias_blind7.toFixed(3)}</td><td>${m.wins_vs_baseline}</td>
          <td>${m.meets_kpi_mape ? "✅ Lulus" : "❌ Belum"}</td>
        </tr>`).join("")}
        </tbody></table>
      `;
      Plotly.newPlot("chart-models", [
        { type: "bar", name: "MAPE Blind7 (%)", x: models.map(m => m.model_name), y: models.map(m => m.mape_blind7), marker: { color: "#0ea5e9" } },
        { type: "bar", name: "WAPE Blind7 (%)", x: models.map(m => m.model_name), y: models.map(m => m.wape_blind7), marker: { color: "#1e3a8a" } },
      ], {
        barmode: "group", margin: { l: 40, r: 10, t: 15, b: 60 },
        shapes: [{ type: "line", x0: -0.5, x1: models.length - 0.5, y0: 15, y1: 15, line: { color: "#dc2626", dash: "dash", width: 2 } }],
        annotations: [{ x: models.length - 1, y: 15, text: "Target KPI ≤15%", showarrow: false, yshift: 10, font: { color: "#dc2626", size: 11 } }],
        legend: { orientation: "h", y: 1.14 }
      }, { responsive: true });

      document.getElementById("fi-title").textContent = `Feature Importance (${DATA.exp.selected_model})`;
      const fiRev = [...DATA.feature_importance].reverse();
      Plotly.newPlot("chart-fi", [{
        type: "bar", orientation: "h",
        x: fiRev.map(f => f.norm_importance), y: fiRev.map(f => f.feature),
        text: fiRev.map(f => f.norm_importance.toFixed(1) + "%"), textposition: "outside",
        marker: { color: "#0284c7" }
      }], { margin: { l: 120, r: 30, t: 10, b: 35 }, xaxis: { title: "Kontribusi Relatif (%)" } }, { responsive: true });

      document.getElementById("blind-title").textContent = `Prediksi vs Aktual Blind Test 7 Hari — ${DATA.exp.selected_model}`;
      Plotly.newPlot("chart-blind", [
        { type: "scatter", mode: "lines+markers", name: "Aktual", x: DATA.blind_daily.dates, y: DATA.blind_daily.act, line: { color: "#1e3a8a", width: 2.5 } },
        { type: "scatter", mode: "lines+markers", name: "Prediksi", x: DATA.blind_daily.dates, y: DATA.blind_daily.pred, line: { color: "#0ea5e9", width: 2.5, dash: "dash" } },
      ], { margin: { l: 45, r: 10, t: 15, b: 35 }, yaxis: { title: "Total Porsi / Hari" }, legend: { orientation: "h", y: 1.12 } }, { responsive: true });

      document.getElementById("error-table").innerHTML = `
        <table><thead><tr><th>Tanggal</th><th>Menu</th><th>Aktual</th><th>Prediksi</th><th>Selisih</th><th>Abs Error</th></tr></thead><tbody>
        ${DATA.top_errors.map(e => `<tr><td>${e.tanggal}</td><td>${e.menu_name}</td><td>${e.sum_qty}</td><td>${e.y_pred}</td><td>${e.error}</td><td>${e.abs_error}</td></tr>`).join("")}
        </tbody></table>
      `;

      // Page 5 ETL
      document.getElementById("etl-table").innerHTML = `
        <table><thead><tr><th>Tahap Audit</th><th>Sebelum</th><th>Sesudah</th><th>Keterangan</th></tr></thead><tbody>
        ${DATA.etl.audit_table.map(a => `<tr><td><strong>${a.tahap}</strong></td><td>${a.sebelum.toLocaleString("id-ID")}</td><td>${a.sesudah.toLocaleString("id-ID")}</td><td class="small">${a.keterangan}</td></tr>`).join("")}
        </tbody></table>
      `;
      Plotly.newPlot("chart-hour", [{
        type: "bar", x: DATA.hourly.hours.map(h => h + ":00"), y: DATA.hourly.counts,
        text: DATA.hourly.counts, textposition: "outside", marker: { color: "#1d4ed8" }
      }], { margin: { l: 45, r: 10, t: 15, b: 40 }, yaxis: { title: "Transaksi" } }, { responsive: true });
      Plotly.newPlot("chart-pay", [{
        type: "pie", labels: DATA.payments.labels, values: DATA.payments.counts, hole: 0.45
      }], { margin: { l: 10, r: 10, t: 10, b: 10 } }, { responsive: true });

      document.getElementById("sqlite-table").innerHTML = `
        <table><thead><tr><th>Tabel SQLite</th><th>Jumlah Baris</th></tr></thead><tbody>
        ${DATA.sqlite_tables.map(t => `<tr><td><code>${t.table}</code></td><td>${t.rows.toLocaleString("id-ID")}</td></tr>`).join("")}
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
