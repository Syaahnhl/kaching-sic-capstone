"""
Dashboard Interaktif Sistem Informasi Cerdas — Kaching POS (Prototipe Mandiri)
Studi Kasus: Restoran Bukit Padangan, Pati, Jawa Tengah
Catatan: Berjalan sepenuhnya terpisah dari aplikasi produksi Kaching POS.
Menggunakan data sampel teranonimisasi (simulasi realistis) melalui pipeline ETL,
model forecasting tervalidasi, SQLite Data Mart, dan Decision Engine (BOM + SS + ROP).
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import DB_PATH, DEFAULT_SERVICE_LEVEL_Z, MODELS_DIR, PROCESSED_DIR, RAW_DIR
from decision_engine import compute_recommendations, run_policy_simulation

st.set_page_config(
    page_title="Kaching SIC — Demand Forecast & Smart Restock",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom Minimal Styling ──────────────────────────────────────────
st.markdown(
    """
    <style>
      .stMetric { background: #F8FAFC; border: 1px solid #E2E8F0; padding: 12px 14px; border-radius: 10px; }
      .badge-urgent { background:#FEE2E2; color:#991B1B; padding:2px 8px; border-radius:999px; font-weight:600; font-size:0.8rem; }
      .badge-watch  { background:#FEF3C7; color:#92400E; padding:2px 8px; border-radius:999px; font-weight:600; font-size:0.8rem; }
      .badge-safe   { background:#DCFCE7; color:#166534; padding:2px 8px; border-radius:999px; font-weight:600; font-size:0.8rem; }
      .small-note   { color:#64748B; font-size:0.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def rupiah(x: float) -> str:
    return f"Rp {x:,.0f}".replace(",", ".")


@st.cache_data(show_spinner=False)
def load_artifacts():
    required = [
        PROCESSED_DIR / "daily_panel.csv",
        PROCESSED_DIR / "transactions_clean.csv",
        PROCESSED_DIR / "etl_summary.json",
        PROCESSED_DIR / "forecasts_h3.csv",
        PROCESSED_DIR / "recommendations.csv",
        RAW_DIR / "ingredients.csv",
        RAW_DIR / "bom.csv",
        MODELS_DIR / "experiment_results.json",
        MODELS_DIR / "blind_test_predictions.csv",
        MODELS_DIR / "feature_importance.csv",
        MODELS_DIR / "simulation_e7.json",
    ]
    missing = [str(p.relative_to(BASE_DIR)) for p in required if not p.exists()]
    if missing:
        return None, missing

    data = {
        "panel": pd.read_csv(PROCESSED_DIR / "daily_panel.csv"),
        "tx": pd.read_csv(PROCESSED_DIR / "transactions_clean.csv"),
        "etl": json.loads((PROCESSED_DIR / "etl_summary.json").read_text(encoding="utf-8")),
        "forecasts": pd.read_csv(PROCESSED_DIR / "forecasts_h3.csv"),
        "recs": pd.read_csv(PROCESSED_DIR / "recommendations.csv"),
        "ingredients": pd.read_csv(RAW_DIR / "ingredients.csv"),
        "bom": pd.read_csv(RAW_DIR / "bom.csv"),
        "exp": json.loads((MODELS_DIR / "experiment_results.json").read_text(encoding="utf-8")),
        "blind": pd.read_csv(MODELS_DIR / "blind_test_predictions.csv"),
        "fi": pd.read_csv(MODELS_DIR / "feature_importance.csv"),
        "sim_e7": json.loads((MODELS_DIR / "simulation_e7.json").read_text(encoding="utf-8")),
    }
    return data, []


data, missing_files = load_artifacts()
if missing_files:
    st.error("Artefak pipeline belum lengkap. Jalankan pipeline terlebih dahulu dari terminal:")
    st.code(
        "python src/generate_sample_data.py\n"
        "python src/etl_pipeline.py\n"
        "python src/train_evaluate.py\n"
        "python src/decision_engine.py"
    )
    st.write("File belum ditemukan:", missing_files)
    st.stop()

panel = data["panel"]
tx = data["tx"]
etl = data["etl"]
forecasts = data["forecasts"]
ingredients = data["ingredients"]
bom = data["bom"]
exp = data["exp"]
blind = data["blind"]
fi = data["fi"]

selected_model = exp["selected_model"]
sel_metrics = next(m for m in exp["models"] if m["model_name"] == selected_model)

# ── Sidebar Navigation ──────────────────────────────────────────────
st.sidebar.title("Kaching SIC")
st.sidebar.caption("Prototipe Sistem Informasi Cerdas\nStudi Kasus: Restoran Bukit Padangan")

page = st.sidebar.radio(
    "Menu Dashboard",
    [
        "1. Ringkasan Eksekutif",
        "2. Prediksi per Menu (H=3)",
        "3. Rekomendasi Belanja (SPK)",
        "4. Evaluasi Model & Eksperimen",
        "5. Kualitas Data & ETL Audit",
        "6. Tentang & Batasan Sistem",
    ],
)

st.sidebar.divider()
st.sidebar.markdown("**Pengaturan SPK Dinamis**")
z_map = {
    "90% (z = 1,28) — Hemat Stok": 1.28,
    "95% (z = 1,65) — Seimbang": 1.65,
    "98% (z = 2,05) — Anti-Stockout": 2.05,
}
z_label = st.sidebar.selectbox("Target Service Level", list(z_map.keys()), index=1)
service_z = z_map[z_label]

st.sidebar.divider()
st.sidebar.info(
    "Sumber data: **Dataset sampel teranonimisasi (simulasi)** "
    "yang merepresentasikan struktur Kaching POS — tidak mengganggu sistem produksi."
)

# Live recalculation using Decision Engine
recs = compute_recommendations(forecasts, ingredients, bom, service_level_z=service_z)
sim_e7 = run_policy_simulation(panel, blind, ingredients, bom, selected_model, service_level_z=service_z)

DAY_ORDER_ID = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
DAY_EN_TO_ID = {
    "Monday": "Senin", "Tuesday": "Selasa", "Wednesday": "Rabu",
    "Thursday": "Kamis", "Friday": "Jumat", "Saturday": "Sabtu", "Sunday": "Minggu",
}

# ═══════════════════════════════════════════════════════════════════
# PAGE 1: RINGKASAN EKSEKUTIF
# ═══════════════════════════════════════════════════════════════════
if page == "1. Ringkasan Eksekutif":
    st.title("Ringkasan Eksekutif — Peramalan & Pengadaan Cerdas")
    st.caption(
        f"Periode Data: {etl['date_min']} s.d. {etl['date_max']} ({etl['n_days']} hari) | "
        f"Model Aktif: **{selected_model}** | Horizon Prediksi: **H = 3 hari** | "
        f"Service Level: **{z_label.split(' ')[0]}**"
    )

    n_urgent = int((recs["status_urgent"] == "MENDESAK").sum())
    est_po = float(recs["estimated_cost"].sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transaksi Valid (ETL)", f"{etl['n_clean_transactions']:,}", f"-{etl['n_raw_transactions'] - etl['n_clean_transactions']} anomali/batal")
    c2.metric("Total Omzet 30 Hari", rupiah(etl["total_revenue"]), f"{etl['total_qty_sold']:,} porsi terjual")
    c3.metric(
        f"MAPE Blind Test ({selected_model})",
        f"{sel_metrics['mape_blind7']:.2f}%",
        "Lulus KPI ≤ 15%" if sel_metrics["meets_kpi_mape"] else "Perlu evaluasi",
        delta_color="normal" if sel_metrics["meets_kpi_mape"] else "inverse",
    )
    c4.metric("Bahan Berstatus MENDESAK", f"{n_urgent} / {len(recs)} bahan", f"Estimasi PO: {rupiah(est_po)}")

    st.divider()

    col_l, col_r = st.columns([1.45, 1])

    with col_l:
        st.subheader("Tren Penjualan Harian & Proyeksi 3 Hari ke Depan")
        hist_daily = panel.groupby("tanggal", as_index=False)["sum_qty"].sum()
        hist_daily["tipe"] = "Aktual"
        hist_daily = hist_daily.rename(columns={"sum_qty": "qty"})

        fc_daily = forecasts.groupby("tanggal", as_index=False).agg(
            qty=("y_pred", "sum"), lower=("y_lower", "sum"), upper=("y_upper", "sum")
        )
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=hist_daily["tanggal"], y=hist_daily["qty"],
            mode="lines+markers", name="Aktual (Historis)",
            line=dict(color="#1E3A8A", width=2.5),
        ))
        fig.add_trace(go.Scatter(
            x=fc_daily["tanggal"], y=fc_daily["qty"],
            mode="lines+markers", name=f"Prediksi ({selected_model})",
            line=dict(color="#0EA5E9", width=2.5, dash="dash"),
        ))
        fig.add_trace(go.Scatter(
            x=list(fc_daily["tanggal"]) + list(fc_daily["tanggal"][::-1]),
            y=list(fc_daily["upper"]) + list(fc_daily["lower"][::-1]),
            fill="toself", fillcolor="rgba(14, 165, 233, 0.18)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Rentang Prediksi 80%",
        ))
        fig.update_layout(
            height=340, margin=dict(l=10, r=10, t=15, b=10),
            xaxis_title="Tanggal", yaxis_title="Total Porsi / Hari",
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.subheader("Efek Hari Operasional (Day-of-Week)")
        dow_df = panel.copy()
        dow_df["hari"] = dow_df["day_name"].map(DAY_EN_TO_ID)
        dow_agg = dow_df.groupby(["day_of_week", "hari"], as_index=False)["sum_qty"].sum()
        n_weeks = dow_df.groupby("hari")["tanggal"].nunique().reset_index(name="n_hari")
        dow_agg = dow_agg.merge(n_weeks, on="hari")
        dow_agg["rata_porsi"] = (dow_agg["sum_qty"] / dow_agg["n_hari"]).round(1)
        dow_agg = dow_agg.sort_values("day_of_week")

        fig_dow = px.bar(
            dow_agg, x="hari", y="rata_porsi",
            text="rata_porsi",
            color=dow_agg["day_of_week"].apply(lambda d: "Akhir Pekan (Jumat–Minggu)" if d >= 4 else "Hari Kerja (Senin–Kamis)"),
            color_discrete_map={
                "Akhir Pekan (Jumat–Minggu)": "#1D4ED8",
                "Hari Kerja (Senin–Kamis)": "#93C5FD",
            },
        )
        fig_dow.update_layout(
            height=340, margin=dict(l=10, r=10, t=15, b=10),
            xaxis_title="", yaxis_title="Rata-rata Porsi / Hari",
            legend=dict(orientation="h", y=1.12, title=""),
        )
        st.plotly_chart(fig_dow, use_container_width=True)

    st.subheader("Dampak Kebijakan SPK — Simulasi Blind Test 7 Hari (E7)")
    e1, e2, e3 = st.columns(3)
    e1.metric(
        "Stockout Rate: Manual (P80)",
        f"{sim_e7['policy_a_stockout_pct']:.2f}%",
        f"{sim_e7['n_obs']} observasi bahan-hari",
    )
    e2.metric(
        f"Stockout Rate: Sistem Cerdas (z={service_z:.2f})",
        f"{sim_e7['policy_b_stockout_pct']:.2f}%",
        f"{sim_e7['stockout_rel_change_pct']:+.1f}% relatif",
        delta_color="inverse" if sim_e7["stockout_rel_change_pct"] <= 0 else "normal",
    )
    e3.metric(
        "Estimasi Proksi Waste Bahan Segar",
        rupiah(sim_e7["policy_b_waste_rp"]),
        f"vs Manual {rupiah(sim_e7['policy_a_waste_rp'])} ({sim_e7['waste_rel_change_pct']:+.1f}%)",
        delta_color="inverse" if sim_e7["waste_rel_change_pct"] <= 0 else "normal",
    )
    st.markdown(
        '<p class="small-note">Proksi waste menghitung sisa stok harian bahan mudah busuk (shelf life ≤ 5 hari) × 35% biaya satuan. '
        'Ini merupakan simulasi keputusan berbasis data historis, bukan pencatatan limbah dapur aktual.</p>',
        unsafe_allow_html=True,
    )

# ═══════════════════════════════════════════════════════════════════
# PAGE 2: PREDIKSI PER MENU (H=3)
# ═══════════════════════════════════════════════════════════════════
elif page == "2. Prediksi per Menu (H=3)":
    st.title("Prediksi Permintaan per Menu (Horizon H = 3 Hari)")
    st.caption(f"Dihasilkan secara rekursif oleh model terpilih **{selected_model}** dengan selang prediksi 80%.")

    col_f1, col_f2 = st.columns([1, 2])
    categories = ["Semua"] + sorted(panel["category"].unique().tolist())
    sel_cat = col_f1.selectbox("Filter Kategori", categories)

    menu_opts = panel if sel_cat == "Semua" else panel.loc[panel["category"] == sel_cat]
    menu_names = sorted(menu_opts["menu_name"].unique().tolist())
    sel_menu = col_f2.selectbox("Pilih Menu untuk Detail Grafik", menu_names)

    m_hist = panel.loc[panel["menu_name"] == sel_menu].sort_values("tanggal")
    m_fc = forecasts.loc[forecasts["menu_name"] == sel_menu].sort_values("tanggal")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=m_hist["tanggal"], y=m_hist["sum_qty"],
        mode="lines+markers", name="Aktual (30 Hari)",
        line=dict(color="#1E3A8A", width=2.2),
    ))
    fig.add_trace(go.Scatter(
        x=m_fc["tanggal"], y=m_fc["y_pred"],
        mode="lines+markers", name="Prediksi (H=3)",
        line=dict(color="#0EA5E9", width=2.5, dash="dash"),
    ))
    fig.add_trace(go.Scatter(
        x=list(m_fc["tanggal"]) + list(m_fc["tanggal"][::-1]),
        y=list(m_fc["y_upper"]) + list(m_fc["y_lower"][::-1]),
        fill="toself", fillcolor="rgba(14,165,233,0.18)",
        line=dict(color="rgba(255,255,255,0)"), name="Selang 80%",
    ))
    fig.update_layout(
        height=370, margin=dict(l=10, r=10, t=20, b=10),
        xaxis_title="Tanggal", yaxis_title="Jumlah Porsi",
        title=f"Historis & Proyeksi Permintaan — {sel_menu}",
        legend=dict(orientation="h", y=1.08),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Tabel Proyeksi Semua Menu")
    fc_show = forecasts if sel_cat == "Semua" else forecasts.loc[forecasts["category"] == sel_cat]
    pivot = (
        fc_show.pivot_table(index=["menu_id", "menu_name", "category"], columns="tanggal", values="y_pred", aggfunc="sum")
        .reset_index()
    )
    date_cols = [c for c in pivot.columns if c not in ("menu_id", "menu_name", "category")]
    pivot["Total 3 Hari"] = pivot[date_cols].sum(axis=1).round(1)
    pivot = pivot.sort_values("Total 3 Hari", ascending=False).reset_index(drop=True)
    st.dataframe(pivot, use_container_width=True, hide_index=True)

# ═══════════════════════════════════════════════════════════════════
# PAGE 3: REKOMENDASI BELANJA (SPK)
# ═══════════════════════════════════════════════════════════════════
elif page == "3. Rekomendasi Belanja (SPK)":
    st.title("Rekomendasi Pengadaan Bahan Baku (Decision Engine)")
    st.caption(
        "Konversi otomatis prediksi menu H=3 ke kebutuhan bahan baku melalui **Bill of Materials (BOM)**, "
        "**Safety Stock** (`z × σ × √LT`), **Reorder Point**, dan pembulatan ke **pack size** supplier."
    )

    with st.expander("Simulasi Perubahan Stok Saat Ini (What-If)", expanded=False):
        st.caption("Ubah stok aktual dapur di bawah ini untuk melihat rekomendasi belanja terhitung ulang secara langsung:")
        stock_override: dict[str, float] = {}
        cols = st.columns(3)
        for idx, row in ingredients.iterrows():
            c = cols[idx % 3]
            val = c.number_input(
                f"{row['ingredient_name']} ({row['unit']})",
                min_value=0.0,
                value=float(row["current_stock"]),
                step=0.5,
                key=f"stk_{row['ingredient_id']}",
            )
            stock_override[row["ingredient_id"]] = val
        recs = compute_recommendations(
            forecasts, ingredients, bom, service_level_z=service_z, stock_override=stock_override
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MENDESAK (Order Segera)", int((recs["status_urgent"] == "MENDESAK").sum()))
    c2.metric("PANTAU", int((recs["status_urgent"] == "PANTAU").sum()))
    c3.metric("AMAN", int((recs["status_urgent"] == "AMAN").sum()))
    c4.metric("Total Estimasi Belanja", rupiah(float(recs["estimated_cost"].sum())))

    status_filter = st.multiselect(
        "Filter Status Prioritas",
        ["MENDESAK", "PANTAU", "AMAN"],
        default=["MENDESAK", "PANTAU", "AMAN"],
    )
    recs_f = recs.loc[recs["status_urgent"].isin(status_filter)].copy()

    # Visual comparison: current stock vs ROP vs 3d demand + SS
    fig_rec = go.Figure()
    fig_rec.add_bar(name="Stok Saat Ini", x=recs_f["ingredient_name"], y=recs_f["current_stock"], marker_color="#16A34A")
    fig_rec.add_bar(name="Reorder Point (ROP)", x=recs_f["ingredient_name"], y=recs_f["rop"], marker_color="#F59E0B")
    fig_rec.add_bar(name="Kebutuhan 3H + SS", x=recs_f["ingredient_name"], y=recs_f["demand_3d"] + recs_f["safety_stock"], marker_color="#1E3A8A")
    fig_rec.update_layout(
        barmode="group", height=360, margin=dict(l=10, r=10, t=20, b=60),
        xaxis_tickangle=-25, yaxis_title="Kuantitas (sesuai satuan bahan)",
        legend=dict(orientation="h", y=1.10),
    )
    st.plotly_chart(fig_rec, use_container_width=True)

    st.subheader("Daftar Rekomendasi & Dasar Keputusan (Traceable)")
    display_cols = [
        "ingredient_id", "ingredient_name", "unit", "current_stock",
        "demand_3d", "safety_stock", "rop", "order_qty_pack", "pack_size",
        "estimated_cost", "status_urgent", "reason",
    ]
    st.dataframe(
        recs_f[display_cols].rename(columns={
            "ingredient_id": "ID",
            "ingredient_name": "Bahan Baku",
            "unit": "Satuan",
            "current_stock": "Stok Kini",
            "demand_3d": "Kebutuhan 3H",
            "safety_stock": "Safety Stock",
            "rop": "ROP",
            "order_qty_pack": "Saran Pesan",
            "pack_size": "Pack Size",
            "estimated_cost": "Est. Biaya (Rp)",
            "status_urgent": "Status",
            "reason": "Dasar Rekomendasi",
        }),
        use_container_width=True,
        hide_index=True,
    )

    col_d1, col_d2 = st.columns(2)
    po_df = recs_f.loc[recs_f["order_qty_pack"] > 0]
    col_d1.download_button(
        "Unduh Draf Purchase Order (CSV)",
        data=po_df.to_csv(index=False).encode("utf-8"),
        file_name="draf_po_kaching_sic.csv",
        mime="text/csv",
        disabled=po_df.empty,
    )

    if not po_df.empty:
        lines = ["Halo Supplier, mohon konfirmasi ketersediaan pesanan bahan berikut (Restoran Bukit Padangan):"]
        for _, r in po_df.iterrows():
            lines.append(f"- {r['ingredient_name']}: {r['order_qty_pack']:.1f} {r['unit']} ({r['status_urgent']})")
        lines.append(f"Estimasi total: {rupiah(float(po_df['estimated_cost'].sum()))}. Terima kasih.")
        wa_msg = "\n".join(lines)
        wa_url = f"https://wa.me/?text={quote(wa_msg)}"
        col_d2.link_button("Buka Draf Pesan WhatsApp (Read-Only)", wa_url)
    else:
        col_d2.info("Tidak ada bahan yang perlu dipesan pada skenario stok ini.")

# ═══════════════════════════════════════════════════════════════════
# PAGE 4: EVALUASI MODEL & EKSPERIMEN
# ═══════════════════════════════════════════════════════════════════
elif page == "4. Evaluasi Model & Eksperimen":
    st.title("Evaluasi Model & Perbandingan Eksperimen")
    st.caption(
        f"Periode Latih: **{exp['train_period']}** | "
        f"Blind Test Kronologis (7H): **{exp['blind_test_period']}** | "
        f"Rolling-Origin CV: **{exp['cv_folds']} fold**"
    )

    models_df = pd.DataFrame(exp["models"]).sort_values("wape_blind7").reset_index(drop=True)
    models_df["Terpilih"] = models_df["model_name"].apply(lambda n: "✅ YA" if n == selected_model else "")

    st.subheader("Tabel Perbandingan Baseline vs Kandidat Model")
    st.dataframe(
        models_df.rename(columns={
            "model_name": "Model",
            "mape_16f": "MAPE 16F (%)",
            "wape_16f": "WAPE 16F (%)",
            "mape_blind7": "MAPE Blind7 (%)",
            "wape_blind7": "WAPE Blind7 (%)",
            "mae_blind7": "MAE Blind7",
            "rmse_blind7": "RMSE Blind7",
            "bias_blind7": "Bias Blind7",
            "wins_vs_baseline": "Menang vs Baseline",
            "meets_kpi_mape": "Lulus KPI ≤15%",
        }),
        use_container_width=True,
        hide_index=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Perbandingan WAPE & MAPE Blind Test (%)")
        melt = models_df.melt(
            id_vars=["model_name"],
            value_vars=["mape_blind7", "wape_blind7"],
            var_name="Metrik",
            value_name="Nilai (%)",
        )
        fig_m = px.bar(
            melt, x="model_name", y="Nilai (%)", color="Metrik",
            barmode="group", text="Nilai (%)",
            color_discrete_map={"mape_blind7": "#0EA5E9", "wape_blind7": "#1E3A8A"},
        )
        fig_m.add_hline(y=15.0, line_dash="dash", line_color="#DC2626", annotation_text="Target KPI MAPE ≤ 15%")
        fig_m.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=30), xaxis_title="")
        st.plotly_chart(fig_m, use_container_width=True)

    with col_b:
        st.subheader(f"Feature Importance ({selected_model})")
        if not fi.empty:
            fig_fi = px.bar(
                fi.sort_values("norm_importance", ascending=True),
                x="norm_importance", y="feature", orientation="h",
                text="norm_importance",
                color_discrete_sequence=["#0284C7"],
            )
            fig_fi.update_layout(
                height=340, margin=dict(l=10, r=10, t=20, b=30),
                xaxis_title="Kontribusi Relatif (%)", yaxis_title="Fitur",
            )
            st.plotly_chart(fig_fi, use_container_width=True)
        else:
            st.info("Feature importance tidak tersedia untuk model ini.")

    st.subheader(f"Prediksi vs Aktual Blind Test 7 Hari — {selected_model}")
    b_sel = blind.loc[blind["model_name"] == selected_model].copy()
    b_daily = b_sel.groupby("tanggal", as_index=False).agg(Aktual=("sum_qty", "sum"), Prediksi=("y_pred", "sum"))
    fig_b = go.Figure()
    fig_b.add_trace(go.Scatter(x=b_daily["tanggal"], y=b_daily["Aktual"], mode="lines+markers", name="Aktual", line=dict(color="#1E3A8A", width=2.5)))
    fig_b.add_trace(go.Scatter(x=b_daily["tanggal"], y=b_daily["Prediksi"], mode="lines+markers", name="Prediksi", line=dict(color="#0EA5E9", width=2.5, dash="dash")))
    fig_b.update_layout(height=300, margin=dict(l=10, r=10, t=15, b=10), yaxis_title="Total Porsi / Hari")
    st.plotly_chart(fig_b, use_container_width=True)

    st.subheader("Analisis Kesalahan (Top-10 Deviasi Terbesar)")
    b_sel["error"] = (b_sel["y_pred"] - b_sel["sum_qty"]).round(2)
    b_sel["abs_error"] = b_sel["error"].abs().round(2)
    st.dataframe(
        b_sel.sort_values("abs_error", ascending=False).head(10)[
            ["tanggal", "menu_name", "sum_qty", "y_pred", "error", "abs_error"]
        ].rename(columns={"sum_qty": "Aktual", "y_pred": "Prediksi", "error": "Selisih (Pred-Akt)", "abs_error": "Abs Error"}),
        use_container_width=True,
        hide_index=True,
    )

# ═══════════════════════════════════════════════════════════════════
# PAGE 5: KUALITAS DATA & ETL AUDIT
# ═══════════════════════════════════════════════════════════════════
elif page == "5. Kualitas Data & ETL Audit":
    st.title("Kualitas Data, ETL Audit & SQLite Data Mart")
    st.caption("Bukti proses pembersihan data, pencegahan *data leakage*, dan integrasi 10 tabel SQLite.")

    st.subheader("Ringkasan Perubahan Sebelum vs Sesudah ETL")
    audit_df = pd.DataFrame(etl["audit_table"])
    st.dataframe(audit_df, use_container_width=True, hide_index=True)

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.subheader("Distribusi Jam Sibuk Operasional")
        hr_df = tx.groupby("hour", as_index=False)["transaction_id"].count().rename(columns={"transaction_id": "jumlah_tx"})
        fig_hr = px.bar(hr_df, x="hour", y="jumlah_tx", text="jumlah_tx", color_discrete_sequence=["#1D4ED8"])
        fig_hr.update_layout(height=300, xaxis_title="Jam (WIB)", yaxis_title="Jumlah Transaksi")
        st.plotly_chart(fig_hr, use_container_width=True)

    with col_p2:
        st.subheader("Distribusi Metode Pembayaran")
        pay_df = tx["payment_method"].value_counts().reset_index()
        pay_df.columns = ["metode", "jumlah"]
        fig_pay = px.pie(pay_df, names="metode", values="jumlah", hole=0.45)
        fig_pay.update_layout(height=300)
        st.plotly_chart(fig_pay, use_container_width=True)

    st.subheader("Status Tabel SQLite Data Mart (`data/kaching_analytics.db`)")
    if DB_PATH.exists():
        with sqlite3.connect(DB_PATH) as conn:
            tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name").fetchall()
            tbl_info = []
            for (tname,) in tables:
                cnt = conn.execute(f"SELECT COUNT(*) FROM {tname}").fetchone()[0]
                tbl_info.append({"Tabel SQLite": tname, "Jumlah Baris": cnt})
        st.dataframe(pd.DataFrame(tbl_info), use_container_width=True, hide_index=True)

# ═══════════════════════════════════════════════════════════════════
# PAGE 6: TENTANG & BATASAN SISTEM
# ═══════════════════════════════════════════════════════════════════
else:
    st.title("Tentang Sistem, Arsitektur & Batasan")
    st.markdown(
        """
        ### Tujuan Prototipe
        Prototipe mandiri ini dikembangkan untuk **Capstone Project Sistem Informasi Cerdas** dengan studi kasus
        pengelolaan permintaan dan bahan baku **Restoran Bukit Padangan (Kaching POS)**, **tanpa mengubah atau mengganggu
        sistem produksi Kaching POS**.

        ### Arsitektur End-to-End (5 Lapis)
        1. **Sumber Data (Sampel Teranonimisasi)**: `data/raw/*.csv` — bebas PII, patuh UU No. 27 Tahun 2022.
        2. **Pipeline ETL & Feature Engineering**: `src/etl_pipeline.py` — deduplikasi `app_uuid`, pembersihan nilai tidak valid,
           *zero-padded daily panel*, dan fitur *lag/rolling* berbasis `.shift(1)` (bebas *data leakage*).
        3. **Penyimpanan Analitik**: `data/kaching_analytics.db` (SQLite, 10 tabel).
        4. **Pemodelan & Evaluasi**: `src/train_evaluate.py` — membandingkan `B1_SeasonalNaive`, `B2_MovingAvg7`,
           `E2_GLMPoisson`, `E3_LightGBM`, dan `E4_CatBoost` pada *rolling-origin CV* 16 fold dan *blind test* 7 hari.
        5. **Decision Engine & Dashboard**: `src/decision_engine.py` + `app.py` (Streamlit + Plotly) untuk mengubah prediksi
           menjadi daftar belanja prioritas (`MENDESAK` / `PANTAU` / `AMAN`) beserta alasan yang dapat ditelusuri.

        ### Batasan & Penanganan Risiko
        - **Data sampel simulasi**: Angka transaksi adalah data sintetis realistis untuk demonstrasi aman tanpa membuka data riil gerai.
        - **Periode 30 hari**: Belum menangkap musiman tahunan (mis. Lebaran, Natal, libur sekolah panjang).
        - **Human-in-the-loop**: Sistem hanya menghasilkan rekomendasi dan draf PO/WhatsApp; keputusan pembelian tetap di tangan pemilik/manajer.
        - **Fallback data kosong/gagal**: Jika artefak pipeline belum tersedia, dashboard menampilkan instruksi perintah pemulihan yang jelas.
        """
    )
    st.json(exp)
