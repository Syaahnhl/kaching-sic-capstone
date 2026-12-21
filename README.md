# Kaching SIC Capstone Prototype — Peramalan Permintaan & SPK Pengadaan

Prototipe **mandiri** (terpisah penuh dari aplikasi produksi Kaching POS) untuk mata kuliah **Sistem Informasi Cerdas**, dengan studi kasus pengelolaan stok bahan baku **Restoran Bukit Padangan, Pati**.

> **Catatan Transparansi:** Data di `data/raw/` adalah **dataset sampel sintetis teranonimisasi** yang meniru pola transaksi Kaching POS (efek akhir pekan, jam sibuk malam, pesanan besar, duplikasi retry `app_uuid`, missing value, dan nilai tidak valid) agar aman didemonstrasikan tanpa menyentuh sistem produksi maupun data pribadi pelanggan.

## Cara Menjalankan (End-to-End)

```powershell
cd "d:\Kuliah\Semester 7\Sistem Informasi Cerdas\kaching-sic-capstone"
pip install -r requirements.txt

python src/generate_sample_data.py
python src/etl_pipeline.py
python src/train_evaluate.py
python src/decision_engine.py
python -m unittest discover -s tests -v

streamlit run app.py
```

Dashboard akan terbuka di browser pada `http://localhost:8501`.

## Fitur Dashboard (6 Halaman)
1. **Ringkasan Eksekutif** — KPI utama, tren penjualan + proyeksi H=3 (selang 80%), efek hari (*Day-of-Week*), dan hasil simulasi kebijakan E7.
2. **Prediksi per Menu (H=3)** — filter kategori & menu, grafik historis + prediksi 3 hari ke depan, tabel pivot seluruh menu.
3. **Rekomendasi Belanja (SPK)** — simulasi *what-if* stok dapur, pengaturan *Service Level* (`z`), perhitungan `Safety Stock`, `ROP`, pembulatan `pack_size`, *traceable reason*, ekspor PO CSV, dan draf pesan WhatsApp.
4. **Evaluasi Model & Eksperimen** — perbandingan `B1_SeasonalNaive`, `B2_MovingAvg7`, `E2_GLMPoisson`, `E3_LightGBM`, `E4_CatBoost` (CV 16 fold & blind test 7 hari), *feature importance*, dan analisis kesalahan Top-10.
5. **Kualitas Data & ETL Audit** — ringkasan sebelum/sesudah ETL, distribusi jam sibuk & metode pembayaran, serta status 10 tabel SQLite Data Mart (`data/kaching_analytics.db`).
6. **Tentang & Batasan Sistem** — arsitektur 5 lapis, kepatuhan privasi (UU PDP No. 27/2022), dan batasan model.
