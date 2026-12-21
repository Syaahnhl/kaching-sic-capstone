"""
Generate realistic anonymized sample POS data for Restoran Bukit Padangan (Kaching POS).
Outputs CSV files to data/raw/ so the entire prototype runs standalone without
touching production Kaching POS systems or exposing real customer PII.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from config import END_DATE, RANDOM_SEED, RAW_DIR, START_DATE


MENUS = [
    ("MNU-01", "Ayam Goreng Kampung", "Makanan Utama", 32000, 19000, 26),
    ("MNU-02", "Ayam Bakar Madu", "Makanan Utama", 35000, 20500, 21),
    ("MNU-03", "Nila Goreng Kremes", "Makanan Utama", 34000, 20000, 19),
    ("MNU-04", "Nila Bakar Kecap", "Makanan Utama", 36000, 21000, 15),
    ("MNU-05", "Lele Goreng Renyah", "Makanan Utama", 24000, 13000, 17),
    ("MNU-06", "Bebek Goreng Sambal Ijo", "Makanan Utama", 45000, 27500, 11),
    ("MNU-07", "Nasi Goreng Spesial", "Makanan Utama", 26000, 13500, 24),
    ("MNU-08", "Mie Goreng Jawa", "Makanan Utama", 24000, 12500, 16),
    ("MNU-09", "Capcay Kuah Seafood", "Sayuran", 28000, 15500, 12),
    ("MNU-10", "Cah Kangkung Terasi", "Sayuran", 18000, 8000, 20),
    ("MNU-11", "Sayur Asem Kampung", "Sayuran", 16000, 7500, 14),
    ("MNU-12", "Tahu Tempe Penyet", "Lauk Pendamping", 15000, 7000, 25),
    ("MNU-13", "Mendoan Hangat", "Camilan", 16000, 7200, 22),
    ("MNU-14", "Bakwan Jagung", "Camilan", 15000, 6500, 13),
    ("MNU-15", "Pisang Goreng Keju", "Camilan", 18000, 8500, 12),
    ("MNU-16", "Sambal Terasi Dadak", "Pelengkap", 6000, 2500, 28),
    ("MNU-17", "Sambal Ijo Pedas", "Pelengkap", 6000, 2600, 20),
    ("MNU-18", "Nasi Putih Pulen", "Pelengkap", 7000, 2800, 58),
    ("MNU-19", "Es Teh Manis", "Minuman", 7000, 2200, 48),
    ("MNU-20", "Teh Hangat", "Minuman", 6000, 2000, 21),
    ("MNU-21", "Es Jeruk Peras", "Minuman", 12000, 5000, 29),
    ("MNU-22", "Jeruk Hangat", "Minuman", 11000, 4800, 13),
    ("MNU-23", "Jus Alpukat", "Minuman", 18000, 8500, 15),
    ("MNU-24", "Jus Mangga", "Minuman", 17000, 8000, 14),
    ("MNU-25", "Jus Jambu Merah", "Minuman", 16000, 7500, 12),
    ("MNU-26", "Es Buah Segar", "Minuman", 18000, 8800, 16),
    ("MNU-27", "Kopi Tubruk", "Minuman", 10000, 3800, 11),
    ("MNU-28", "Kopi Susu Gula Aren", "Minuman", 18000, 7800, 18),
    ("MNU-29", "Wedang Jahe", "Minuman", 12000, 4500, 9),
    ("MNU-30", "Air Mineral Botol", "Minuman", 6000, 2600, 26),
]

INGREDIENTS = [
    ("ING-01", "Daging Ayam Karkas", "kg", 1, 2, 1.0, 38000, 14.0),
    ("ING-02", "Ikan Nila Segar", "kg", 1, 2, 1.5, 36000, 9.0),
    ("ING-03", "Beras Pandan Wangi", "kg", 2, 30, 5.0, 16500, 22.0),
    ("ING-04", "Santan Kemasan", "L", 2, 14, 1.0, 28000, 4.5),
    ("ING-05", "Minyak Goreng", "L", 2, 30, 2.0, 18000, 18.0),
    ("ING-06", "Tempe Kedelai", "kg", 1, 3, 1.0, 18000, 6.0),
    ("ING-07", "Sayuran Hijau Mix", "kg", 1, 2, 1.0, 15000, 8.0),
    ("ING-08", "Gula Cair", "L", 2, 30, 2.0, 21000, 9.0),
    ("ING-09", "Teh Tubruk", "kg", 3, 45, 0.5, 65000, 2.5),
    ("ING-10", "Buah Segar Mix", "kg", 1, 3, 2.0, 26000, 10.0),
    ("ING-11", "Jeruk Peras", "kg", 1, 4, 2.0, 22000, 7.0),
    ("ING-12", "Bumbu Dasar & Rempah", "kg", 1, 5, 1.0, 48000, 5.5),
]

# (menu_id, ingredient_id, qty_per_porsi)
BOM_ROWS = [
    ("MNU-01", "ING-01", 0.28), ("MNU-01", "ING-05", 0.04), ("MNU-01", "ING-12", 0.03),
    ("MNU-02", "ING-01", 0.28), ("MNU-02", "ING-08", 0.02), ("MNU-02", "ING-12", 0.04),
    ("MNU-03", "ING-02", 0.26), ("MNU-03", "ING-05", 0.04), ("MNU-03", "ING-12", 0.03),
    ("MNU-04", "ING-02", 0.26), ("MNU-04", "ING-12", 0.04),
    ("MNU-05", "ING-05", 0.03), ("MNU-05", "ING-12", 0.02),
    ("MNU-06", "ING-05", 0.05), ("MNU-06", "ING-12", 0.04),
    ("MNU-07", "ING-03", 0.12), ("MNU-07", "ING-05", 0.02), ("MNU-07", "ING-12", 0.02),
    ("MNU-08", "ING-05", 0.02), ("MNU-08", "ING-07", 0.05), ("MNU-08", "ING-12", 0.02),
    ("MNU-09", "ING-07", 0.18), ("MNU-09", "ING-12", 0.03),
    ("MNU-10", "ING-07", 0.16), ("MNU-10", "ING-12", 0.02),
    ("MNU-11", "ING-07", 0.15), ("MNU-11", "ING-12", 0.02),
    ("MNU-12", "ING-06", 0.14), ("MNU-12", "ING-05", 0.02), ("MNU-12", "ING-12", 0.02),
    ("MNU-13", "ING-06", 0.12), ("MNU-13", "ING-05", 0.03),
    ("MNU-14", "ING-05", 0.02), ("MNU-14", "ING-12", 0.01),
    ("MNU-15", "ING-05", 0.02), ("MNU-15", "ING-04", 0.02),
    ("MNU-16", "ING-12", 0.03),
    ("MNU-17", "ING-12", 0.03),
    ("MNU-18", "ING-03", 0.11),
    ("MNU-19", "ING-08", 0.035), ("MNU-19", "ING-09", 0.012),
    ("MNU-20", "ING-08", 0.025), ("MNU-20", "ING-09", 0.012),
    ("MNU-21", "ING-11", 0.15), ("MNU-21", "ING-08", 0.03),
    ("MNU-22", "ING-11", 0.14), ("MNU-22", "ING-08", 0.025),
    ("MNU-23", "ING-10", 0.16), ("MNU-23", "ING-08", 0.03), ("MNU-23", "ING-04", 0.03),
    ("MNU-24", "ING-10", 0.17), ("MNU-24", "ING-08", 0.025),
    ("MNU-25", "ING-10", 0.16), ("MNU-25", "ING-08", 0.025),
    ("MNU-26", "ING-10", 0.18), ("MNU-26", "ING-08", 0.03), ("MNU-26", "ING-04", 0.04),
    ("MNU-27", "ING-08", 0.02),
    ("MNU-28", "ING-08", 0.03), ("MNU-28", "ING-04", 0.03),
    ("MNU-29", "ING-08", 0.02), ("MNU-29", "ING-12", 0.02),
]

DOW_MULTIPLIER = {
    0: 0.72,  # Mon
    1: 0.74,  # Tue
    2: 0.82,  # Wed
    3: 0.94,  # Thu
    4: 1.24,  # Fri
    5: 1.48,  # Sat
    6: 1.44,  # Sun
}

PAYMENT_METHODS = ["QRIS", "Tunai", "Debit/EDC", "Transfer"]
PAYMENT_WEIGHTS = [0.46, 0.34, 0.14, 0.06]


def generate_all() -> None:
    rng = np.random.default_rng(RANDOM_SEED)

    menus_df = pd.DataFrame(
        MENUS,
        columns=["menu_id", "menu_name", "category", "price", "hpp", "base_daily_qty"],
    )
    menus_df["menu_id_num"] = np.arange(1, len(menus_df) + 1)
    menus_df.to_csv(RAW_DIR / "menus.csv", index=False)

    ingredients_df = pd.DataFrame(
        INGREDIENTS,
        columns=[
            "ingredient_id",
            "ingredient_name",
            "unit",
            "lead_time_hari",
            "shelf_life_hari",
            "pack_size",
            "unit_cost",
            "current_stock",
        ],
    )
    ingredients_df.to_csv(RAW_DIR / "ingredients.csv", index=False)

    bom_df = pd.DataFrame(BOM_ROWS, columns=["menu_id", "ingredient_id", "qty_per_porsi"])
    bom_df.to_csv(RAW_DIR / "bom.csv", index=False)

    start = datetime.strptime(START_DATE, "%Y-%m-%d")
    end = datetime.strptime(END_DATE, "%Y-%m-%d")
    dates = []
    cur = start
    while cur <= end:
        dates.append(cur)
        cur += timedelta(days=1)

    tx_rows = []
    item_rows = []
    tx_id = 1
    item_id = 1

    # Generate daily item demand then group into realistic transactions
    for dt in dates:
        dow = dt.weekday()
        is_payday = 1 if (dt.day >= 25 or dt.day <= 3) else 0
        # Slight upward trend and payday boost
        trend_mult = 1.0 + 0.004 * (dt - start).days
        payday_mult = 1.12 if is_payday else 1.0
        day_mult = DOW_MULTIPLIER[dow] * trend_mult * payday_mult

        # Expected daily qty per menu with overdispersion
        daily_menu_qty = {}
        for _, m in menus_df.iterrows():
            mu = max(1.0, m["base_daily_qty"] * day_mult * rng.uniform(0.92, 1.08))
            qty = int(rng.poisson(mu))
            # Occasional large catering order on weekends
            if m["category"] in ("Makanan Utama", "Minuman") and rng.random() < 0.012:
                qty += int(rng.integers(10, 22))
            if qty > 0:
                daily_menu_qty[m["menu_id"]] = qty

        total_items_today = sum(daily_menu_qty.values())
        n_tx = max(45, int(round(total_items_today / rng.uniform(4.8, 5.6))))

        # Bucket menu quantities across n_tx transactions
        tx_buckets: list[list[tuple[str, int]]] = [[] for _ in range(n_tx)]
        for menu_id, qty in daily_menu_qty.items():
            # Split qty into chunks of 1-3 portions
            remaining = qty
            while remaining > 0:
                chunk = min(remaining, int(rng.choice([1, 1, 2, 2, 3], p=[0.42, 0.25, 0.16, 0.11, 0.06])))
                bucket_idx = int(rng.integers(0, n_tx))
                tx_buckets[bucket_idx].append((menu_id, chunk))
                remaining -= chunk

        price_map = dict(zip(menus_df["menu_id"], menus_df["price"]))

        for bucket in tx_buckets:
            if not bucket:
                continue
            hour = int(rng.choice([11, 12, 13, 15, 16, 17, 18, 19, 20, 21],
                                  p=[0.04, 0.06, 0.05, 0.07, 0.09, 0.13, 0.18, 0.19, 0.13, 0.06]))
            minute = int(rng.integers(0, 60))
            ts = dt.replace(hour=hour, minute=minute, second=int(rng.integers(0, 60)))
            app_uuid = str(uuid.uuid4())
            payment = str(rng.choice(PAYMENT_METHODS, p=PAYMENT_WEIGHTS))
            status = "Batal" if rng.random() < 0.032 else "Selesai"

            # Merge same menu in single tx
            merged: dict[str, int] = {}
            for mid, q in bucket:
                merged[mid] = merged.get(mid, 0) + q

            total_amount = 0.0
            for mid, q in merged.items():
                price = float(price_map[mid])
                subtotal = price * q
                total_amount += subtotal
                item_rows.append({
                    "item_id": item_id,
                    "transaction_id": tx_id,
                    "menu_id": mid,
                    "quantity": q,
                    "price": price,
                    "subtotal": subtotal,
                })
                item_id += 1

            tx_rows.append({
                "transaction_id": tx_id,
                "app_uuid": app_uuid,
                "created_at_device": ts.isoformat(sep=" "),
                "tanggal": dt.strftime("%Y-%m-%d"),
                "total_amount": total_amount,
                "payment_method": payment,
                "status": status,
                "customer_ref": f"CUST-{int(rng.integers(1000, 9999))}",  # Anonymized token, no PII
            })
            tx_id += 1

    tx_df = pd.DataFrame(tx_rows)
    items_df = pd.DataFrame(item_rows)

    # Inject realistic data quality defects for ETL pipeline to audit & clean:
    # 1) 14 duplicate retry rows (same app_uuid)
    dup_sample = tx_df.sample(n=14, random_state=RANDOM_SEED).copy()
    dup_sample["transaction_id"] = np.arange(tx_id, tx_id + len(dup_sample))
    tx_df_raw = pd.concat([tx_df, dup_sample], ignore_index=True)

    # 2) 5 missing payment_method rows
    missing_idx = tx_df_raw.sample(n=5, random_state=RANDOM_SEED + 1).index
    tx_df_raw.loc[missing_idx, "payment_method"] = np.nan

    # 3) 3 invalid negative total_amount rows (test/void artifacts)
    bad_idx = tx_df_raw.loc[tx_df_raw["status"] == "Selesai"].sample(n=3, random_state=RANDOM_SEED + 2).index
    tx_df_raw.loc[bad_idx, "total_amount"] = -1000.0

    tx_df_raw.to_csv(RAW_DIR / "transactions_raw.csv", index=False)
    items_df.to_csv(RAW_DIR / "transaction_items_raw.csv", index=False)

    print(
        f"Generated sample data in {RAW_DIR}:\n"
        f"  menus={len(menus_df)}, ingredients={len(ingredients_df)}, bom={len(bom_df)}\n"
        f"  transactions_raw={len(tx_df_raw)} (incl. 14 retry duplicates, 5 NaN payment, 3 invalid amounts)\n"
        f"  transaction_items_raw={len(items_df)}"
    )


if __name__ == "__main__":
    generate_all()
