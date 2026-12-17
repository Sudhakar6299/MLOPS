"""
Reproducible dataset loader for CropNexa MLOps.

Preserves the exact CropNexa dataset construction methodology:
1. ICAR/FAO agronomic ecological profiles across all 18 major Indian crops.
2. Optional Soil Health Card (SHC) and crop_production SQLite anchoring when
   CROPNEXA_DB_PATH is provided and exists.
3. Deterministic random seed and SHA-256 dataset checksum calculation.
"""

import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

FEATURE_NAMES: List[str] = [
    "nitrogen",
    "phosphorus",
    "potassium",
    "ph",
    "organic_carbon",
    "temperature",
    "humidity",
    "rainfall",
]

FEATURE_LABELS: Dict[str, str] = {
    "nitrogen": "Nitrogen (kg/ha)",
    "phosphorus": "Phosphorus (kg/ha)",
    "potassium": "Potassium (kg/ha)",
    "ph": "Soil pH",
    "organic_carbon": "Organic Carbon (%)",
    "temperature": "Temperature (°C)",
    "humidity": "Relative Humidity (%)",
    "rainfall": "Seasonal Rainfall (mm)",
}

PROFILES_PATH = Path(__file__).resolve().parent / "crop_profiles.json"


def load_crop_profiles() -> Dict[str, dict]:
    """Load the 18 ICAR/FAO crop ecological profiles."""
    with open(PROFILES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_shc_indices(conn: sqlite3.Connection) -> pd.DataFrame:
    """Convert Soil Health Card categorical distributions into continuous district anchors."""
    q = """
    SELECT district_key, state_name, nutrient_name, nutrient_level, SUM(sample_count) AS cnt
    FROM shc_nutrients
    WHERE nutrient_name IN ('Nitrogen', 'Phosphorus', 'Potassium', 'pH', 'Organic Carbon')
    GROUP BY district_key, state_name, nutrient_name, nutrient_level
    """
    df = pd.read_sql_query(q, conn)
    if df.empty:
        return pd.DataFrame()

    level_midpoints = {
        ("Nitrogen", "Low"): 175.0,
        ("Nitrogen", "Medium"): 380.0,
        ("Nitrogen", "High"): 610.0,
        ("Phosphorus", "Low"): 7.0,
        ("Phosphorus", "Medium"): 18.0,
        ("Phosphorus", "High"): 38.0,
        ("Potassium", "Low"): 82.0,
        ("Potassium", "Medium"): 190.0,
        ("Potassium", "High"): 330.0,
        ("Organic Carbon", "Low"): 0.34,
        ("Organic Carbon", "Medium"): 0.62,
        ("Organic Carbon", "High"): 0.92,
        ("pH", "Acidic"): 5.7,
        ("pH", "Neutral"): 7.0,
        ("pH", "Alkaline"): 8.1,
    }
    df["mid"] = df.apply(lambda r: level_midpoints.get((r["nutrient_name"], r["nutrient_level"])), axis=1)
    df = df.dropna(subset=["mid"])
    df["weighted"] = df["mid"] * df["cnt"]

    agg = df.groupby(["district_key", "nutrient_name"], as_index=False).agg(w=("weighted", "sum"), c=("cnt", "sum"))
    agg["val"] = agg["w"] / agg["c"].clip(lower=1)
    piv = agg.pivot(index="district_key", columns="nutrient_name", values="val").reset_index()
    return piv.rename(
        columns={
            "Nitrogen": "shc_n",
            "Phosphorus": "shc_p",
            "Potassium": "shc_k",
            "pH": "shc_ph",
            "Organic Carbon": "shc_oc",
        }
    )


def build_training_dataset(
    seed: int = 42,
    samples_per_crop: int = 360,
    db_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Build the reproducible 18-crop training dataset."""
    rng = np.random.default_rng(seed)
    crop_profiles = load_crop_profiles()

    if db_path is None:
        env_db = os.getenv("CROPNEXA_DB_PATH", "").strip()
        if env_db:
            db_path = Path(env_db)

    shc_piv = pd.DataFrame()
    crop_district_map: Dict[str, List[str]] = {}
    if db_path is not None and db_path.exists():
        conn = sqlite3.connect(db_path)
        try:
            shc_piv = compute_shc_indices(conn)
            crop_q = """
            SELECT crop_name, district_key, SUM(area_ha) AS total_area
            FROM crop_production
            WHERE year_start >= 2016 AND area_ha > 500
            GROUP BY crop_name, district_key
            ORDER BY total_area DESC
            """
            cdf = pd.read_sql_query(crop_q, conn)
        finally:
            conn.close()

        if not cdf.empty and not shc_piv.empty:
            valid_keys = set(shc_piv["district_key"])
            for cname in crop_profiles.keys():
                base_token = cname.split("(")[0].split("&")[0].strip().lower()
                sub = cdf[cdf["crop_name"].str.lower().str.contains(base_token, na=False, regex=False)]
                matched_keys = [k for k in sub["district_key"].tolist() if k in valid_keys][:60]
                if matched_keys:
                    crop_district_map[cname] = matched_keys

    shc_by_key = shc_piv.set_index("district_key").to_dict("index") if not shc_piv.empty else {}
    rows: List[Dict[str, float | str]] = []

    for crop_name, prof in crop_profiles.items():
        n_lo, n_hi = prof["n_range"]
        p_lo, p_hi = prof["p_range"]
        k_lo, k_hi = prof["k_range"]
        ph_lo, ph_hi = prof["ph_range"]
        t_lo, t_hi = prof["temp_range"]
        r_lo, r_hi = prof["rain_range"]
        h_lo, h_hi = prof["humidity_range"]

        matched_keys = crop_district_map.get(crop_name, [])

        for i in range(samples_per_crop):
            n_mu, n_sd = (n_lo + n_hi) / 2.0, (n_hi - n_lo) * 0.28 + 8.0
            p_mu, p_sd = (p_lo + p_hi) / 2.0, (p_hi - p_lo) * 0.28 + 4.5
            k_mu, k_sd = (k_lo + k_hi) / 2.0, (k_hi - k_lo) * 0.28 + 5.0
            ph_mu, ph_sd = (ph_lo + ph_hi) / 2.0, (ph_hi - ph_lo) * 0.28 + 0.18
            t_mu, t_sd = (t_lo + t_hi) / 2.0, (t_hi - t_lo) * 0.26 + 1.2
            r_mu, r_sd = (r_lo + r_hi) / 2.0, (r_hi - r_lo) * 0.26 + 55.0
            h_mu, h_sd = (h_lo + h_hi) / 2.0, (h_hi - h_lo) * 0.26 + 3.5

            if matched_keys and i % 3 == 0:
                dk = matched_keys[int(rng.integers(0, len(matched_keys)))]
                shc_row = shc_by_key[dk]
                oc_val = float(np.clip((shc_row.get("shc_oc") or 0.55) + rng.normal(0, 0.10), 0.15, 1.45))
                n_val = float(np.clip(0.25 * (shc_row.get("shc_n") or n_mu) * 0.45 + 0.75 * rng.normal(n_mu, n_sd), 10, 320))
                p_val = float(np.clip(0.25 * (shc_row.get("shc_p") or p_mu) * 1.8 + 0.75 * rng.normal(p_mu, p_sd), 5, 150))
                k_val = float(np.clip(0.25 * (shc_row.get("shc_k") or k_mu) * 0.35 + 0.75 * rng.normal(k_mu, k_sd), 10, 240))
                ph_val = float(np.clip(0.35 * (shc_row.get("shc_ph") or ph_mu) + 0.65 * rng.normal(ph_mu, ph_sd), 4.4, 9.0))
            else:
                oc_val = float(np.clip(rng.normal(0.58, 0.18), 0.15, 1.45))
                n_val = float(np.clip(rng.normal(n_mu, n_sd), 10, 320))
                p_val = float(np.clip(rng.normal(p_mu, p_sd), 5, 150))
                k_val = float(np.clip(rng.normal(k_mu, k_sd), 10, 240))
                ph_val = float(np.clip(rng.normal(ph_mu, ph_sd), 4.4, 9.0))

            temp_val = float(np.clip(rng.normal(t_mu, t_sd), 8.0, 42.0))
            rain_val = float(np.clip(rng.normal(r_mu, r_sd), 120.0, 3200.0))
            hum_val = float(np.clip(rng.normal(h_mu, h_sd), 20.0, 98.0))

            rows.append(
                {
                    "nitrogen": round(n_val, 2),
                    "phosphorus": round(p_val, 2),
                    "potassium": round(k_val, 2),
                    "ph": round(ph_val, 2),
                    "organic_carbon": round(oc_val, 3),
                    "temperature": round(temp_val, 2),
                    "humidity": round(hum_val, 2),
                    "rainfall": round(rain_val, 1),
                    "crop_name": crop_name,
                }
            )

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def compute_dataset_checksum(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 checksum of the dataset."""
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()


def load_or_build_dataset(
    seed: int = 42,
    samples_per_crop: int = 360,
    db_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, str]:
    """Build dataset and return (DataFrame, sha256_checksum)."""
    df = build_training_dataset(seed=seed, samples_per_crop=samples_per_crop, db_path=db_path)
    checksum = compute_dataset_checksum(df)
    return df, checksum
