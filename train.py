"""
train.py — CropSense ML Training Pipeline
==========================================
Trains Random Forest, Gradient Boosting, and Ridge Regression
on a CSV dataset, saves models + metadata to /models/
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ── CONFIG ────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

YIELD_MAP = {
    "rice": 4.2, "maize": 5.8, "chickpea": 1.6, "kidneybeans": 1.8,
    "pigeonpeas": 1.3, "mothbeans": 0.9, "mungbean": 1.2, "blackgram": 1.0,
    "lentil": 1.1, "pomegranate": 8.5, "banana": 33.0, "mango": 7.0,
    "grapes": 12.0, "watermelon": 24.0, "muskmelon": 21.0, "apple": 17.0,
    "orange": 20.0, "papaya": 28.0, "coconut": 8.5, "cotton": 2.2,
    "jute": 2.5, "coffee": 1.5,
}
YIELD_STD = {
    "rice": 0.5, "maize": 0.8, "chickpea": 0.2, "kidneybeans": 0.2,
    "pigeonpeas": 0.18, "mothbeans": 0.12, "mungbean": 0.15, "blackgram": 0.12,
    "lentil": 0.14, "pomegranate": 1.0, "banana": 2.5, "mango": 0.8,
    "grapes": 1.2, "watermelon": 2.0, "muskmelon": 1.8, "apple": 1.5,
    "orange": 2.0, "papaya": 2.5, "coconut": 0.9, "cotton": 0.25,
    "jute": 0.28, "coffee": 0.18,
}


def derive_yield(row):
    """Derive realistic yield from agronomic scoring."""
    crop = row["label"]
    base = YIELD_MAP.get(crop, 2.0)
    std  = YIELD_STD.get(crop, 0.3)

    # Optimal ranges per crop (condensed from agronomic literature)
    OPTS = {
        "rice":        dict(rain=(1500,2500), temp=(20,35), hum=(75,95), ph=(5.5,7.0), N=(60,100), P=(40,60), K=(40,60)),
        "maize":       dict(rain=(500,800),  temp=(18,30), hum=(55,75), ph=(5.8,7.5), N=(60,100), P=(40,60), K=(20,50)),
        "chickpea":    dict(rain=(300,500),  temp=(15,27), hum=(14,30), ph=(5.8,8.7), N=(0,40),   P=(40,80), K=(20,40)),
        "kidneybeans": dict(rain=(300,500),  temp=(15,27), hum=(18,25), ph=(5.5,7.0), N=(10,40),  P=(40,80), K=(20,40)),
        "pigeonpeas":  dict(rain=(600,1000), temp=(18,30), hum=(30,50), ph=(5.5,7.0), N=(10,40),  P=(40,80), K=(20,40)),
        "mothbeans":   dict(rain=(200,400),  temp=(25,38), hum=(25,45), ph=(3.5,7.0), N=(10,40),  P=(40,80), K=(20,40)),
        "mungbean":    dict(rain=(500,700),  temp=(25,35), hum=(30,50), ph=(6.2,7.0), N=(10,40),  P=(40,80), K=(20,40)),
        "blackgram":   dict(rain=(600,900),  temp=(25,35), hum=(65,80), ph=(5.0,7.5), N=(10,40),  P=(40,80), K=(20,40)),
        "lentil":      dict(rain=(250,400),  temp=(15,25), hum=(30,55), ph=(6.0,8.0), N=(10,40),  P=(40,80), K=(20,40)),
        "pomegranate": dict(rain=(600,900),  temp=(18,37), hum=(15,60), ph=(5.5,7.5), N=(10,40),  P=(10,40), K=(40,80)),
        "banana":      dict(rain=(1200,2000),temp=(25,35), hum=(75,90), ph=(5.5,7.0), N=(80,120), P=(60,90), K=(150,200)),
        "mango":       dict(rain=(600,1200), temp=(24,38), hum=(50,80), ph=(5.5,7.5), N=(10,40),  P=(10,30), K=(30,60)),
        "grapes":      dict(rain=(700,1200), temp=(15,30), hum=(60,85), ph=(5.5,6.5), N=(10,40),  P=(10,40), K=(30,80)),
        "watermelon":  dict(rain=(400,600),  temp=(25,38), hum=(80,95), ph=(5.5,7.0), N=(80,120), P=(10,50), K=(40,80)),
        "muskmelon":   dict(rain=(200,350),  temp=(25,38), hum=(90,95), ph=(5.5,7.0), N=(80,120), P=(10,50), K=(40,80)),
        "apple":       dict(rain=(1000,1500),temp=(20,24), hum=(90,95), ph=(5.5,7.5), N=(0,20),   P=(100,150),K=(100,200)),
        "orange":      dict(rain=(1200,2500),temp=(15,35), hum=(90,95), ph=(6.0,7.5), N=(0,20),   P=(10,30), K=(10,15)),
        "papaya":      dict(rain=(1500,2500),temp=(25,40), hum=(90,95), ph=(6.0,7.5), N=(40,60),  P=(10,50), K=(40,60)),
        "coconut":     dict(rain=(1500,2500),temp=(25,35), hum=(90,95), ph=(5.0,8.0), N=(0,40),   P=(0,40),  K=(30,50)),
        "cotton":      dict(rain=(700,1200), temp=(21,35), hum=(80,90), ph=(6.0,8.0), N=(100,140),P=(40,60), K=(20,40)),
        "jute":        dict(rain=(1200,2000),temp=(24,37), hum=(70,90), ph=(6.0,8.0), N=(60,100), P=(40,60), K=(40,60)),
        "coffee":      dict(rain=(1500,3000),temp=(15,28), hum=(55,65), ph=(6.0,6.5), N=(80,120), P=(10,40), K=(30,60)),
    }

    def sc(v, lo, hi):
        if lo <= v <= hi: return 1.0
        if v < lo: return max(0.05, 1 - (lo - v) / max(lo, 1) * 1.5)
        return max(0.05, 1 - (v - hi) / max(hi, 1) * 1.0)

    o = OPTS.get(crop, OPTS["rice"])
    s = (sc(row["rainfall"],    o["rain"][0], o["rain"][1]) * 0.30 +
         sc(row["temperature"], o["temp"][0], o["temp"][1]) * 0.24 +
         sc(row["humidity"],    o["hum"][0],  o["hum"][1])  * 0.12 +
         sc(row["ph"],          o["ph"][0],   o["ph"][1])   * 0.06 +
         min(1.0, row["n"] / max(o["N"][1], 1))             * 0.15 +
         min(1.0, row["p"] / max(o["P"][1], 1))             * 0.07 +
         min(1.0, row["k"] / max(o["K"][1], 1))             * 0.06)

    yield_val = base * s + np.random.normal(0, std * 0.10)
    return max(0.05, round(yield_val, 3))


def load_and_prepare(csv_path: str):
    """Load CSV, validate columns, derive yield, encode."""
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip().str.lower()

    required = {"n", "p", "k", "temperature", "humidity", "ph", "rainfall", "label"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")

    df = df.dropna()
    df["label"] = df["label"].str.strip().str.lower()

    # Derive yield if not present
    if "yield" not in df.columns:
        np.random.seed(42)
        df["yield"] = df.apply(derive_yield, axis=1)

    le = LabelEncoder()
    df["crop_enc"] = le.fit_transform(df["label"])

    return df, le


def train(csv_path: str = None):
    if csv_path is None:
        csv_path = os.path.join(DATA_DIR, "crop_data.csv")

    print(f"\n{'='*55}")
    print(f"  CropSense ML Training Pipeline")
    print(f"  Dataset: {csv_path}")
    print(f"{'='*55}\n")

    df, le = load_and_prepare(csv_path)
    print(f"  Loaded {len(df)} rows | {df['label'].nunique()} unique crops")
    print(f"  Crops: {sorted(df['label'].unique().tolist())}\n")

    features = ["n", "p", "k", "temperature", "humidity", "ph", "rainfall", "crop_enc"]
    X = df[features]
    y = df["yield"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=df["label"]
    )
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}\n")

    # ── Train models ─────────────────────────────────────────────
    MODELS = {
        "Random Forest": RandomForestRegressor(
            n_estimators=300, max_depth=20, min_samples_leaf=1,
            random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.06, max_depth=6,
            random_state=42
        ),
        "Ridge Regression": Ridge(alpha=10.0),
    }

    results  = {}
    trained  = {}

    for name, model in MODELS.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        mae  = round(mean_absolute_error(y_test, pred), 4)
        rmse = round(float(np.sqrt(mean_squared_error(y_test, pred))), 4)
        r2   = round(r2_score(y_test, pred), 4)
        results[name] = {"mae": mae, "rmse": rmse, "r2": r2}
        trained[name] = model
        print(f"  {name:<22} R²={r2:.4f}  MAE={mae:.4f}  RMSE={rmse:.4f}")

    # ── Feature importances (from RF) ─────────────────────────────
    rf  = trained["Random Forest"]
    fi  = dict(zip(features, [round(float(v), 4) for v in rf.feature_importances_]))
    print(f"\n  Feature importances (RF): {fi}")

    # ── Per-crop stats ────────────────────────────────────────────
    crop_stats = (
        df.groupby("label")["yield"]
        .agg(["mean", "std", "min", "max", "count"])
        .round(3)
        .to_dict("index")
    )

    # ── Save everything ───────────────────────────────────────────
    joblib.dump(trained["Random Forest"],    os.path.join(MODELS_DIR, "rf_model.pkl"))
    joblib.dump(trained["Gradient Boosting"],os.path.join(MODELS_DIR, "gb_model.pkl"))
    joblib.dump(trained["Ridge Regression"], os.path.join(MODELS_DIR, "lr_model.pkl"))
    joblib.dump(le,                           os.path.join(MODELS_DIR, "label_encoder.pkl"))

    meta = {
        "metrics":            results,
        "feature_importance": fi,
        "features":           features,
        "crop_classes":       le.classes_.tolist(),
        "crop_stats":         crop_stats,
        "dataset_size":       len(df),
        "train_size":         len(X_train),
        "test_size":          len(X_test),
        "n_crops":            int(df["label"].nunique()),
    }
    with open(os.path.join(MODELS_DIR, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n  ✅ Models saved to {MODELS_DIR}")
    print(f"  ✅ Metadata saved to metadata.json")
    print(f"{'='*55}\n")
    return meta


if __name__ == "__main__":
    import sys
    csv = sys.argv[1] if len(sys.argv) > 1 else None
    train(csv)
