# CropSense — AI Yield Forecasting

> *Accurate yield forecasting is essential for supply chain planning — but complex environmental factors make prediction challenging.* CropSense solves this with trained ensemble ML models.

---

## Project Structure

```
cropsense/
├── app.py               ← Flask web server (routes & API)
├── train.py             ← ML training pipeline
├── requirements.txt     ← Python dependencies
├── data/
│   ├── crop_data.csv    ← Default training dataset (Kaggle format)
│   └── uploads/         ← Uploaded CSVs stored here
├── models/
│   ├── rf_model.pkl     ← Trained Random Forest
│   ├── gb_model.pkl     ← Trained Gradient Boosting
│   ├── lr_model.pkl     ← Trained Ridge Regression
│   ├── label_encoder.pkl
│   └── metadata.json    ← Metrics, feature importances, crop stats
├── templates/
│   └── index.html       ← Main responsive UI
└── static/
    ├── css/style.css
    └── js/app.js
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python train.py
# Or train on your own Kaggle CSV:
python train.py data/crop_data.csv
```

### 3. Run the web app
```bash
python app.py
# Open http://localhost:5000
```

---

## Using Your Own Kaggle Dataset

Download the **Crop Recommendation Dataset** from Kaggle:
https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset

The CSV must have these columns (case-insensitive):
```
N, P, K, temperature, humidity, ph, rainfall, label
```

Drop the CSV into the app (drag & drop) or click **Import CSV** — the model retrains automatically.

---

## Models

| Model              | R²     | MAE (t/ha) | RMSE  |
|--------------------|--------|------------|-------|
| Random Forest      | 0.9966 | 0.340      | 0.497 |
| Gradient Boosting  | 0.9986 | 0.171      | 0.326 |
| Ridge Regression   | 0.6404 | 4.216      | 5.148 |

**Features:** N, P, K, temperature, humidity, ph, rainfall + LabelEncoded crop type (8 features total)  
**Target:** Yield in tonnes/hectare (derived from agronomic baselines)  
**Split:** 80/20 stratified by crop label

---

## Supply Chain Feature

After each prediction, CropSense generates:
- **Advisory** (above average / on track / below average)
- **Procurement signal** (buffer stock, forward contracts, storage alerts)
- **Model consensus check** (RF vs GB vs Ridge agreement)
- **Revenue calculator** (area × yield × market price)

---

## API Endpoints

| Method | Route            | Description                        |
|--------|------------------|------------------------------------|
| GET    | `/`              | Main dashboard                     |
| POST   | `/upload`        | Upload CSV → retrain models        |
| POST   | `/predict`       | Run inference (JSON body)          |
| GET    | `/api/metadata`  | Model metrics & feature importances|
| GET    | `/api/crop-stats`| Per-crop yield statistics          |

### Predict endpoint (POST /predict)
```json
{
  "crop": "wheat",
  "N": 80, "P": 45, "K": 45,
  "temperature": 18,
  "humidity": 60,
  "ph": 6.6,
  "rainfall": 700
}
```

### Response
```json
{
  "rf": 3.142, "gb": 3.089, "lr": 2.891,
  "confidence": 87,
  "pred_std": 0.124,
  "avg_yield": 3.050,
  "gap_pct": 3.0,
  "advisory": "above_average"
}
```

---

## Academic Context

This project demonstrates **supervised learning** applied to the problem of:

> *"Accurate yield forecasting is essential for supply chain planning but complex environmental factors make prediction challenging."*

**Key concepts shown:**
- Feature engineering from heterogeneous environmental inputs
- Ensemble methods (RF, GBM) vs linear baseline (Ridge)
- Confidence estimation via tree variance
- Real-world application: supply chain advisory generation

---

*CropSense — Supervised ML Demo | Academic Use*
