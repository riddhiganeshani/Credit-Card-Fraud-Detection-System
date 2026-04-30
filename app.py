"""
app.py  –  Flask web dashboard for Credit Card Fraud Detection
Run:  python app.py
Open: http://127.0.0.1:5000
"""

import json, random, os
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE    = Path(__file__).parent
MODELS  = BASE / "models"
OUTPUTS = BASE / "outputs"
IMAGES  = BASE / "images"
DATA    = BASE / "data" / "transactions.csv"

app = Flask(__name__, template_folder=str(BASE/"templates"),
            static_folder=str(BASE/"static"))

# ── lazy-load artifacts ────────────────────────────────────────────────────
_model = _scaler = _feat_cols = None

def get_artifacts():
    global _model, _scaler, _feat_cols
    if _model is None:
        _model     = joblib.load(MODELS / "best_model.pkl")
        _scaler    = joblib.load(MODELS / "scaler.pkl")
        _feat_cols = joblib.load(MODELS / "feature_cols.pkl")
    return _model, _scaler, _feat_cols

# ═══════════════════════════════════════════════════════════════════════════
# ROUTES
# ═══════════════════════════════════════════════════════════════════════════
@app.route("/")
def index():
    return render_template("index.html")

# ── metrics ─────────────────────────────────────────────────────────────────
@app.route("/api/metrics")
def api_metrics():
    path = OUTPUTS / "metrics.json"
    if not path.exists():
        return jsonify({"error": "Model not trained yet. Run: python main.py"}), 503
    return jsonify(json.loads(path.read_text()))

# ── dataset stats ───────────────────────────────────────────────────────────
@app.route("/api/stats")
def api_stats():
    if not DATA.exists():
        return jsonify({"error": "Dataset not found. Run: python main.py"}), 503
    df = pd.read_csv(DATA)
    fraud = int(df["Class"].sum())
    total = len(df)
    return jsonify({
        "total":      total,
        "fraud":      fraud,
        "legit":      total - fraud,
        "fraud_pct":  round(fraud/total*100, 2),
        "avg_amount": round(float(df["amount"].mean()), 2),
        "max_amount": round(float(df["amount"].max()), 2),
        "fraud_avg_amount": round(float(df[df["Class"]==1]["amount"].mean()), 2),
    })

# ── transactions list ────────────────────────────────────────────────────────
@app.route("/api/transactions")
def api_transactions():
    if not DATA.exists():
        return jsonify([])
    df = pd.read_csv(DATA).head(200)
    df["Class_label"] = df["Class"].map({0:"Legit", 1:"FRAUD"})
    df["amount"] = df["amount"].round(2)
    return jsonify(df[["transaction_id","timestamp","amount",
                        "is_online","is_foreign","Class_label"]].to_dict(orient="records"))

# ── sample predictions ────────────────────────────────────────────────────────
@app.route("/api/predictions")
def api_predictions():
    path = OUTPUTS / "sample_predictions.json"
    if not path.exists():
        return jsonify([])
    return jsonify(json.loads(path.read_text()))

# ── live predict (single transaction) ─────────────────────────────────────
@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        model, scaler, feat_cols = get_artifacts()
    except Exception as e:
        return jsonify({"error": f"Model not ready: {e}"}), 503

    data = request.json or {}
    scale_cols = ["amount","distance_from_home","distance_from_last","ratio_to_median"]

    row = {
        "amount":               float(data.get("amount", 100)),
        "hour":                 int(data.get("hour", 12)),
        "day_of_week":          int(data.get("day_of_week", 1)),
        "v1": float(data.get("v1", 0)),
        "v2": float(data.get("v2", 0)),
        "v3": float(data.get("v3", 0)),
        "v4": float(data.get("v4", 0)),
        "v5": float(data.get("v5", 0)),
        "distance_from_home":   float(data.get("distance_from_home", 5)),
        "distance_from_last":   float(data.get("distance_from_last", 2)),
        "ratio_to_median":      float(data.get("ratio_to_median", 1)),
        "is_foreign":           int(data.get("is_foreign", 0)),
        "is_online":            int(data.get("is_online", 0)),
    }

    X = pd.DataFrame([row])
    X[scale_cols] = scaler.transform(X[scale_cols])
    prob  = float(model.predict_proba(X)[0][1])
    pred  = int(prob >= 0.5)

    return jsonify({
        "fraud_probability": round(prob, 4),
        "prediction":        pred,
        "label":             "FRAUD 🚨" if pred else "LEGITIMATE ✅",
        "risk_level":        "HIGH" if prob>.7 else ("MEDIUM" if prob>.4 else "LOW"),
        "timestamp":         datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })

# ── simulate stream (last 20 random txns) ─────────────────────────────────
@app.route("/api/simulate")
def api_simulate():
    """Return 20 freshly scored random transactions for the live feed."""
    try:
        model, scaler, feat_cols = get_artifacts()
    except Exception:
        return jsonify([])

    scale_cols = ["amount","distance_from_home","distance_from_last","ratio_to_median"]
    rng = np.random.default_rng()

    rows = []
    for _ in range(20):
        is_fraud = rng.random() < 0.15      # 15 % chance for demo excitement
        row = {
            "amount":             float(rng.lognormal(4.5 if is_fraud else 3.5, 1.2)),
            "hour":               int(rng.choice([0,1,2,3] if is_fraud else range(8,22))),
            "day_of_week":        int(rng.integers(0,7)),
            "v1": float(rng.normal(-3 if is_fraud else 0, 1.5)),
            "v2": float(rng.normal( 3 if is_fraud else 0, 1.5)),
            "v3": float(rng.normal(-2 if is_fraud else 0, 1.5)),
            "v4": float(rng.normal( 2 if is_fraud else 0, 1.5)),
            "v5": float(rng.normal(-1 if is_fraud else 0, 2)),
            "distance_from_home":  float(rng.exponential(80 if is_fraud else 10)),
            "distance_from_last":  float(rng.exponential(40 if is_fraud else 5)),
            "ratio_to_median":     float(rng.uniform(3,10) if is_fraud else rng.uniform(.5,2)),
            "is_foreign":          int(rng.choice([0,1], p=[.3,.7] if is_fraud else [.95,.05])),
            "is_online":           int(rng.choice([0,1], p=[.3,.7] if is_fraud else [.6,.4])),
        }
        X = pd.DataFrame([row])
        X[scale_cols] = scaler.transform(X[scale_cols])
        prob = float(model.predict_proba(X)[0][1])
        pred = int(prob >= 0.5)
        rows.append({
            "id":          f"TXN{rng.integers(10000,99999)}",
            "amount":      round(row["amount"], 2),
            "hour":        row["hour"],
            "is_foreign":  bool(row["is_foreign"]),
            "is_online":   bool(row["is_online"]),
            "fraud_prob":  round(prob, 4),
            "label":       "FRAUD" if pred else "LEGIT",
            "timestamp":   datetime.now().strftime("%H:%M:%S"),
        })
    return jsonify(rows)

# ── image list (for gallery) ──────────────────────────────────────────────
@app.route("/api/images")
def api_images():
    if not IMAGES.exists():
        return jsonify([])
    imgs = [f.name for f in sorted(IMAGES.glob("*.png"))]
    return jsonify(imgs)

if __name__ == "__main__":
    print("\n🚀  Starting Fraud Detection Dashboard …")
    print("   Open → http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)
