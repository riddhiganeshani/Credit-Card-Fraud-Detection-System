"""
train_model.py
Loads transactions.csv → preprocesses → SMOTE → trains RF + XGBoost →
evaluates → saves models + metrics JSON + all charts to outputs/ & images/
"""

import json, warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_recall_curve, roc_auc_score, roc_curve, average_precision_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

BASE  = Path(__file__).parent.parent
DATA  = BASE / "data"  / "transactions.csv"
MODELS= BASE / "models"
OUT   = BASE / "outputs"
IMGS  = BASE / "images"
for d in (MODELS, OUT, IMGS): d.mkdir(exist_ok=True)

# ── palette ─────────────────────────────────────────────────────────────────
CLR = {"bg":"#0f1117","card":"#1a1f2e","accent":"#00d4ff",
       "fraud":"#ff4757","legit":"#2ed573","warn":"#ffa502"}
plt.rcParams.update({
    "figure.facecolor": "#ffffff", "axes.facecolor": "#f8f9fa",
    "axes.edgecolor": "#cccccc",   "axes.labelcolor": "#222222",
    "xtick.color": "#333333",      "ytick.color": "#333333",
    "text.color": "#111111",       "grid.color": "#e0e0e0",
    "font.family": "monospace",
})

# ── helpers ──────────────────────────────────────────────────────────────────
def savefig(name):
    p = IMGS / name
    plt.savefig(p, dpi=130, bbox_inches="tight", facecolor=CLR["bg"])
    plt.close()
    print(f"  → saved {p.name}")

# ═══════════════════════════════════════════════════════════════════════════
# 1. LOAD & PREPROCESS
# ═══════════════════════════════════════════════════════════════════════════
def load_and_preprocess():
    print("\n[1] Loading data …")
    df = pd.read_csv(DATA, parse_dates=["timestamp"])

    # feature columns
    feat_cols = ["amount","hour","day_of_week","v1","v2","v3","v4","v5",
                 "distance_from_home","distance_from_last","ratio_to_median",
                 "is_foreign","is_online"]

    X = df[feat_cols].copy()
    y = df["Class"]

    # scale continuous cols
    scale_cols = ["amount","distance_from_home","distance_from_last","ratio_to_median"]
    scaler = StandardScaler()
    X[scale_cols] = scaler.fit_transform(X[scale_cols])

    joblib.dump(scaler,    MODELS / "scaler.pkl")
    joblib.dump(feat_cols, MODELS / "feature_cols.pkl")
    print(f"  Rows: {len(df)}, Fraud: {y.sum()} ({y.mean()*100:.1f}%)")
    return df, X, y, feat_cols

# ═══════════════════════════════════════════════════════════════════════════
# 2. EDA CHARTS
# ═══════════════════════════════════════════════════════════════════════════
def eda_charts(df):
    print("\n[2] Generating EDA charts …")

    # class distribution
    fig, ax = plt.subplots(figsize=(6,4))
    counts = df["Class"].value_counts()
    bars = ax.bar(["Legitimate","Fraud"], counts.values,
                  color=[CLR["legit"], CLR["fraud"]], width=0.5, edgecolor="#000")
    for b in bars:
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+50,
                f"{b.get_height():,}", ha="center", fontsize=11, color="#fff")
    ax.set_title("Class Distribution", fontsize=14, color=CLR["accent"], pad=12)
    ax.set_ylabel("Count"); ax.grid(axis="y", alpha=.4)
    savefig("class_distribution.png")

    # amount distribution
    fig, axes = plt.subplots(1, 2, figsize=(12,4))
    for ax, cls, lbl, col in zip(axes, [0,1],
                                  ["Legitimate","Fraud"],
                                  [CLR["legit"], CLR["fraud"]]):
        d = df[df["Class"]==cls]["amount"]
        ax.hist(d, bins=40, color=col, alpha=.8, edgecolor="#000")
        ax.set_title(f"{lbl} – Amount Distribution", color=CLR["accent"])
        ax.set_xlabel("Amount (₹)"); ax.set_ylabel("Frequency")
    plt.suptitle("Transaction Amount by Class", y=1.02, color="#fff", fontsize=13)
    plt.tight_layout(); savefig("amount_distribution.png")

    # hourly fraud heatmap
    pivot = df.groupby(["hour","Class"]).size().unstack(fill_value=0)
    pivot.columns = ["Legitimate","Fraud"]
    fig, ax = plt.subplots(figsize=(14,4))
    ax.bar(pivot.index, pivot["Legitimate"], label="Legitimate", color=CLR["legit"], alpha=.7)
    ax.bar(pivot.index, pivot["Fraud"],      label="Fraud",      color=CLR["fraud"], alpha=.9)
    ax.set_title("Transactions by Hour of Day", color=CLR["accent"], fontsize=13)
    ax.set_xlabel("Hour"); ax.set_ylabel("Count")
    ax.legend(); ax.grid(axis="y", alpha=.3)
    savefig("hourly_fraud_pattern.png")

    # correlation heatmap
    num_cols = ["amount","v1","v2","v3","v4","v5",
                "distance_from_home","distance_from_last","ratio_to_median","Class"]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(9,7))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0,
                annot=True, fmt=".2f", linewidths=.5,
                annot_kws={"size":8}, ax=ax,
                cbar_kws={"shrink":.8})
    ax.set_title("Feature Correlation Matrix", color=CLR["accent"], fontsize=13)
    plt.tight_layout(); savefig("correlation_heatmap.png")

# ═══════════════════════════════════════════════════════════════════════════
# 3. TRAIN
# ═══════════════════════════════════════════════════════════════════════════
def train(X, y):
    print("\n[3] Training models …")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=.2, random_state=42, stratify=y)

    # SMOTE on training set only
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_tr, y_tr)
    print(f"  After SMOTE → {y_res.value_counts().to_dict()}")

    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
        "random_forest":       RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),
        "xgboost":             XGBClassifier(n_estimators=150, use_label_encoder=False,
                                             eval_metric="logloss", random_state=42),
    }

    results = {}
    for name, clf in models.items():
        clf.fit(X_res, y_res)
        joblib.dump(clf, MODELS / f"{name}.pkl")
        y_pred  = clf.predict(X_te)
        y_prob  = clf.predict_proba(X_te)[:,1]
        roc     = roc_auc_score(y_te, y_prob)
        ap      = average_precision_score(y_te, y_prob)
        report  = classification_report(y_te, y_pred, output_dict=True)
        results[name] = {"roc_auc":roc, "avg_precision":ap, "report":report,
                         "y_te":y_te.tolist(), "y_pred":y_pred.tolist(),
                         "y_prob":y_prob.tolist()}
        print(f"  [{name}] ROC-AUC={roc:.4f}  AP={ap:.4f}")

    # save best model alias
    best = max(results, key=lambda k: results[k]["roc_auc"])
    joblib.dump(joblib.load(MODELS/f"{best}.pkl"), MODELS/"best_model.pkl")
    print(f"\n  ★ Best model: {best}")

    # save metrics
    metrics = {k: {m: v for m,v in r.items() if m not in ("y_te","y_pred","y_prob")}
               for k,r in results.items()}
    metrics["best_model"] = best
    (OUT/"metrics.json").write_text(json.dumps(metrics, indent=2))

    return results, best, X_te, y_te

# ═══════════════════════════════════════════════════════════════════════════
# 4. EVALUATION CHARTS
# ═══════════════════════════════════════════════════════════════════════════
def eval_charts(results, best, X_te, y_te):
    print("\n[4] Generating evaluation charts …")

    # confusion matrix for best model
    r = results[best]
    cm = confusion_matrix(r["y_te"], r["y_pred"])
    fig, ax = plt.subplots(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Legit","Fraud"], yticklabels=["Legit","Fraud"],
                linewidths=2, ax=ax, cbar=False,
                annot_kws={"size":16, "weight":"bold"})
    ax.set_title(f"Confusion Matrix – {best.replace('_',' ').title()}",
                 color=CLR["accent"], fontsize=13)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    savefig("confusion_matrix.png")

    # ROC curves
    fig, ax = plt.subplots(figsize=(7,6))
    colors = [CLR["accent"], CLR["warn"], CLR["fraud"]]
    for (name, r), col in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(r["y_te"], r["y_prob"])
        ax.plot(fpr, tpr, color=col, lw=2,
                label=f"{name.replace('_',' ').title()} (AUC={r['roc_auc']:.3f})")
    ax.plot([0,1],[0,1],"--", color="#555", lw=1)
    ax.set_title("ROC Curves – All Models", color=CLR["accent"], fontsize=13)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=.3); savefig("roc_curves.png")

    # Precision-Recall curves
    fig, ax = plt.subplots(figsize=(7,6))
    for (name, r), col in zip(results.items(), colors):
        prec, rec, _ = precision_recall_curve(r["y_te"], r["y_prob"])
        ax.plot(rec, prec, color=col, lw=2,
                label=f"{name.replace('_',' ').title()} (AP={r['avg_precision']:.3f})")
    ax.set_title("Precision-Recall Curves", color=CLR["accent"], fontsize=13)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.legend(fontsize=9); ax.grid(alpha=.3)
    savefig("precision_recall_curves.png")

    # Feature importance (RF or XGB)
    for mname in ("xgboost", "random_forest"):
        if mname in results:
            clf = joblib.load(MODELS / f"{mname}.pkl")
            fi  = clf.feature_importances_
            feat_cols = joblib.load(MODELS/"feature_cols.pkl")
            idx = np.argsort(fi)[::-1]
            fig, ax = plt.subplots(figsize=(8,5))
            ax.barh([feat_cols[i] for i in idx[::-1]],
                    fi[idx[::-1]], color=CLR["accent"], edgecolor="#000")
            ax.set_title(f"Feature Importances – {mname.replace('_',' ').title()}",
                         color=CLR["accent"], fontsize=13)
            ax.set_xlabel("Importance"); ax.grid(axis="x", alpha=.3)
            savefig("feature_importance.png")
            break

    print("  All charts saved to images/")

# ═══════════════════════════════════════════════════════════════════════════
# 5. SAMPLE PREDICTIONS JSON
# ═══════════════════════════════════════════════════════════════════════════
def save_sample_predictions(results, best):
    r  = results[best]
    df = pd.DataFrame({
        "actual":      r["y_te"][:50],
        "predicted":   r["y_pred"][:50],
        "fraud_prob":  [round(p,4) for p in r["y_prob"][:50]],
        "alert":       ["🚨 FRAUD" if p>.5 else "✅ LEGIT" for p in r["y_prob"][:50]],
    })
    df.to_json(OUT/"sample_predictions.json", orient="records", indent=2)
    print(f"\n[5] Sample predictions → {OUT/'sample_predictions.json'}")

# ═══════════════════════════════════════════════════════════════════════════
def run():
    df, X, y, feat_cols = load_and_preprocess()
    eda_charts(df)
    results, best, X_te, y_te = train(X, y)
    eval_charts(results, best, X_te, y_te)
    save_sample_predictions(results, best)
    print("\n✅  Training complete!\n")

if __name__ == "__main__":
    run()
