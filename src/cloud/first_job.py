"""Day 2: prothom cloud job. Laptop-e ar Azure-e ek-i code chole."""
import argparse
import os
import platform
import socket

import matplotlib
import sklearn
from sklearn.datasets import make_classification
from sklearn.metrics import (
    average_precision_score, precision_recall_curve, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")  # cloud machine-e kono screen nei
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--threshold", type=float, default=0.5)
parser.add_argument("--model", choices=["logistic", "xgboost"], default="logistic")
args = parser.parse_args()

print("=== 1. Kothay cholche ===")
print("Machine :", socket.gethostname())
print("OS      :", platform.platform())
print("CPU     :", os.cpu_count())
print("Python  :", platform.python_version(), "| scikit-learn", sklearn.__version__)

print("\n=== 2. Data ===")
# 20,000 nokol claim, pray 3% fraud (Day 1-er motoi)
X, y = make_classification(
    n_samples=20_000, n_features=20, n_informative=6,
    weights=[0.97], flip_y=0.005, class_sep=0.8, random_state=42,
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(f"Claim {len(y):,} | fraud {y.mean():.1%}")

print("\n=== 3. Train ===")
if args.model == "xgboost":
    from xgboost import XGBClassifier
    model = XGBClassifier(n_estimators=200, max_depth=4, random_state=42)
else:
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

score = model.predict_proba(X_test)[:, 1]
pred = (score >= args.threshold).astype(int)
metrics = {
    "recall": recall_score(y_test, pred),
    "precision": precision_score(y_test, pred, zero_division=0),
    "pr_auc": average_precision_score(y_test, score),
    "claims_flagged": int(pred.sum()),
}
print(f"model = {args.model} | threshold = {args.threshold}")
for name, value in metrics.items():
    print(f"  {name:<15} {value:.3f}")

print("\n=== 4. Result rakha ===")
# outputs/ folder-e ja rakhbe, Azure ML seta nijei job-er sathe joma rakhe
os.makedirs("outputs", exist_ok=True)
precision, recall, _ = precision_recall_curve(y_test, score)
plt.figure(figsize=(6, 4))
plt.plot(recall, precision)
plt.scatter([metrics["recall"]], [metrics["precision"]], color="crimson", zorder=3,
            label=f"threshold {args.threshold}")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title(f"{args.model}: PR-AUC {metrics['pr_auc']:.3f}")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/pr_curve.png", dpi=120)

# Azure-e AZUREML_RUN_ID thake; tokhon metric job-er Metrics tab-e jay
if os.getenv("AZUREML_RUN_ID"):
    import mlflow
    mlflow.log_metrics(metrics)
    print("Metrics tab-e pathano holo")
else:
    print("Laptop-e cholche, tai shudhu outputs/ folder-e rakhlam")
print("Shesh.")
