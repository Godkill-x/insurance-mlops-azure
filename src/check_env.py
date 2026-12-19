"""S01: environment thik ache kina, ar fraud data-y accuracy keno thokay."""
import platform
import sys
import sysconfig

import lightgbm
import pandas as pd
import pyarrow
import sklearn
import xgboost
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, recall_score
from sklearn.model_selection import train_test_split

print(f"Python {platform.python_version()} ({sysconfig.get_platform()})")
print(f"Path   {sys.executable}")
for lib in (pd, pyarrow, sklearn, xgboost, lightgbm):
    print(f"  {lib.__name__:<10} {lib.__version__}")

# 20,000 nokol claim, pray 3% fraud
X, y = make_classification(
    n_samples=20_000, n_features=20, n_informative=6,
    weights=[0.97], flip_y=0.005, class_sep=0.8, random_state=42,
)
# stratify=y: train ar test dutotei fraud-er onupat ek
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(f"\nClaim {len(y):,} | fraud {y.mean():.1%}")

models = {
    "Boka model": DummyClassifier(strategy="most_frequent"),  # sobaike "genuine" bole
    "Logistic": LogisticRegression(max_iter=1000),
    "XGBoost": xgboost.XGBClassifier(n_estimators=200, max_depth=4, random_state=42),
    "LightGBM": lightgbm.LGBMClassifier(n_estimators=200, random_state=42, verbose=-1),
}
rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)                # 0 / 1 (threshold 0.5)
    score = model.predict_proba(X_test)[:, 1]   # fraud howar shombhabona
    rows.append({
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "pr_auc": average_precision_score(y_test, score),
    })
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("\nSob thik ache.")
