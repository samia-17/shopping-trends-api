"""Does anything predict Subscription Status? Cross-validated answer, saved for the API.

Run:  pip install -r requirements-dev.txt && python train.py
"""
import json, warnings
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
df = pd.read_csv(ROOT / "data" / "shopping_trends.csv")
y = (df["Subscription Status"] == "Yes").astype(int)
X = df.drop(columns=["Customer ID", "Subscription Status"])
cat = [c for c in X.columns if X[c].dtype == object or str(X[c].dtype).startswith("str")]
num = [c for c in X.columns if c not in cat]


def pipe(clf, cols):
    ct = ColumnTransformer([("o", OneHotEncoder(handle_unknown="ignore"), [c for c in cols if c in cat]),
                            ("n", StandardScaler(), [c for c in cols if c in num])])
    return Pipeline([("p", ct), ("m", clf)])


cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
allc = list(X.columns)
rows = []
for name, model, cols in [
    ("Always say “No” (baseline)", pipe(DummyClassifier(strategy="most_frequent"), allc), allc),
    ("Logistic Regression, gender only", pipe(LogisticRegression(), ["Gender"]), ["Gender"]),
    ("Logistic Regression, all 16 features", pipe(LogisticRegression(max_iter=2000), allc), allc),
    ("Random Forest, all 16 features", pipe(RandomForestClassifier(300, min_samples_leaf=5, random_state=42), allc), allc),
    ("Logistic Regression, gender + discount ✅", pipe(LogisticRegression(), ["Gender", "Discount Applied"]), ["Gender", "Discount Applied"]),
]:
    r = cross_validate(model, X[cols], y, cv=cv, scoring=["accuracy", "balanced_accuracy", "roc_auc", "f1"], n_jobs=-1)
    row = {"model": name, "accuracy": round(r["test_accuracy"].mean(), 3), "balanced_accuracy": round(r["test_balanced_accuracy"].mean(), 3),
           "roc_auc": round(r["test_roc_auc"].mean(), 3), "f1": round(r["test_f1"].mean(), 3), "inputs": len(cols)}
    print(row)
    rows.append(row)

# the whole "model": subscription rate for each gender x discount group
tab = (df.assign(sub=y).groupby(["Gender", "Discount Applied"])["sub"].agg(["sum", "size"]).reset_index())
table = [{"gender": r.Gender, "discount_applied": r["Discount Applied"] == "Yes", "customers": int(r["size"]),
          "subscribed": int(r["sum"]), "rate": round(float(r["sum"] / r["size"]), 4)} for _, r in tab.iterrows()]
(ROOT / "model" / "metrics.json").write_text(json.dumps({"cv": rows, "rates": table, "n": len(df),
                                                         "subscription_rate": float(y.mean())}, indent=2))
print(table)
