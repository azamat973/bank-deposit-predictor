"""Train the project's final model once and save it to model.joblib.

Run only if you need to rebuild the file:  python train_model.py
Needs the original UCI bank-full.csv in this folder. The app never runs this.
"""
import sys

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import BINARY_COLS, NOMINAL_COLS, NUM_COLS, prepare_features

SEED = 42
path = sys.argv[1] if len(sys.argv) > 1 else "bank-full.csv"

df = pd.read_csv(path, sep=";")
assert df.shape == (45211, 17), "Expected the original bank-full.csv (45211 x 17)."
df = df.drop(columns="duration")        # known only after the call: leakage
df = df.loc[df["job"].ne("unknown")]    # 288 rows removed, as in the notebook

X = prepare_features(df)
y = df["y"].map({"yes": 1, "no": 0})
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y)

model = Pipeline([
    ("preprocess", ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore",
                              sparse_output=False), NOMINAL_COLS),
        ("binary", "passthrough", BINARY_COLS),
    ])),
    ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
])
model.fit(X_train, y_train)

pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:, 1]
metrics = {
    "accuracy": accuracy_score(y_test, pred),
    "precision": precision_score(y_test, pred),
    "recall": recall_score(y_test, pred),
    "f1": f1_score(y_test, pred),
    "roc_auc": roc_auc_score(y_test, prob),
}
print("scikit-learn", sklearn.__version__)
print({k: round(v, 4) for k, v in metrics.items()})
print("TN, FP, FN, TP =", confusion_matrix(y_test, pred).ravel().tolist())

# The saved model must be the one reported in the notebook, report and slides.
reported = {"accuracy": 0.8936, "precision": 0.6589, "recall": 0.1874,
            "f1": 0.2919, "roc_auc": 0.7698}
for name, value in reported.items():
    assert round(metrics[name], 4) == value, f"{name} differs from the notebook"

joblib.dump(model, "model.joblib")
print("Metrics match the notebook. Saved model.joblib")

