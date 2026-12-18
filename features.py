"""Feature preparation shared by train_model.py and app.py.

The rules are the same as in the Week 4 notebook (Section 1), so the app
feeds the model exactly the kind of columns it was trained on.
"""
import numpy as np
import pandas as pd

NUM_COLS = ["age", "day", "pdays", "previous", "balance_log", "campaign_log"]
NOMINAL_COLS = ["job", "marital", "education", "contact", "month"]
BINARY_COLS = ["default", "housing", "loan", "prev_contacted",
               "poutcome_success", "poutcome_other"]


def prepare_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn raw UCI-style columns into the 17 columns the pipeline expects."""
    X = raw.copy()
    # pdays = -1 means "never contacted before": keep that as a flag, use 0 days.
    X["prev_contacted"] = X["pdays"].ne(-1).astype(int)
    X["pdays"] = X["pdays"].replace(-1, 0)
    # Signed log keeps negative balances and compresses extreme ones.
    X["balance_log"] = np.sign(X["balance"]) * np.log1p(X["balance"].abs())
    # UCI 'campaign' includes the call being predicted, so subtract it.
    X["campaign_log"] = np.log1p(X["campaign"] - 1)
    for col in ["default", "housing", "loan"]:
        X[col] = X[col].map({"yes": 1, "no": 0})
    X["poutcome_success"] = X["poutcome"].eq("success").astype(int)
    X["poutcome_other"] = X["poutcome"].eq("other").astype(int)
    return X[NUM_COLS + NOMINAL_COLS + BINARY_COLS]

