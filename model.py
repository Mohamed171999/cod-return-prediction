"""Predict which Cash on Delivery orders will come back, and turn the prediction into a decision: call or not."""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

HERE = Path(__file__).parent
# Assumptions. The cod-impact-analysis project uses the same costs and tests the share of stopped returns.
COSTS = {
    "call": 2.0,      # riyals for each confirmation call
    "stopped": 0.30,  # share of returns that a call stops before shipping
    "saved": 37.0,    # riyals for each stopped return: 20 to ship, 20 to bring back, less 3 to cancel
}
# Split by time, because the model is always used on orders that come after its training.
TRAIN = ("2025-09-01", "2026-05-01")  # June to August 2025 only fill the customer history
CHOOSE = ("2026-05-01", "2026-07-01")
TEST = ("2026-07-01", "2026-09-01")

# The facts that passed the steps in study.py. Night and weekend did not.
TEXT = ["city", "source"]
FLAGS = ["address_missing", "no_history"]
COUNTS = ["past_delivered", "past_returned"]
FEATURES = TEXT + FLAGS + COUNTS + ["order_value"]


def load(file=HERE / "data" / "orders.csv"):
    return pd.read_csv(file, dtype={"customer_id": str})


def features(orders):
    """Run sql/features.sql on the orders."""
    with sqlite3.connect(":memory:") as database:
        orders.to_sql("orders", database, index=False)
        database.execute("CREATE INDEX by_customer ON orders (customer_id, result_time)")
        return pd.read_sql((HERE / "sql" / "features.sql").read_text(encoding="utf-8"), database)


def between(table, period):
    return table[(table["order_time"] >= period[0]) & (table["order_time"] < period[1])]


def models(facts=None):
    """A simple model and a complex one. The simple one gives each fact a fixed weight."""
    facts = FEATURES if facts is None else facts
    numbers = [name for name in facts if name in COUNTS + ["order_value"]]
    columns = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), [name for name in facts if name in TEXT]),
        (FunctionTransformer(np.log1p, feature_names_out="one-to-one"), numbers),
        remainder="passthrough")
    trees = make_column_transformer((OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                                     [name for name in facts if name in TEXT]), remainder="passthrough")
    return {"Logistic regression": make_pipeline(columns, LogisticRegression(max_iter=2000)),
            "Gradient boosting": make_pipeline(trees, HistGradientBoostingClassifier(
                learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100, max_iter=150, random_state=0))}


def call_from(costs=COSTS):
    """Call when the chance of a return is above this: there, the call saves exactly what it costs."""
    return costs["call"] / (costs["stopped"] * costs["saved"])


def saving(returned, called, costs=COSTS):
    """Riyals saved on each order: a call always costs, and it saves only on orders that would come back."""
    return np.asarray(called) * (np.asarray(returned) * costs["stopped"] * costs["saved"] - costs["call"])


# Rules a manager could use without a model.
RULES = {
    "Returned an order before": lambda t: t["past_returned"] > 0,
    "Address is incomplete": lambda t: t["address_missing"] == 1,
    "Returned before, or incomplete address": lambda t: (t["past_returned"] > 0) | (t["address_missing"] == 1),
    "No history, or returned before": lambda t: (t["no_history"] == 1) | (t["past_returned"] > 0),
    "No history, returned before, or incomplete address":
        lambda t: (t["no_history"] == 1) | (t["past_returned"] > 0) | (t["address_missing"] == 1),
    "Order above 300 riyals": lambda t: t["order_value"] > 300,
}
