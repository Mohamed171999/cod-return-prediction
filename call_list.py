"""Make the list of new orders to call before shipping, the riskiest first.

python call_list.py [new_orders.csv]        writes call_list.csv
"""

import sys

import numpy as np
import pandas as pd

from model import FEATURES, HERE, TRAIN, call_from, features, load, models

# A delivery is known in 2 to 5 days and a return in 6 to 14. Among the orders of last week, the finished ones are
# nearly all deliveries, so learning from them would make returns look rare.
WAIT_DAYS = 14
# Columns that say one thing together get one reason.
REASONS = {"address": ["address_missing"], "value": ["order_value"], "history": ["no_history", "past_delivered", "past_returned"]}


def words(reason, row):
    if reason == "history":
        return "no earlier result" if row["no_history"] else "returned before" if row["past_returned"] else "few accepted orders"
    return {"address": "incomplete address", "value": "high order value"}.get(reason) or row[reason]


def reasons(model, rows):
    """The two facts that raise the chance of each order most, against the average order."""
    columns, regression = model[0], model[-1]
    values = columns.transform(rows[FEATURES])
    values = pd.DataFrame(values.toarray() if hasattr(values, "toarray") else values, index=rows.index,
                          columns=[name.split("__")[1] for name in columns.get_feature_names_out()])
    push = (values - model.average) * regression.coef_[0]
    parts = REASONS | {text: [name for name in push if name.startswith(f"{text}_")] for text in ("city", "source")}
    push = pd.DataFrame({reason: push[names].sum(axis=1) for reason, names in parts.items()})
    return push.apply(lambda row: ", ".join(words(reason, rows.loc[row.name]) for reason in row[row > 0.05].nlargest(2).index), axis=1)


def make_list(orders, new):
    table = features(pd.concat([orders, new], ignore_index=True))
    today = pd.Timestamp(new["order_time"].min())
    age = today - pd.to_datetime(table["order_time"])
    past = table[(table["order_time"] >= TRAIN[0]) & (age >= pd.Timedelta(days=WAIT_DAYS))]
    past = past.dropna(subset=["returned"])  # an old order can still be without a result
    model = models()["Logistic regression"].fit(past[FEATURES], past["returned"].astype(int))
    average = model[0].transform(past[FEATURES])
    model.average = np.asarray(average.mean(axis=0)).ravel()

    rows = table[table["order_id"].isin(new["order_id"])].copy()
    rows["chance"] = model.predict_proba(rows[FEATURES])[:, 1]
    rows["why"] = reasons(model, rows)
    rows = rows[rows["chance"] > call_from()].sort_values("chance", ascending=False)
    return rows[["order_id", "city", "order_value", "chance", "why"]].round({"chance": 2})


if __name__ == "__main__":
    new_orders = load(sys.argv[1] if len(sys.argv) > 1 else HERE / "data" / "new_orders.csv")
    calls = make_list(load(), new_orders)
    calls.to_csv(HERE / "call_list.csv", index=False, lineterminator="\n")
    print(f"Call {len(calls)} of {len(new_orders)} new orders. The list is in call_list.csv\n")
    print(calls.head(8).to_string(index=False))
