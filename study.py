"""How the facts of the model were chosen. Each step hands its result to the next one.

1. questions    asked before any model: does the return rate differ between these groups? Only a clear yes goes on.
2. add_facts    the facts enter one by one, the strongest first. A fact stays only if the predictions get clearly better.
3. mistakes     what do the returns that the model misses have in common, and do the good orders have it too?

The questions use the training months, and the other two steps the next two months. The test months are never used here.
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import roc_auc_score

from model import CHOOSE, TRAIN, between, call_from, features, load, models, saving

SURE = 0.01  # a difference this unlikely to be chance counts as a yes


def yes_no(column, yes, no):
    return lambda t: np.where(t[column] == 1, yes, no)


# The question, the groups that answer it, and the columns that enter the model if the answer is yes.
QUESTIONS = {
    "Earlier orders": ("Does the customer's past say something about the next order?", ["no_history", "past_delivered", "past_returned"],
                       lambda t: np.select([t["no_history"] == 1, t["past_returned"] > 0], ["no earlier result", "returned before"], "only accepted before")),
    "Address": ("Do orders with an incomplete address come back more?", ["address_missing"], yes_no("address_missing", "incomplete", "complete")),
    "City": ("Is the return rate different between cities?", ["city"], lambda t: t["city"]),
    "Source": ("Is it different between the sources that bring the order?", ["source"], lambda t: t["source"]),
    "Order value": ("Do expensive orders come back more?", ["order_value"],
                    lambda t: np.select([t["order_value"] < 150, t["order_value"] < 300], ["below 150", "150 to 300"], "300 and more")),
    "Night": ("Are orders between midnight and 6 more risky?", ["night"], yes_no("night", "night", "day")),
    "Weekend": ("Are orders on Friday and Saturday more risky?", ["weekend"], yes_no("weekend", "weekend", "other days")),
}


def ask(table):
    answers = []
    for name, (question, columns, groups) in QUESTIONS.items():
        group = pd.Series(groups(table), index=table.index)
        rates = table["returned"].groupby(group).mean().sort_values()
        chance = chi2_contingency(pd.crosstab(group, table["returned"])).pvalue
        answers.append({"name": name, "question": question, "columns": columns, "yes": bool(chance < SURE),
                        "low": rates.index[0], "low_rate": rates.iloc[0], "high": rates.index[-1], "high_rate": rates.iloc[-1]})
    return sorted(answers, key=lambda a: a["low_rate"] - a["high_rate"])


def predict(facts, train, table):
    if not facts:
        return np.full(len(table), train["returned"].mean())
    model = models(facts)["Logistic regression"].fit(train[facts], train["returned"])
    return model.predict_proba(table[facts])[:, 1]


def error(returned, chance):
    """The squared distance between the chance and what happened (0 or 1), for each order."""
    return (np.asarray(returned) - chance) ** 2


def better(returned, old, new):
    """How much the error falls, in % of the old one, with the 95% range."""
    fall, base = error(returned, old) - error(returned, new), error(returned, old).mean()
    noise = 1.96 * fall.std(ddof=1) / len(fall) ** 0.5
    return {"fall": fall.mean() / base, "low": (fall.mean() - noise) / base, "high": (fall.mean() + noise) / base}


def add_facts(answers, train, choose):
    kept, steps, returned = [], [], choose["returned"].to_numpy()
    chance = predict(kept, train, choose)
    for answer in (a for a in answers if a["yes"]):
        new = predict(kept + answer["columns"], train, choose)
        step = {"name": answer["name"]} | better(returned, chance, new)
        step |= {"stays": bool(step["low"] > 0), "auc": roc_auc_score(returned, new), "saving": saving(returned, new > call_from()).sum() / 2}
        steps.append(step)
        if step["stays"]:
            kept, chance = kept + answer["columns"], new
    return kept, steps


def mistakes(kept, train, choose):
    """Among the orders the model does not call: are the returned ones different from the good ones?"""
    quiet = choose[predict(kept, train, choose) <= call_from()]
    missed = quiet["returned"] == 1
    rows = []
    for name, column, value in (("Complete address", "address_missing", 0), ("Has an earlier result", "no_history", 0),
                                ("Never returned before, and has an earlier result", None, None), ("From Riyadh or Jeddah", "city", ("Riyadh", "Jeddah")),
                                ("Below 200 riyals", None, None), ("Ordered at night", "night", 1), ("Ordered on the weekend", "weekend", 1)):
        if name.startswith("Never"):
            has = (quiet["no_history"] == 0) & (quiet["past_returned"] == 0)
        elif name.startswith("Below"):
            has = quiet["order_value"] < 200
        else:
            has = quiet[column].isin(value) if isinstance(value, tuple) else quiet[column] == value
        rows.append({"name": name, "missed": has[missed].mean(), "good": has[~missed].mean(),
                     "different": bool(chi2_contingency(pd.crosstab(has, missed)).pvalue < SURE)})
    return {"orders": len(quiet), "missed": int(missed.sum()), "returned": int(choose["returned"].sum()), "rate": missed.mean(), "facts": rows}


def study(table):
    train, choose = between(table, TRAIN), between(table, CHOOSE)
    answers = ask(train)
    kept, steps = add_facts(answers, train, choose)
    return {"answers": answers, "steps": steps, "kept": kept, "mistakes": mistakes(kept, train, choose)}


if __name__ == "__main__":
    result = study(features(load()))
    print(pd.DataFrame(result["answers"]).drop(columns=["question", "columns"]).round(3).to_string(index=False), "\n")
    print(pd.DataFrame(result["steps"]).round(4).to_string(index=False), "\n\nIn the model:", ", ".join(result["kept"]), "\n")
    print({key: value for key, value in result["mistakes"].items() if key != "facts"})
    print(pd.DataFrame(result["mistakes"]["facts"]).round(3).to_string(index=False))
