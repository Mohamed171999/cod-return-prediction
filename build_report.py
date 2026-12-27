"""Train on the old months, choose on the next two, test on the last two, and write the numbers for docs/index.html.

python build_report.py
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from model import CHOOSE, COSTS, FEATURES, HERE, RULES, TEST, TRAIN, between, call_from, features, load, models, saving
from study import study

CALL_COSTS = (1, 2, 3, 4, 5)


def with_range(values, months):
    """Riyals each month, with the 95% range."""
    total, error = values.sum() / months, 1.96 * values.std(ddof=1) * len(values) ** 0.5 / months
    return {"value": total, "low": total - error, "high": total + error}


def best_rule(table, costs):
    return max(RULES, key=lambda name: saving(table["returned"], RULES[name](table), costs).sum())


def leaked_auc(orders, table):
    """The usual mistake: a return rate for each customer that includes the order we want to predict."""
    returned = orders["result"].eq("Returned")
    rate = returned.groupby(orders["customer_id"]).mean()
    leak = orders.set_index("order_id")["customer_id"].map(rate)
    return roc_auc_score(table["returned"], table["order_id"].map(leak))


def effects(model, table):
    """The chance for an ordinary order, and what one changed fact does to it."""
    ordinary = {"city": "Riyadh", "source": "Meta", "address_missing": 0, "no_history": 0,
                "past_delivered": 1, "past_returned": 0, "order_value": table["order_value"].median()}
    changed = {"Ordinary order": {}, "Incomplete address": {"address_missing": 1},
               "Returned the only earlier order": {"past_delivered": 0, "past_returned": 1},
               "No earlier result": {"no_history": 1, "past_delivered": 0}, "Sent to Abha": {"city": "Abha"},
               "Came from TikTok": {"source": "TikTok"}, "Costs twice as much": {"order_value": 2 * ordinary["order_value"]},
               "Came from a CRM message": {"source": "CRM"}}
    rows = pd.DataFrame([ordinary | change for change in changed.values()])
    return [{"name": name, "chance": chance} for name, chance in zip(changed, model.predict_proba(rows[FEATURES])[:, 1])]


def make_report():
    orders = load()
    table = features(orders)
    train, choose, test = (between(table, period) for period in (TRAIN, CHOOSE, TEST))
    months = 2

    # The two middle months pick the model and the rule. The last two are used once, for the result.
    trained = {name: model.fit(train[FEATURES], train["returned"]) for name, model in models().items()}
    tried = [{"name": name, "auc": roc_auc_score(choose["returned"], model.predict_proba(choose[FEATURES])[:, 1]),
              "saving": saving(choose["returned"], model.predict_proba(choose[FEATURES])[:, 1] > call_from()).sum() / months}
             for name, model in trained.items()]
    # Trees must be clearly better (2%) to be worth a model that is harder to explain.
    simple, complex_ = tried
    chosen = complex_["name"] if complex_["saving"] > 1.02 * simple["saving"] else simple["name"]
    score = trained[chosen].predict_proba(test[FEATURES])[:, 1].round(4)
    returned = test["returned"].to_numpy()

    def ways(costs):
        rule = best_rule(choose, costs)
        return {"Call everyone": np.ones(len(test), bool), f"Simple rule: {rule[0].lower() + rule[1:]}": RULES[rule](test).to_numpy(),
                "Model": score > call_from(costs)}

    called = ways(COSTS)
    money = {name: saving(returned, who) for name, who in called.items()}
    everyone, rule, model = money.values()
    by_cost = []
    for cost in CALL_COSTS:
        costs = COSTS | {"call": cost}
        by_cost.append({"cost": cost, "from": call_from(costs)} | {key: float(saving(returned, who, costs).sum() / months)
                       for key, who in zip(("everyone", "rule", "model"), ways(costs).values())})

    groups = pd.DataFrame({"score": score, "returned": returned})
    groups = groups.groupby(pd.qcut(groups["score"].rank(method="first"), 10, labels=False)).mean()
    picked, rate = called["Model"], returned[called["Model"]].mean()
    drop = rate * COSTS["stopped"]
    return {
        "costs": COSTS, "call_from": call_from(), "chosen": chosen, "tried": tried,
        "periods": {"train": TRAIN, "choose": CHOOSE, "test": TEST},
        "orders": {"train": len(train), "choose": len(choose), "test": len(test)}, "months": months,
        "return_rate": returned.mean(), "auc": roc_auc_score(returned, score), "leaked_auc": leaked_auc(orders, test),
        "ways": [{"name": name, "calls": who.sum() / months, "caught": returned[who].sum() / returned.sum(),
                  "rate": returned[who].mean()} | with_range(money[name], months) for name, who in called.items()],
        "model_against_everyone": with_range(model - everyone, months),
        "model_against_rule": with_range(model - rule, months),
        "by_cost": by_cost,
        # Below this share of stopped returns, the model's calls cost more than they save.
        "stopped_limit": COSTS["call"] / (rate * COSTS["saved"]),
        "study": study(table),
        "groups": groups.round(4).to_dict("records"),
        "effects": effects(trained[chosen], train),
        # Orders in each half of a test that calls one half of the risky orders: 80% chance of a clear answer.
        "test_half": 7.85 * (rate * (1 - rate) + (rate - drop) * (1 - rate + drop)) / drop ** 2,
        "risky_each_day": picked.sum() / (pd.Timestamp(TEST[1]) - pd.Timestamp(TEST[0])).days,
        # Every test order for the calculator: chance x 10,000, returned or not, in the simple rule or not.
        "scores": [[int(round(s * 10000)), int(r), int(u)] for s, r, u in zip(score, returned, list(called.values())[1])],
    }


if __name__ == "__main__":
    report = make_report()
    text = json.dumps(report, default=float, separators=(",", ":"))
    (HERE / "docs" / "data.js").write_text(f"const REPORT = {text};\n", encoding="utf-8", newline="\n")
    print(json.dumps({key: value for key, value in report.items() if key != "scores"}, default=lambda x: round(float(x), 3), indent=1))
