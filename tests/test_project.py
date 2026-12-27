"""The history, the money and the published report, checked without the code that made them."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).parent.parent
sys.path.insert(0, str(HERE))
from build_report import make_report  # noqa: E402
from call_list import make_list  # noqa: E402
from make_data import make_orders  # noqa: E402
from model import CHOOSE, FEATURES, TEST, TRAIN, between, call_from, features, load, models, saving  # noqa: E402
from study import better, study  # noqa: E402


@pytest.fixture(scope="module")
def orders():
    return load()


@pytest.fixture(scope="module")
def table(orders):
    return features(orders)


def order(number, time, result, result_time, customer="C1"):
    return {"order_id": number, "customer_id": customer, "order_time": time, "city": "Riyadh", "source": "Meta",
            "order_value": 100.0, "address_complete": 1, "result": result, "result_time": result_time}


def test_history_uses_only_known_results():
    rows = features(pd.DataFrame([
        order("A", "2026-01-01 10:00:00", "Returned", "2026-01-10 10:00:00"),
        order("B", "2026-01-05 10:00:00", "Delivered", "2026-01-08 10:00:00"),  # A is still on its way
        order("C", "2026-01-09 10:00:00", "Delivered", "2026-01-12 10:00:00"),  # only B is known
        order("D", "2026-02-01 10:00:00", None, None),                          # all three are known
        order("E", "2026-02-01 10:00:00", "Delivered", "2026-02-03 10:00:00", "C2"),
    ])).set_index("order_id")
    assert rows[["no_history", "past_delivered", "past_returned"]].T.to_dict("list") == {
        "A": [1, 0, 0], "B": [1, 0, 0], "C": [0, 1, 0], "D": [0, 2, 1], "E": [1, 0, 0]}


def test_history_matches_a_second_calculation(orders, table):
    by_customer = dict(list(orders.groupby("customer_id")))
    known = table.set_index("order_id")
    for row in orders.sample(300, random_state=1).itertuples():
        theirs = by_customer[row.customer_id]
        past = theirs[theirs["result_time"] < row.order_time]["result"].value_counts()
        assert known.at[row.order_id, "past_delivered"] == past.get("Delivered", 0)
        assert known.at[row.order_id, "past_returned"] == past.get("Returned", 0)


def test_money_by_hand():
    # Ten calls cost 20 riyals. Two of the orders would come back, and a call stops 30% of returns: 2 x 0.3 x 37 = 22.2.
    assert saving([1, 1] + [0] * 8, [True] * 10).sum() == pytest.approx(2.2)
    assert saving([1, 0], [False, False]).sum() == 0
    # At the limit a call saves exactly its cost: 18.02% x 0.3 x 37 = 2.
    assert call_from() * 0.3 * 37 == pytest.approx(2)


def test_better_by_hand():
    # Errors were 0.25 each and are now 0.01: the error falls by 96%, and all orders agree, so the range is one point.
    assert better([1, 0], np.array([0.5, 0.5]), np.array([0.9, 0.1])) == pytest.approx({"fall": 0.96, "low": 0.96, "high": 0.96})


def test_facts_come_from_the_study(table):
    # The study gets no test months here, and its answer is the list that the model uses.
    result = study(table[table["order_time"] < CHOOSE[1]])
    assert sorted(result["kept"]) == sorted(FEATURES)
    assert {step["name"] for step in result["steps"]} == {a["name"] for a in result["answers"] if a["yes"]}


def test_model_finds_the_true_risk(table):
    """The generator knows the true chance of each order. The model saw only the results."""
    everything, chance = make_orders()
    model = models()["Logistic regression"]
    train, test = between(table, TRAIN), between(table, TEST)
    score = model.fit(train[FEATURES], train["returned"]).predict_proba(test[FEATURES])[:, 1]
    true = test["order_id"].map(dict(zip(everything["order_id"], chance)))
    groups = pd.DataFrame({"score": score, "true": true.to_numpy()}).groupby(pd.qcut(score, 10, labels=False)).mean()
    assert (groups["score"] - groups["true"]).abs().max() < 0.025


def test_published_report_is_current():
    text = (HERE / "docs" / "data.js").read_text(encoding="utf-8")
    published = json.loads(text.removeprefix("const REPORT = ").rstrip().removesuffix(";"))
    fresh = json.loads(json.dumps(make_report(), default=float))

    def same(a, b, where=""):
        if isinstance(a, dict):
            assert a.keys() == b.keys(), where
            for key in a.keys() - {"scores"}:
                same(a[key], b[key], f"{where}/{key}")
        elif isinstance(a, list):
            assert len(a) == len(b), where
            for i, (x, y) in enumerate(zip(a, b)):
                same(x, y, f"{where}/{i}")
        elif isinstance(a, (int, float)):
            assert a == pytest.approx(b, rel=0.01, abs=0.01), where  # another computer can round the last digits differently
        else:
            assert a == b, where
    same(published, fresh)

    # The calculator on the page starts from the same orders, so it must give the same saving.
    scores = np.array(published["scores"])
    called = scores[scores[:, 0] / 10000 > call_from()]
    assert (called[:, 1].sum() * 11.1 - 2 * len(called)) / 2 == pytest.approx(published["ways"][2]["value"])


def test_call_list(orders):
    new = load(HERE / "data" / "new_orders.csv")
    assert "result" not in new
    calls = make_list(orders, new)
    assert 0 < len(calls) < len(new) and set(calls["order_id"]) <= set(new["order_id"])
    assert calls["chance"].is_monotonic_decreasing and calls["chance"].min() >= round(call_from(), 2)
    assert calls["why"].str.len().gt(0).all()

    # The reason about the past must be true for each order.
    history = features(pd.concat([orders, new], ignore_index=True)).set_index("order_id").loc[calls["order_id"]]
    why = calls.set_index("order_id")["why"]
    assert (history.loc[why.str.contains("returned before"), "past_returned"] > 0).all()
    assert (history.loc[why.str.contains("no earlier result"), "no_history"] == 1).all()
    assert (history.loc[why.str.contains("few accepted"), "no_history"] == 0).all()


def test_call_list_with_unfinished_orders(orders):
    waiting = orders.copy()
    waiting.loc[waiting.index[-20000::50], ["result", "result_time"]] = None
    assert len(make_list(waiting, load(HERE / "data" / "new_orders.csv"))) > 0
