"""Make synthetic Cash on Delivery orders.

data/orders.csv      shipped orders and how each one ended
data/new_orders.csv  the orders of the next day, which are not shipped yet and have no result

python make_data.py

Nothing here comes from a company. The chance that an order comes back is written below, so the tests can compare
the model with the true chance.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
START, NEW_DAY, PER_DAY = "2025-06-01", "2026-09-01", 135
CITIES = {"Riyadh": (0.40, 0.0), "Jeddah": (0.25, 0.0), "Dammam": (0.15, 0.1), "Medina": (0.12, 0.3), "Abha": (0.08, 0.6)}
SOURCES = {"Snapchat": (0.27, 0.15), "TikTok": (0.23, 0.45), "Google Ads": (0.18, -0.15), "Meta": (0.14, 0.15),
           "Organic Search": (0.12, -0.3), "CRM": (0.06, -0.5)}
HOURS = np.array([5, 3, 2, 1, 1, 1, 2, 3, 4, 5, 6, 6, 6, 6, 6, 6, 7, 7, 8, 9, 10, 10, 9, 7], float)
REPEAT = 0.45  # share of orders from customers who ordered before


def true_chance(orders, habit, is_new):
    """The chance of a return. The habit of each customer is hidden: only earlier orders give a hint of it."""
    hour = orders["order_time"].dt.hour
    score = (-2.0 + habit
             + orders["city"].map({city: effect for city, (_, effect) in CITIES.items()})
             + orders["source"].map({source: effect for source, (_, effect) in SOURCES.items()})
             + 0.6 * np.log(orders["order_value"] / 220)
             + 0.9 * (orders["address_complete"] == 0)
             + 0.35 * (hour < 6)
             + 0.35 * is_new)
    return 1 / (1 + np.exp(-score))


def make_orders(seed=7):
    rng = np.random.default_rng(seed)
    days = pd.date_range(START, NEW_DAY)
    day = np.repeat(days.to_numpy(), rng.poisson(PER_DAY, len(days)))
    n = len(day)
    seconds = rng.choice(24, n, p=HOURS / HOURS.sum()) * 3600 + rng.integers(0, 3600, n)
    time = np.sort(day + seconds.astype("timedelta64[s]"))

    # Each order is from a new customer or from one who ordered before, and who keeps the same city and habit.
    customer, first, repeats, picks = np.empty(n, int), np.zeros(n, bool), rng.random(n) < REPEAT, rng.random(n)
    count = 0
    for i in range(n):
        if count and repeats[i]:
            customer[i] = int(picks[i] * count)
        else:
            customer[i], first[i], count = count, True, count + 1
    home = rng.choice(list(CITIES), count, p=[share for share, _ in CITIES.values()])
    habit = rng.normal(0, 1.0, count)

    orders = pd.DataFrame({
        "order_id": [f"R{i:06d}" for i in range(1, n + 1)],
        "customer_id": [f"C{c + 1:05d}" for c in customer],
        "order_time": pd.DatetimeIndex(time),
        "city": home[customer],
        "source": rng.choice(list(SOURCES), n, p=[share for share, _ in SOURCES.values()]),
        "order_value": np.round(rng.lognormal(np.log(220), 0.45, n), 2),
        "address_complete": (rng.random(n) > 0.14).astype(int),
    })
    chance = true_chance(orders, habit[customer], first)
    returned = rng.random(n) < chance
    # The store learns the result later: 2 to 5 days for a delivery, 6 to 14 for a return.
    wait = np.where(returned, rng.uniform(6, 14, n), rng.uniform(2, 5, n))
    orders["result"] = np.where(returned, "Returned", "Delivered")
    orders["result_time"] = (orders["order_time"] + pd.to_timedelta(wait, unit="D")).dt.floor("s")
    return orders, chance


if __name__ == "__main__":
    data, _ = make_orders()
    new = data["order_time"] >= NEW_DAY
    (HERE / "data").mkdir(exist_ok=True)
    data[~new].to_csv(HERE / "data" / "orders.csv", index=False, lineterminator="\n")
    data[new].drop(columns=["result", "result_time"]).to_csv(HERE / "data" / "new_orders.csv", index=False, lineterminator="\n")
    print(f"{(~new).sum():,} orders, {(data['result'] == 'Returned')[~new].mean():.1%} returned, and {new.sum()} new orders")
