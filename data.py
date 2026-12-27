"""Sample residents and the renewal model behind the dashboard."""
import sqlite3

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["rent_increase_pct", "years_in_unit", "open_requests", "late_payments"]
EXPIRING_SQL = """
SELECT property, COUNT(*) AS expiring, ROUND(AVG(p_renew) * 100, 1) AS expected_renewal_pct,
       ROUND(SUM((1 - p_renew) * rent), 0) AS monthly_rent_at_risk
FROM residents WHERE days_to_expiry BETWEEN 0 AND :days
GROUP BY property ORDER BY monthly_rent_at_risk DESC
"""


def sample(n: int = 3000, seed: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"resident": [f"R{i:04d}" for i in range(n)], "property": rng.choice(["Midtown", "Riverside", "Parkview", "Lakeside"], n), "rent": rng.normal(1750, 350, n).clip(900).round(),
                      "rent_increase_pct": rng.uniform(0, 10, n).round(1), "years_in_unit": rng.integers(1, 8, n), "open_requests": rng.poisson(.7, n), "late_payments": rng.poisson(.4, n)})
    z = 1.3 - .22 * d.rent_increase_pct + .25 * d.years_in_unit - .55 * d.open_requests - .3 * d.late_payments
    past = rng.random(n) < .7                                             # leases that already ended, with a known outcome
    d["renewed"] = np.where(past, rng.random(n) < 1 / (1 + np.exp(-z)), np.nan); d["days_to_expiry"] = np.where(past, -rng.integers(1, 700, n), rng.integers(0, 180, n))
    return d


def train(d: pd.DataFrame):
    known = d[d.renewed.notna()]; return make_pipeline(StandardScaler(), LogisticRegression()).fit(known[FEATURES], known.renewed.astype(int))


def with_scores(d: pd.DataFrame, model) -> pd.DataFrame:
    now = d[d.renewed.isna()].drop(columns="renewed"); return now.assign(p_renew=model.predict_proba(now[FEATURES])[:, 1])


def by_property(now: pd.DataFrame, days: int) -> pd.DataFrame:
    with sqlite3.connect(":memory:") as con:
        now.to_sql("residents", con, index=False); return pd.read_sql(EXPIRING_SQL, con, params={"days": days})


def what_if(model, row: pd.Series, increase: float) -> dict:
    """Expected monthly rent from this resident at another rent increase."""
    new = row.rent * (1 + increase / 100); p = float(model.predict_proba(pd.DataFrame([{**row[FEATURES], "rent_increase_pct": increase}])[FEATURES].astype(float))[0, 1])
    return {"new_rent": new, "p_renew": p, "expected_rent": new * p}
