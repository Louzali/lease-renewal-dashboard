from pathlib import Path

import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from streamlit.testing.v1 import AppTest

from data import FEATURES, by_property, sample, train, what_if, with_scores


@pytest.fixture(scope="module")
def m():
    d = sample(); k = train(d); return d, k, with_scores(d, k)


def test_model_works_on_held_out_leases(m):
    a, b = train_test_split(m[0][m[0].renewed.notna()], random_state=0); assert roc_auc_score(b.renewed.astype(int), train(a).predict_proba(b[FEATURES])[:, 1]) > .65


def test_higher_increase_means_fewer_renewals(m):
    r = m[2].iloc[0]; assert what_if(m[1], r, 0)["p_renew"] > what_if(m[1], r, 10)["p_renew"]


def test_sql_matches_pandas(m):
    due = m[2][m[2].days_to_expiry <= 90]; t = by_property(m[2], 90)
    assert t.expiring.sum() == len(due) and t.monthly_rent_at_risk.sum() == pytest.approx(((1 - due.p_renew) * due.rent).sum(), abs=4)


def test_app_renders_and_reacts():
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30).run(); assert not app.exception and len(app.metric) == 6
    before = int(app.metric[0].value); app.sidebar.slider[0].set_value(180).run(); assert not app.exception and int(app.metric[0].value) > before
