"""streamlit run app.py"""
import streamlit as st

from data import by_property, sample, train, what_if, with_scores

st.set_page_config(page_title="Lease renewals", layout="wide")


@st.cache_resource
def load():
    d = sample(); m = train(d); return m, with_scores(d, m)


model, now = load()
st.title("Lease renewals")
days = st.sidebar.slider("Leases ending in the next (days)", 30, 180, 90, 30)
due = now[now.days_to_expiry <= days].sort_values("p_renew")
a, b, c = st.columns(3)
a.metric("Leases ending", len(due)); b.metric("Expected to renew", f"{due.p_renew.mean():.0%}"); c.metric("Monthly rent at risk", f"${((1 - due.p_renew) * due.rent).sum():,.0f}")
t = by_property(now, days)
st.bar_chart(t, x="property", y="monthly_rent_at_risk", x_label="", y_label="Monthly rent at risk ($)")
st.subheader("Residents to contact first")
st.dataframe(due.head(25).assign(p_renew=lambda x: (x.p_renew * 100).round())[["resident", "property", "rent", "days_to_expiry", "rent_increase_pct", "open_requests", "p_renew"]].rename(columns={"p_renew": "chance to renew %"}), hide_index=True)
st.subheader("Try another rent increase")
who = st.selectbox("Resident", due.resident.head(25)); row = due[due.resident == who].iloc[0]
inc = st.slider("Rent increase (%)", 0.0, 10.0, float(row.rent_increase_pct), .5); r = what_if(model, row, inc)
x, y, z = st.columns(3)
x.metric("New rent", f"${r['new_rent']:,.0f}"); y.metric("Chance to renew", f"{r['p_renew']:.0%}"); z.metric("Expected monthly rent", f"${r['expected_rent']:,.0f}")
