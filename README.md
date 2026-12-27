# Lease Renewal Dashboard

A small web app for property managers: which leases are ending soon, which residents may leave, and how much rent is at risk.

- A logistic regression trained on past leases estimates each resident's chance of renewing
- SQL summarises rent at risk by property
- A slider shows how a different rent increase changes the chance of renewal and the expected rent

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
pytest -q
```

Residents are simulated. With real data, the model would need a fairness review before anyone acts on it.

## Stack

Python (pandas, scikit-learn), SQL (SQLite), Streamlit
