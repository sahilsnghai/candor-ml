"""
Creates realistic practice datasets in data/raw/ so you can try every example.

    python scripts/make_sample_data.py

Files created:
  churn.csv   - binary classification, mixed numeric + text columns, missing values
  fraud.csv   - binary classification, VERY imbalanced (about 3% fraud)
  house.csv   - regression (predict price), categorical + numeric, outliers
  flowers.csv - multi-class classification (3 classes), all numeric
  sales.csv   - forecasting: daily sales of 3 shops for a year (weekly pattern, trend, promotions)
  data.csv    - copy of churn.csv (the default in params.yaml)
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

rng = np.random.default_rng(42)
out = Path(__file__).resolve().parent.parent / "data/raw"
out.mkdir(parents=True, exist_ok=True)


def add_missing(df, cols, frac=0.05):
    for c in cols:
        df.loc[df.sample(frac=frac, random_state=1).index, c] = np.nan
    return df


# ---------------------------------------------------------------- churn
n = 3000
churn = pd.DataFrame({
    "customer_id": [f"C{i:05d}" for i in range(n)],
    "age": rng.integers(18, 75, n),
    "tenure_months": rng.integers(0, 72, n),
    "monthly_charges": rng.normal(70, 25, n).clip(15, 150).round(2),
    "contract": rng.choice(["month-to-month", "one-year", "two-year"], n, p=[.55, .25, .2]),
    "payment_method": rng.choice(["upi", "card", "netbanking", "cash"], n),
    "city_tier": rng.choice(["tier1", "tier2", "tier3"], n),
    "support_calls": rng.poisson(2, n),
    "has_streaming": rng.choice(["yes", "no"], n),
})
logit = (-1.5 + 0.03 * (churn.monthly_charges - 70) - 0.05 * churn.tenure_months
         + 0.35 * churn.support_calls + 1.2 * (churn.contract == "month-to-month")
         - 0.8 * (churn.contract == "two-year"))
churn["churn"] = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "yes", "no")
churn = add_missing(churn, ["age", "monthly_charges", "payment_method"])
churn.to_csv(out / "churn.csv", index=False)

# ---------------------------------------------------------------- fraud
n = 5000
fraud = pd.DataFrame({
    "txn_id": range(n),
    "amount": rng.lognormal(7, 1.2, n).round(2),
    "hour": rng.integers(0, 24, n),
    "merchant_type": rng.choice(["grocery", "electronics", "travel", "fuel", "online"], n),
    "is_international": rng.choice([0, 1], n, p=[.9, .1]),
    "txns_last_24h": rng.poisson(3, n),
    "account_age_days": rng.integers(1, 3000, n),
})
logit = (-5.2 + 0.0002 * fraud.amount + 1.5 * fraud.is_international
         + 0.9 * fraud.hour.isin([1, 2, 3, 4]) + 0.25 * fraud.txns_last_24h
         - 0.0006 * fraud.account_age_days + 0.8 * (fraud.merchant_type == "electronics"))
fraud["is_fraud"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
fraud.to_csv(out / "fraud.csv", index=False)

# ---------------------------------------------------------------- house
n = 2500
house = pd.DataFrame({
    "house_id": range(n),
    "area_sqft": rng.normal(1200, 450, n).clip(300, 5000).round(),
    "bedrooms": rng.integers(1, 6, n),
    "bathrooms": rng.integers(1, 4, n),
    "age_years": rng.integers(0, 40, n),
    "city": rng.choice(["mumbai", "pune", "bangalore", "delhi", "jaipur"], n),
    "furnishing": rng.choice(["unfurnished", "semi", "full"], n),
    "floor": rng.integers(0, 30, n),
    "near_metro": rng.choice(["yes", "no"], n),
})
city_rate = house.city.map({"mumbai": 18000, "delhi": 12000, "bangalore": 9000,
                            "pune": 7500, "jaipur": 5000})
house["price_lakh"] = ((house.area_sqft * city_rate * (1 - 0.008 * house.age_years)
                        * np.where(house.near_metro == "yes", 1.12, 1.0)
                        * house.furnishing.map({"unfurnished": 1, "semi": 1.05, "full": 1.1})
                        ) / 1e5 * rng.normal(1, 0.08, n)).round(2)
outliers = house.sample(frac=0.01, random_state=3).index
house.loc[outliers, "price_lakh"] *= 4                       # a few crazy prices
house = add_missing(house, ["age_years", "furnishing"], 0.03)
house.to_csv(out / "house.csv", index=False)

# ---------------------------------------------------------------- flowers
iris = load_iris(as_frame=True)
flowers = iris.frame.rename(columns=lambda c: c.replace(" (cm)", "").replace(" ", "_"))
flowers["species"] = flowers.pop("target").map(dict(enumerate(iris.target_names)))
flowers.to_csv(out / "flowers.csv", index=False)

# ---------------------------------------------------------------- sales (forecast)
days = pd.date_range("2024-01-01", periods=365, freq="D")
parts = []
for shop, size in [("north", 120), ("centre", 200), ("south", 80)]:
    weekly = 1 + 0.35 * np.isin(days.dayofweek, [5, 6])        # busier weekends
    trend = 1 + 0.4 * np.arange(len(days)) / len(days)          # slow growth over the year
    promo = (rng.random(len(days)) < 0.1).astype(int)           # about 1 day in 10 has a promotion
    sales = size * weekly * trend * (1 + 0.5 * promo) * rng.normal(1, 0.08, len(days))
    parts.append(pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "shop": shop,
                               "onpromotion": promo, "sales": sales.round(0)}))
pd.concat(parts).to_csv(out / "sales.csv", index=False)

shutil.copy(out / "churn.csv", out / "data.csv")
for f in ["churn", "fraud", "house", "flowers", "sales"]:
    print(f"data/raw/{f}.csv  ->  {pd.read_csv(out / f'{f}.csv').shape}")
print("data/raw/data.csv  ->  copy of churn.csv")
