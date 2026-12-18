"""Creates two CSVs to validate the leakage screening of Data Audit (target column: churn)."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 1000


def base() -> pd.DataFrame:
    tenure = rng.integers(1, 72, n)
    monthly = rng.normal(70, 20, n).round(2)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n)
    p = 0.15 + 0.25 * (contract == "Month-to-month") - 0.002 * tenure
    churn = np.where(rng.random(n) < p.clip(0.02, 0.9), "Yes", "No")
    return pd.DataFrame({
        "customerID": [f"C{i:05d}" for i in range(n)],
        "tenure": tenure,
        "monthly_charges": monthly,
        "contract": contract,
        "city": rng.choice(["Chennai", "Mumbai", "Delhi", "Pune", "Kolkata"], n),
        "churn": churn,
    })


# 1) Clean control: realistic, noisy relationships only. Expect no target-dependent findings.
clean = base()
clean.to_csv("clean_control.csv", index=False)

# 2) Planted leakage.
leaky = base()
# a) post-outcome column with an innocent name: categorical, almost perfectly determined by churn
leaky["account_status"] = np.where(leaky["churn"] == "Yes", "Closed", "Active")
flip = rng.choice(n, 3, replace=False)  # tiny noise so it is not an exact copy
leaky.loc[flip, "account_status"] = np.where(leaky.loc[flip, "account_status"] == "Closed", "Active", "Closed")
# b) post-outcome numeric column with an innocent name: only exists for churned customers
leaky["days_since_last_login"] = np.where(leaky["churn"] == "Yes", rng.integers(60, 120, n), rng.integers(0, 30, n))
# c) the same customerID appearing on several rows (would land on both sides of a random split)
dupes = leaky.sample(150, random_state=1).copy()
dupes["monthly_charges"] = (dupes["monthly_charges"] + rng.normal(0, 2, len(dupes))).round(2)
leaky = pd.concat([leaky, dupes], ignore_index=True).sample(frac=1, random_state=3).reset_index(drop=True)
leaky.to_csv("planted_leakage.csv", index=False)
print("clean_control.csv:", len(clean), "rows | planted_leakage.csv:", len(leaky), "rows")
