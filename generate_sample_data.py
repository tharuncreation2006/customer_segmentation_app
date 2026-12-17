"""Generates a SAMPLE dataset that mimics the structure of the Kaggle
'Mall Customer Segmentation' data (200 rows, same columns).
Replace dataset/Mall_Customers.csv with the real Kaggle file for real results:
https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python
"""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
# (n, income_mean, income_sd, spend_mean, spend_sd, age_mean, age_sd)
groups = [
    (81, 55, 8, 50, 8, 43, 12),   # average
    (39, 87, 14, 18, 9, 41, 10),  # high income, low spend
    (22, 26, 7, 21, 11, 45, 13),  # low income, low spend
    (35, 86, 14, 82, 8, 33, 6),   # high income, high spend
    (23, 25, 7, 79, 9, 25, 5),    # low income, high spend
]
rows = []
for n, im, isd, sm, ssd, am, asd in groups:
    inc = np.clip(rng.normal(im, isd, n), 15, 137).round()
    sp = np.clip(rng.normal(sm, ssd, n), 1, 99).round()
    age = np.clip(rng.normal(am, asd, n), 18, 70).round()
    rows.append(pd.DataFrame({"Age": age, "Annual Income (k$)": inc, "Spending Score (1-100)": sp}))
df = pd.concat(rows).sample(frac=1, random_state=1).reset_index(drop=True)
df.insert(0, "Gender", rng.choice(["Female", "Male"], size=len(df), p=[0.56, 0.44]))
df.insert(0, "CustomerID", range(1, len(df) + 1))
df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]] = df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].astype(int)
df.to_csv("dataset/Mall_Customers.csv", index=False)
print(df.shape); print(df.head())
