import pandas as pd
import numpy as np

# Generate synthetic dataset
np.random.seed(42)
date_range = pd.date_range(start="2022-01-01", end="2023-12-31", freq="D")
n_days = len(date_range)

data = {
    "date": date_range,
    "sales": np.random.poisson(lam=100, size=n_days),
    "marketing_spend": np.random.uniform(500, 1500, size=n_days),
    "promotions": np.random.choice([0, 1], size=n_days, p=[0.7, 0.3]),
    "season": np.random.choice(["Winter", "Spring", "Summer", "Fall"], size=n_days),
    "other_factors": np.random.normal(loc=50, scale=10, size=n_days),
}

df = pd.DataFrame(data)

df.to_csv("synthetic_sales_data.csv", index=False)

print("Synthetic dataset saved as 'synthetic_sales_data.csv'")
