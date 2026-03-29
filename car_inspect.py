import pandas as pd

# Load your saved dataset
df = pd.read_csv('car_health_dataset.csv')

# ── 1. Shape ──────────────────────────────────────────────────────
print("=== Shape (rows, columns) ===")
print(df.shape)

# ── 2. First 5 rows — see what actual values look like ────────────
print("\n=== First 5 rows ===")
print(df.head())

# ── 3. Data types + missing value count ───────────────────────────
print("\n=== Column info ===")
print(df.info())

# ── 4. Missing values — column by column ─────────────────────────
print("\n=== Missing values per column ===")
print(df.isnull().sum())

# ── 5. Statistical summary ────────────────────────────────────────
print("\n=== Statistics (min, max, mean, std) ===")
print(df.describe().round(2))