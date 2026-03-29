import pandas as pd
import numpy as np
import os

np.random.seed(42)
n = 1000

data = {
    'engine_temp_c':        np.random.normal(90, 10, n),
    'rpm_avg':              np.random.normal(2200, 400, n),
    'oil_pressure_psi':     np.random.normal(35, 8, n),
    'oil_life_pct':         np.random.uniform(0, 100, n),
    'fault_code_count':     np.random.poisson(0.3, n),
    'battery_voltage':      np.random.normal(12.6, 0.4, n),
    'total_km':             np.sort(np.random.uniform(5000, 150000, n)),
    'km_since_service':     np.random.uniform(0, 15000, n),
    'daily_km':             np.random.normal(40, 20, n),
    'hard_brakes_per_day':  np.random.poisson(1.5, n),
    'fuel_efficiency_kml':  np.random.normal(12, 2, n),
}

df = pd.DataFrame(data)

df['needs_service'] = (
    (df['oil_life_pct'] < 15) |
    (df['fault_code_count'] >= 2) |
    (df['battery_voltage'] < 12.0) |
    (df['engine_temp_c'] > 108) |
    (df['km_since_service'] > 12000)
).astype(int)

# Save it
df.to_csv('car_health_dataset.csv', index=False)
print("Saved to:", os.path.abspath('car_health_dataset.csv'))
print(f"Rows: {len(df)} | Columns: {len(df.columns)}")
print(f"Healthy: {(df['needs_service']==0).sum()} | Needs service: {(df['needs_service']==1).sum()}")