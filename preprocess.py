import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
import os

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

print("=" * 55)
print("   CAR HEALTH ML — PREPROCESSING PIPELINE")
print("=" * 55)

# ── STEP 1: Load ──────────────────────────────────────────────────
df = pd.read_csv('car_health_dataset.csv')
print(f"\n✅ Step 1 — Loaded | Shape: {df.shape}")

# ── STEP 2: Handle missing values ─────────────────────────────────
missing_before = df.isnull().sum().sum()
df.fillna(df.median(numeric_only=True), inplace=True)
missing_after = df.isnull().sum().sum()
print(f"✅ Step 2 — Missing values: {missing_before} before → {missing_after} after")

# ── STEP 3: Clip outliers ─────────────────────────────────────────
df['engine_temp_c']       = df['engine_temp_c'].clip(50, 130)
df['rpm_avg']             = df['rpm_avg'].clip(600, 6000)
df['oil_pressure_psi']    = df['oil_pressure_psi'].clip(10, 80)
df['battery_voltage']     = df['battery_voltage'].clip(10, 15)
df['fuel_efficiency_kml'] = df['fuel_efficiency_kml'].clip(3, 25)
df['daily_km']            = df['daily_km'].clip(0, 300)
df['hard_brakes_per_day'] = df['hard_brakes_per_day'].clip(0, 20)
print(f"✅ Step 3 — Outliers clipped")
print(f"   engine_temp_c  → min: {df['engine_temp_c'].min():.1f}  max: {df['engine_temp_c'].max():.1f}")
print(f"   rpm_avg        → min: {df['rpm_avg'].min():.0f}  max: {df['rpm_avg'].max():.0f}")
print(f"   battery_voltage→ min: {df['battery_voltage'].min():.2f}  max: {df['battery_voltage'].max():.2f}")

# ── STEP 4: Separate features and label ───────────────────────────
X = df.drop(columns=['needs_service'])
y = df['needs_service']
print(f"\n✅ Step 4 — Features (X): {X.shape} | Label (y): {y.shape}")
print(f"   Features: {list(X.columns)}")

# ── STEP 5: Train / test split ────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y        # keeps same healthy/unhealthy ratio in both splits
)
print(f"\n✅ Step 5 — Split done")
print(f"   Training set : {len(X_train)} rows  ({len(X_train)/len(df)*100:.0f}%)")
print(f"   Test set     : {len(X_test)} rows  ({len(X_test)/len(df)*100:.0f}%)")
print(f"   Train label balance — healthy: {(y_train==0).sum()}  needs service: {(y_train==1).sum()}")
print(f"   Test  label balance — healthy: {(y_test==0).sum()}  needs service: {(y_test==1).sum()}")

# ── STEP 6: Scale features ────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # learn mean+std from train only
X_test_scaled  = scaler.transform(X_test)        # apply same scale to test

print(f"\n✅ Step 6 — Scaling done (StandardScaler)")
print(f"   Before scaling — engine_temp_c mean: {X_train['engine_temp_c'].mean():.1f}")
print(f"   After  scaling — engine_temp_c mean: {X_train_scaled[:, 0].mean():.4f}  (should be ~0.0)")
print(f"   After  scaling — engine_temp_c std : {X_train_scaled[:, 0].std():.4f}   (should be ~1.0)")

# ── STEP 7: Save everything ───────────────────────────────────────
# Save scaler — needed later to scale real car readings before prediction
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# Save processed splits — so model training script can load directly
np.save('X_train.npy', X_train_scaled)
np.save('X_test.npy',  X_test_scaled)
np.save('y_train.npy', y_train.values)
np.save('y_test.npy',  y_test.values)

# Save feature names — needed later when we predict on a real car
with open('feature_names.pkl', 'wb') as f:
    pickle.dump(list(X.columns), f)

print(f"\n✅ Step 7 — Files saved to {os.path.abspath('.')}")
print(f"   scaler.pkl        — the scaler (reuse on real car data)")
print(f"   X_train.npy       — scaled training features")
print(f"   X_test.npy        — scaled test features")
print(f"   y_train.npy       — training labels")
print(f"   y_test.npy        — test labels")
print(f"   feature_names.pkl — column order (important for prediction)")

print("\n" + "=" * 55)
print("   PREPROCESSING COMPLETE — READY FOR TRAINING")
print("=" * 55)
