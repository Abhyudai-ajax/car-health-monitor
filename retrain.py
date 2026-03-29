import numpy as np
import pandas as pd
import pickle
import json
import os
import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

print("=" * 55)
print("   CAR HEALTH ML — PHASE 7: MONITOR & RETRAIN")
print("=" * 55)

REGISTRY_FILE  = 'model_registry.json'
NEW_DATA_FILE  = 'new_car_data.csv'
BASE_DATA_FILE = 'car_health_dataset.csv'

# ════════════════════════════════════════════════════════
# PART 1 — MODEL REGISTRY
# Tracks every model version: when trained, accuracy, active
# ════════════════════════════════════════════════════════

def load_registry():
    if os.path.exists(REGISTRY_FILE):
        with open(REGISTRY_FILE) as f:
            return json.load(f)
    return {"versions": [], "active_version": None}

def save_registry(reg):
    with open(REGISTRY_FILE, 'w') as f:
        json.dump(reg, f, indent=2)

def register_model(accuracy, data_rows, notes=""):
    reg = load_registry()
    version_id = len(reg["versions"]) + 1
    entry = {
        "version":    version_id,
        "timestamp":  datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "accuracy":   round(accuracy, 4),
        "data_rows":  data_rows,
        "notes":      notes,
        "file":       f"model_v{version_id}.pkl",
    }
    reg["versions"].append(entry)
    reg["active_version"] = version_id
    save_registry(reg)
    return version_id

def print_registry():
    reg = load_registry()
    print("\n  Model registry:")
    print(f"  {'Ver':<5} {'Trained':<22} {'Accuracy':<10} {'Rows':<8} Notes")
    print(f"  {'─'*65}")
    for v in reg["versions"]:
        active = " ← ACTIVE" if v["version"] == reg["active_version"] else ""
        print(f"  v{v['version']:<4} {v['timestamp']:<22} {v['accuracy']*100:.2f}%{'':<5} {v['data_rows']:<8} {v['notes']}{active}")

# ════════════════════════════════════════════════════════
# PART 2 — SIMULATE NEW REAL-WORLD DATA
# In a real system, this would come from actual OBD readings
# confirmed by the owner ("yes it needed service" / "no it didn't")
# ════════════════════════════════════════════════════════

def simulate_new_data(n=120):
    """
    Simulates n new car readings collected after deployment.
    In a real system, these would be actual sensor logs + owner confirmation.
    """
    np.random.seed(99)
    data = {
        'engine_temp_c':        np.random.normal(91, 11, n),
        'rpm_avg':              np.random.normal(2300, 420, n),
        'oil_pressure_psi':     np.random.normal(34, 9, n),
        'oil_life_pct':         np.random.uniform(0, 100, n),
        'fault_code_count':     np.random.poisson(0.4, n),
        'battery_voltage':      np.random.normal(12.5, 0.5, n),
        'total_km':             np.sort(np.random.uniform(10000, 160000, n)),
        'km_since_service':     np.random.uniform(0, 16000, n),
        'daily_km':             np.random.normal(45, 22, n),
        'hard_brakes_per_day':  np.random.poisson(1.6, n),
        'fuel_efficiency_kml':  np.random.normal(11.8, 2.1, n),
    }
    df = pd.DataFrame(data)
    df['needs_service'] = (
        (df['oil_life_pct'] < 15) |
        (df['fault_code_count'] >= 2) |
        (df['battery_voltage'] < 12.0) |
        (df['engine_temp_c'] > 108) |
        (df['km_since_service'] > 12000)
    ).astype(int)
    df.to_csv(NEW_DATA_FILE, index=False)
    print(f"  ✅ Simulated {n} new real-world readings → {NEW_DATA_FILE}")
    print(f"     Healthy: {(df['needs_service']==0).sum()} | Needs service: {(df['needs_service']==1).sum()}")
    return df

# ════════════════════════════════════════════════════════
# PART 3 — CHECK IF RETRAINING IS NEEDED
# Trigger: enough new data collected, or accuracy has drifted
# ════════════════════════════════════════════════════════

def should_retrain(min_new_rows=50):
    if not os.path.exists(NEW_DATA_FILE):
        print("  No new data file found — skipping retrain check.")
        return False
    new_df = pd.read_csv(NEW_DATA_FILE)
    print(f"  New data rows available: {len(new_df)}")
    if len(new_df) >= min_new_rows:
        print(f"  ✅ Threshold met ({min_new_rows} rows) — retraining triggered")
        return True
    else:
        print(f"  ⏳ Not enough new data yet (need {min_new_rows}, have {len(new_df)})")
        return False

# ════════════════════════════════════════════════════════
# PART 4 — RETRAIN ON COMBINED DATA
# Merges original + new data, trains a fresh model
# ════════════════════════════════════════════════════════

def retrain():
    print("\n── Retraining ──────────────────────────────────────")

    # Load original data
    df_base = pd.read_csv(BASE_DATA_FILE)
    df_new  = pd.read_csv(NEW_DATA_FILE)

    # Combine
    df_combined = pd.concat([df_base, df_new], ignore_index=True)
    print(f"  Base rows:     {len(df_base)}")
    print(f"  New rows:      {len(df_new)}")
    print(f"  Combined rows: {len(df_combined)}")

    # Load feature names
    with open('feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)

    X = df_combined[feature_names]
    y = df_combined['needs_service']

    # Clip outliers (same rules as preprocessing)
    X = X.copy()
    X['engine_temp_c']       = X['engine_temp_c'].clip(50, 130)
    X['rpm_avg']             = X['rpm_avg'].clip(600, 6000)
    X['battery_voltage']     = X['battery_voltage'].clip(10, 15)
    X['fuel_efficiency_kml'] = X['fuel_efficiency_kml'].clip(3, 25)
    X['daily_km']            = X['daily_km'].clip(0, 300)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale (retrain scaler on the combined dataset)
    new_scaler = StandardScaler()
    X_train_sc = new_scaler.fit_transform(X_train)
    X_test_sc  = new_scaler.transform(X_test)

    # Train new model
    new_model = RandomForestClassifier(n_estimators=100, random_state=42)
    new_model.fit(X_train_sc, y_train)
    new_acc = accuracy_score(y_test, new_model.predict(X_test_sc))
    print(f"\n  New model accuracy: {new_acc*100:.2f}%")

    return new_model, new_scaler, new_acc, len(df_combined)

# ════════════════════════════════════════════════════════
# PART 5 — COMPARE AND DEPLOY
# Only replace the live model if the new one is better
# ════════════════════════════════════════════════════════

def compare_and_deploy(new_model, new_scaler, new_acc, total_rows):
    print("\n── Comparing models ────────────────────────────────")

    # Load old model's accuracy from registry
    reg = load_registry()
    if reg["versions"]:
        old_acc = reg["versions"][-1]["accuracy"]
        print(f"  Current live model accuracy : {old_acc*100:.2f}%")
        print(f"  New model accuracy          : {new_acc*100:.2f}%")

        if new_acc > old_acc:
            print(f"  ✅ New model is better (+{(new_acc-old_acc)*100:.2f}%) — deploying")
            deploy = True
        else:
            print(f"  ⚠️  New model is NOT better — keeping current model")
            deploy = False
    else:
        print("  No previous model in registry — deploying automatically")
        deploy = True

    if deploy:
        # Save versioned copy
        reg2 = load_registry()
        version_id = len(reg2["versions"]) + 1
        versioned_file = f"model_v{version_id}.pkl"
        with open(versioned_file, 'wb') as f:
            pickle.dump(new_model, f)

        # Replace the live model
        with open('best_model.pkl', 'wb') as f:
            pickle.dump(new_model, f)

        # Replace the live scaler
        with open('scaler.pkl', 'wb') as f:
            pickle.dump(new_scaler, f)

        # Register in registry
        vid = register_model(new_acc, total_rows,
                             notes=f"retrain with {total_rows} rows")
        print(f"  ✅ Deployed as v{vid} — best_model.pkl updated")
        print(f"  ✅ Versioned copy saved: {versioned_file}")

# ════════════════════════════════════════════════════════
# PART 6 — DRIFT DETECTION
# Checks if the live model's accuracy has dropped on new data
# ════════════════════════════════════════════════════════

def check_drift():
    print("\n── Drift detection ─────────────────────────────────")
    if not os.path.exists(NEW_DATA_FILE):
        print("  No new data to check drift against.")
        return

    with open('best_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)

    df_new = pd.read_csv(NEW_DATA_FILE)
    X_new = df_new[feature_names]
    y_new = df_new['needs_service']

    X_new_sc = scaler.transform(X_new)
    drift_acc = accuracy_score(y_new, model.predict(X_new_sc))

    print(f"  Live model accuracy on new data: {drift_acc*100:.2f}%")
    if drift_acc < 0.85:
        print(f"  ⚠️  DRIFT ALERT — accuracy below 85% on new data!")
        print(f"     Consider retraining immediately.")
    else:
        print(f"  ✅ No significant drift detected — model still healthy")

# ════════════════════════════════════════════════════════
# RUN EVERYTHING
# ════════════════════════════════════════════════════════

print("\n[1/5] Simulating new real-world car data...")
simulate_new_data(n=120)

print("\n[2/5] Checking drift on live model...")
check_drift()

print("\n[3/5] Checking if retraining is needed...")
if should_retrain(min_new_rows=50):

    print("\n[4/5] Retraining on combined dataset...")
    new_model, new_scaler, new_acc, total_rows = retrain()

    print("\n[5/5] Comparing and deploying...")
    compare_and_deploy(new_model, new_scaler, new_acc, total_rows)

else:
    print("\n  Skipping retrain — not enough data yet.")

print("\n── Final model registry ────────────────────────────")
print_registry()

print("\n" + "=" * 55)
print("   PHASE 7 COMPLETE")
print("=" * 55)
print("\nFiles in D:\\Car health\\:")
print("  model_registry.json  — full version history")
print("  model_v1.pkl         — versioned snapshot")
print("  new_car_data.csv     — the new data collected")
print("  best_model.pkl       — updated live model")
print("  scaler.pkl           — updated scaler")