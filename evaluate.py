import numpy as np
import pickle
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

print("=" * 55)
print("   CAR HEALTH ML — MODEL EVALUATION")
print("=" * 55)

# ── Load everything ───────────────────────────────────────────────
X_test  = np.load('X_test.npy')
y_test  = np.load('y_test.npy')

with open('best_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

print("✅ Model and data loaded")

# ── Predict on test set ───────────────────────────────────────────
y_pred      = model.predict(X_test)
y_pred_prob = model.predict_proba(X_test)[:, 1]  # probability of "needs service"

# ════════════════════════════════════════════════════════
# VISUAL 1 — Confusion Matrix
# ════════════════════════════════════════════════════════
print("\n── Visual 1: Confusion Matrix ──")

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

print(f"  True Negatives  (healthy   → predicted healthy)  : {tn}")
print(f"  False Positives (healthy   → predicted sick)     : {fp}  ← false alarm")
print(f"  False Negatives (sick      → predicted healthy)  : {fn}  ← dangerous miss")
print(f"  True Positives  (sick      → predicted sick)     : {tp}")

fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=['Healthy', 'Needs Service'])
disp.plot(ax=ax, colorbar=False, cmap='Blues')
ax.set_title('Confusion Matrix — Random Forest', fontsize=13, pad=12)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.close()
print("  ✅ Saved: confusion_matrix.png")

# ════════════════════════════════════════════════════════
# VISUAL 2 — Feature Importance
# ════════════════════════════════════════════════════════
print("\n── Visual 2: Feature Importance ──")

importances = model.feature_importances_
indices     = np.argsort(importances)[::-1]   # sort highest first
sorted_features    = [feature_names[i] for i in indices]
sorted_importances = importances[indices]

print("  Feature ranking:")
for i, (feat, imp) in enumerate(zip(sorted_features, sorted_importances)):
    bar = "█" * int(imp * 100)
    print(f"  {i+1:>2}. {feat:<25} {imp:.4f}  {bar}")

fig, ax = plt.subplots(figsize=(8, 5))
colors = ['#1D9E75' if i == 0 else '#378ADD' if i < 3 else '#B4B2A9'
          for i in range(len(sorted_features))]
bars = ax.barh(sorted_features[::-1], sorted_importances[::-1],
               color=colors[::-1], edgecolor='none', height=0.6)
ax.set_xlabel('Importance Score', fontsize=11)
ax.set_title('Feature Importance — Which sensors matter most?', fontsize=13, pad=12)
ax.spines[['top', 'right', 'left']].set_visible(False)
ax.tick_params(axis='y', labelsize=10)
ax.tick_params(axis='x', labelsize=9)

# Add value labels on bars
for bar, val in zip(bars, sorted_importances[::-1]):
    ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
            f'{val:.3f}', va='center', fontsize=9, color='#444441')

plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150)
plt.close()
print("  ✅ Saved: feature_importance.png")

# ════════════════════════════════════════════════════════
# VISUAL 3 — Live Prediction on fake cars
# ════════════════════════════════════════════════════════
print("\n── Visual 3: Live Prediction Test ──")

# Each value must match feature order exactly
# ['engine_temp_c', 'rpm_avg', 'oil_pressure_psi', 'oil_life_pct',
#  'fault_code_count', 'battery_voltage', 'total_km',
#  'km_since_service', 'daily_km', 'hard_brakes_per_day', 'fuel_efficiency_kml']

healthy_car = np.array([[
    88.0,    # engine_temp_c       — normal
    2100.0,  # rpm_avg             — normal
    36.0,    # oil_pressure_psi    — normal
    72.0,    # oil_life_pct        — plenty of oil life left
    0.0,     # fault_code_count    — no faults
    12.7,    # battery_voltage     — healthy battery
    45000.0, # total_km            — mid-life car
    3000.0,  # km_since_service    — recently serviced
    38.0,    # daily_km            — moderate use
    1.0,     # hard_brakes_per_day — normal
    12.5,    # fuel_efficiency_kml — normal
]])

sick_car = np.array([[
    112.0,   # engine_temp_c       — overheating
    3200.0,  # rpm_avg             — high strain
    18.0,    # oil_pressure_psi    — dangerously low
    6.0,     # oil_life_pct        — almost no oil life
    3.0,     # fault_code_count    — multiple faults
    11.6,    # battery_voltage     — weak battery
    92000.0, # total_km            — high mileage
    13500.0, # km_since_service    — way overdue
    65.0,    # daily_km            — heavy use
    5.0,     # hard_brakes_per_day — aggressive driving
    8.2,     # fuel_efficiency_kml — poor efficiency
]])

# Scale both cars using the same scaler from preprocessing
healthy_scaled = scaler.transform(healthy_car)
sick_scaled    = scaler.transform(sick_car)

# Predict
for label, car_scaled in [("HEALTHY CAR", healthy_scaled),
                            ("SICK CAR",    sick_scaled)]:
    pred      = model.predict(car_scaled)[0]
    prob      = model.predict_proba(car_scaled)[0][1] * 100
    health_pct = 100 - prob
    verdict   = "⚠️  NEEDS SERVICE" if pred == 1 else "✅ HEALTHY"

    print(f"\n  [{label}]")
    print(f"  Health score : {health_pct:.1f}%")
    print(f"  Service prob : {prob:.1f}%")
    print(f"  Verdict      : {verdict}")

print("\n" + "=" * 55)
print("   EVALUATION COMPLETE")
print("=" * 55)
print("\nFiles saved:")
print("  confusion_matrix.png")
print("  feature_importance.png")
