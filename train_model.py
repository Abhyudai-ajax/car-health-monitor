import numpy as np
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier

print("=" * 55)
print("   CAR HEALTH ML — MODEL TRAINING")
print("=" * 55)

# ── Load preprocessed data ────────────────────────────────────────
X_train = np.load('X_train.npy')
X_test  = np.load('X_test.npy')
y_train = np.load('y_train.npy')
y_test  = np.load('y_test.npy')

print(f"\n✅ Data loaded")
print(f"   Training: {X_train.shape} | Test: {X_test.shape}")

# ── Define all 3 models ───────────────────────────────────────────
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
    'XGBoost':             XGBClassifier(n_estimators=100, random_state=42,
                                         eval_metric='logloss', verbosity=0),
}

results = {}

# ── Train and evaluate each model ────────────────────────────────
for name, model in models.items():
    print(f"\n{'─'*55}")
    print(f"  Training: {name}")
    print(f"{'─'*55}")

    # TRAINING — model learns from 800 rows
    model.fit(X_train, y_train)
    print(f"  ✅ Training complete")

    # PREDICTION — model predicts on 200 unseen rows
    y_pred = model.predict(X_test)

    # EVALUATION — how often was it right?
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"  Accuracy: {acc*100:.2f}%")

    # Detailed breakdown
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred,
          target_names=['Healthy', 'Needs Service']))
   

# ── Compare all 3 ─────────────────────────────────────────────────
print("=" * 55)
print("   FINAL COMPARISON")
print("=" * 55)
for name, acc in sorted(results.items(), key=lambda x: x[1], reverse=True):
    bar = "█" * int(acc * 30)
    print(f"  {name:<25} {acc*100:.2f}%  {bar}")

best_name = max(results, key=results.get)
print(f"\n  🏆 Best model: {best_name} ({results[best_name]*100:.2f}%)")

# ── Save the best model ───────────────────────────────────────────
best_model = models[best_name]
with open('best_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

print(f"  ✅ Saved to best_model.pkl")
print("\n" + "=" * 55)
print("   TRAINING COMPLETE — READY FOR EVALUATION")
print("=" * 55)