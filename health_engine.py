
import numpy as np
import pandas as pd
import pickle
import datetime

print("=" * 55)
print("   CAR HEALTH ML — HEALTH SCORE ENGINE")
print("=" * 55)

# ── Load model and scaler ─────────────────────────────────────────
with open('best_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)

print("✅ Model loaded\n")

# ════════════════════════════════════════════════════════
# CORE FUNCTION — takes raw sensor readings, returns health
# ════════════════════════════════════════════════════════
def get_health_score(sensor_readings: dict, threshold: float = 40.0) -> dict:
    """
    Takes a dictionary of sensor readings from a car.
    Returns health score, status, alert flag, and recommendation.

    Parameters:
        sensor_readings : dict of feature_name → value
        threshold       : alert owner if health drops below this %

    Returns:
        dict with health_score, status, alert, recommendation
    """

    # Step 1 — Convert to DataFrame with correct column order
    df_input = pd.DataFrame([sensor_readings], columns=feature_names)

    # Step 2 — Scale using the saved scaler (same scale as training)
    scaled = scaler.transform(df_input)

    # Step 3 — Get probability of "needs service" from model
    prob_needs_service = model.predict_proba(scaled)[0][1]

    # Step 4 — Convert to health score
    health_score = round((1 - prob_needs_service) * 100, 1)

    # Step 5 — Determine status label
    if health_score >= 75:
        status = "EXCELLENT"
        color  = "🟢"
    elif health_score >= 50:
        status = "GOOD"
        color  = "🟡"
    elif health_score >= 25:
        status = "POOR"
        color  = "🟠"
    else:
        status = "CRITICAL"
        color  = "🔴"

    # Step 6 — Build smart recommendation
    recommendations = []
    if sensor_readings['oil_life_pct'] < 15:
        recommendations.append("Oil change urgently needed")
    if sensor_readings['km_since_service'] > 10000:
        recommendations.append(f"Service overdue by {sensor_readings['km_since_service']-10000:.0f} km")
    if sensor_readings['battery_voltage'] < 12.2:
        recommendations.append("Battery voltage low — check or replace")
    if sensor_readings['engine_temp_c'] > 105:
        recommendations.append("Engine running hot — check coolant")
    if sensor_readings['fault_code_count'] > 0:
        recommendations.append(f"{int(sensor_readings['fault_code_count'])} fault code(s) detected — scan OBD port")
    if not recommendations:
        recommendations.append("All systems normal — no action needed")

    # Step 7 — Alert decision
    alert = health_score < threshold

    return {
        'health_score':    health_score,
        'status':          status,
        'color':           color,
        'alert':           alert,
        'threshold':       threshold,
        'recommendations': recommendations,
        'timestamp':       datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


# ════════════════════════════════════════════════════════
# DISPLAY FUNCTION — prints a clean dashboard
# ════════════════════════════════════════════════════════
def print_dashboard(car_name: str, result: dict):
    print(f"\n{'═'*55}")
    print(f"  CAR HEALTH REPORT — {car_name}")
    print(f"  {result['timestamp']}")
    print(f"{'═'*55}")

    # Health bar
    filled = int(result['health_score'] / 5)
    empty  = 20 - filled
    bar    = "█" * filled + "░" * empty

    print(f"\n  Health Score : {result['color']} {result['health_score']}%")
    print(f"  [{bar}]")
    print(f"  Status       : {result['status']}")
    print(f"  Alert thresh : {result['threshold']}%")

    if result['alert']:
        print(f"\n  ⚠️  ALERT — Health below {result['threshold']}% threshold!")
        print(f"  Owner notification: SEND")
    else:
        print(f"\n  ✅ No alert — health above {result['threshold']}% threshold")
        print(f"  Owner notification: NONE")

    print(f"\n  Recommendations:")
    for rec in result['recommendations']:
        print(f"    • {rec}")

    print(f"{'─'*55}")


# ════════════════════════════════════════════════════════
# TEST — run 4 different cars through the engine
# ════════════════════════════════════════════════════════

# Car 1 — brand new, perfect condition
car1 = {
    'engine_temp_c': 87.0, 'rpm_avg': 2000.0, 'oil_pressure_psi': 38.0,
    'oil_life_pct': 95.0, 'fault_code_count': 0.0, 'battery_voltage': 12.8,
    'total_km': 8000.0, 'km_since_service': 800.0, 'daily_km': 30.0,
    'hard_brakes_per_day': 0.0, 'fuel_efficiency_kml': 14.0
}

# Car 2 — ageing but maintained
car2 = {
    'engine_temp_c': 95.0, 'rpm_avg': 2400.0, 'oil_pressure_psi': 30.0,
    'oil_life_pct': 38.0, 'fault_code_count': 0.0, 'battery_voltage': 12.4,
    'total_km': 67000.0, 'km_since_service': 7500.0, 'daily_km': 55.0,
    'hard_brakes_per_day': 2.0, 'fuel_efficiency_kml': 11.0
}

# Car 3 — needs attention soon
car3 = {
    'engine_temp_c': 103.0, 'rpm_avg': 2800.0, 'oil_pressure_psi': 22.0,
    'oil_life_pct': 12.0, 'fault_code_count': 1.0, 'battery_voltage': 12.1,
    'total_km': 98000.0, 'km_since_service': 11200.0, 'daily_km': 70.0,
    'hard_brakes_per_day': 3.0, 'fuel_efficiency_kml': 9.5
}

# Car 4 — critical, needs immediate service
car4 = {
    'engine_temp_c': 114.0, 'rpm_avg': 3300.0, 'oil_pressure_psi': 14.0,
    'oil_life_pct': 4.0, 'fault_code_count': 3.0, 'battery_voltage': 11.5,
    'total_km': 134000.0, 'km_since_service': 14500.0, 'daily_km': 90.0,
    'hard_brakes_per_day': 5.0, 'fuel_efficiency_kml': 7.8
}

# Run all four through the engine with threshold = 40%
for name, car in [("Car 1 — New",      car1),
                   ("Car 2 — Ageing",   car2),
                   ("Car 3 — Warning",  car3),
                   ("Car 4 — Critical", car4)]:
    result = get_health_score(car, threshold=40.0)
    print_dashboard(name, result)

print("\n✅ Health engine complete — ready for Phase 6 alert system")