from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
import numpy as np
import pandas as pd
import pickle
import datetime
import random
import os

app = Flask(__name__)

# ── CORS CONFIG ──────────────────────────────────────────────
# Development: allow all origins
# Production: replace "*" with your actual frontend URL
# e.g. CORS(app, origins=["https://yourfrontend.com"])
CORS(app, origins=["http://127.0.0.1:5500"])

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_model():
    with open(os.path.join(BASE_DIR, 'best_model.pkl'), 'rb') as f:
        model = pickle.load(f)
    with open(os.path.join(BASE_DIR, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)
    with open(os.path.join(BASE_DIR, 'feature_names.pkl'), 'rb') as f:
        feature_names = pickle.load(f)
    return model, scaler, feature_names

def get_health(sensor_readings, threshold=40.0):
    model, scaler, feature_names = load_model()
    df_input = pd.DataFrame([sensor_readings], columns=feature_names)
    scaled = scaler.transform(df_input)
    prob = model.predict_proba(scaled)[0][1]
    score = round((1 - prob) * 100, 1)

    if score >= 75:   status, color = "Excellent", "#1D9E75"
    elif score >= 50: status, color = "Good",      "#BA7517"
    elif score >= 25: status, color = "Poor",      "#D85A30"
    else:             status, color = "Critical",  "#E24B4A"

    recs = []
    if sensor_readings['oil_life_pct'] < 15:
        recs.append("Oil change urgently needed")
    if sensor_readings['km_since_service'] > 10000:
        recs.append(f"Service overdue by {sensor_readings['km_since_service']-10000:.0f} km")
    if sensor_readings['battery_voltage'] < 12.2:
        recs.append("Battery voltage low — check or replace")
    if sensor_readings['engine_temp_c'] > 105:
        recs.append("Engine running hot — check coolant")
    if sensor_readings['fault_code_count'] > 0:
        recs.append(f"{int(sensor_readings['fault_code_count'])} fault code(s) detected — scan OBD port")
    if not recs:
        recs.append("All systems normal — no action needed")

    return {
        'health_score': score,
        'status': status,
        'color': color,
        'alert': bool(score < threshold),
        'threshold': threshold,
        'recommendations': recs,
        'timestamp': datetime.datetime.now().strftime("%H:%M:%S"),
        'sensors': sensor_readings,
    }

# Simulated live sensor state
_sensor_state = {
    'engine_temp_c': 88.0,
    'rpm_avg': 2100.0,
    'oil_pressure_psi': 36.0,
    'oil_life_pct': 72.0,
    'fault_code_count': 0.0,
    'battery_voltage': 12.7,
    'total_km': 45000.0,
    'km_since_service': 3200.0,
    'daily_km': 38.0,
    'hard_brakes_per_day': 1.0,
    'fuel_efficiency_kml': 12.5,
}

def drift_sensors():
    _sensor_state['engine_temp_c']    = round(max(70, min(130, _sensor_state['engine_temp_c']    + random.uniform(-0.8, 0.8))), 1)
    _sensor_state['rpm_avg']          = round(max(800, min(4500, _sensor_state['rpm_avg']         + random.uniform(-40, 40))),   0)
    _sensor_state['battery_voltage']  = round(max(11.0, min(14.5, _sensor_state['battery_voltage'] + random.uniform(-0.02, 0.02))), 2)
    _sensor_state['oil_life_pct']     = round(max(0, _sensor_state['oil_life_pct'] - random.uniform(0, 0.05)), 1)
    _sensor_state['km_since_service'] = round(_sensor_state['km_since_service'] + random.uniform(0, 0.3), 0)
    _sensor_state['total_km']         = round(_sensor_state['total_km'] + random.uniform(0, 0.2), 0)
    _sensor_state['fuel_efficiency_kml'] = round(max(6, min(18, _sensor_state['fuel_efficiency_kml'] + random.uniform(-0.05, 0.05))), 1)

@app.route('/')
def index():
    return render_template('dashboard.html')

@app.route('/api/health')
def health_api():
    drift_sensors()
    result = get_health(dict(_sensor_state))
    return jsonify(result)

@app.route('/api/health/custom', methods=['POST'])
def custom_health():
    data = request.json
    result = get_health(data)
    return jsonify(result)

if __name__ == '__main__':
    print("=" * 50)
    print("  Car Health Dashboard running!")
    print("  Open: Render URL (not localhost)")
    print("=" * 50)

    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)