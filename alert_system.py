import numpy as np
import pandas as pd
import pickle
import datetime
import smtplib
import csv
import os
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

print("=" * 55)
print("   CAR HEALTH ML — ALERT SYSTEM")
print("=" * 55)

# ── Load model, scaler, features ─────────────────────────────────
with open('best_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
with open('feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)

print("✅ Model loaded\n")

# ════════════════════════════════════════════════════════
# OWNER CONFIG — edit these
# ════════════════════════════════════════════════════════
OWNER_CONFIG = {
    'name':            'Car Owner',
    'email':           'your_email@gmail.com',   # ← change this
    'alert_threshold': 40.0,                     # alert if health drops below this
    'car_name':        'My Car',
}

# Email sender config (uses Gmail)
EMAIL_CONFIG = {
    'sender_email':    'your_email@gmail.com',   # ← your Gmail
    'sender_password': 'your_app_password',      # ← Gmail app password
    'smtp_server':     'smtp.gmail.com',
    'smtp_port':       587,
}

ALERT_LOG_FILE = 'alert_history.csv'

# ════════════════════════════════════════════════════════
# HEALTH SCORE FUNCTION (from Phase 5, cleaned up)
# ════════════════════════════════════════════════════════
def get_health_score(sensor_readings: dict, threshold: float) -> dict:
    df_input = pd.DataFrame([sensor_readings], columns=feature_names)
    scaled   = scaler.transform(df_input)
    prob     = model.predict_proba(scaled)[0][1]
    score    = round((1 - prob) * 100, 1)

    if score >= 75:   status, color = "EXCELLENT", "🟢"
    elif score >= 50: status, color = "GOOD",      "🟡"
    elif score >= 25: status, color = "POOR",      "🟠"
    else:             status, color = "CRITICAL",  "🔴"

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
        recs.append(f"{int(sensor_readings['fault_code_count'])} fault code(s) detected")
    if not recs:
        recs.append("All systems normal")

    return {
        'health_score':    score,
        'status':          status,
        'color':           color,
        'alert':           score < threshold,
        'recommendations': recs,
        'timestamp':       datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

# ════════════════════════════════════════════════════════
# CHANNEL 1 — Console log (always runs)
# ════════════════════════════════════════════════════════
def log_to_console(result: dict, owner: dict):
    score = result['health_score']
    filled = int(score / 5)
    bar    = "█" * filled + "░" * (20 - filled)

    print(f"\n{'═'*55}")
    print(f"  {owner['car_name']} — Health Report")
    print(f"  {result['timestamp']}")
    print(f"{'═'*55}")
    print(f"  {result['color']} Health Score : {score}%")
    print(f"  [{bar}]")
    print(f"  Status        : {result['status']}")
    print(f"  Alert at      : below {owner['alert_threshold']}%")
    print(f"\n  Recommendations:")
    for r in result['recommendations']:
        print(f"    • {r}")

    if result['alert']:
        print(f"\n  ⚠️  ALERT TRIGGERED — health is {score}%")
        print(f"  Notifying {owner['name']} at {owner['email']}")
    else:
        print(f"\n  ✅ No alert — car is healthy")
    print(f"{'─'*55}")

# ════════════════════════════════════════════════════════
# CHANNEL 2 — Email alert
# ════════════════════════════════════════════════════════
def send_email_alert(result: dict, owner: dict):
    if not result['alert']:
        print("  📧 Email: not sent (no alert)")
        return

    subject = f"⚠️ Car Health Alert — {owner['car_name']} is at {result['health_score']}%"

    recs_html = "".join(
        f"<li style='margin:6px 0'>{r}</li>"
        for r in result['recommendations']
    )

    # Score bar color
    if result['health_score'] >= 75:   bar_color = "#1D9E75"
    elif result['health_score'] >= 50: bar_color = "#BA7517"
    elif result['health_score'] >= 25: bar_color = "#D85A30"
    else:                              bar_color = "#E24B4A"

    body = f"""
    <html><body style="font-family:sans-serif;max-width:500px;margin:auto;padding:24px">
      <h2 style="color:#E24B4A">⚠️ Car Health Alert</h2>
      <p>Hi {owner['name']},</p>
      <p>Your car <b>{owner['car_name']}</b> needs attention.</p>

      <div style="background:#f5f5f5;border-radius:8px;padding:16px;margin:16px 0">
        <div style="font-size:32px;font-weight:bold;color:{bar_color}">
          {result['health_score']}%
        </div>
        <div style="color:#666;font-size:14px">Health Score — {result['status']}</div>
        <div style="background:#e0e0e0;border-radius:4px;height:10px;margin-top:10px">
          <div style="background:{bar_color};width:{result['health_score']}%;
                      height:10px;border-radius:4px"></div>
        </div>
      </div>

      <h3>Recommended actions:</h3>
      <ul>{recs_html}</ul>

      <p style="color:#999;font-size:12px">
        Generated at {result['timestamp']} by Car Health ML System
      </p>
    </body></html>
    """

    try:
        msg = MIMEMultipart('alternative')
        msg['Subject'] = subject
        msg['From']    = EMAIL_CONFIG['sender_email']
        msg['To']      = owner['email']
        msg.attach(MIMEText(body, 'html'))

        with smtplib.SMTP(EMAIL_CONFIG['smtp_server'],
                          EMAIL_CONFIG['smtp_port']) as server:
            server.starttls()
            server.login(EMAIL_CONFIG['sender_email'],
                         EMAIL_CONFIG['sender_password'])
            server.sendmail(EMAIL_CONFIG['sender_email'],
                            owner['email'], msg.as_string())

        print(f"  📧 Email: sent to {owner['email']}")

    except Exception as e:
        print(f"  📧 Email: skipped (configure EMAIL_CONFIG to enable) — {e}")

# ════════════════════════════════════════════════════════
# CHANNEL 3 — Save to alert history CSV
# ════════════════════════════════════════════════════════
def save_to_history(result: dict, owner: dict, sensor_readings: dict):
    file_exists = os.path.exists(ALERT_LOG_FILE)

    with open(ALERT_LOG_FILE, 'a', newline='') as f:
        writer = csv.writer(f)

        if not file_exists:
            writer.writerow([
                'timestamp', 'car_name', 'health_score', 'status',
                'alert_triggered', 'recommendations',
                'oil_life_pct', 'km_since_service',
                'battery_voltage', 'engine_temp_c', 'fault_codes'
            ])

        writer.writerow([
            result['timestamp'],
            owner['car_name'],
            result['health_score'],
            result['status'],
            result['alert'],
            ' | '.join(result['recommendations']),
            sensor_readings['oil_life_pct'],
            sensor_readings['km_since_service'],
            sensor_readings['battery_voltage'],
            sensor_readings['engine_temp_c'],
            sensor_readings['fault_code_count'],
        ])

    print(f"  📋 History: saved to {ALERT_LOG_FILE}")

# ════════════════════════════════════════════════════════
# MASTER ALERT FUNCTION — runs all three channels
# ════════════════════════════════════════════════════════
def run_health_check(sensor_readings: dict,
                     owner: dict = OWNER_CONFIG) -> dict:
    result = get_health_score(sensor_readings, owner['alert_threshold'])

    log_to_console(result, owner)          # always runs
    send_email_alert(result, owner)        # runs only if alert triggered
    save_to_history(result, owner,
                    sensor_readings)       # always saves

    return result

# ════════════════════════════════════════════════════════
# TEST — simulate 4 cars checking in
# ════════════════════════════════════════════════════════
cars = {
    "New car":      {'engine_temp_c':88,'rpm_avg':2000,'oil_pressure_psi':38,
                     'oil_life_pct':95,'fault_code_count':0,'battery_voltage':12.8,
                     'total_km':8000,'km_since_service':800,'daily_km':30,
                     'hard_brakes_per_day':0,'fuel_efficiency_kml':14.0},

    "Ageing car":   {'engine_temp_c':95,'rpm_avg':2400,'oil_pressure_psi':30,
                     'oil_life_pct':38,'fault_code_count':0,'battery_voltage':12.4,
                     'total_km':67000,'km_since_service':7500,'daily_km':55,
                     'hard_brakes_per_day':2,'fuel_efficiency_kml':11.0},

    "Warning car":  {'engine_temp_c':103,'rpm_avg':2800,'oil_pressure_psi':22,
                     'oil_life_pct':12,'fault_code_count':1,'battery_voltage':12.1,
                     'total_km':98000,'km_since_service':11200,'daily_km':70,
                     'hard_brakes_per_day':3,'fuel_efficiency_kml':9.5},

    "Critical car": {'engine_temp_c':114,'rpm_avg':3300,'oil_pressure_psi':14,
                     'oil_life_pct':4,'fault_code_count':3,'battery_voltage':11.5,
                     'total_km':134000,'km_since_service':14500,'daily_km':90,
                     'hard_brakes_per_day':5,'fuel_efficiency_kml':7.8},
}

for car_name, readings in cars.items():
    config = {**OWNER_CONFIG, 'car_name': car_name}
    run_health_check(readings, owner=config)

print("\n✅ Alert system complete!")
print(f"📋 Full history saved to: alert_history.csv")
print("\nNext: open alert_history.csv to see all 4 car readings logged.")