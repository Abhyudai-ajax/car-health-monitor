# 🚗 Car Health Monitor

### AI-Powered Vehicle Health Prediction & Monitoring System

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.x-black?logo=flask)](https://flask.palletsprojects.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Machine%20Learning-orange?logo=xgboost)](https://xgboost.readthedocs.io/)
[![Scikit--learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas)](https://pandas.pydata.org/)
[![Render](https://img.shields.io/badge/Deployed%20on-Render-46E3B7?logo=render)](https://render.com/)

> An intelligent vehicle health monitoring system that uses machine learning to analyze vehicle sensor parameters, generate a health score, detect potential issues, and provide actionable maintenance recommendations.

🔗 **Live Demo:** https://car-health-monitor.onrender.com

🔗 **GitHub:** https://github.com/Abhyudai-ajax/car-health-monitor

---

## 📌 Overview

**Car Health Monitor** is a machine-learning-based web application designed to provide an easy way to monitor the overall health of a vehicle.

The system takes important vehicle parameters such as:

* Engine temperature
* RPM
* Oil pressure
* Oil life
* Battery voltage
* Fault codes
* Total kilometers
* Kilometers since last service
* Daily distance
* Hard braking frequency
* Fuel efficiency

and uses a trained machine learning model to estimate the vehicle's health.

The application converts the model prediction into an easy-to-understand **health score and status**, while also generating maintenance recommendations when potentially problematic conditions are detected.

The project combines **Machine Learning + Python + Flask + Data Processing + Web Development** into a complete end-to-end application.

---

## ✨ Key Features

### 🤖 Machine Learning Health Prediction

The system uses a trained machine learning model to estimate vehicle health from multiple sensor and maintenance parameters.

The prediction is converted into a percentage-based health score.

### 📊 Vehicle Health Dashboard

A web dashboard provides a simple visual representation of the vehicle's current condition.

The dashboard displays:

* Overall health score
* Vehicle health status
* Sensor information
* Alerts
* Maintenance recommendations
* Current readings

### 🚨 Intelligent Alerts

The system automatically identifies potentially problematic conditions.

Examples include:

* Low oil life
* Overdue servicing
* Low battery voltage
* High engine temperature
* Detected fault codes
* Low overall health score

### 🔧 Maintenance Recommendations

Instead of only returning a prediction, the application provides actionable suggestions based on the vehicle's condition.

For example:

```text
Oil change urgently needed
Service overdue by 1250 km
Battery voltage low — check or replace
Engine running hot — check coolant
2 fault code(s) detected — scan OBD port
```

### 📡 Simulated Live Sensor Monitoring

The application includes simulated sensor readings that continuously change over time to demonstrate how the system could work with live vehicle telemetry.

This makes the dashboard behave like a real-time vehicle monitoring system without requiring physical OBD hardware.

### 🌐 REST API

The Flask backend exposes APIs that can be used by the dashboard or other applications.

---

# 🧠 How It Works

The overall workflow is:

```text
              Vehicle Parameters
                     │
                     ▼
        ┌─────────────────────────┐
        │   Data Preprocessing     │
        │   Scaling & Validation   │
        └────────────┬────────────┘
                     │
                     ▼
        ┌─────────────────────────┐
        │   ML Health Prediction  │
        │      XGBoost Model      │
        └────────────┬────────────┘
                     │
                     ▼
        ┌─────────────────────────┐
        │    Health Score         │
        │       0 - 100            │
        └────────────┬────────────┘
                     │
                     ▼
          ┌─────────────────────┐
          │ Health Classification│
          └──────────┬──────────┘
                     │
          ┌──────────┴───────────┐
          ▼                      ▼
      Status                  Alerts
          │                      │
          └──────────┬───────────┘
                     ▼
          Maintenance Suggestions
                     │
                     ▼
               Web Dashboard
```

---

# 📈 Health Score

The model probability is converted into a health score between **0 and 100**.

|  Score | Status       |
| -----: | ------------ |
| 75–100 | 🟢 Excellent |
|  50–74 | 🟡 Good      |
|  25–49 | 🟠 Poor      |
|   0–24 | 🔴 Critical  |

The application can also trigger an alert when the health score falls below the configured threshold.

---

# 🔍 Monitored Parameters

The current system works with multiple vehicle health indicators.

| Parameter             | Description                           |
| --------------------- | ------------------------------------- |
| `engine_temp_c`       | Engine temperature in °C              |
| `rpm_avg`             | Average engine RPM                    |
| `oil_pressure_psi`    | Engine oil pressure                   |
| `oil_life_pct`        | Remaining oil life percentage         |
| `fault_code_count`    | Number of detected fault codes        |
| `battery_voltage`     | Vehicle battery voltage               |
| `total_km`            | Total distance travelled              |
| `km_since_service`    | Distance travelled since last service |
| `daily_km`            | Average daily distance                |
| `hard_brakes_per_day` | Hard braking events per day           |
| `fuel_efficiency_kml` | Fuel efficiency in km/L               |

---

# 🧪 Dataset

The project includes a vehicle health dataset:

**Dataset:** `car_health_dataset.csv`

The dataset contains vehicle sensor and maintenance-related features used during the machine learning workflow.

📁 Dataset:

https://github.com/Abhyudai-ajax/car-health-monitor/blob/main/car_health_dataset.csv

The data is processed before being passed to the machine learning model.

---

# 🧠 Machine Learning Pipeline

The project follows a complete ML pipeline:

```text
Dataset
   │
   ▼
Data Preprocessing
   │
   ▼
Feature Preparation
   │
   ▼
Feature Scaling
   │
   ▼
Model Training
   │
   ▼
Model Evaluation
   │
   ▼
Best Model Selection
   │
   ▼
Model Serialization
   │
   ▼
Flask Application
```

The repository contains separate scripts for preprocessing, training, evaluation, retraining, and dataset handling.

### Main ML components

* **Pandas** — Data manipulation
* **NumPy** — Numerical computation
* **Scikit-learn** — Preprocessing and ML utilities
* **XGBoost** — Machine learning model
* **Joblib / Pickle** — Model artifact storage

---

# 🏗️ Project Architecture

```text
car-health-monitor/
│
├── 📁 templates/
│   └── dashboard.html
│
├── 📄 app.py
├── 📄 alert_system.py
├── 📄 car_inspect.py
├── 📄 dataset.py
├── 📄 evaluate.py
├── 📄 health_engine.py
├── 📄 preprocess.py
├── 📄 retrain.py
├── 📄 train_model.py
├── 📄 test_import.py
│
├── 📊 car_health_dataset.csv
│
├── 📦 best_model.pkl
├── 📦 scaler.pkl
├── 📦 feature_names.pkl
│
├── 📄 requirements.txt
├── 📄 .gitignore
└── 📄 README.md
```

---

# ⚙️ Tech Stack

### Backend

* Python
* Flask
* Flask-CORS

### Machine Learning

* XGBoost
* Scikit-learn
* Pandas
* NumPy

### Data Visualization / Processing

* Matplotlib
* Pandas

### Database / ORM

* Flask-SQLAlchemy
* SQLAlchemy

### Frontend

* HTML
* CSS
* JavaScript
* Flask Jinja Templates

### Deployment

* Render

---

# 🚀 Getting Started

## 1. Clone the Repository

```bash
git clone https://github.com/Abhyudai-ajax/car-health-monitor.git

cd car-health-monitor
```

## 2. Create a Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## 4. Run the Application

```bash
python app.py
```

The application will start on:

```text
http://localhost:5000
```

Open the URL in your browser to access the dashboard.

---

# 🔌 API Endpoints

## Get Vehicle Health

### `GET /api/health`

Returns the current simulated sensor readings and predicted vehicle health.

Example response:

```json
{
  "health_score": 82.5,
  "status": "Excellent",
  "alert": false,
  "threshold": 40.0,
  "recommendations": [
    "All systems normal — no action needed"
  ]
}
```

---

## Custom Health Prediction

### `POST /api/health/custom`

Allows custom vehicle sensor data to be submitted for health prediction.

Example:

```json
{
  "engine_temp_c": 92,
  "rpm_avg": 2200,
  "oil_pressure_psi": 35,
  "oil_life_pct": 65,
  "fault_code_count": 0,
  "battery_voltage": 12.6,
  "total_km": 45000,
  "km_since_service": 3000,
  "daily_km": 40,
  "hard_brakes_per_day": 1,
  "fuel_efficiency_kml": 12.5
}
```

---

# 🖥️ Live Demo

The application is deployed and available online:

### 👉 https://car-health-monitor.onrender.com

The deployed application demonstrates:

* Vehicle health scoring
* Simulated sensor monitoring
* Health classification
* Alerts
* Maintenance recommendations
* Interactive dashboard

---

# 📊 Example Use Case

Imagine a vehicle has:

```text
Engine Temperature     → 110°C
Battery Voltage        → 11.9V
Oil Life               → 8%
Fault Codes            → 2
KM Since Service       → 12,500 km
```

The system can identify these conditions and generate recommendations such as:

```text
⚠ Oil change urgently needed
⚠ Service overdue by 2,500 km
⚠ Battery voltage low
⚠ Engine running hot
⚠ Fault codes detected
```

This turns raw sensor values into information that is easier for a vehicle owner to understand.

---

# 🎯 Project Objectives

The main objectives of the project are:

1. Build a machine-learning-based vehicle health prediction system.
2. Process multiple vehicle sensor and maintenance parameters.
3. Convert ML predictions into an understandable health score.
4. Detect potentially abnormal vehicle conditions.
5. Generate automated maintenance recommendations.
6. Provide a web-based monitoring dashboard.
7. Demonstrate how the system could be extended to real vehicle telemetry.

---

# 🔮 Future Improvements

The current project uses simulated sensor data. The next stage would be connecting the system to actual vehicle telemetry.

Potential improvements include:

* 🔌 Real OBD-II integration
* 📡 Live vehicle sensor streaming
* 📱 Mobile application
* 🔔 Push notifications for critical alerts
* 📈 Historical health tracking
* 📊 Advanced analytics dashboard
* 🧠 Improved predictive maintenance models
* 🔧 Component-level failure prediction
* ☁️ Cloud-based vehicle data storage
* 👤 User accounts and multiple vehicle profiles
* 📅 Service history and maintenance scheduling
* 🤖 AI-powered maintenance assistant

---

# ⚠️ Disclaimer

This project is intended for **educational and demonstration purposes**.

The health predictions are generated using a machine learning model and simulated sensor data. They should not be considered a replacement for professional vehicle diagnostics, manufacturer recommendations, or certified automotive inspection.

---

# 👨‍💻 Author

### Abhyudai Tiwari

Computer Science Student | AI/ML & Full-Stack Developer

* GitHub: https://github.com/Abhyudai-ajax
* Project: https://github.com/Abhyudai-ajax/car-health-monitor

---

# ⭐ Support

If you found this project interesting, consider giving the repository a ⭐ on GitHub.

---

## 📄 License

This project is available for educational and development purposes.
