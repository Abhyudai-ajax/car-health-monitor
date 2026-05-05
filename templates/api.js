// ── api.js ────────────────────────────────────────────────────
// Single place to configure your Flask backend URL.
// Change this one line when deploying to production.
// ─────────────────────────────────────────────────────────────

const API_BASE = "http://127.0.0.1:5500/templates/dashboard.html";   // <- change this for production

// ── Connection state ──────────────────────────────────────────
let _isConnected = false;
let _onStatusChange = null;

export function onConnectionChange(cb) {
  _onStatusChange = cb;
}

function setConnected(val) {
  if (_isConnected !== val) {
    _isConnected = val;
    if (_onStatusChange) _onStatusChange(val);
  }
}

// ── GET /api/health ───────────────────────────────────────────
// Returns live sensor data + ML health score from Flask backend.
// Falls back to simulated data if backend is unreachable.
export async function fetchLiveHealth() {
  try {
    const res = await fetch(`${API_BASE}/api/health`, {
      method: "GET",
      headers: { "Content-Type": "application/json" },
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    setConnected(true);
    return { ok: true, data };
  } catch (err) {
    setConnected(false);
    return { ok: false, error: err.message, data: null };
  }
}

// ── POST /api/health/custom ───────────────────────────────────
// Sends custom sensor values and gets ML prediction back.
// sensorPayload must match all 11 feature keys exactly.
export async function fetchCustomHealth(sensorPayload) {
  // Validate all required keys are present
  const REQUIRED_KEYS = [
    "engine_temp_c", "rpm_avg", "oil_pressure_psi", "oil_life_pct",
    "fault_code_count", "battery_voltage", "total_km",
    "km_since_service", "daily_km", "hard_brakes_per_day",
    "fuel_efficiency_kml",
  ];
  const missing = REQUIRED_KEYS.filter((k) => !(k in sensorPayload));
  if (missing.length > 0) {
    return { ok: false, error: `Missing fields: ${missing.join(", ")}`, data: null };
  }

  // Coerce all values to numbers
  const payload = {};
  for (const k of REQUIRED_KEYS) {
    payload[k] = parseFloat(sensorPayload[k]);
    if (isNaN(payload[k])) {
      return { ok: false, error: `Invalid value for "${k}"`, data: null };
    }
  }

  try {
    const res = await fetch(`${API_BASE}/api/health/custom`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    setConnected(true);
    return { ok: true, data };
  } catch (err) {
    setConnected(false);
    return { ok: false, error: err.message, data: null };
  }
}

// ── Simulated fallback (used when Flask is offline) ───────────
let _simState = {
  engine_temp_c: 88.0, rpm_avg: 2100, oil_pressure_psi: 36.0,
  oil_life_pct: 72.0, fault_code_count: 0, battery_voltage: 12.72,
  total_km: 45000, km_since_service: 3200, daily_km: 38,
  hard_brakes_per_day: 1, fuel_efficiency_kml: 12.5,
};

function drift(v, min, max, delta) {
  return parseFloat(Math.max(min, Math.min(max, v + (Math.random() - 0.5) * delta)).toFixed(2));
}

export function getSimulatedHealth() {
  _simState.engine_temp_c    = drift(_simState.engine_temp_c, 70, 130, 1.6);
  _simState.rpm_avg          = Math.round(drift(_simState.rpm_avg, 800, 4500, 80));
  _simState.battery_voltage  = drift(_simState.battery_voltage, 11.0, 14.5, 0.04);
  _simState.oil_life_pct     = parseFloat(Math.max(0, _simState.oil_life_pct - Math.random() * 0.05).toFixed(1));
  _simState.km_since_service = Math.round(_simState.km_since_service + Math.random() * 0.3);
  _simState.total_km         = Math.round(_simState.total_km + Math.random() * 0.2);
  _simState.fuel_efficiency_kml = drift(_simState.fuel_efficiency_kml, 6, 18, 0.1);

  let prob = 0;
  if (_simState.oil_life_pct < 15) prob += 0.15;
  if (_simState.km_since_service > 10000) prob += 0.20;
  if (_simState.battery_voltage < 12.2) prob += 0.15;
  if (_simState.engine_temp_c > 105) prob += 0.20;
  if (_simState.fault_code_count > 0) prob += 0.30;
  const score = parseFloat(Math.max(0, Math.min(100, (1 - prob) * 100)).toFixed(1));

  let status, color;
  if (score >= 75) { status = "Excellent"; color = "#1D9E75"; }
  else if (score >= 50) { status = "Good"; color = "#BA7517"; }
  else if (score >= 25) { status = "Poor"; color = "#D85A30"; }
  else { status = "Critical"; color = "#E24B4A"; }

  const recs = [];
  if (_simState.oil_life_pct < 15) recs.push("Oil change urgently needed");
  if (_simState.km_since_service > 10000) recs.push(`Service overdue by ${_simState.km_since_service - 10000} km`);
  if (_simState.battery_voltage < 12.2) recs.push("Battery voltage low — check or replace");
  if (_simState.engine_temp_c > 105) recs.push("Engine running hot — check coolant");
  if (_simState.fault_code_count > 0) recs.push(`${_simState.fault_code_count} fault code(s) detected`);
  if (!recs.length) recs.push("All systems normal — no action needed");

  return {
    health_score: score, status, color,
    alert: score < 40, recommendations: recs,
    timestamp: new Date().toLocaleTimeString(),
    sensors: { ..._simState },
  };
}
// ── REAL SERVICE CENTERS (FREE - NO API KEY) ─────────────────

async function loadRealServiceCenters(lat, lon) {

  const map = L.map('map').setView([lat, lon], 13);

  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 19,
  }).addTo(map);

  // User marker
  L.marker([lat, lon]).addTo(map)
    .bindPopup("You are here")
    .openPopup();

  // Overpass API query (car repair shops)
  const query = `
    [out:json];
    (
      node["shop"="car_repair"](around:5000,${lat},${lon});
    );
    out;
  `;

  const url = "https://overpass-api.de/api/interpreter?data=" + encodeURIComponent(query);

  try {
    const res = await fetch(url);
    const data = await res.json();

    let html = "";

    if (data.elements.length === 0) {
      html = "<p>No service centres found nearby</p>";
    }

    data.elements.forEach(place => {
      const name = place.tags.name || "Car Service Center";

      // Map marker
      L.marker([place.lat, place.lon])
        .addTo(map)
        .bindPopup(name);

      // List UI
      html += `
        <div class="shop-card">
          <div class="shop-name">${name}</div>
          <div>Nearby location</div>
        </div>
      `;
    });

    document.getElementById("shopGrid").innerHTML = html;

  } catch (err) {
    document.getElementById("shopGrid").innerHTML = "Error loading data";
    console.error(err);
  }
}