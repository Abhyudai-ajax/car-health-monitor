// Step 1: Get location
navigator.geolocation.getCurrentPosition(
  init,
  () => {
    alert("Please enable location!");
  },
  {
    enableHighAccuracy: true,
    timeout: 10000,
    maximumAge: 0
  }
);

function init(pos) {
  const lat = pos.coords.latitude;
  const lon = pos.coords.longitude;

  localStorage.setItem("lat", lat);
  localStorage.setItem("lon", lon);

  loadCenters(lat, lon);
}

// Step 2: Dummy service centers (replace later)
function loadCenters(lat, lon) {
  const centers = [
    { name: "AutoFix Garage", lat: lat + 0.01, lon: lon + 0.01 },
    { name: "CarCare Hub", lat: lat + 0.02, lon: lon + 0.015 },
    { name: "Speed Motors", lat: lat - 0.01, lon: lon - 0.02 }
  ];

  const list = document.getElementById("centers");

  centers.forEach(center => {
    const li = document.createElement("li");
    li.textContent = center.name;

    li.onclick = () => selectCenter(center, lat, lon);

    list.appendChild(li);
  });
}

// Step 3: When user selects a center
function selectCenter(center, lat, lon) {
  localStorage.setItem("selectedCenter", JSON.stringify(center));

  const url = `https://www.google.com/maps/dir/?api=1&origin=${lat},${lon}&destination=${center.lat},${center.lon}&travelmode=driving`;

  document.getElementById("directions").textContent =
    "Directions:\n" + url;

  document.getElementById("continueBtn").style.display = "block";
}

// Step 4: Go to dashboard
document.getElementById("continueBtn").onclick = () => {
  window.location.href = "dashboard.html";
};