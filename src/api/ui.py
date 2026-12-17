"""Interactive Web UI HTML template served directly by FastAPI at /ui."""

from __future__ import annotations

UI_HTML = """<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>House Price Prediction — MLOps Web UI</title>
  <style>
    :root {
      --bg: #0f172a;
      --surface: #1e293b;
      --surface-2: #273449;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --primary: #3b82f6;
      --primary-hover: #2563eb;
      --success: #10b981;
      --warning: #f59e0b;
      --danger: #ef4444;
      --radius: 12px;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: linear-gradient(180deg, #0b1120 0%, var(--bg) 100%);
      color: var(--text);
      min-height: 100vh;
      line-height: 1.5;
    }

    .container {
      max-width: 1280px;
      margin: 0 auto;
      padding: 24px 20px 48px;
    }

    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      padding-bottom: 20px;
      margin-bottom: 24px;
      border-bottom: 1px solid var(--border);
    }

    .brand h1 {
      font-size: 1.6rem;
      font-weight: 700;
      letter-spacing: -0.02em;
    }

    .brand p {
      color: var(--muted);
      font-size: 0.92rem;
      margin-top: 2px;
    }

    .status-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }

    .badge {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 0.82rem;
      font-weight: 600;
      background: var(--surface);
      border: 1px solid var(--border);
    }

    .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--muted);
    }
    .dot.healthy { background: var(--success); box-shadow: 0 0 8px var(--success); }
    .dot.degraded { background: var(--warning); }

    .nav-links {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }

    .nav-links a {
      text-decoration: none;
      color: var(--text);
      background: var(--surface);
      border: 1px solid var(--border);
      padding: 6px 12px;
      border-radius: 8px;
      font-size: 0.82rem;
      transition: background 0.15s, border-color 0.15s;
    }
    .nav-links a:hover {
      background: var(--surface-2);
      border-color: var(--primary);
    }

    .grid {
      display: grid;
      grid-template-columns: 1.45fr 1fr;
      gap: 24px;
      align-items: start;
    }

    @media (max-width: 960px) {
      .grid { grid-template-columns: 1fr; }
    }

    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 22px;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
    }

    .card + .card {
      margin-top: 20px;
    }

    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 18px;
    }

    .card-title {
      font-size: 1.08rem;
      font-weight: 600;
    }

    .presets {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }

    .preset-btn {
      background: var(--surface-2);
      color: var(--text);
      border: 1px solid var(--border);
      padding: 5px 11px;
      border-radius: 8px;
      font-size: 0.8rem;
      cursor: pointer;
      transition: all 0.15s;
    }
    .preset-btn:hover {
      border-color: var(--primary);
      background: rgba(59, 130, 246, 0.16);
    }

    .section-label {
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--primary);
      font-weight: 700;
      margin: 18px 0 10px;
    }
    .section-label:first-of-type { margin-top: 4px; }

    .form-grid {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 14px;
    }

    @media (max-width: 640px) {
      .form-grid { grid-template-columns: repeat(2, 1fr); }
    }

    .field {
      display: flex;
      flex-direction: column;
      gap: 5px;
    }

    .field label {
      font-size: 0.82rem;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
    }

    .field label span.val {
      color: var(--text);
      font-weight: 600;
    }

    input[type="number"], select {
      width: 100%;
      padding: 9px 11px;
      background: #0f172a;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      font-size: 0.9rem;
      outline: none;
      transition: border-color 0.15s;
    }
    input[type="number"]:focus, select:focus {
      border-color: var(--primary);
    }

    input[type="range"] {
      width: 100%;
      accent-color: var(--primary);
      margin-top: 6px;
    }

    .actions {
      display: flex;
      gap: 12px;
      margin-top: 22px;
    }

    .btn-primary {
      flex: 1;
      padding: 12px 18px;
      background: var(--primary);
      color: #fff;
      border: none;
      border-radius: 10px;
      font-size: 0.98rem;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s, transform 0.05s;
    }
    .btn-primary:hover { background: var(--primary-hover); }
    .btn-primary:active { transform: translateY(1px); }
    .btn-primary:disabled { opacity: 0.6; cursor: not-allowed; }

    .btn-secondary {
      padding: 12px 16px;
      background: var(--surface-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 10px;
      font-size: 0.9rem;
      cursor: pointer;
    }
    .btn-secondary:hover { border-color: var(--muted); }

    .result-box {
      text-align: center;
      padding: 24px 16px;
      border-radius: 10px;
      background: linear-gradient(135deg, rgba(59, 130, 246, 0.14), rgba(16, 185, 129, 0.12));
      border: 1px solid rgba(59, 130, 246, 0.35);
    }

    .result-label {
      font-size: 0.85rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }

    .result-price {
      font-size: 2.4rem;
      font-weight: 800;
      margin: 6px 0 4px;
      color: #fff;
      letter-spacing: -0.02em;
    }

    .result-sub {
      font-size: 0.85rem;
      color: var(--muted);
    }

    .meta-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      margin-top: 16px;
    }

    .meta-item {
      background: #0f172a;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
    }

    .meta-item .k {
      font-size: 0.74rem;
      color: var(--muted);
      text-transform: uppercase;
    }
    .meta-item .v {
      font-size: 0.9rem;
      font-weight: 600;
      margin-top: 2px;
      word-break: break-all;
    }

    .alert-error {
      display: none;
      margin-top: 14px;
      padding: 12px 14px;
      border-radius: 8px;
      background: rgba(239, 68, 68, 0.14);
      border: 1px solid rgba(239, 68, 68, 0.45);
      color: #fecaca;
      font-size: 0.86rem;
    }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.83rem;
      margin-top: 8px;
    }
    th, td {
      text-align: left;
      padding: 8px 6px;
      border-bottom: 1px solid var(--border);
    }
    th {
      color: var(--muted);
      font-weight: 600;
      font-size: 0.76rem;
      text-transform: uppercase;
    }
    td.price-col {
      color: var(--success);
      font-weight: 700;
    }
    .empty-state {
      color: var(--muted);
      font-size: 0.85rem;
      text-align: center;
      padding: 16px 0;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="brand">
        <h1>House Price Prediction</h1>
        <p>End-to-End MLOps Serving UI &bull; FastAPI + MLflow + Prometheus + Grafana</p>
      </div>
      <div class="status-bar">
        <div class="badge" id="healthBadge">
          <span class="dot" id="healthDot"></span>
          <span id="healthText">Checking API...</span>
        </div>
        <div class="nav-links">
          <a href="/docs" target="_blank">Swagger Docs</a>
          <a href="/health" target="_blank">Health</a>
          <a href="/metrics" target="_blank">Metrics</a>
          <a id="mlflowLink" href="http://localhost:5000" target="_blank">MLflow UI</a>
          <a id="prometheusLink" href="http://localhost:9090" target="_blank">Prometheus</a>
          <a id="grafanaLink" href="http://localhost:3000" target="_blank">Grafana</a>
        </div>
      </div>
    </header>

    <div class="grid">
      <!-- Left Column: Input Form -->
      <div class="card">
        <div class="card-header">
          <div class="card-title">Spesifikasi Properti</div>
          <div class="presets">
            <button type="button" class="preset-btn" onclick="applyPreset('starter')">Starter Home</button>
            <button type="button" class="preset-btn" onclick="applyPreset('family')">Family Suburban</button>
            <button type="button" class="preset-btn" onclick="applyPreset('luxury')">Luxury Villa</button>
          </div>
        </div>

        <form id="predictForm">
          <div class="section-label">1. Kualitas &amp; Lokasi</div>
          <div class="form-grid">
            <div class="field">
              <label for="OverallQual">Overall Quality <span class="val" id="OverallQualVal">7 / 10</span></label>
              <input type="range" id="OverallQual" min="1" max="10" value="7" oninput="document.getElementById('OverallQualVal').textContent = this.value + ' / 10'" />
            </div>
            <div class="field">
              <label for="OverallCond">Overall Condition <span class="val" id="OverallCondVal">5 / 10</span></label>
              <input type="range" id="OverallCond" min="1" max="10" value="5" oninput="document.getElementById('OverallCondVal').textContent = this.value + ' / 10'" />
            </div>
            <div class="field">
              <label for="Neighborhood">Neighborhood</label>
              <select id="Neighborhood">
                <option value="CollgCr" selected>CollgCr (College Creek)</option>
                <option value="NAmes">NAmes (North Ames)</option>
                <option value="NridgHt">NridgHt (Northridge Heights)</option>
                <option value="NoRidge">NoRidge (Northridge)</option>
                <option value="StoneBr">StoneBr (Stone Brook)</option>
                <option value="Somerst">Somerst (Somerset)</option>
                <option value="Timber">Timber (Timberland)</option>
                <option value="Gilbert">Gilbert</option>
                <option value="Crawfor">Crawfor (Crawford)</option>
                <option value="Sawyer">Sawyer</option>
                <option value="Edwards">Edwards</option>
                <option value="OldTown">OldTown</option>
                <option value="BrkSide">BrkSide (Brookside)</option>
                <option value="IDOTRR">IDOTRR</option>
              </select>
            </div>
            <div class="field">
              <label for="MSZoning">Zoning</label>
              <select id="MSZoning">
                <option value="RL" selected>RL (Residential Low)</option>
                <option value="RM">RM (Residential Medium)</option>
                <option value="FV">FV (Floating Village)</option>
                <option value="RH">RH (Residential High)</option>
              </select>
            </div>
            <div class="field">
              <label for="ExterQual">Exterior Quality</label>
              <select id="ExterQual">
                <option value="Ex">Ex (Excellent)</option>
                <option value="Gd" selected>Gd (Good)</option>
                <option value="TA">TA (Average)</option>
                <option value="Fa">Fa (Fair)</option>
              </select>
            </div>
            <div class="field">
              <label for="KitchenQual">Kitchen Quality</label>
              <select id="KitchenQual">
                <option value="Ex">Ex (Excellent)</option>
                <option value="Gd" selected>Gd (Good)</option>
                <option value="TA">TA (Average)</option>
                <option value="Fa">Fa (Fair)</option>
              </select>
            </div>
          </div>

          <div class="section-label">2. Luas &amp; Tahun Bangunan</div>
          <div class="form-grid">
            <div class="field">
              <label for="GrLivArea">Living Area (sq ft)</label>
              <input type="number" id="GrLivArea" value="1710" min="100" max="15000" step="10" required />
            </div>
            <div class="field">
              <label for="TotalBsmtSF">Basement Area (sq ft)</label>
              <input type="number" id="TotalBsmtSF" value="856" min="0" max="10000" step="10" />
            </div>
            <div class="field">
              <label for="LotArea">Lot Area (sq ft)</label>
              <input type="number" id="LotArea" value="8450" min="500" max="250000" step="50" />
            </div>
            <div class="field">
              <label for="FirstFlrSF">1st Floor (sq ft)</label>
              <input type="number" id="FirstFlrSF" value="856" min="0" max="10000" step="10" />
            </div>
            <div class="field">
              <label for="SecondFlrSF">2nd Floor (sq ft)</label>
              <input type="number" id="SecondFlrSF" value="854" min="0" max="10000" step="10" />
            </div>
            <div class="field">
              <label for="YearBuilt">Year Built</label>
              <input type="number" id="YearBuilt" value="2003" min="1800" max="2030" required />
            </div>
            <div class="field">
              <label for="YearRemodAdd">Year Remodeled</label>
              <input type="number" id="YearRemodAdd" value="2003" min="1800" max="2030" />
            </div>
            <div class="field">
              <label for="YrSold">Year Sold</label>
              <input type="number" id="YrSold" value="2008" min="1950" max="2035" />
            </div>
            <div class="field">
              <label for="CentralAir">Central Air</label>
              <select id="CentralAir">
                <option value="Y" selected>Yes (Y)</option>
                <option value="N">No (N)</option>
              </select>
            </div>
          </div>

          <div class="section-label">3. Ruangan &amp; Fasilitas</div>
          <div class="form-grid">
            <div class="field">
              <label for="FullBath">Full Bathrooms</label>
              <input type="number" id="FullBath" value="2" min="0" max="8" />
            </div>
            <div class="field">
              <label for="HalfBath">Half Bathrooms</label>
              <input type="number" id="HalfBath" value="1" min="0" max="6" />
            </div>
            <div class="field">
              <label for="BedroomAbvGr">Bedrooms</label>
              <input type="number" id="BedroomAbvGr" value="3" min="0" max="12" />
            </div>
            <div class="field">
              <label for="TotRmsAbvGrd">Total Rooms</label>
              <input type="number" id="TotRmsAbvGrd" value="8" min="1" max="20" />
            </div>
            <div class="field">
              <label for="GarageCars">Garage Capacity (Cars)</label>
              <input type="number" id="GarageCars" value="2" min="0" max="6" />
            </div>
            <div class="field">
              <label for="GarageArea">Garage Area (sq ft)</label>
              <input type="number" id="GarageArea" value="548" min="0" max="3000" step="10" />
            </div>
            <div class="field">
              <label for="Fireplaces">Fireplaces</label>
              <input type="number" id="Fireplaces" value="0" min="0" max="5" />
            </div>
          </div>

          <div class="alert-error" id="errorBox"></div>

          <div class="actions">
            <button type="submit" class="btn-primary" id="submitBtn">Prediksi Harga Rumah</button>
            <button type="button" class="btn-secondary" onclick="applyPreset('family')">Reset</button>
          </div>
        </form>
      </div>

      <!-- Right Column: Prediction Output, Model Info & History -->
      <div>
        <div class="card">
          <div class="card-header">
            <div class="card-title">Hasil Estimasi</div>
          </div>
          <div class="result-box">
            <div class="result-label">Predicted Sale Price</div>
            <div class="result-price" id="predictedPrice">$ —</div>
            <div class="result-sub" id="resultSubtitle">Isi fitur properti lalu klik Prediksi Harga Rumah</div>
          </div>

          <div class="meta-grid">
            <div class="meta-item">
              <div class="k">Active Model</div>
              <div class="v" id="metaModel">—</div>
            </div>
            <div class="meta-item">
              <div class="k">Inference Latency</div>
              <div class="v" id="metaLatency">—</div>
            </div>
            <div class="meta-item">
              <div class="k">Validation R&sup2; / RMSE</div>
              <div class="v" id="metaScores">—</div>
            </div>
            <div class="meta-item">
              <div class="k">Request ID</div>
              <div class="v" id="metaReqId">—</div>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-header">
            <div class="card-title">Riwayat Prediksi Sesi Ini</div>
          </div>
          <div id="historyContainer">
            <div class="empty-state">Belum ada prediksi pada sesi ini.</div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <script>
    const PRESETS = {
      starter: {
        OverallQual: 5, OverallCond: 6, Neighborhood: "OldTown", MSZoning: "RM",
        ExterQual: "TA", KitchenQual: "TA", GrLivArea: 1080, TotalBsmtSF: 640,
        LotArea: 5400, FirstFlrSF: 1080, SecondFlrSF: 0, YearBuilt: 1955,
        YearRemodAdd: 1972, YrSold: 2008, CentralAir: "Y", FullBath: 1,
        HalfBath: 0, BedroomAbvGr: 2, TotRmsAbvGrd: 5, GarageCars: 1,
        GarageArea: 280, Fireplaces: 0
      },
      family: {
        OverallQual: 7, OverallCond: 5, Neighborhood: "CollgCr", MSZoning: "RL",
        ExterQual: "Gd", KitchenQual: "Gd", GrLivArea: 1710, TotalBsmtSF: 856,
        LotArea: 8450, FirstFlrSF: 856, SecondFlrSF: 854, YearBuilt: 2003,
        YearRemodAdd: 2003, YrSold: 2008, CentralAir: "Y", FullBath: 2,
        HalfBath: 1, BedroomAbvGr: 3, TotRmsAbvGrd: 8, GarageCars: 2,
        GarageArea: 548, Fireplaces: 0
      },
      luxury: {
        OverallQual: 9, OverallCond: 5, Neighborhood: "NridgHt", MSZoning: "RL",
        ExterQual: "Ex", KitchenQual: "Ex", GrLivArea: 2850, TotalBsmtSF: 1650,
        LotArea: 14200, FirstFlrSF: 1650, SecondFlrSF: 1200, YearBuilt: 2008,
        YearRemodAdd: 2009, YrSold: 2010, CentralAir: "Y", FullBath: 3,
        HalfBath: 1, BedroomAbvGr: 4, TotRmsAbvGrd: 10, GarageCars: 3,
        GarageArea: 860, Fireplaces: 2
      }
    };

    const historyItems = [];

    function formatUSD(value) {
      return new Intl.NumberFormat("en-US", {
        style: "currency",
        currency: "USD",
        maximumFractionDigits: 2
      }).format(value);
    }

    function applyPreset(key) {
      const p = PRESETS[key];
      if (!p) return;
      for (const [id, val] of Object.entries(p)) {
        const el = document.getElementById(id);
        if (el) el.value = val;
      }
      document.getElementById("OverallQualVal").textContent = p.OverallQual + " / 10";
      document.getElementById("OverallCondVal").textContent = p.OverallCond + " / 10";
      hideError();
    }

    function showError(msg) {
      const box = document.getElementById("errorBox");
      box.textContent = msg;
      box.style.display = "block";
    }

    function hideError() {
      const box = document.getElementById("errorBox");
      box.style.display = "none";
      box.textContent = "";
    }

    function renderHistory() {
      const container = document.getElementById("historyContainer");
      if (historyItems.length === 0) {
        container.innerHTML = '<div class="empty-state">Belum ada prediksi pada sesi ini.</div>';
        return;
      }
      const rows = historyItems.slice(0, 8).map(item => `
        <tr>
          <td>${item.time}</td>
          <td>${item.neighborhood}</td>
          <td>${item.area} sq ft (Q${item.qual})</td>
          <td class="price-col">${formatUSD(item.price)}</td>
          <td>${item.latency} ms</td>
        </tr>
      `).join("");
      container.innerHTML = `
        <table>
          <thead>
            <tr>
              <th>Waktu</th>
              <th>Area</th>
              <th>Spek</th>
              <th>Estimasi</th>
              <th>Latensi</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      `;
    }

    async function loadServiceStatus() {
      try {
        const [healthRes, infoRes] = await Promise.all([
          fetch("/health"),
          fetch("/model/info")
        ]);
        const health = await healthRes.json();
        const info = await infoRes.json();

        const dot = document.getElementById("healthDot");
        const text = document.getElementById("healthText");
        if (health.status === "healthy") {
          dot.className = "dot healthy";
          text.textContent = "API Healthy (" + (health.model_name || "ready") + ")";
        } else {
          dot.className = "dot degraded";
          text.textContent = "Degraded (Model Not Loaded)";
        }

        if (info.model_loaded) {
          document.getElementById("metaModel").textContent =
            `${info.model_name} (v${info.model_version || "1.0.0"})`;
          const r2 = info.metrics?.val_r2;
          const rmse = info.metrics?.val_rmse;
          if (r2 !== undefined && rmse !== undefined) {
            document.getElementById("metaScores").textContent =
              `R² ${Number(r2).toFixed(4)} | RMSE ${formatUSD(rmse)}`;
          }
        }
      } catch (err) {
        document.getElementById("healthText").textContent = "API Unreachable";
      }
    }

    document.getElementById("predictForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      hideError();

      const btn = document.getElementById("submitBtn");
      btn.disabled = true;
      btn.textContent = "Menghitung prediksi...";

      const payload = {
        OverallQual: Number(document.getElementById("OverallQual").value),
        OverallCond: Number(document.getElementById("OverallCond").value),
        Neighborhood: document.getElementById("Neighborhood").value,
        MSZoning: document.getElementById("MSZoning").value,
        ExterQual: document.getElementById("ExterQual").value,
        KitchenQual: document.getElementById("KitchenQual").value,
        GrLivArea: Number(document.getElementById("GrLivArea").value),
        TotalBsmtSF: Number(document.getElementById("TotalBsmtSF").value),
        LotArea: Number(document.getElementById("LotArea").value),
        "1stFlrSF": Number(document.getElementById("FirstFlrSF").value),
        "2ndFlrSF": Number(document.getElementById("SecondFlrSF").value),
        YearBuilt: Number(document.getElementById("YearBuilt").value),
        YearRemodAdd: Number(document.getElementById("YearRemodAdd").value),
        YrSold: Number(document.getElementById("YrSold").value),
        CentralAir: document.getElementById("CentralAir").value,
        FullBath: Number(document.getElementById("FullBath").value),
        HalfBath: Number(document.getElementById("HalfBath").value),
        BedroomAbvGr: Number(document.getElementById("BedroomAbvGr").value),
        TotRmsAbvGrd: Number(document.getElementById("TotRmsAbvGrd").value),
        GarageCars: Number(document.getElementById("GarageCars").value),
        GarageArea: Number(document.getElementById("GarageArea").value),
        Fireplaces: Number(document.getElementById("Fireplaces").value)
      };

      try {
        const resp = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
        const data = await resp.json();

        if (!resp.ok) {
          const detailText = (data.details || [])
            .map(d => `${d.field || "input"}: ${d.message}`)
            .join(" | ");
          showError(`${data.error || "Error"} (${resp.status}): ${data.message}${detailText ? " — " + detailText : ""}`);
          return;
        }

        document.getElementById("predictedPrice").textContent = formatUSD(data.predicted_price);
        document.getElementById("resultSubtitle").textContent =
          `Estimasi harga untuk properti ${payload.Neighborhood} (${payload.GrLivArea} sq ft, Quality ${payload.OverallQual}/10)`;
        document.getElementById("metaModel").textContent = `${data.model_name} (v${data.model_version})`;
        document.getElementById("metaLatency").textContent = `${data.latency_ms} ms`;
        document.getElementById("metaReqId").textContent = data.request_id.slice(0, 12) + "...";

        historyItems.unshift({
          time: new Date().toLocaleTimeString(),
          neighborhood: payload.Neighborhood,
          area: payload.GrLivArea,
          qual: payload.OverallQual,
          price: data.predicted_price,
          latency: data.latency_ms
        });
        renderHistory();
      } catch (err) {
        showError("Gagal menghubungi API: " + err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = "Prediksi Harga Rumah";
      }
    });

    function buildSiblingServiceUrl(port, path = "") {
      const { protocol, hostname } = window.location;
      // GitHub Codespaces forwarded port pattern: <codespace-name>-<port>.app.github.dev
      if (hostname.endsWith(".app.github.dev") || hostname.endsWith(".githubpreview.dev")) {
        const updatedHost = hostname.replace(/-\d+(\.(?:app\.github|githubpreview)\.dev)$/, `-${port}$1`);
        return `${protocol}//${updatedHost}${path}`;
      }
      return `${protocol}//${hostname}:${port}${path}`;
    }

    function initServiceLinks() {
      const mlflowEl = document.getElementById("mlflowLink");
      const promEl = document.getElementById("prometheusLink");
      const grafanaEl = document.getElementById("grafanaLink");
      if (mlflowEl) mlflowEl.href = buildSiblingServiceUrl(5000);
      if (promEl) promEl.href = buildSiblingServiceUrl(9090);
      if (grafanaEl) grafanaEl.href = buildSiblingServiceUrl(3000);
    }

    initServiceLinks();
    loadServiceStatus();
  </script>
</body>
</html>
"""
