/* ── CropSense Frontend JS ──────────────────────────────────────── */

// ── STATE ─────────────────────────────────────────────────────────
let META         = {};
let activeModel  = 'rf';
let history      = [];
let chartInst    = null;
let activeChart  = 'yield';
let lastResult   = null;

const CROP_COLORS = {
  rice:'#3B7A57', maize:'#F5A623', chickpea:'#C4A35A', kidneybeans:'#A0522D',
  pigeonpeas:'#8FBC8F', mothbeans:'#DAA520', mungbean:'#6B8E23', blackgram:'#4A4A2A',
  lentil:'#BDB76B', pomegranate:'#C41E3A', banana:'#FFD700', mango:'#FF8C00',
  grapes:'#6B3FA0', watermelon:'#FF6347', muskmelon:'#FFA07A', apple:'#DC143C',
  orange:'#FF7F00', papaya:'#FF4500', coconut:'#8B6914', cotton:'#A9A9A9',
  jute:'#8B8B00', coffee:'#6F4E37', wheat:'#D4A843',
};

const FI_LABELS = {
  n:'Nitrogen (N)', p:'Phosphorus (P)', k:'Potassium (K)',
  temperature:'Temperature', humidity:'Humidity', ph:'Soil pH',
  rainfall:'Rainfall', crop_enc:'Crop type'
};

// ── INIT ──────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', async () => {
  initSliders();
  setupDragDrop();
  await loadMeta();
});

async function loadMeta() {
  try {
    const res = await fetch('/api/metadata');
    META = await res.json();
    applyMeta();
    renderChart('yield');
  } catch (e) {
    setStatus('error', 'Model not loaded');
    console.error(e);
  }
}

function applyMeta() {
  if (!META || !META.metrics) return;

  setStatus('online', `RF R²=${META.metrics['Random Forest']?.r2 ?? '—'}`);

  // Hero stats
  setText('st-samples', META.dataset_size ?? '—');
  setText('st-crops',   META.n_crops ?? '—');
  setText('st-r2',      META.metrics['Random Forest']?.r2 ?? '—');
  setText('st-mae',     META.metrics['Random Forest']?.mae ?? '—');

  // Populate crop dropdown
  const sel = document.getElementById('cropSelect');
  const crops = (META.crop_classes ?? []).slice().sort();
  sel.innerHTML = '<option value="">— Select crop —</option>' +
    crops.map(c => `<option value="${c}">${cap(c)}</option>`).join('');

  // Training stats footer
  const m = META.metrics;
  document.getElementById('trainStats').innerHTML =
    `<strong style="color:var(--bark)">Dataset:</strong> ${META.dataset_size} samples · ${META.n_crops} crop types · ${META.train_size} train / ${META.test_size} test (80/20 stratified split).&nbsp;
     <strong style="color:var(--bark)">Random Forest</strong> R²=${m['Random Forest']?.r2} MAE=${m['Random Forest']?.mae} RMSE=${m['Random Forest']?.rmse} &nbsp;|&nbsp;
     <strong style="color:var(--bark)">Gradient Boosting</strong> R²=${m['Gradient Boosting']?.r2} &nbsp;|&nbsp;
     <strong style="color:var(--bark)">Ridge Regression</strong> R²=${m['Ridge Regression']?.r2}.
     Features: N, P, K, temperature, humidity, pH, rainfall + LabelEncoded crop type.`;

  updateMetricsDisplay('rf');
}

// ── SLIDER HELPERS ────────────────────────────────────────────────
function sl(el, vid, isDecimal = false) {
  const pct = ((el.value - el.min) / (el.max - el.min)) * 100;
  el.style.setProperty('--p', pct + '%');
  document.getElementById(vid).textContent = isDecimal
    ? (el.value / 10).toFixed(1)
    : el.value;
}

function initSliders() {
  document.querySelectorAll('input[type=range]').forEach(el => {
    const pct = ((el.value - el.min) / (el.max - el.min)) * 100;
    el.style.setProperty('--p', pct + '%');
  });
}

// ── CROP AUTO-FILL ────────────────────────────────────────────────
const CROP_OPTS = {
  rice:         {N:80, P:50, K:40, T:25, H:82, PH:65, R:2000},
  maize:        {N:80, P:44, K:35, T:24, H:65, PH:66, R:650},
  chickpea:     {N:20, P:60, K:30, T:21, H:22, PH:72, R:400},
  kidneybeans:  {N:25, P:60, K:30, T:21, H:22, PH:62, R:400},
  pigeonpeas:   {N:25, P:60, K:30, T:24, H:40, PH:62, R:800},
  mothbeans:    {N:25, P:60, K:30, T:32, H:35, PH:53, R:300},
  mungbean:     {N:25, P:60, K:30, T:30, H:40, PH:66, R:600},
  blackgram:    {N:25, P:60, K:30, T:30, H:72, PH:62, R:750},
  lentil:       {N:25, P:60, K:30, T:20, H:43, PH:70, R:325},
  pomegranate:  {N:25, P:25, K:60, T:28, H:37, PH:65, R:750},
  banana:       {N:100,P:75, K:175,T:30, H:82, PH:62, R:1600},
  mango:        {N:25, P:20, K:45, T:31, H:65, PH:65, R:900},
  grapes:       {N:25, P:25, K:55, T:23, H:72, PH:60, R:950},
  watermelon:   {N:100,P:30, K:60, T:32, H:87, PH:62, R:500},
  muskmelon:    {N:100,P:30, K:60, T:32, H:92, PH:62, R:275},
  apple:        {N:10, P:125,K:150,T:22, H:92, PH:65, R:1250},
  orange:       {N:10, P:20, K:12, T:25, H:92, PH:68, R:1850},
  papaya:       {N:50, P:30, K:50, T:33, H:92, PH:68, R:2000},
  coconut:      {N:20, P:20, K:40, T:30, H:92, PH:65, R:2000},
  cotton:       {N:120,P:50, K:30, T:28, H:85, PH:70, R:950},
  jute:         {N:80, P:50, K:50, T:31, H:80, PH:70, R:1600},
  coffee:       {N:100,P:25, K:45, T:22, H:60, PH:63, R:2250},
  wheat:        {N:80, P:45, K:45, T:18, H:60, PH:66, R:700},
};

function onCropChange() {
  const crop = document.getElementById('cropSelect').value;
  if (!crop || !CROP_OPTS[crop]) return;
  const o = CROP_OPTS[crop];
  setSlider('sN', o.N, 'vN'); setSlider('sP', o.P, 'vP'); setSlider('sK', o.K, 'vK');
  setSlider('sT', o.T, 'vT'); setSlider('sH', o.H, 'vH');
  setSlider('sPH', o.PH, 'vPH', true);
  setSlider('sR', o.R, 'vR');
}

function setSlider(id, val, vid, isDecimal = false) {
  const el = document.getElementById(id);
  el.value = val;
  const pct = ((val - el.min) / (el.max - el.min)) * 100;
  el.style.setProperty('--p', pct + '%');
  document.getElementById(vid).textContent = isDecimal ? (val / 10).toFixed(1) : val;
}

// ── MODEL SELECT ──────────────────────────────────────────────────
function selectModel(btn) {
  document.querySelectorAll('.mtab').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  activeModel = btn.dataset.model;
  updateMetricsDisplay(activeModel);
}

function updateMetricsDisplay(model) {
  if (!META.metrics) return;
  const keyMap = { rf: 'Random Forest', gb: 'Gradient Boosting', lr: 'Ridge Regression' };
  const m = META.metrics[keyMap[model]] ?? {};
  setText('mR2',   m.r2   ?? '—');
  setText('mMAE',  m.mae  ?? '—');
  setText('mRMSE', m.rmse ?? '—');
}

// ── PREDICTION ────────────────────────────────────────────────────
async function runPredict() {
  const crop = document.getElementById('cropSelect').value;
  if (!crop) { toast('Please select a crop first'); return; }

  const btn = document.getElementById('predictBtn');
  btn.innerHTML = '<span class="spinner"></span> Running model...';
  btn.disabled = true;

  const body = {
    crop,
    N:           +document.getElementById('sN').value,
    P:           +document.getElementById('sP').value,
    K:           +document.getElementById('sK').value,
    temperature: +document.getElementById('sT').value,
    humidity:    +document.getElementById('sH').value,
    ph:          +document.getElementById('sPH').value / 10,
    rainfall:    +document.getElementById('sR').value,
    model:       activeModel,
  };

  try {
    const res  = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const data = await res.json();

    if (data.error) { toast('Error: ' + data.error); return; }

    lastResult = data;
    showResult(data);
    showAdvisory(data);
    addHistory(crop, body, data);
    updateSCCalc();
    if (activeChart === 'history') renderChart('history');
    toast('Prediction complete ✓');
  } catch (e) {
    toast('Server error — is Flask running?');
    console.error(e);
  } finally {
    btn.innerHTML = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg> Predict Yield`;
    btn.disabled = false;
  }
}

function showResult(data) {
  const modelVal = activeModel === 'gb' ? data.gb : activeModel === 'lr' ? data.lr : data.rf;

  document.getElementById('resultPlaceholder').style.display = 'none';
  const rm = document.getElementById('resultMain');
  rm.style.display = 'block';

  const ry = document.getElementById('resultYield');
  ry.textContent = modelVal.toFixed(3);
  ry.classList.remove('show');
  requestAnimationFrame(() => ry.classList.add('show'));

  document.getElementById('confFill').style.width = data.confidence + '%';
  document.getElementById('confPct').textContent  = data.confidence + '%';
  document.getElementById('resultRange').textContent =
    `±${data.pred_std.toFixed(3)} t/ha  (tree std dev)`;

  // Model comparison bars
  const maxV = Math.max(data.rf, data.gb, Math.max(data.lr, 0.01));
  document.getElementById('modelComp').innerHTML = `
    <div class="comp-row"><span class="comp-name">Random Forest</span><div class="comp-bw"><div class="comp-b" id="cb-rf" style="background:#3B7A57;width:0%"></div></div><span class="comp-val">${data.rf.toFixed(3)} t/ha</span></div>
    <div class="comp-row"><span class="comp-name">Grad. Boosting</span><div class="comp-bw"><div class="comp-b" id="cb-gb" style="background:#D4A843;width:0%"></div></div><span class="comp-val">${data.gb.toFixed(3)} t/ha</span></div>
    <div class="comp-row"><span class="comp-name">Ridge Reg.</span><div class="comp-bw"><div class="comp-b" id="cb-lr" style="background:#8B6914;width:0%"></div></div><span class="comp-val">${data.lr.toFixed(3)} t/ha</span></div>
  `;
  setTimeout(() => {
    document.getElementById('cb-rf').style.width = (data.rf / maxV * 100) + '%';
    document.getElementById('cb-gb').style.width = (data.gb / maxV * 100) + '%';
    document.getElementById('cb-lr').style.width = (Math.max(data.lr,0) / maxV * 100) + '%';
  }, 80);
}

// ── SUPPLY CHAIN ADVISORY ─────────────────────────────────────────
function showAdvisory(data) {
  const banner = document.getElementById('advisoryBanner');
  banner.style.display = 'flex';
  banner.className = 'advisory-banner';

  const cropName = cap(data.crop);
  const rf = data.rf;
  const avg = data.avg_yield;
  const gap = data.gap_pct;
  const gapAbs = Math.abs(gap);

  let icon, title, msg, gapLabel, cls;

  if (data.advisory === 'above_average') {
    icon = '📈'; cls = 'above';
    title = `${cropName} yield forecast above average`;
    msg   = `Predicted yield of <strong>${rf.toFixed(3)} t/ha</strong> is ${gapAbs}% above the historical average (${avg.toFixed(2)} t/ha). <strong>Supply chain action:</strong> consider pre-booking storage capacity and transport logistics now to avoid bottlenecks during bumper harvest.`;
    gapLabel = `+${gap}% vs avg`;
  } else if (data.advisory === 'below_average') {
    icon = '⚠️'; cls = 'below';
    title = `${cropName} yield forecast below average — supply risk`;
    msg   = `Predicted yield of <strong>${rf.toFixed(3)} t/ha</strong> is ${gapAbs}% below the historical average (${avg.toFixed(2)} t/ha). <strong>Supply chain action:</strong> review buffer stock levels, activate secondary suppliers, and consider early procurement to hedge against shortfall.`;
    gapLabel = `${gap}% vs avg`;
  } else {
    icon = '✅'; cls = 'on_track';
    title = `${cropName} yield on track — supply chain stable`;
    msg   = `Predicted yield of <strong>${rf.toFixed(3)} t/ha</strong> aligns with the historical average (${avg.toFixed(2)} t/ha). <strong>Supply chain action:</strong> standard procurement planning applies. Monitor confidence interval ±${data.pred_std.toFixed(3)} for variance.`;
    gapLabel = `${gap > 0 ? '+' : ''}${gap}% vs avg`;
  }

  banner.classList.add(cls);
  document.getElementById('advisoryIcon').textContent  = icon;
  document.getElementById('advisoryTitle').textContent = title;
  document.getElementById('advisoryMsg').innerHTML     = msg;
  document.getElementById('advisoryGap').textContent   = gapLabel;

  // Detailed supply chain insights
  const area  = +document.getElementById('sArea').value;
  const price = +document.getElementById('sPrice').value;
  const totalTonnes = (rf * area).toFixed(1);
  const revenue = ((rf * area * price) / 1000).toFixed(1);

  document.getElementById('scPanel').innerHTML = `
    <div class="sc-insight ${data.advisory === 'below_average' ? 'alert' : ''}">
      <div class="sc-insight-icon">🌍</div>
      <div class="sc-insight-text">
        <strong>Yield forecast:</strong> ${rf.toFixed(3)} t/ha with ${data.confidence}% confidence.
        Environmental complexity score: rainfall ${document.getElementById('sR').value}mm,
        temp ${document.getElementById('sT').value}°C, humidity ${document.getElementById('sH').value}%
        — ${data.confidence >= 88 ? 'conditions are near-optimal for this crop.' : 'conditions deviate from optimum; forecast uncertainty is elevated.'}
      </div>
    </div>
    <div class="sc-insight ${data.advisory === 'above_average' ? '' : 'warning'}">
      <div class="sc-insight-icon">📦</div>
      <div class="sc-insight-text">
        <strong>Procurement signal:</strong>
        ${data.advisory === 'above_average'
          ? `Surplus expected. Recommend increasing downstream storage allocation by ~${gapAbs}% and alerting distribution partners of higher inbound volumes.`
          : data.advisory === 'below_average'
          ? `Shortfall risk. Activate contingency procurement. Consider forward contracts to lock price before market reacts to reduced supply.`
          : `Yield aligned with forecast. Standard replenishment orders apply. No buffer adjustment needed at this time.`}
      </div>
    </div>
    <div class="sc-insight">
      <div class="sc-insight-icon">📉</div>
      <div class="sc-insight-text">
        <strong>Model agreement:</strong> RF=${data.rf.toFixed(3)}, GB=${data.gb.toFixed(3)}, Ridge=${data.lr.toFixed(3)} t/ha.
        ${Math.abs(data.rf - data.gb) < 0.3
          ? 'High model consensus — prediction reliability is strong.'
          : 'Model spread is notable — treat as a range estimate rather than a point forecast.'}
      </div>
    </div>
  `;

  document.getElementById('scCalc').style.display = 'block';
  updateSCCalc();
}

function updateSCCalc() {
  if (!lastResult) return;
  const area   = +document.getElementById('sArea').value;
  const price  = +document.getElementById('sPrice').value;
  const rf     = lastResult.rf;
  const tonnes = rf * area;
  const rev    = tonnes * price;
  document.getElementById('scCalc').innerHTML = `
    <div class="sc-calc-row"><span>Predicted yield / ha</span><span>${rf.toFixed(3)} t</span></div>
    <div class="sc-calc-row"><span>Farm area</span><span>${area} ha</span></div>
    <div class="sc-calc-row"><span>Total expected harvest</span><span>${tonnes.toFixed(1)} t</span></div>
    <div class="sc-calc-row"><span>Market price</span><span>$${price}/t</span></div>
    <div class="sc-calc-row"><span>Estimated revenue</span><span>$${(rev/1000).toFixed(1)}K</span></div>
  `;
}

// ── HISTORY ───────────────────────────────────────────────────────
function addHistory(crop, body, data) {
  history.unshift({ crop, N: body.N, T: body.temperature, R: body.rainfall, rf: data.rf, color: CROP_COLORS[crop] || '#888' });
  if (history.length > 12) history.pop();
  renderHistory();
}

function renderHistory() {
  const list = document.getElementById('historyList');
  if (!history.length) { list.innerHTML = '<div class="empty-msg">No predictions yet.</div>'; return; }
  list.innerHTML = history.map(h => `
    <div class="history-item">
      <div>
        <div class="hist-crop"><span class="hist-dot" style="background:${h.color}"></span>${cap(h.crop)}</div>
        <div class="hist-params">N=${h.N} · T=${h.T}°C · R=${h.R}mm</div>
      </div>
      <div><div class="hist-yield">${h.rf.toFixed(3)}</div><div class="hist-unit">t/ha</div></div>
    </div>`).join('');
}

function clearHistory() { history = []; renderHistory(); renderChart('history'); }

// ── CHARTS ────────────────────────────────────────────────────────
function switchChart(type, btn) {
  activeChart = type;
  document.querySelectorAll('.ctab').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderChart(type);
}

function renderChart(type) {
  const ctx = document.getElementById('mainChart').getContext('2d');
  if (chartInst) { chartInst.destroy(); chartInst = null; }

  let cfg;
  if (type === 'yield')   cfg = buildYieldChart();
  else if (type === 'fi') cfg = buildFIChart();
  else if (type === 'models') cfg = buildModelsChart();
  else                    cfg = buildHistoryChart();

  chartInst = new Chart(ctx, cfg);
}

function buildYieldChart() {
  const stats  = META.crop_stats ?? {};
  const crops  = Object.keys(stats).sort();
  const means  = crops.map(c => +(stats[c].mean ?? 0).toFixed(2));
  const colors = crops.map(c => (CROP_COLORS[c] ?? '#888') + 'CC');
  return {
    type: 'bar',
    data: { labels: crops.map(cap), datasets: [{ label: 'Avg yield (t/ha)', data: means, backgroundColor: colors, borderRadius: 5, borderSkipped: false }] },
    options: { responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: { ticks: { color: '#7A6A58', callback: v => v + ' t/ha' }, grid: { color: 'rgba(92,61,46,0.07)' } },
        x: { ticks: { color: '#7A6A58', maxRotation: 40, font: { size: 10 } }, grid: { display: false } }
      }
    }
  };
}

function buildFIChart() {
  const fi = META.feature_importance ?? {};
  const items = Object.entries(fi)
    .map(([k, v]) => ({ label: FI_LABELS[k] ?? k, v: +(v * 100).toFixed(1), color: '#3B7A57' }))
    .sort((a, b) => b.v - a.v);
  const colors = ['#3B7A57','#534AB7','#D4A843','#6BAF8A','#C4A35A','#F5A623','#A0522D','#BDB76B'];
  return {
    type: 'bar',
    data: { labels: items.map(i => i.label), datasets: [{ data: items.map(i => i.v), backgroundColor: colors.slice(0, items.length).map(c => c + 'CC'), borderRadius: 5, borderSkipped: false }] },
    options: { indexAxis: 'y', responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: '#7A6A58', callback: v => v + '%' }, grid: { color: 'rgba(92,61,46,0.07)' } },
        y: { ticks: { color: '#7A6A58', font: { size: 12 } }, grid: { display: false } }
      }
    }
  };
}

function buildModelsChart() {
  const m = META.metrics ?? {};
  const keys = ['Random Forest', 'Gradient Boosting', 'Ridge Regression'];
  return {
    type: 'bar',
    data: { labels: keys,
      datasets: [
        { label: 'R²',   data: keys.map(k => m[k]?.r2  ?? 0), backgroundColor: ['#3B7A57BB','#D4A843BB','#8B6914BB'], borderRadius: 5, borderSkipped: false },
      ]
    },
    options: { responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: { min: 0, max: 1.05, ticks: { color: '#7A6A58' }, grid: { color: 'rgba(92,61,46,0.07)' } },
        x: { ticks: { color: '#7A6A58' }, grid: { display: false } }
      }
    }
  };
}

function buildHistoryChart() {
  if (!history.length) return {
    type: 'bar',
    data: { labels: ['No data'], datasets: [{ data: [0], backgroundColor: '#ddd' }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } }
  };
  const rev = [...history].reverse();
  return {
    type: 'line',
    data: {
      labels: rev.map((_, i) => `Run ${i + 1}`),
      datasets: [{
        label: 'Predicted (t/ha)',
        data: rev.map(h => h.rf),
        borderColor: '#3B7A57',
        backgroundColor: 'rgba(59,122,87,.1)',
        pointBackgroundColor: rev.map(h => h.color),
        pointRadius: 6, fill: true, tension: 0.4,
      }]
    },
    options: { responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: { ticks: { color: '#7A6A58', callback: v => v + ' t/ha' }, grid: { color: 'rgba(92,61,46,0.07)' } },
        x: { ticks: { color: '#7A6A58' }, grid: { display: false } }
      }
    }
  };
}

// ── CSV UPLOAD ────────────────────────────────────────────────────
async function handleCSVUpload(input) {
  const file = input.files[0];
  if (!file) return;
  await uploadCSV(file);
  input.value = '';
}

async function uploadCSV(file) {
  const bar     = document.getElementById('uploadBar');
  const barFill = document.getElementById('uploadBarFill');
  bar.classList.add('active');
  barFill.style.width = '20%';
  toast('Uploading & training on ' + file.name + '...');

  const fd = new FormData();
  fd.append('file', file);

  try {
    barFill.style.width = '60%';
    const res  = await fetch('/upload', { method: 'POST', body: fd });
    barFill.style.width = '90%';
    const data = await res.json();

    if (data.error) { toast('Upload error: ' + data.error); return; }

    META = data.meta;
    applyMeta();
    renderChart(activeChart);
    barFill.style.width = '100%';
    toast(`✅ Retrained on ${data.meta.dataset_size} samples · R²=${data.meta.metrics['Random Forest']?.r2}`);
  } catch (e) {
    toast('Upload failed — is Flask running?');
    console.error(e);
  } finally {
    setTimeout(() => { bar.classList.remove('active'); barFill.style.width = '0%'; }, 800);
  }
}

// ── DRAG & DROP CSV ───────────────────────────────────────────────
function setupDragDrop() {
  const overlay = document.createElement('div');
  overlay.className = 'drop-overlay';
  overlay.innerHTML = '<div class="drop-box">Drop CSV to retrain<p>Kaggle crop recommendation format</p></div>';
  document.body.appendChild(overlay);

  let dragCount = 0;
  document.addEventListener('dragenter', e => { e.preventDefault(); dragCount++; if (dragCount === 1) overlay.classList.add('show'); });
  document.addEventListener('dragleave', e => { dragCount--; if (dragCount === 0) overlay.classList.remove('show'); });
  document.addEventListener('dragover', e => e.preventDefault());
  document.addEventListener('drop', async e => {
    e.preventDefault(); dragCount = 0; overlay.classList.remove('show');
    const file = e.dataTransfer?.files[0];
    if (file?.name.endsWith('.csv')) await uploadCSV(file);
    else toast('Please drop a .csv file');
  });
}

// ── STATUS ────────────────────────────────────────────────────────
function setStatus(state, text) {
  document.getElementById('modelStatus').querySelector('.status-dot').className = 'status-dot ' + state;
  document.getElementById('modelStatusText').textContent = text;
}

// ── UTILS ─────────────────────────────────────────────────────────
function setText(id, val)   { const el = document.getElementById(id); if (el) el.textContent = val; }
function cap(s)             { return s ? s.charAt(0).toUpperCase() + s.slice(1) : s; }

function toast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('on');
  clearTimeout(t._t);
  t._t = setTimeout(() => t.classList.remove('on'), 2800);
}
