import {
  BrowserDualScopeEngine,
  detectInternalLiquidity,
  parseStatementText,
} from "./engine.js";

const engine = new BrowserDualScopeEngine();

const PRESETS = [
  { label: "Conad Superstore", desc: "CONAD SUPERSTORE BOLOGNA", amt: 41.20, dir: "OUT" },
  { label: "Parafarmacia Conad", desc: "PARAFARMACIA CONAD BOLOGNA", amt: 14.50, dir: "OUT" },
  { label: "Conad Self 24h Fuel", desc: "CONAD SELF 24H CARBURANTI BOLOGNA", amt: 55.00, dir: "OUT" },
  { label: "PayPal *Uber Eats", desc: "PAYPAL *UBER EATS MILANO", amt: 19.80, dir: "OUT" },
  { label: "SDD Enel Energia", desc: "ADDEBITO SDD ENEL ENERGIA LUCE", amt: 112.00, dir: "OUT" },
  { label: "Tabaccheria (Dual-Scope)", desc: "POS TABACCHERIA CENTRALE IQOS ROMA", amt: 6.50, dir: "OUT" },
  { label: "Salary (Inflow)", desc: "BONIFICO STIPENDIO ACME S.P.A.", amt: 2150.00, dir: "IN" },
  { label: "Unknown Local Merchant", desc: "POS DA MARIO 99812 MILANO", amt: 28.00, dir: "OUT" },
];

const $ = (id) => document.getElementById(id);

function setStatus(pct, text) {
  $("status-text").textContent = text;
  $("status-pct").textContent = `${pct}%`;
  $("progress-fill").style.width = `${pct}%`;
}

function populateCategorySelect(selectEl, lang) {
  selectEl.innerHTML = "";
  for (const m of engine.allMicros) {
    const opt = document.createElement("option");
    opt.value = m;
    opt.textContent = `${engine.getLabel(m, lang, "analytical")} (${m})`;
    selectEl.appendChild(opt);
  }
}

function renderDualScopeToggles() {
  const lang = $("lang-select").value;
  const grid = $("dual-scope-grid");
  grid.innerHTML = "";
  for (const m of engine.allMicros) {
    const label = document.createElement("label");
    label.className = "toggle-item";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = engine.isCategoryEnabled(m);
    cb.addEventListener("change", () => {
      engine.setCategoryEnabled(m, cb.checked);
      updateMemoryCounters();
    });
    const span = document.createElement("span");
    span.textContent = engine.getLabel(m, lang, "analytical");
    label.appendChild(cb);
    label.appendChild(span);
    grid.appendChild(label);
  }
}

function updateMemoryCounters() {
  const rules = Object.keys(engine.memory.exactRules).length;
  const protos = Object.keys(engine.memory.userPrototypes).length;
  const folds = Object.keys(engine.memory.foldIns).length;
  const disabled = engine.memory.disabledCategories.length;
  $("memory-summary").textContent =
    `Local memory: ${rules} exact rules (L0) · ${protos} prototypes (L1) · ${folds} fold-ins · ${disabled} disabled categories`;
}

async function runSinglePredict() {
  if (!engine.session) return;
  const desc = $("tx-desc").value.trim();
  if (!desc) return;
  const amt = parseFloat($("tx-amount").value) || 0;
  const dir = $("tx-dir").value;
  const mode = $("mode-select").value;
  const lang = $("lang-select").value;

  $("predict-btn").disabled = true;
  try {
    const res = await engine.categorize(desc, amt, dir, { mode, lang });
    $("result-card").style.display = "block";
    $("res-badge").className = `badge badge-${res.status}`;
    $("res-badge").textContent = res.status;

    const headline =
      res.status === "SUGGEST_MISSING_CATEGORY"
        ? `Suggest enabling: ${engine.getLabel(res.suggestedCategory, lang, "analytical")} (${res.suggestedCategory})`
        : res.status === "ASK_USER_HITL"
        ? `Low confidence — Top guess: ${res.displayLabel} (${res.microCategory})`
        : `${res.displayLabel} (${res.displayCategory})`;
    $("res-title").textContent = headline;

    $("res-meta").innerHTML = `
      <span>Input: <code>${res.formatted}</code></span>
      <span>Key: <code>${res.merchantKey || "-"}</code></span>
      <span>Source: <code>${res.source}</code></span>
      <span>Confidence: <strong>${res.confidence.toFixed(3)}</strong> (margin ${res.margin.toFixed(3)})</span>
      <span>WASM Latency: <strong>${res.latencyMs.toFixed(1)} ms</strong></span>
    `;

    // Top-5 bars
    const barsEl = $("res-bars");
    barsEl.innerHTML = "";
    res.topK.forEach(([cat, sc], idx) => {
      const pct = Math.max(0, Math.min(100, Math.round(sc * 100)));
      const row = document.createElement("div");
      row.className = "bar-row";
      row.innerHTML = `
        <span>${engine.getLabel(cat, lang, "analytical")}</span>
        <div class="bar-track"><div class="bar-fill ${idx === 0 ? "top" : ""}" style="width:${pct}%"></div></div>
        <strong>${sc.toFixed(3)}</strong>
      `;
      barsEl.appendChild(row);
    });

    // Missing category actions
    const suggestActions = $("suggest-actions");
    if (res.status === "SUGGEST_MISSING_CATEGORY" && res.suggestedCategory) {
      suggestActions.style.display = "flex";
      suggestActions.dataset.suggested = res.suggestedCategory;
    } else {
      suggestActions.style.display = "none";
    }

    // Preselect top guess in feedback dropdown
    $("feedback-select").value = res.microCategory;
    updateMemoryCounters();
  } finally {
    $("predict-btn").disabled = false;
  }
}

async function analyzeStatementText(csvText, sourceLabel) {
  if (!engine.session) return;
  const rows = parseStatementText(csvText);
  const owner = $("owner-name").value.trim();
  const mode = $("mode-select").value;
  const lang = $("lang-select").value;

  const active = [];
  const filtered = [];
  for (const r of rows) {
    if (r.state && r.state !== "COMPLETED" && r.state !== "COMPLETATO") {
      filtered.push({ ...r, reason: r.state });
      continue;
    }
    const liq = detectInternalLiquidity(r.description, r.txType, r.product, owner);
    if (liq) {
      filtered.push({ ...r, reason: liq });
      continue;
    }
    active.push(r);
  }

  $("batch-progress").textContent = `Classifying ${active.length} active transactions in browser WASM (${filtered.length} internal/void filtered)...`;
  const t0 = performance.now();
  const classified = [];
  for (let i = 0; i < active.length; i++) {
    const tx = active[i];
    const res = await engine.categorize(tx.description, tx.amount, tx.direction, { mode, lang });
    classified.push({ tx, res });
    if (i % 10 === 0 || i === active.length - 1) {
      $("batch-progress").textContent = `Classified ${i + 1}/${active.length} (${sourceLabel})...`;
      await new Promise((r) => setTimeout(r, 0));
    }
  }
  const elapsedSec = (performance.now() - t0) / 1000;
  const txPerSec = active.length / Math.max(elapsedSec, 0.001);

  let totalOut = 0;
  let totalIn = 0;
  const macroTotals = new Map();
  for (const { tx, res } of classified) {
    if (tx.direction === "IN") {
      totalIn += tx.amount;
    } else {
      totalOut += tx.amount;
      const key =
        res.status === "ASK_USER_HITL"
          ? "Uncategorized / HITL"
          : engine.meta.macro_labels[lang][res.macroCategory] || res.macroCategory;
      macroTotals.set(key, (macroTotals.get(key) || 0) + tx.amount);
    }
  }

  $("batch-results").style.display = "block";
  $("kpi-total").textContent = `${rows.length} rows (${filtered.length} filtered)`;
  $("kpi-out").textContent = `€${totalOut.toFixed(2)}`;
  $("kpi-in").textContent = `€${totalIn.toFixed(2)}`;
  $("kpi-speed").textContent = `${txPerSec.toFixed(1)} tx/s (${(elapsedSec * 1000).toFixed(0)} ms)`;

  // Macro breakdown bars
  const sortedMacros = Array.from(macroTotals.entries()).sort((a, b) => b[1] - a[1]);
  const maxMacro = sortedMacros[0]?.[1] || 1;
  const macroEl = $("macro-bars");
  macroEl.innerHTML = "";
  for (const [label, amt] of sortedMacros) {
    const pct = Math.round((amt / maxMacro) * 100);
    const share = totalOut > 0 ? ((amt / totalOut) * 100).toFixed(1) : "0.0";
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <span>${label}</span>
      <div class="bar-track"><div class="bar-fill top" style="width:${pct}%"></div></div>
      <strong>€${amt.toFixed(0)} (${share}%)</strong>
    `;
    macroEl.appendChild(row);
  }

  // Table rows (first 60)
  const tbody = $("batch-tbody");
  tbody.innerHTML = "";
  for (const { tx, res } of classified.slice(0, 60)) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${tx.description.slice(0, 48)}</td>
      <td>${tx.direction === "IN" ? "+" : "−"}€${tx.amount.toFixed(2)}</td>
      <td>${res.displayLabel}</td>
      <td>${res.confidence.toFixed(3)}</td>
      <td><span class="badge badge-${res.status}">${res.status}</span></td>
    `;
    tbody.appendChild(tr);
  }
  $("batch-progress").textContent = `Done: ${active.length} active transactions classified locally in ${(elapsedSec * 1000).toFixed(0)} ms.`;
}

function wireUI() {
  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(btn.dataset.tab).classList.add("active");
    });
  });

  // Presets
  const presetsEl = $("presets");
  for (const p of PRESETS) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "preset-pill";
    b.textContent = p.label;
    b.addEventListener("click", () => {
      $("tx-desc").value = p.desc;
      $("tx-amount").value = p.amt.toFixed(2);
      $("tx-dir").value = p.dir;
      runSinglePredict();
    });
    presetsEl.appendChild(b);
  }

  $("predict-btn").addEventListener("click", runSinglePredict);
  $("tx-desc").addEventListener("keydown", (e) => {
    if (e.key === "Enter") runSinglePredict();
  });

  $("lang-select").addEventListener("change", () => {
    populateCategorySelect($("feedback-select"), $("lang-select").value);
    renderDualScopeToggles();
    if ($("result-card").style.display === "block") runSinglePredict();
  });

  $("teach-btn").addEventListener("click", async () => {
    const target = $("feedback-select").value;
    await engine.recordFeedback($("tx-desc").value, parseFloat($("tx-amount").value) || 0, $("tx-dir").value, target);
    updateMemoryCounters();
    await runSinglePredict();
  });

  $("reset-memory-btn").addEventListener("click", () => {
    engine.resetMemory();
    renderDualScopeToggles();
    updateMemoryCounters();
    if ($("result-card").style.display === "block") runSinglePredict();
  });

  $("enable-suggested-btn").addEventListener("click", () => {
    const sug = $("suggest-actions").dataset.suggested;
    if (sug) {
      engine.setCategoryEnabled(sug, true);
      renderDualScopeToggles();
      updateMemoryCounters();
      runSinglePredict();
    }
  });

  $("fold-suggested-btn").addEventListener("click", () => {
    const sug = $("suggest-actions").dataset.suggested;
    if (sug) {
      engine.addFoldIn(sug, "leisure_entertainment");
      updateMemoryCounters();
      runSinglePredict();
    }
  });

  $("demo-disable-tobacco-btn").addEventListener("click", () => {
    engine.setCategoryEnabled("vices_tobacco", false);
    renderDualScopeToggles();
    updateMemoryCounters();
    document.querySelector('[data-tab="tab-single"]').click();
    $("tx-desc").value = "POS TABACCHERIA CENTRALE IQOS ROMA";
    $("tx-amount").value = "6.50";
    $("tx-dir").value = "OUT";
    runSinglePredict();
  });

  // Batch upload & demo statement
  $("dropzone").addEventListener("click", () => $("file-input").click());
  $("file-input").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    await analyzeStatementText(text, file.name);
  });

  $("load-sample-btn").addEventListener("click", async () => {
    for (const url of ["./sample_statement.tsv", "../data/sample_statement.tsv"]) {
      const resp = await fetch(url);
      if (resp.ok) {
        const text = await resp.text();
        await analyzeStatementText(text, "sample_statement.tsv");
        return;
      }
    }
    $("batch-progress").textContent = "Could not fetch sample_statement.tsv.";
  });
}

async function boot() {
  wireUI();
  try {
    await engine.init(setStatus);
    populateCategorySelect($("feedback-select"), $("lang-select").value);
    renderDualScopeToggles();
    updateMemoryCounters();
    $("predict-btn").disabled = false;
    $("load-sample-btn").disabled = false;
    await runSinglePredict();
  } catch (err) {
    setStatus(0, `Error loading ONNX model: ${err.message}`);
    console.error(err);
  }
}

boot();
