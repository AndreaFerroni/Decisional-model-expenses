/**
 * On-Device Dual-Scope Expense Categorizer Engine for Browser (ONNX Runtime Web WASM).
 * Mirrors `src/expense_categorizer/{preprocessing,engine,parsers,memory}.py`.
 */
import { UnigramTokenizer } from "./tokenizer_unigram.js";

const STORAGE_KEY = "expense_categorizer_v1_memory";
const CACHE_NAME = "expense-categorizer-onnx-v1";

export function amountToBucket(amount) {
  const a = Math.abs(Number(amount) || 0);
  if (a < 5) return "MICRO";
  if (a < 25) return "SMALL";
  if (a < 120) return "MED";
  if (a < 500) return "LARGE";
  return "XL";
}

export function formatTransactionInput(description, amount, direction = "OUT") {
  const dir = String(direction || "OUT").toUpperCase() === "IN" ? "IN" : "OUT";
  const bucket = amountToBucket(amount);
  const clean = String(description || "").trim().replace(/\s+/g, " ");
  return `[${dir} | ${bucket}] ${clean}`;
}

export function normalizeMerchantKey(description) {
  let s = String(description || "").toLowerCase();
  const prefixes = [
    /^pagamento\s+(?:pos\s+)?(?:carta\s+)?(?:n\.\s*)?(?:\*+\d+\s+)?(?:presso\s+)?/i,
    /^addebito\s+(?:diretto\s+)?(?:sepa\s+)?(?:sdd\s+)?(?:core\s+)?(?:a\s+favore\s+di\s+)?/i,
    /^disposizione\s+bonifico\s+(?:sepa\s+)?(?:a\s+)?/i,
    /^bonifico\s+(?:sepa\s+)?(?:a\s+|da\s+)?/i,
    /^(?:paypal|stripe|sumup|satispay|sq|izettle|klarna|apple\s+pay|google\s+pay)\s*\*+\s*/i,
    /^pos\s+/i,
  ];
  for (const rx of prefixes) {
    s = s.replace(rx, "");
  }
  s = s.replace(/\*+\d+/g, " ");
  s = s.replace(/\b\d{4,}\b/g, " ");
  s = s.replace(/[^a-z0-9àèéìòù\s]/gi, " ");
  s = s.replace(/\s+/g, " ").trim();
  const tokens = s.split(" ").filter(Boolean);
  while (tokens.length > 1 && /^[a-z]{2}$/.test(tokens[tokens.length - 1])) {
    tokens.pop();
  }
  return tokens.join(" ");
}

export function detectInternalLiquidity(desc, txType = "", product = "", ownerName = "") {
  const prodLow = String(product || "").trim().toLowerCase();
  const tipoLow = String(txType || "").trim().toLowerCase();
  const descLow = String(desc || "").trim().toLowerCase().replace(/\s+/g, " ");

  if (["risparmi", "savings", "pocket", "pockets", "vault", "vaults"].includes(prodLow)) {
    return "FILTERED_SAVINGS";
  }

  const pocketKws = [
    "fondi monetari flessibili", "fondo emergenza", "da pocket", "su pocket",
    "prelievo da pocket", "flexible cash funds", "to pocket", "from pocket",
    "to vault", "from vault",
  ];
  if (pocketKws.some((kw) => descLow.includes(kw))) {
    return "FILTERED_POCKET_OR_MMF";
  }

  if (
    ["prelievo", "atm", "cash withdrawal"].includes(tipoLow) ||
    ["prelievo di contanti", "prelievo atm", "prelievo bancomat", "atm withdrawal"].some((kw) => descLow.includes(kw))
  ) {
    return "FILTERED_ATM_WITHDRAWAL";
  }

  if (
    ["ricarica", "top-up", "topup"].includes(tipoLow) &&
    !["pagamento da", "payment from", "rimborso", "refund", "stipendio", "salary"].some((kw) => descLow.includes(kw))
  ) {
    return "FILTERED_SELF_TOPUP";
  }

  if (
    ["giroconto interno", "giroconto tra conti", "trasferimento tra conti propri", "internal transfer"].some((kw) =>
      descLow.includes(kw)
    )
  ) {
    return "FILTERED_INTERNAL_TRANSFER";
  }

  const ownerClean = String(ownerName || "").trim().toLowerCase().replace(/\s+/g, " ");
  if (ownerClean.length >= 3) {
    const selfPatterns = [
      `to ${ownerClean}`, `a ${ownerClean}`, `from ${ownerClean}`,
      `da ${ownerClean}`, `pagamento da ${ownerClean}`,
    ];
    if (selfPatterns.some((pat) => descLow.includes(pat))) {
      return "FILTERED_SELF_TRANSFER";
    }
  }
  return null;
}

export function parseEuropeanAmount(raw) {
  let txt = String(raw || "").trim().replace(/\u00a0/g, "").replace(/\s+/g, "");
  if (!txt) return null;
  if (txt.includes(",") && txt.includes(".")) {
    if (txt.lastIndexOf(",") > txt.lastIndexOf(".")) {
      txt = txt.replace(/\./g, "").replace(",", ".");
    } else {
      txt = txt.replace(/,/g, "");
    }
  } else if (txt.includes(",")) {
    txt = txt.replace(",", ".");
  }
  txt = txt.replace(/[€$£]/g, "");
  const n = Number(txt);
  return Number.isFinite(n) ? n : null;
}

function splitDelimitedLine(line, delim) {
  const out = [];
  let cur = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === delim && !inQuotes) {
      out.push(cur);
      cur = "";
    } else {
      cur += ch;
    }
  }
  out.push(cur);
  return out;
}

export function parseStatementText(text) {
  const lines = String(text || "").replace(/^\uFEFF/, "").split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length < 2) return [];
  const head = lines[0];
  let delim = ",";
  if ((head.match(/\t/g) || []).length >= (head.match(/,/g) || []).length && head.includes("\t")) {
    delim = "\t";
  } else if ((head.match(/;/g) || []).length > (head.match(/,/g) || []).length) {
    delim = ";";
  }

  const headers = splitDelimitedLine(head, delim).map((h) => h.trim().toLowerCase());
  const pick = (row, cands) => {
    for (const c of cands) {
      const idx = headers.indexOf(c);
      if (idx !== -1 && row[idx] !== undefined && row[idx].trim() !== "") {
        return row[idx].trim();
      }
    }
    return "";
  };

  const rows = [];
  for (let i = 1; i < lines.length; i++) {
    const cols = splitDelimitedLine(lines[i], delim);
    const desc = pick(cols, ["descrizione", "description", "causale", "merchant", "narrative", "memo"]);
    const rawAmt = pick(cols, ["importo", "amount", "valore", "value"]);
    const amt = parseEuropeanAmount(rawAmt);
    if (amt === null || !desc) continue;

    const txType = pick(cols, ["tipo", "type", "operazione"]);
    const product = pick(cols, ["prodotto", "product", "conto", "account"]);
    const state = (pick(cols, ["stato", "state", "status"]) || "COMPLETED").toUpperCase();
    const date = pick(cols, ["data di completamento", "completed date", "data di inizio", "started date", "data", "date"]);
    rows.push({
      date,
      description: desc,
      amount: Math.abs(amt),
      signedAmount: amt,
      direction: amt >= 0 ? "IN" : "OUT",
      txType,
      product,
      state,
    });
  }
  return rows;
}

async function fetchWithFallback(paths, onProgress = null, useCache = false) {
  let lastErr = null;
  for (const url of paths) {
    try {
      if (useCache && typeof caches !== "undefined") {
        const cache = await caches.open(CACHE_NAME);
        const cached = await cache.match(url);
        if (cached) {
          if (onProgress) onProgress(100, "Loaded from browser cache");
          return await cached.arrayBuffer();
        }
      }
      const resp = await fetch(url);
      if (!resp.ok) {
        lastErr = new Error(`HTTP ${resp.status} for ${url}`);
        continue;
      }
      if (!onProgress || !resp.body) {
        const buf = await resp.arrayBuffer();
        if (useCache && typeof caches !== "undefined") {
          const cache = await caches.open(CACHE_NAME);
          await cache.put(url, new Response(buf.slice(0)));
        }
        return buf;
      }
      const total = Number(resp.headers.get("content-length")) || 33660669;
      const reader = resp.body.getReader();
      const chunks = [];
      let received = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.length;
        const pct = Math.min(99, Math.round((received / total) * 100));
        onProgress(pct, `Downloading ONNX INT8 model (${(received / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB)`);
      }
      const merged = new Uint8Array(received);
      let offset = 0;
      for (const c of chunks) {
        merged.set(c, offset);
        offset += c.length;
      }
      if (useCache && typeof caches !== "undefined") {
        try {
          const cache = await caches.open(CACHE_NAME);
          await cache.put(url, new Response(merged.buffer.slice(0)));
        } catch {
          // Ignore cache quota errors
        }
      }
      onProgress(100, "Model downloaded");
      return merged.buffer;
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr || new Error("Failed to fetch asset");
}

function l2Normalize(vec) {
  let norm = 0;
  for (let i = 0; i < vec.length; i++) norm += vec[i] * vec[i];
  norm = Math.sqrt(norm) || 1e-12;
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] / norm;
  return out;
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export class BrowserDualScopeEngine {
  constructor() {
    this.session = null;
    this.tokenizer = null;
    this.meta = null;
    this.allMicros = [];
    this.protoMatrix = []; // Array of 53 Float32Array(384)
    this.thresholds = {
      auto_threshold: 0.35,
      suggest_threshold: 0.45,
      suggest_margin: 0.05,
      user_proto_threshold: 0.68,
    };
    this.memory = this._loadMemory();
  }

  _loadMemory() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        return {
          exactRules: parsed.exactRules || {},
          foldIns: parsed.foldIns || {},
          userPrototypes: parsed.userPrototypes || {},
          disabledCategories: parsed.disabledCategories || [],
        };
      }
    } catch {
      // ignore storage errors
    }
    return { exactRules: {}, foldIns: {}, userPrototypes: {}, disabledCategories: [] };
  }

  _saveMemory() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(this.memory));
    } catch {
      // ignore storage quota errors
    }
  }

  resetMemory() {
    this.memory = { exactRules: {}, foldIns: {}, userPrototypes: {}, disabledCategories: [] };
    this._saveMemory();
  }

  isCategoryEnabled(micro) {
    return !this.memory.disabledCategories.includes(micro);
  }

  setCategoryEnabled(micro, enabled) {
    const set = new Set(this.memory.disabledCategories);
    if (enabled) set.delete(micro);
    else set.add(micro);
    this.memory.disabledCategories = Array.from(set);
    this._saveMemory();
  }

  addFoldIn(sourceMicro, targetMicro) {
    this.memory.foldIns[sourceMicro] = targetMicro;
    this._saveMemory();
  }

  async init(onStatus) {
    if (typeof ort === "undefined") {
      throw new Error("ONNX Runtime Web (ort) failed to load from CDN.");
    }
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.simd = true;

    onStatus(5, "Loading taxonomy metadata & 30k tokenizer...");
    const [metaBuf, tokBuf, embBuf] = await Promise.all([
      fetchWithFallback(["./taxonomy_meta.json", "./docs/taxonomy_meta.json"]),
      fetchWithFallback(["./model/tokenizer.json", "../artifacts/onnx_int8/tokenizer.json"]),
      fetchWithFallback(["./model/taxonomy_embeddings.json", "../artifacts/onnx_int8/taxonomy_embeddings.json"]),
    ]);

    const dec = new TextDecoder("utf-8");
    this.meta = JSON.parse(dec.decode(metaBuf));
    this.tokenizer = new UnigramTokenizer(JSON.parse(dec.decode(tokBuf)));
    const embJson = JSON.parse(dec.decode(embBuf));

    if (embJson.calibrated_thresholds) {
      this.thresholds = { ...this.thresholds, ...embJson.calibrated_thresholds };
    }
    this.allMicros = this.meta.all_micros;
    this.protoMatrix = this.allMicros.map((m) => l2Normalize(new Float32Array(embJson.category_embeddings[m])));

    const modelBuf = await fetchWithFallback(
      ["./model/model_quantized_int8.onnx", "../artifacts/onnx_int8/model_quantized_int8.onnx"],
      (pct, msg) => onStatus(Math.max(10, Math.round(10 + pct * 0.8)), msg),
      true
    );

    onStatus(94, "Initializing ONNX Runtime WebAssembly session...");
    this.session = await ort.InferenceSession.create(new Uint8Array(modelBuf), {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    onStatus(100, "Ready — 100% On-Device WASM");
  }

  async encodeText(formattedText) {
    const ids = this.tokenizer.encode(formattedText, 64);
    const seqLen = ids.length;
    const inputIds = new BigInt64Array(seqLen);
    const attnMask = new BigInt64Array(seqLen);
    for (let i = 0; i < seqLen; i++) {
      inputIds[i] = BigInt(ids[i]);
      attnMask[i] = 1n;
    }
    const feeds = {
      input_ids: new ort.Tensor("int64", inputIds, [1, seqLen]),
      attention_mask: new ort.Tensor("int64", attnMask, [1, seqLen]),
    };
    const results = await this.session.run(feeds);
    const hidden = results.last_hidden_state.data; // Float32Array [1 * seqLen * 384]
    const dim = 384;
    const pooled = new Float32Array(dim);
    for (let t = 0; t < seqLen; t++) {
      const base = t * dim;
      for (let d = 0; d < dim; d++) {
        pooled[d] += hidden[base + d];
      }
    }
    for (let d = 0; d < dim; d++) pooled[d] /= seqLen;
    return l2Normalize(pooled);
  }

  getLabel(categoryId, lang = "en", mode = "analytical") {
    if (mode === "minimalist" && this.meta.macro_labels[lang][categoryId]) {
      return this.meta.macro_labels[lang][categoryId];
    }
    return this.meta.micro_labels[lang][categoryId] || this.meta.macro_labels[lang][categoryId] || categoryId;
  }

  async recordFeedback(description, amount, direction, targetMicro) {
    const dir = String(direction || "OUT").toUpperCase() === "IN" ? "IN" : "OUT";
    const key = normalizeMerchantKey(description);
    if (key) {
      this.memory.exactRules[`${dir}|${key}`] = targetMicro;
    }
    const formatted = formatTransactionInput(description, amount, dir);
    const vec = await this.encodeText(formatted);
    const prev = this.memory.userPrototypes[targetMicro];
    if (prev && prev.vec && prev.count) {
      const n = prev.count;
      const merged = new Float32Array(384);
      for (let i = 0; i < 384; i++) merged[i] = (prev.vec[i] * n + vec[i]) / (n + 1);
      this.memory.userPrototypes[targetMicro] = { vec: Array.from(l2Normalize(merged)), count: n + 1 };
    } else {
      this.memory.userPrototypes[targetMicro] = { vec: Array.from(vec), count: 1 };
    }
    this._saveMemory();
  }

  async categorize(description, amount, direction = "OUT", { mode = "analytical", lang = "en" } = {}) {
    const t0 = performance.now();
    const dir = String(direction || "OUT").toUpperCase() === "IN" ? "IN" : "OUT";
    const formatted = formatTransactionInput(description, amount, dir);
    const merchantKey = normalizeMerchantKey(description);

    // Level 0: Exact Rule Cache
    const ruleHit = this.memory.exactRules[`${dir}|${merchantKey}`];
    if (ruleHit) {
      const macro = this.meta.micro_to_macro[ruleHit] || ruleHit;
      const displayCat = mode === "minimalist" ? macro : ruleHit;
      return {
        formatted,
        merchantKey,
        status: "AUTO_ASSIGN",
        source: "LEVEL_0_RULE_CACHE",
        assignedCategory: ruleHit,
        microCategory: ruleHit,
        macroCategory: macro,
        displayCategory: displayCat,
        displayLabel: this.getLabel(displayCat, lang, mode),
        confidence: 1.0,
        margin: 1.0,
        suggestedCategory: null,
        topK: [[ruleHit, 1.0]],
        latencyMs: performance.now() - t0,
      };
    }

    // Encode with ONNX INT8 WASM
    const vec = await this.encodeText(formatted);

    // Level 1: User Prototype k-NN (384D)
    let bestProtoCat = null;
    let bestProtoScore = -1;
    for (const [cat, entry] of Object.entries(this.memory.userPrototypes)) {
      const sc = dot(vec, entry.vec);
      if (sc > bestProtoScore) {
        bestProtoScore = sc;
        bestProtoCat = cat;
      }
    }

    // Score all 53 global prototypes
    const scores = this.allMicros.map((m, idx) => [m, dot(vec, this.protoMatrix[idx])]);
    scores.sort((a, b) => b[1] - a[1]);
    const topK = scores.slice(0, 5);

    if (bestProtoCat && bestProtoScore >= this.thresholds.user_proto_threshold) {
      const macro = this.meta.micro_to_macro[bestProtoCat] || bestProtoCat;
      const displayCat = mode === "minimalist" ? macro : bestProtoCat;
      return {
        formatted,
        merchantKey,
        status: "AUTO_ASSIGN",
        source: "LEVEL_1_USER_PROTOTYPE",
        assignedCategory: bestProtoCat,
        microCategory: bestProtoCat,
        macroCategory: macro,
        displayCategory: displayCat,
        displayLabel: this.getLabel(displayCat, lang, mode),
        confidence: bestProtoScore,
        margin: bestProtoScore - (scores[1]?.[1] ?? 0),
        suggestedCategory: null,
        topK,
        latencyMs: performance.now() - t0,
      };
    }

    // Dual-Scope: C_all vs C_user
    const [globalBest, globalScore] = scores[0];
    const userScores = scores.filter(([m]) => this.isCategoryEnabled(m));
    const [userBest, userScore] = userScores[0] || [globalBest, globalScore];
    const secondUserScore = userScores[1]?.[1] ?? 0;

    // Permanent fold-in override if globalBest is disabled but mapped
    if (!this.isCategoryEnabled(globalBest) && this.memory.foldIns[globalBest] && globalScore >= this.thresholds.auto_threshold) {
      const folded = this.memory.foldIns[globalBest];
      const macro = this.meta.micro_to_macro[folded] || folded;
      const displayCat = mode === "minimalist" ? macro : folded;
      return {
        formatted,
        merchantKey,
        status: "AUTO_ASSIGN",
        source: "FOLD_IN_MAPPING",
        assignedCategory: folded,
        microCategory: folded,
        macroCategory: macro,
        displayCategory: displayCat,
        displayLabel: this.getLabel(displayCat, lang, mode),
        confidence: globalScore,
        margin: globalScore - userScore,
        suggestedCategory: null,
        topK,
        latencyMs: performance.now() - t0,
      };
    }

    // Missing Category Suggestion (Zero-LLM)
    if (
      !this.isCategoryEnabled(globalBest) &&
      globalScore >= this.thresholds.suggest_threshold &&
      globalScore - userScore >= this.thresholds.suggest_margin
    ) {
      const macro = this.meta.micro_to_macro[userBest] || userBest;
      return {
        formatted,
        merchantKey,
        status: "SUGGEST_MISSING_CATEGORY",
        source: "BIENCODER_DUAL_SCOPE",
        assignedCategory: userBest,
        microCategory: userBest,
        macroCategory: macro,
        displayCategory: mode === "minimalist" ? macro : userBest,
        displayLabel: this.getLabel(globalBest, lang, "analytical"),
        confidence: globalScore,
        margin: globalScore - userScore,
        suggestedCategory: globalBest,
        topK,
        latencyMs: performance.now() - t0,
      };
    }

    // AUTO_ASSIGN inside C_user
    if (userScore >= this.thresholds.auto_threshold) {
      const macro = this.meta.micro_to_macro[userBest] || userBest;
      const displayCat = mode === "minimalist" ? macro : userBest;
      return {
        formatted,
        merchantKey,
        status: "AUTO_ASSIGN",
        source: "BIENCODER_DUAL_SCOPE",
        assignedCategory: userBest,
        microCategory: userBest,
        macroCategory: macro,
        displayCategory: displayCat,
        displayLabel: this.getLabel(displayCat, lang, mode),
        confidence: userScore,
        margin: userScore - secondUserScore,
        suggestedCategory: null,
        topK,
        latencyMs: performance.now() - t0,
      };
    }

    // ASK_USER_HITL
    const macro = this.meta.micro_to_macro[userBest] || userBest;
    return {
      formatted,
      merchantKey,
      status: "ASK_USER_HITL",
      source: "BIENCODER_DUAL_SCOPE",
      assignedCategory: null,
      microCategory: userBest,
      macroCategory: macro,
      displayCategory: userBest,
      displayLabel: this.getLabel(userBest, lang, "analytical"),
      confidence: userScore,
      margin: userScore - secondUserScore,
      suggestedCategory: null,
      topK,
      latencyMs: performance.now() - t0,
    };
  }
}
