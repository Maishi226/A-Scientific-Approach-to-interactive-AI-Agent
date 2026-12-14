// Local Model Config Helper website: page code. All calculations are in calc.js; all data is in data/*.json.
"use strict";
const $ = (id) => document.getElementById(id);
const state = { models: [], macs: null, rankings: null, config: null, fit: null, flAll: false };

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (c) =>
    ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
}
function kLabel(tokens) { const k = tokens / 1024; return (Number.isInteger(k) ? k : k.toFixed(1)) + "K"; }
// Memory figures are binary GiB (1 GiB = 1.074 GB). Only download sizes are decimal GB, as `ollama list` shows.
function gb(x) { return x == null ? "?" : (x >= 10 ? x.toFixed(1) : x.toFixed(2)) + " GiB"; }
function showError(id, message) { const el = $(id); el.textContent = message || ""; el.classList.toggle("hidden", !message); }
function store(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* not available */ } }
function recall(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }

async function getJSON(url, optional) {
  const res = await fetch(url, { cache: "no-cache" });
  if (!res.ok) { if (optional) return null; throw new Error(`Could not load ${url} (${res.status})`); }
  return res.json();
}

// ---------- 1. Your Mac ----------
function chipLabel(c) { return `${c.chip} (${c.bins})`; }

function setupMacPicker() {
  const chips = state.macs.chips;
  $("chip").innerHTML = '<option value="">Choose your chip...</option>' +
    chips.map((c) => `<option value="${esc(c.id)}">${esc(chipLabel(c))}</option>`).join("");
  const last = recall("ctx_tool_mac");
  const cfg = last && state.macs.configs.find((x) => x.profile === last);
  if (cfg) { $("chip").value = cfg.chip_id; fillMemory(cfg.profile); }
}

function fillMemory(selected) {
  const chipId = $("chip").value;
  const configs = state.macs.configs.filter((x) => x.chip_id === chipId);
  $("memory").disabled = !configs.length;
  $("memory").innerHTML = configs.length
    ? configs.map((x) => `<option value="${esc(x.profile)}">${x.memory_gb} GB</option>`).join("")
    : '<option value="">Choose a chip first</option>';
  if (selected) $("memory").value = selected;
  chooseMac($("memory").value || null);
}

function chooseMac(profile) {
  state.config = profile ? state.macs.configs.find((x) => x.profile === profile) : null;
  state.flAll = false;
  if (state.config) store("ctx_tool_mac", profile);
  renderMac();
  renderFitList();
  fillModelSelect();
}

function renderMac() {
  const cfg = state.config;
  $("mac-facts").classList.toggle("hidden", !cfg);
  $("usable-note").classList.toggle("hidden", !cfg);
  if (!cfg) return;
  const chip = state.macs.chips.find((c) => c.id === cfg.chip_id);
  const u = state.macs.gpu_usable;
  const pct = Math.round(u.fraction * 100);
  const fact = (k, v, s) => `<div class="fact"><div class="k">${k}</div><div class="v">${v}</div>` +
                             (s ? `<div class="s">${s}</div>` : "") + `</div>`;
  $("mac-facts").innerHTML =
    fact("Memory", `${cfg.memory_gb} GB`, `<a href="${esc(chip.memory_source)}" target="_blank" rel="noopener">Apple Tech Specs</a>`) +
    fact("GPU can use (about)", gb(cfg.gpu_usable_gb),
         cfg.gpu_usable_measured
           ? `<span class="tag-ok">Measured</span> on this Mac type (${pct}%)`
           : `<span class="tag-untested">Not tested</span> ${pct}% of memory, suggested`) +
    fact("Memory bandwidth", `${cfg.bandwidth_gbps} GB/s`,
         chip.bandwidth_official
           ? `<a href="${esc(chip.bandwidth_source)}" target="_blank" rel="noopener">Apple</a>; sets how fast the model writes`
           : `Not published by Apple; <a href="${esc(chip.bandwidth_source)}" target="_blank" rel="noopener">AnandTech's figure</a>`);
  const m = u.measured;
  $("usable-note").innerHTML = `<strong>Your Mac's memory is not all usable by the GPU.</strong>
    macOS lets the GPU use only part of it. We measured one Mac: on an ${esc(m.chip)} with ${m.memory_gb} GB, the GPU
    could use ${gb(m.memory_gb * u.fraction)} (${pct}%), the same limit Ollama uses. We have not tested other Macs, so for them we
    suggest counting on about ${pct}% of the memory; the real value may be a little higher or lower.`;
}

// ---------- 2. Models that fit ----------
const FL_SHOW = 8;

function rankingFor(profile) {
  const r = state.rankings && state.rankings.profiles && state.rankings.profiles[profile];
  return r && r.ok ? r : null;
}

function renderFitList() {
  const cfg = state.config;
  $("fl-body").classList.toggle("hidden", !cfg);
  $("fl-choose").classList.toggle("hidden", !!cfg);
  if (!cfg) { state.fit = null; return; }
  const ranking = rankingFor(cfg.profile);
  state.fit = Calc.fitList(state.models, cfg.gpu_usable_gb, ranking ? ranking.models : null);
  const d = state.fit;

  let status = `${d.models.length} of the ${state.models.length} models in our list fit on this Mac's GPU ` +
    `(about ${gb(cfg.gpu_usable_gb)}): llama.cpp models with at least ${kLabel(Calc.MIN_USEFUL_CTX)} of context; ` +
    `for MLX builds only the model itself is checked, since MLX memory cannot be predicted yet.`;
  if (!ranking) {
    status += `<div class="notice"><strong>No llmfit ranking for this Mac yet.</strong> Models are listed by size.</div>`;
  } else {
    status += ` Ordered by llmfit's score (${esc(state.rankings.llmfit_version)}, computed ` +
      `${esc(state.rankings.created)} for this Mac): it scored ${d.scored} of them` +
      (d.scored < d.models.length ? "; the rest are listed after, by size." : ".");
  }
  $("fl-status").innerHTML = status;

  const q = $("fl-filter").value.trim().toLowerCase();
  const rows = d.models.filter((m) => !q ||
    [m.hf_name, m.name, m.ollama_name, m.family, m.use_case, m.parameter_count].join(" ").toLowerCase().includes(q));
  const shown = (state.flAll || q) ? rows : rows.slice(0, FL_SHOW);
  const more = $("fl-more");
  more.classList.toggle("hidden", !!q || rows.length <= FL_SHOW);
  more.textContent = state.flAll ? "Show fewer" : `Show all ${rows.length}`;
  if (!rows.length) {
    $("fl-table").innerHTML = `<tbody><tr><td class="muted">${q ? "No model matches this filter." :
      "No model in our list fits this Mac."}</td></tr></tbody>`;
    return;
  }
  let html = `<thead><tr><th>Model</th><th class="num">Download</th><th class="num">Longest context on GPU</th>` +
             (ranking ? `<th class="num">llmfit score</th>` : "") + `<th>Get it</th></tr></thead><tbody>`;
  for (const m of shown) {
    const mt = m.mlx_measured_top;
    const ctx = m.max_ctx == null
      ? (mt ? `<span class="small">Measured: ${Number(mt.max_gib).toFixed(1)} GiB at ${Number(mt.input_tokens).toLocaleString("en-US")} tokens</span>` +
              `<div class="small muted">${esc(mt.device || "")}</div>`
            : '<span class="small muted">No data</span>')
      : (m.max_ctx_is_low_estimate ? "&ge; " : "") + kLabel(m.max_ctx) +
        (m.native_ctx && m.max_ctx >= m.native_ctx ? ' <span class="small muted">(model max)</span>' : "");
    html += `<tr><td><div class="mname">${esc(m.hf_name || m.name)}</div>` +
      (m.based_on ? `<div class="small" style="color:var(--accent)">${esc(m.based_on)}</div>` : "") +
      `<div class="small muted">${esc(m.ollama_name)}${m.runner === "mlx" ? ' <span class="tag-mlx" title="MLX version: the longer the input, the more memory it uses.">MLX</span> <span class="tag-easy">No num_ctx needed</span>' : ""}` +
      ` · ${esc(m.parameter_count || "")}${m.use_case ? " · llmfit: " + esc(m.use_case) : ""}</div></td>` +
      `<td class="num">${m.download_gb != null ? Number(m.download_gb).toFixed(1) + " GB" : "?"}</td>` +
      `<td class="num">${ctx}</td>` +
      (ranking ? `<td class="num">${m.score != null ? Math.round(m.score) : "&ndash;"}</td>` : "") +
      `<td><code>${esc(m.pull)}</code><button type="button" class="secondary copy" data-copy="${esc(m.pull)}">Copy</button>` +
      `<button type="button" class="secondary copy" data-use="${esc(m.name)}">Set num_ctx &rarr;</button></td></tr>`;
  }
  $("fl-table").innerHTML = html + "</tbody>";
}

$("fl-table").addEventListener("click", async (e) => {
  const btn = e.target.closest("button");
  if (!btn) return;
  if (btn.dataset.copy) {
    try { await navigator.clipboard.writeText(btn.dataset.copy); btn.textContent = "Copied"; }
    catch (err) { btn.textContent = "Select and copy"; }
    setTimeout(() => { btn.textContent = "Copy"; }, 1500);
  } else if (btn.dataset.use) {
    $("model").value = btn.dataset.use;
    $("rec").innerHTML = ""; $("need").value = "";
    renderPlan();
    location.hash = "#tune";
  }
});

// ---------- two pages ----------
function showPage() {
  const tune = location.hash === "#tune";
  $("page-find").classList.toggle("hidden", tune);
  $("page-tune").classList.toggle("hidden", !tune);
  $("tab-find").classList.toggle("active", !tune);
  $("tab-tune").classList.toggle("active", tune);
  window.scrollTo(0, 0);
}

// ---------- 3. Choose a model (only models that fit the chosen Mac) ----------
function fillModelSelect() {
  const select = $("model");
  const keep = select.value || recall("ctx_tool_model");
  const fits = state.fit ? state.fit.models : [];
  $("model-nomac").classList.toggle("hidden", !!state.config);
  select.disabled = !fits.length;
  select.innerHTML = !state.config ? '<option value="">Choose your Mac on page 1 first</option>'
    : '<option value="">Choose a model...</option>' +
      fits.map((m) => `<option value="${esc(m.name)}">${esc(m.ollama_name)} — ${esc(m.hf_name)}</option>`).join("");
  if (keep && fits.some((m) => m.name === keep)) select.value = keep;
  renderPlan();
}

function selectedModel() {
  const name = $("model").value;
  return name ? state.models.find((m) => m.name === name) : null;
}

// ---------- 4. Memory by context length ----------
function renderMeasured(m) {
  const box = $("plan-measured");
  box.classList.toggle("hidden", !m);
  if (!m) { box.innerHTML = ""; return; }
  const rows = m.rows.slice().sort((a, b) => a.input_tokens - b.input_tokens);
  box.innerHTML =
    `<h3 style="margin:14px 0 6px">Measured memory (not a prediction)</h3>` +
    `<div style="overflow-x:auto"><table aria-label="Measured memory of this MLX model"><thead><tr>` +
    `<th class="num">Input tokens</th><th class="num">Memory (highest run)</th><th class="num">Runs</th></tr></thead><tbody>` +
    rows.map((r) => `<tr><td class="num">${Number(r.input_tokens).toLocaleString("en-US")}</td>` +
                    `<td class="num">${Number(r.max_gib).toFixed(2)} GiB</td><td class="num">${r.runs}</td></tr>`).join("") +
    `</tbody></table></div><ul class="small muted" style="margin-top:8px">` +
    `<li>Measured on one Mac only (${esc(m.device)}, ${esc(m.date)}). Other Macs may give different numbers.</li>` +
    `<li>This is memory right after the request finished, not the peak while the input was being read, which may be higher.</li>` +
    (m.swap_note ? `<li>${esc(m.swap_note)}</li>` : "") +
    `<li>Lengths we did not test are not shown. Above ${Number(rows[rows.length - 1].input_tokens).toLocaleString("en-US")} tokens we have no data.</li></ul>`;
}

function renderPlan(need) {
  const model = selectedModel();
  showError("plan-error", "");
  $("plan-card").classList.toggle("hidden", !model || !state.config);
  if (!model || !state.config) return;
  store("ctx_tool_model", model.name);
  const p = Calc.plan(model, state.config.gpu_usable_gb, need == null ? null : need);
  const mlx = p.runner === "mlx";
  const fact = (k, v, s, cls) => `<div class="fact ${cls || ""}"><div class="k">${k}</div><div class="v">${v}</div>` +
                                 (s ? `<div class="s">${s}</div>` : "") + `</div>`;
  $("plan-sub").innerHTML =
    fact("Model", esc(p.model), esc(p.hf_name), "wide") +
    fact("Engine", mlx ? "MLX" : "GGUF / llama.cpp") +
    fact("Model size", gb(p.weights_gb + (p.projector_gb || 0)),
         (p.projector_gb ? `incl. vision part ${gb(p.projector_gb)} · ` : "") + `+ runtime ${gb(p.overhead_gb)}`) +
    fact("Supports up to", `${p.native_ctx ? p.native_ctx.toLocaleString("en-US") : "?"} tokens`) +
    fact("The GPU can use", gb(p.gpu_limit_gb),
         state.config.gpu_usable_measured ? "measured on this Mac type" : `about ${Math.round(state.macs.gpu_usable.fraction * 100)}%, not tested`);

  $("plan-engine").innerHTML = mlx
    ? `<strong class="big">With this model you don't need to worry about num_ctx.</strong>
       It reads your whole input and uses memory only for the text actually in the conversation.
       <div class="small" style="margin-top:6px">Measured: with nothing set, Gemma 4 12B (MLX) read a 20,664-token
       document and answered correctly.</div>`
    : `<strong class="big">This model needs num_ctx.</strong>
       It takes the memory for the whole num_ctx as soon as it loads, however short your input is. So set
       num_ctx just big enough for your task: this page tells you how much.
       <div class="small" style="margin-top:6px">If you don't set it, Ollama uses 4,096 tokens and refuses longer
       inputs with an error (measured with Gemma 4 12B on a 16 GB Mac; the default may differ with other Ollama
       versions or Macs).</div>`;
  if (p.layout_lines.length) $("plan-engine").innerHTML +=
    `<details class="more"><summary>Model details</summary><ul class="layout small">` +
    p.layout_lines.map((l) => `<li>${esc(l)}</li>`).join("") + `</ul></details>`;

  const predicted = p.memory_predicted;
  $("plan-mem").classList.toggle("hidden", !predicted);
  $("plan-nomem").classList.toggle("hidden", predicted);
  renderMeasured(predicted ? null : p.mlx_measured);
  if (!predicted) {
    $("plan-nomem").innerHTML = `<strong>Memory not predicted for MLX models yet.</strong> ${esc(p.notes[0])}`;
    $("plan-notes").innerHTML = p.notes.slice(1).map((n) => `<li>${esc(n)}</li>`).join("");
  } else {
    const kvLabel = { f16: "f16 (default)", q8_0: "q8_0", q4_0: "q4_0" };
    let html = `<thead><tr><th>num_ctx (window you set)</th>` +
      p.kv_types.map((k) => `<th>${kvLabel[k]}</th>`).join("") + "</tr></thead><tbody>";
    for (const row of p.table) {
      html += `<tr><td><strong>${esc(row.label)}</strong><span class="tok">${row.tokens.toLocaleString("en-US")} tokens</span></td>`;
      for (const k of p.kv_types) {
        const c = row.cells[k];
        const cls = row.beyond_native ? "beyond" : (c.fits ? "fit" : "nofit");
        const pct = Math.min(100, 100 * c.total_gb / p.gpu_limit_gb);
        html += `<td><div class="cell ${cls}"><div class="t">${gb(c.total_gb)}</div>` +
                `<div class="d">KV cache ${gb(c.kv_gb)}</div><div class="bar"><i style="width:${pct.toFixed(0)}%"></i></div></div></td>`;
      }
      html += "</tr>";
    }
    $("plan-table").innerHTML = html + "</tbody>";
    $("plan-capacity").innerHTML = `<div class="cap-title">Largest num_ctx that fits</div><div class="cap-row">` +
      p.kv_types.map((k) => `<div class="cap ${p.capacity[k] ? "" : "none"}"><div class="k">${kvLabel[k]}</div>` +
        `<div class="v">${p.capacity[k] ? p.capacity[k].toLocaleString("en-US") + " tokens" : "none"}</div></div>`).join("") +
      "</div>";
    $("plan-notes").innerHTML = p.notes.map((n) => `<li>${esc(n)}</li>`).join("");
    const anyRed = p.table.some((row) => !row.beyond_native && p.kv_types.some((k) => !row.cells[k].fits));
    $("offload-warning").classList.toggle("hidden", !anyRed);
  }
  if (need != null) renderRecommendation(p.recommendation);
}

function renderRecommendation(r) {
  if (!r) { $("rec").innerHTML = ""; return; }
  if (!r.fits) {
    $("rec").innerHTML = `<div class="rec no"><strong>No setting fits.</strong> ${esc(r.message)}</div>`;
    return;
  }
  if (r.mlx) {
    $("rec").innerHTML = `<div class="rec ok"><div class="big">No num_ctx needed</div>
      <p style="margin:4px 0 0">${esc(r.message)}</p></div>`;
    return;
  }
  const steps = r.steps.map((s) => `<h4>${esc(s.title)}</h4><pre>${esc(s.code)}</pre>`).join("");
  $("rec").innerHTML = `<div class="rec ok"><div class="small muted">Recommended</div>
      <div class="big">num_ctx = ${r.num_ctx.toLocaleString("en-US")}</div>
      <p style="margin:4px 0 0">${esc(r.message)} Memory: about ${gb(r.total_gb)} in total
         (KV cache ${gb(r.kv_gb)}, ${esc(r.kv_type)}).</p>
      <details><summary>How to set it</summary><div class="steps">${steps}</div></details></div>`;
}

// ---------- wiring ----------
window.addEventListener("hashchange", showPage);
$("chip").addEventListener("change", () => fillMemory());
$("memory").addEventListener("change", () => chooseMac($("memory").value || null));
$("fl-filter").addEventListener("input", renderFitList);
$("fl-more").addEventListener("click", () => { state.flAll = !state.flAll; renderFitList(); });
$("model").addEventListener("change", () => { $("rec").innerHTML = ""; renderPlan(); });
$("recommend").addEventListener("click", () => {
  const need = parseInt($("need").value, 10);
  if (!need || need <= 0) { showError("plan-error", "Enter how many tokens one request needs, e.g. 6000."); return; }
  renderPlan(need);
});
for (const btn of document.querySelectorAll(".preset")) {
  btn.addEventListener("click", () => { $("need").value = btn.dataset.need; renderPlan(parseInt(btn.dataset.need, 10)); });
}
$("need").addEventListener("keydown", (e) => { if (e.key === "Enter") $("recommend").click(); });

(async function start() {
  showPage();
  try {
    const [models, macs, rankings] = await Promise.all([
      getJSON("data/models.json"), getJSON("data/macs.json"), getJSON("data/llmfit_rankings.json", true)]);
    state.models = models.models;
    state.macs = macs;
    state.rankings = rankings;
    setupMacPicker();
    if (!state.config) { renderMac(); renderFitList(); fillModelSelect(); }
  } catch (e) {
    showError("load-error", `${e.message}. If you opened this file directly from disk, serve the folder instead ` +
              "(python3 -m http.server -d docs) or open the GitHub Pages address.");
  }
})();
