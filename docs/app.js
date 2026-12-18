// Local Model Config Helper website: page code. All calculations are in calc.js; all data is in data/*.json.
// Two languages: English and Chinese. Fixed texts are in index.html (class "en" / "zh"); texts made here use L().
"use strict";
const $ = (id) => document.getElementById(id);
// os: "mac" or "windows" (null until the user chooses). data holds both; hw / ours / models are the chosen one's.
const state = { os: null, data: null, allModels: [], models: [], hw: null, ours: null, config: null,
                fit: null, flAll: false, need: null, lang: "en" };

// ---------- language ----------
function L(en, zh) { return state.lang === "zh-CN" ? zh : en; }
const isWin = () => state.os === "windows";
const thisPC = () => isWin() ? L("this PC", "这台电脑") : L("this Mac", "这台 Mac");
function setLang(lang) {
  state.lang = lang === "zh-CN" ? "zh-CN" : "en";
  document.documentElement.lang = state.lang;
  store("ctx_tool_lang", state.lang);
  for (const b of document.querySelectorAll(".langs button")) b.classList.toggle("active", b.dataset.lang === state.lang);
  document.title = L("Local Model Config Helper · Find a local model for your computer and set its context length",
                     "本地模型配置助手 · 找到适合你电脑的本地模型并设置上下文长度");
  $("fl-filter").placeholder = L("Filter, e.g. qwen, coder, 8b", "筛选，例如 qwen、coder、8b");
  $("need").placeholder = L("input + output, e.g. 6000", "输入 + 输出，例如 6000");
  if (state.data) { renderPicker(); renderAll(); }
}
function zhBins(s) {
  return s.replace(/(\d+)- or (\d+)-core/g, "$1 或 $2 核").replace(/(\d+)-core/g, "$1 核").replace(/, /g, "，");
}

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (c) =>
    ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
}
function kLabel(tokens) { const k = tokens / 1024; return (Number.isInteger(k) ? k : k.toFixed(1)) + "K"; }
const num = (n) => Math.round(n).toLocaleString("en-US");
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

function renderAll() {
  renderHardware();
  renderFitList();
  fillModelSelect();
}

// ---------- 1. Your computer ----------
const OS_KEY = { mac: "ctx_tool_mac", windows: "ctx_tool_windows" };
const FORMS = { desktop: ["Desktop PC", "台式电脑"], laptop: ["Laptop", "笔记本电脑"] };
const chipOf = (cfg) => state.hw.chips.find((c) => c.id === cfg.chip_id);
const BRANDS = { NVIDIA: "NVIDIA GeForce", AMD: "AMD Radeon" };
const shortGpu = (name) => name.replace(/^(NVIDIA GeForce|AMD Radeon) /, "");

// What the first list offers. Mac: one entry per chip. Windows: one entry per card name; versions of a card with the
// same name (other memory size or type) are chosen in the memory list.
function chipOptions() {
  if (!isWin()) return state.hw.chips.map((c) => ({ value: c.id, label: `${c.chip} (${L(c.bins, zhBins(c.bins))})` }));
  const names = state.hw.chips.filter((c) => c.brand === $("brand").value && c.form === $("form").value).map((c) => c.chip);
  return [...new Set(names)].map((n) => ({ value: n, label: shortGpu(n) }));
}
function configsOf(chip) {
  return state.hw.configs.filter((x) => (isWin() ? x.chip : x.chip_id) === chip).sort((a, b) => a.memory_gb - b.memory_gb);
}
function memoryLabel(cfg, all) {
  const same = all.filter((x) => x.memory_gb === cfg.memory_gb).length > 1;
  return `${cfg.memory_gb} GB` + (same ? ` ${cfg.memory_type}` : "");
}

function setOS(os) {
  state.os = os;
  const d = state.data[os];
  state.hw = d.hw; state.ours = d.ours;
  // On Windows, Ollama runs llama.cpp by default: the MLX entries are for Macs only.
  state.models = os === "windows" ? state.allModels.filter((m) => m.ctx.runner !== "mlx") : state.allModels;
  store("ctx_tool_os", os);
  const last = recall(OS_KEY[os]);
  state.config = (last && state.hw.configs.find((x) => x.profile === last)) || null;
  state.flAll = false;
  renderPicker();
  renderAll();
}

// Draws the lists from state.config (also after a language change). keep: values chosen so far without a full choice.
function renderPicker(keep) {
  for (const b of document.querySelectorAll("#os-choice button")) {
    b.classList.toggle("active", b.dataset.os === state.os);
    b.setAttribute("aria-pressed", String(b.dataset.os === state.os));
  }
  $("hw-picker").classList.toggle("hidden", !state.os);
  if (!state.os) return;
  const cfg = state.config, win = isWin();
  $("hw-picker").classList.toggle("win", win);
  $("brand-box").classList.toggle("hidden", !win);
  $("form-box").classList.toggle("hidden", !win);
  $("win-support").classList.toggle("hidden", !win);
  $("hw-help-question").textContent = win ? L("Not sure which graphics card your PC has?", "不确定你的电脑是什么显卡？")
                                          : L("Not sure which chip and memory your Mac has?", "不确定你的 Mac 是什么芯片、多少内存？");
  $("chip-label").textContent = win ? L("Graphics card", "显卡") : L("Chip", "芯片");
  $("memory-label").textContent = win ? L("Graphics memory (VRAM)", "显存") : L("Memory", "内存");
  const brand = cfg ? cfg.brand : (keep ? keep.brand : $("brand").value);
  $("brand").innerHTML = `<option value="">${L("NVIDIA or AMD...", "NVIDIA 还是 AMD…")}</option>` +
    Object.entries(BRANDS).map(([k, v]) => `<option value="${k}">${v}</option>`).join("");
  $("brand").value = brand || "";
  const form = cfg ? cfg.form : (keep ? keep.form : $("form").value);
  $("form").disabled = !$("brand").value;
  $("form").innerHTML = `<option value="">${L("Desktop or laptop...", "台式还是笔记本…")}</option>` +
    Object.entries(FORMS).map(([k, [en, zh]]) => `<option value="${k}">${L(en, zh)}</option>`).join("");
  $("form").value = form || "";
  const chip = cfg ? (win ? cfg.chip : cfg.chip_id) : (keep ? keep.chip : "");
  $("chip").disabled = win && !$("form").value;
  $("chip").innerHTML = `<option value="">${!win ? L("Choose your chip...", "选择芯片…")
      : $("form").value ? L("Choose your graphics card...", "选择显卡…") : L("Choose brand and type first", "请先选品牌和类型")}</option>` +
    chipOptions().map((o) => `<option value="${esc(o.value)}">${esc(o.label)}</option>`).join("");
  $("chip").value = chip || "";
  const configs = $("chip").value ? configsOf($("chip").value) : [];
  $("memory").disabled = !configs.length;
  $("memory").innerHTML = configs.length
    ? configs.map((x) => `<option value="${esc(x.profile)}">${esc(memoryLabel(x, configs))}</option>`).join("")
    : `<option value="">${win ? L("Choose a graphics card first", "请先选择显卡") : L("Choose a chip first", "请先选择芯片")}</option>`;
  if (cfg) $("memory").value = cfg.profile;
}

function chooseConfig(profile, keep) {
  state.config = profile ? state.hw.configs.find((x) => x.profile === profile) : null;
  state.flAll = false;
  if (state.config) store(OS_KEY[state.os], profile);
  renderPicker(keep);
  renderAll();
}

function sourceName(url) {
  const host = new URL(url).hostname.replace(/^www\.|^images\.|^en\./, "");
  return { "nvidia.com": "NVIDIA", "amd.com": "AMD", "tomshardware.com": "Tom's Hardware", "techpowerup.com": "TechPowerUp",
           "wikipedia.org": "Wikipedia" }[host] || host;
}

function renderHardware() {
  const cfg = state.config, win = isWin();
  $("mac-facts").classList.toggle("hidden", !cfg);
  $("usable-note").classList.toggle("hidden", !cfg);
  $("gpu-support").classList.add("hidden");
  if (!cfg) return;
  const chip = chipOf(cfg);
  const u = state.hw.gpu_usable;
  const pct = Math.round(u.fraction * 100);
  const fact = (k, v, s) => `<div class="fact"><div class="k">${k}</div><div class="v">${v}</div>` +
                             (s ? `<div class="s">${s}</div>` : "") + `</div>`;
  const link = (url, text) => `<a href="${esc(url)}" target="_blank" rel="noopener">${text}</a>`;
  const speed = L("; sets how fast the model writes", "；决定模型生成的速度");
  const maker = win ? cfg.brand : "Apple";
  const notPublished = win
    ? (/our own calculation/.test(chip.notes || "")
        ? L(`Our own calculation from ${link(chip.bandwidth_source, "the memory speed")}`, `我们按${link(chip.bandwidth_source, "显存速度")}算的`)
        : L(`Not found on ${maker}'s pages; figure from ${link(chip.bandwidth_source, esc(sourceName(chip.bandwidth_source)))}`,
            `${maker} 页面上没找到；数字来自 ${link(chip.bandwidth_source, esc(sourceName(chip.bandwidth_source)))}`))
    : L(`Not published by Apple; ${link(chip.bandwidth_source, "AnandTech's figure")}`,
        `Apple 没有公布；${link(chip.bandwidth_source, "AnandTech 的数据")}`);
  $("mac-facts").innerHTML =
    fact(win ? L("Graphics memory (VRAM)", "显存") : L("Memory", "内存"), `${cfg.memory_gb} GB`,
         link(chip.memory_source, win ? L(`${maker} specs`, `${maker} 规格`) : L("Apple Tech Specs", "Apple 技术规格"))) +
    fact(L("GPU can use (about)", "GPU 可用（约）"), gb(cfg.gpu_usable_gb),
         cfg.gpu_usable_measured
           ? `<span class="tag-ok">${L("Measured", "实测")}</span> ${L(`on this Mac type (${pct}%)`, `在这种 Mac 上（${pct}%）`)}`
           : `<span class="tag-untested">${L("Not tested", "未测试")}</span> ${win
               ? L(`${pct}% of the graphics memory, suggested`, `按显存的 ${pct}% 估计`)
               : L(`${pct}% of memory, suggested`, `按内存的 ${pct}% 估计`)}`) +
    fact(win ? L("Graphics memory bandwidth", "显存带宽") : L("Memory bandwidth", "内存带宽"), `${cfg.bandwidth_gbps} GB/s`,
         chip.bandwidth_official ? link(chip.bandwidth_source, maker) + speed : notPublished);
  $("gpu-support").classList.toggle("hidden", !chip.ollama_windows);
  const gpuDocs = (text) => link("https://docs.ollama.com/gpu", text);
  if (chip.ollama_windows) $("gpu-support").innerHTML = chip.ollama_windows === "rocm_list"
    ? L(`This card is on ${gpuDocs("Ollama's list of AMD cards for Windows")}. It needs a recent AMD driver. Not tested by us.`,
        `这张显卡在 ${gpuDocs("Ollama 的 Windows AMD 显卡名单")}里，需要较新的 AMD 驱动。我们没有测试过。`)
    : L(`<strong>This card is not on ${gpuDocs("Ollama's list of AMD cards for Windows")}.</strong> Ollama should be able to use it through
         Vulkan, which is on by default, but we have not tested it. After starting a model, run <code>ollama ps</code>: it should say 100% GPU.`,
        `<strong>这张显卡不在 ${gpuDocs("Ollama 的 Windows AMD 显卡名单")}里。</strong>Ollama 应该可以通过默认开启的 Vulkan 使用它，但我们没有测试过。
         启动模型后运行 <code>ollama ps</code>，显示 100% GPU 就说明用上了显卡。`);
  const m = u.measured || u.measured_elsewhere;
  const measured = gb(m.memory_gb * u.fraction);
  $("usable-note").innerHTML = win
    ? `<details><summary>${L(`Why count on only about ${pct}% of the graphics memory? (not tested)`,
        `为什么只按显存的约 ${pct}% 计算？（未测试）`)}</summary><p>` + L(
        `<strong>Windows, the screen and your open apps also use graphics memory.</strong> How much is free differs from
         PC to PC. We have not tested any Windows PC. We use the ${pct}% we measured on one Mac (${esc(m.chip)} with
         ${m.memory_gb} GB) as a cautious guess. Often more is free, so some models that are not listed may still fit.`,
        `<strong>Windows、屏幕显示和打开的软件也要占用显存。</strong>每台电脑空闲多少都不一样。我们没有测试过任何 Windows 电脑，
         这里借用了在一台 Mac（${m.memory_gb} GB 的 ${esc(m.chip)}）上测得的 ${pct}%，作为比较保守的估计。实际空闲的往往更多，所以有些没列出来的模型可能也放得下。`) + `</p></details>`
    : `<details><summary>${L(`Why can the GPU use only about ${pct}% of the memory?`,
    `为什么 GPU 只能用约 ${pct}% 的内存？`)}</summary><p>` + L(
    `<strong>Your Mac's memory is not all usable by the GPU.</strong> macOS lets the GPU use only part of it. We
     measured one Mac: on an ${esc(m.chip)} with ${m.memory_gb} GB, the GPU could use ${measured} (${pct}%), the same
     limit Ollama uses. We have not tested other Macs, so for them we suggest counting on about ${pct}% of the memory;
     the real value may be a little higher or lower.`,
    `<strong>Mac 的内存并不是全部都能给 GPU 用。</strong>macOS 只让 GPU 使用其中一部分。我们实测了一台 Mac：${m.memory_gb} GB 的 ${esc(m.chip)}，GPU 可以用 ${measured}（${pct}%），和 Ollama 使用的上限相同。其他 Mac 我们没有测过，所以建议按内存的约 ${pct}% 估计；实际值可能略高或略低。`) + `</p></details>`;
}

// ---------- 2. Models that fit ----------
const FL_SHOW = 8;

function oursFor(profile) {
  return (state.ours && state.ours.profiles && state.ours.profiles[profile]) || null;
}

function renderFitList() {
  const cfg = state.config;
  $("fl-body").classList.toggle("hidden", !cfg);
  $("fl-choose").classList.toggle("hidden", !!cfg);
  if (!cfg) { state.fit = null; return; }
  const ours = oursFor(cfg.profile);
  state.fit = Calc.fitList(state.models, cfg.gpu_usable_gb, null);
  const d = state.fit;
  const ourOf = (m) => (ours && ours.ranked[m.ollama_name]) || null;          // [rank, score]
  const total = state.models.length, n = d.models.length, minK = kLabel(Calc.MIN_USEFUL_CTX);

  let status = L(
    `${n} of the ${total} models in our list fit on ${thisPC()}'s GPU (about ${gb(cfg.gpu_usable_gb)})` + (isWin()
      ? `, with at least ${minK} of context. Fit, speed and ranking are calculated, not tested on a Windows PC.`
      : `: llama.cpp models with at least ${minK} of context; for MLX builds only the model itself is checked, since
         MLX memory cannot be predicted yet.`),
    `我们列表里的 ${total} 个模型中，有 ${n} 个装得下${thisPC()}的 GPU（约 ${gb(cfg.gpu_usable_gb)}）` + (isWin()
      ? `，要求至少放得下 ${minK} 的上下文。能不能放下、速度和排名都是算出来的，没有在 Windows 电脑上测试过。`
      : `：llama.cpp 模型要求至少放得下 ${minK} 的上下文；MLX 版本只检查模型本身放不放得下，因为 MLX 的内存目前无法预测。`));
  if (!ours) {
    status += `<div class="notice">${L(`<strong>No ranking for ${thisPC()} yet.</strong> Models are listed by size.`,
                                      `<strong>${thisPC()}还没有排名。</strong>模型按大小排列。`)}</div>`;
  } else {
    status += L(" Ordered by our score.", "按我们的评分排序。");
  }
  $("fl-status").innerHTML = status;

  const q = $("fl-filter").value.trim().toLowerCase();
  let ordered = d.models;
  if (ours) {
    ordered = d.models.map((m, i) => ({ m, i })).sort((a, b) => {
      const ra = ourOf(a.m), rb = ourOf(b.m);
      if (ra && rb) return ra[0] - rb[0];
      if (ra || rb) return ra ? -1 : 1;
      return a.i - b.i;                                   // no benchmark data: after the rest, biggest first
    }).map((x) => x.m);
  }
  const rows = ordered.filter((m) => !q ||
    [m.hf_name, m.name, m.ollama_name, m.family, m.parameter_count].join(" ").toLowerCase().includes(q));
  const shown = (state.flAll || q) ? rows : rows.slice(0, FL_SHOW);
  const more = $("fl-more");
  more.classList.toggle("hidden", !!q || rows.length <= FL_SHOW);
  more.textContent = state.flAll ? L("Show fewer", "收起") : L(`Show all ${rows.length}`, `显示全部 ${rows.length} 个`);
  if (!rows.length) {
    $("fl-table").innerHTML = `<tbody><tr><td class="muted">${q ? L("No model matches this filter.", "没有符合筛选条件的模型。") :
      L(`No model in our list fits ${thisPC()}.`, `我们列表里没有装得下${thisPC()}的模型。`)}</td></tr></tbody>`;
    return;
  }
  let html = `<thead><tr>` +
             (ours ? `<th class="score sorted">${L("Our score", "我们的评分")} &#9660;</th>` : "") +
             `<th>${L("Model", "模型")}</th><th class="num">${L("Download", "下载大小")}</th>` +
             `<th class="num">${L("Longest context on GPU", "GPU 上最长上下文")}</th>` +
             `<th>${L("Next", "下一步")}</th></tr></thead><tbody>`;
  for (const m of shown) {
    const mt = m.mlx_measured_top;
    const ctx = m.max_ctx == null
      ? (mt ? `<span class="small">${L(`Measured: ${Number(mt.max_gib).toFixed(1)} GiB at ${num(mt.input_tokens)} tokens`,
                                       `实测：${num(mt.input_tokens)} tokens 时 ${Number(mt.max_gib).toFixed(1)} GiB`)}</span>` +
              `<div class="small muted">${esc(mt.device || "")}</div>`
            : `<span class="small muted">${L("No data", "无数据")}</span>`)
      : (m.max_ctx_is_low_estimate ? "&ge; " : "") + kLabel(m.max_ctx) +
        (m.native_ctx && m.max_ctx >= m.native_ctx ? ` <span class="small muted">${L("(model max)", "（模型上限）")}</span>` : "");
    const mlxTags = m.runner === "mlx"
      ? ` <span class="tag-mlx" title="${esc(L("MLX version: the longer the input, the more memory it uses.",
                                              "MLX 版本：输入越长，占用内存越多。"))}">MLX</span>` +
        ` <span class="tag-easy">${L("No context length to set", "无需设置上下文长度")}</span>` : "";
    const o = ourOf(m);
    const ourCell = !ours ? "" : `<td class="score">` + (o
      ? `${Math.round(o[1])}<div class="rank">#${o[0]}</div>`
      : (ours.unranked.includes(m.ollama_name)
        ? `<span class="small muted nobench">${L("No benchmark data", "无榜单数据")}</span>` : "&ndash;")) + `</td>`;
    html += `<tr>` + ourCell +
      `<td><div class="mname">${esc(m.ollama_name)}${mlxTags}</div>` +
      `<div class="small muted">${esc(m.hf_name || m.name)}</div>` +
      (m.based_on ? `<div class="small" style="color:var(--accent)">${esc(m.based_on)}</div>` : "") + `</td>` +
      `<td class="num">${m.download_gb != null ? Number(m.download_gb).toFixed(1) + " GB" : "?"}</td>` +
      `<td class="num">${ctx}</td>` +
      `<td><button type="button" class="secondary copy" data-use="${esc(m.ollama_name)}">${L("Select &rarr;", "选择 &rarr;")}</button></td></tr>`;
  }
  $("fl-table").innerHTML = html + "</tbody>";
}

$("fl-table").addEventListener("click", (e) => {
  const btn = e.target.closest("button");
  if (!btn) return;
  if (btn.dataset.use) {
    $("model").value = btn.dataset.use;
    state.need = null; $("need").value = "";
    renderPlan();
    location.hash = "#tune";
  }
});

// ---------- three pages ----------
function showPage() {
  const page = { "#find": "find", "#tune": "tune" }[location.hash] || "why";      // no hash: the introduction
  for (const p of ["why", "find", "tune"]) {
    $(`page-${p}`).classList.toggle("hidden", p !== page);
    $(`tab-${p}`).classList.toggle("active", p === page);
  }
  window.scrollTo(0, 0);
}

// ---------- the model chosen on page 2 (only models that fit the chosen computer) ----------
function fillModelSelect() {
  const select = $("model");
  const keep = select.value || recall("ctx_tool_model");
  const fits = state.fit ? state.fit.models : [];
  // Hidden: the model is chosen on page 2 ("Select"); this only keeps the choice.
  select.innerHTML = `<option value=""></option>` +
    fits.map((m) => `<option value="${esc(m.ollama_name)}">${esc(m.ollama_name)}</option>`).join("");
  if (keep && fits.some((m) => m.ollama_name === keep)) select.value = keep;
  renderPlan(state.need);
}

function selectedModel() {
  const name = $("model").value;
  return name ? state.models.find((m) => m.ollama_name === name) : null;
}

// ---------- 4. Memory by context length: texts ----------
function layoutLines(lay) {
  const total = lay.n_full + lay.n_swa + lay.n_fixed;
  const lines = [];
  if (lay.n_swa || lay.n_fixed) {
    const parts = [L(`${lay.n_full} of ${total} layers keep notes for every input token`,
                     `${total} 层中有 ${lay.n_full} 层为每个输入 token 都记一份`)];
    if (lay.n_swa) parts.push(L(`${lay.n_swa} keep notes only for the last ${num(lay.window)} tokens`,
                                `${lay.n_swa} 层只记最近 ${num(lay.window)} 个 token`));
    if (lay.n_fixed) parts.push(L(`${lay.n_fixed} keep a fixed-size state that does not grow`,
                                  `${lay.n_fixed} 层保存固定大小的状态，不会增长`));
    lines.push(parts.join(L("; ", "；")) + L(".", "。"));
  } else {
    lines.push(L(`All ${total} layers keep notes for every input token.`, `全部 ${total} 层都为每个输入 token 记一份。`));
  }
  lines.push(L(`Each extra token costs about ${num(lay.kib_per_token)} KiB (f16 KV cache) once the input is long.`,
               `输入较长时，每多一个 token 约多占 ${num(lay.kib_per_token)} KiB（f16 KV 缓存）。`));
  if (lay.note) lines.push(lay.window_unknown
    ? L(lay.note, `模型有 ${num(lay.window)} token 的滑动窗口，但文件没写清哪些层使用它，所以按全部层都是全注意力计算（会高估内存）。`)
    : lay.note);
  return lines;
}

function noteText(n) {
  switch (n.id) {
    case "model_too_big": return L("The model itself does not fit in the GPU memory budget, so no context length fits. Pick a smaller or more compressed model.",
                                   "模型本身就放不进 GPU 内存预算，所以任何上下文长度都放不下。请换一个更小或压缩程度更高的模型。");
    case "native": return L(`This model supports up to ${num(n.native)} tokens. Longer rows are shown for memory only; the model cannot use that much input.`,
                            `这个模型最多支持 ${num(n.native)} 个 token。更长的行只是列出内存供参考，模型用不了那么长的输入。`);
    case "kv_quant": return L("q8_0 and q4_0 store the KV cache in less memory, but Ollama only uses them when started with OLLAMA_FLASH_ATTENTION=1 and OLLAMA_KV_CACHE_TYPE. They may lower answer quality on long inputs. Their memory figures follow llama.cpp's storage format (1.0625 and 0.5625 bytes per value instead of 2) but have not been checked by measurement yet.",
                              "q8_0 和 q4_0 用更少的内存存 KV 缓存，但只有用 OLLAMA_FLASH_ATTENTION=1 和 OLLAMA_KV_CACHE_TYPE 启动 Ollama 时才会生效，长输入时可能降低回答质量。它们的内存数字按 llama.cpp 的存储格式计算（每个值 1.0625 和 0.5625 字节，f16 是 2 字节），还没有实测验证。");
    case "vision": return L(`The vision part of this model (${n.gb.toFixed(2)} GiB) is included in the model size: Ollama loads it onto the GPU together with the model.`,
                            `这个模型的视觉部分（${n.gb.toFixed(2)} GiB）已算进模型大小：Ollama 会把它和模型一起加载到 GPU 上。`);
    case "mlx_not_predicted": return L(
      "MLX memory cannot be predicted yet. In our measurements (gemma4:12b, qwen3.5:4b, qwen3.5:9b) it followed the formula up to about 8K tokens of input. Above 8K it no longer did: qwen3.5 grew 1.2 to 1.3 times faster than the formula, and gemma4:12b jumped in steps of 0.3125 GiB (320 MiB): repeats at the same length sometimes landed on different steps, e.g. 7.90 vs 8.22 GiB at about 9,760 tokens; between the steps it grew about as the formula says. We have not pinned down why, so we show no predicted figures rather than wrong ones. Where we measured a model ourselves, the measurements are shown below.",
      "MLX 的内存目前无法预测。我们的实测（gemma4:12b、qwen3.5:4b、qwen3.5:9b）显示，输入在大约 8K token 以内时符合公式；超过 8K 就不符合了：qwen3.5 比公式长得快 1.2 到 1.3 倍，gemma4:12b 按 0.3125 GiB（320 MiB）一级一级地跳：同样长度重复测试，有时落在不同的台阶上，例如约 9,760 token 时 7.90 和 8.22 GiB；台阶之间则大致符合公式。原因还没查清，所以我们宁可不给预测，也不给错误的数字。我们亲自测过的模型，实测数据列在下面。");
    case "mlx_num_ctx": return L("Why the context length need not be set (measured): with num_ctx (Ollama's context length setting) 2048, gemma4:12b, qwen3.5:4b and qwen3.5:9b still read a ~4,000-token input whole, and their memory did not change with num_ctx.",
                                 "为什么不需要设置上下文长度（实测）：num_ctx（Ollama 里的上下文长度设置）设为 2048 时，gemma4:12b、qwen3.5:4b 和 qwen3.5:9b 依然把约 4,000 token 的输入完整读完，内存也不随 num_ctx 变化。");
    case "mlx_kv": return L("Ollama's KV cache setting has no effect on MLX models (measured): with OLLAMA_KV_CACHE_TYPE set to q8_0 or q4_0, qwen3.5:9b (MLX) used exactly the same memory as with the default 16-bit cache.",
                            "Ollama 的 KV 缓存设置对 MLX 模型无效（实测）：OLLAMA_KV_CACHE_TYPE 设为 q8_0 或 q4_0 时，qwen3.5:9b（MLX）占用的内存和默认 16 位缓存完全一样。");
    default: return "";
  }
}

function recText(r) {
  switch (r.reason) {
    case "too_long": return L(`The task needs about ${kLabel(r.num_ctx)} tokens, but this model supports at most ${num(r.native)}. Shorten the input (split it, summarise it, or retrieve only the relevant parts).`,
                              `这个任务需要约 ${kLabel(r.num_ctx)} 个 token，但这个模型最多支持 ${num(r.native)} 个。请缩短输入（拆分、先总结，或只检索相关部分）。`);
    case "too_big": return L(`The task needs about ${kLabel(r.num_ctx)} tokens, more than ${thisPC()} can hold for this model (at most ${num(r.max)} tokens). Shorten the input or use a smaller model.`,
                             `这个任务需要约 ${kLabel(r.num_ctx)} 个 token，超过了${thisPC()}为这个模型能装下的上限（最多 ${num(r.max)} 个）。请缩短输入或换一个更小的模型。`);
    case "mlx": return L(`Ollama's MLX engine takes your whole ${num(r.need)}-token request (input + output). There is nothing to set.`,
                         `Ollama 的 MLX 引擎会完整处理你这次 ${num(r.need)} token 的请求（输入 + 输出），什么都不用设置。`);
    case "f16": return L(`Set the context length to ${num(r.num_ctx)}: enough for ${num(r.need)} tokens, and no bigger. This model reserves memory for the whole context length when it loads, so every extra token costs memory even if you never use it.`,
                         `把上下文长度设为 ${num(r.num_ctx)}：够 ${num(r.need)} 个 token 用，而且不多。这个模型加载时就会为整个上下文长度预留内存，所以每多一个 token 都要占内存，用不用都一样。`);
    case "quant": return L(`Set the context length to ${num(r.num_ctx)} with a ${r.kv_type} KV cache (the ${r.kv_type} memory figures follow llama.cpp's storage format but have not been checked by measurement yet): with the default f16 cache it would not fit.`,
                           `把上下文长度设为 ${num(r.num_ctx)}，并使用 ${r.kv_type} KV 缓存（${r.kv_type} 的内存数字按 llama.cpp 的存储格式计算，还没有实测验证）：用默认的 f16 缓存放不下。`);
    default: return r.message;
  }
}

function stepTitle(t) {
  const zh = { "In an interactive session": "在交互式会话里", "In a Modelfile (then run ollama create)": "写进 Modelfile（然后运行 ollama create）",
               "In an API request body": "在 API 请求里" };
  if (zh[t]) return L(t, zh[t]);
  const m = t.match(/^First, set a (\S+) KV cache and restart the Ollama app$/);
  return m ? L(t, `先设置 ${m[1]} KV 缓存，再重启 Ollama 应用`) : t;
}

// ---------- 4. Memory by context length ----------
function renderMeasured(m) {
  const box = $("plan-measured");
  box.classList.toggle("hidden", !m);
  if (!m) { box.innerHTML = ""; return; }
  const rows = m.rows.slice().sort((a, b) => a.input_tokens - b.input_tokens);
  const top = num(rows[rows.length - 1].input_tokens);
  box.innerHTML =
    `<h3 style="margin:14px 0 6px">${L("Measured memory (not a prediction)", "实测内存（不是预测）")}</h3>` +
    `<div style="overflow-x:auto"><table aria-label="Measured memory of this MLX model"><thead><tr>` +
    `<th class="num">${L("Input tokens", "输入 token 数")}</th><th class="num">${L("Memory (highest run)", "内存（取最高一次）")}</th>` +
    `<th class="num">${L("Runs", "次数")}</th></tr></thead><tbody>` +
    rows.map((r) => `<tr><td class="num">${num(r.input_tokens)}</td>` +
                    `<td class="num">${Number(r.max_gib).toFixed(2)} GiB</td><td class="num">${r.runs}</td></tr>`).join("") +
    `</tbody></table></div><ul class="small muted" style="margin-top:8px">` +
    `<li>${L(`Measured on one Mac only (${esc(m.device)}, ${esc(m.date)}). Other Macs may give different numbers.`,
             `只在一台 Mac 上测过（${esc(m.device)}，${esc(m.date)}）。其他 Mac 的结果可能不同。`)}</li>` +
    `<li>${L("This is memory right after the request finished, not the peak while the input was being read, which may be higher.",
             "这是请求结束后马上测的内存，不是读取输入时的峰值，峰值可能更高。")}</li>` +
    (m.swap_note ? `<li>${esc(m.swap_note)}</li>` : "") +
    `<li>${L(`Lengths we did not test are not shown. Above ${top} tokens we have no data.`,
             `没测过的长度不列出。超过 ${top} 个 token 我们没有数据。`)}</li></ul>`;
}

function headFacts(m, p) {
  const parts = [];
  if (m && m.download_gb != null) parts.push(L(`Download ${Number(m.download_gb).toFixed(1)} GB`, `下载 ${Number(m.download_gb).toFixed(1)} GB`));
  if (m && m.parameter_count) parts.push(L(`${esc(m.parameter_count)} parameters`, `${esc(m.parameter_count)} 参数`));
  if (p.native_ctx) parts.push(L(`Supports up to ${num(p.native_ctx)} tokens`, `最多支持 ${num(p.native_ctx)} tokens`));
  return parts.join(" · ");
}

function renderModelHead(p, mlx) {
  const cfg = state.config;
  const chip = chipOf(cfg);
  $("model-head").innerHTML =
    `<div class="label">${L("Your model", "你选的模型")}</div>` +
    `<div class="row2"><div><div class="name">${esc(p.model)}</div>` +
    `<div class="muted">${esc(p.hf_name)} · ${esc(chip ? chip.chip : "")}, ${cfg.memory_gb} GB</div>` +
    `<div class="small muted">${headFacts(selectedModel(), p)}</div>` +
    `<div class="tags">${mlx ? `<span class="tag-mlx">MLX</span> <span class="tag-easy">${L("No context length to set", "无需设置上下文长度")}</span>`
                               : `<span class="tag-untested">${L("Needs a context length", "需要设置上下文长度")}</span>`}</div></div>` +
    `<a class="btn secondary" href="#find">${L("&larr; Choose another model", "&larr; 换一个模型")}</a></div>`;
}

// What happens without a context length. Newer Ollama versions choose the default from the GPU memory
// (docs.ollama.com/context-length: < 24 GiB 4K, 24-48 GiB 32K, >= 48 GiB 256K); older ones always use 4,096.
function defaultCtxNote(gpuGiB) {
  if (isWin()) {
    const v = state.config.memory_gb, big = v >= 24;
    return { en: `If you don't set it, newer Ollama versions choose the default from the graphics memory: ` +
                 (big ? `32K tokens from 24 GiB, 4,096 below that. Your card has ${v} GB, so ${v > 24 ? "probably 32K" : "it can be either"}.`
                      : `4,096 tokens below 24 GiB, so on this PC probably 4,096.`) +
                 ` We have not tested this on Windows. The command below sets it to what your task needs.`,
             zh: `如果不设置，较新的 Ollama 会按显存选默认值：` +
                 (big ? `24 GiB 及以上是 32K，以下是 4,096。你的显卡是 ${v} GB，${v > 24 ? "大概是 32K" : "两种都有可能"}。`
                      : `24 GiB 以下是 4,096 个 token，所以这台电脑大概是 4,096。`) +
                 `我们没有在 Windows 上测试过。下面的命令会把它设成你的任务需要的长度。` };
  }
  const g = gb(gpuGiB);
  const same = " Either way, the command below sets it to what your task needs.";
  const sameZh = "无论哪种情况，下面的命令都会把它设成你的任务需要的长度。";
  if (gpuGiB < 24) {
    return { en: `If you don't set it, Ollama uses 4,096 tokens and refuses longer inputs with an error (measured with
                  Gemma 4 12B on a 16 GB Mac; the default may differ with other Ollama versions).`,
             zh: `如果不设置，Ollama 默认用 4,096 个 token，更长的输入会直接报错（在 16 GB 的 Mac 上用 Gemma 4 12B 实测；其他 Ollama 版本的默认值可能不同）。` };
  }
  const k = gpuGiB < 48 ? "32K" : "256K";
  return { en: `If you don't set it, newer Ollama versions choose the default from the GPU memory: on this Mac (about
                ${g} for the GPU) probably ${k} tokens. That is usually more than the task needs, and this model takes
                the memory for all of it as soon as it loads, which can leave little for anything else or not fit at
                all. Older Ollama versions use 4,096 and refuse longer inputs. Not measured on a Mac this size.${same}`,
           zh: `如果不设置，较新的 Ollama 会按 GPU 内存选默认值：这台 Mac（GPU 约 ${g}）大概是 ${k} 个 token。这通常比任务需要的多得多，而这个模型一加载就按整个长度占用内存，可能挤占其他程序的内存，甚至放不下。较旧的 Ollama 默认用 4,096，更长的输入会报错。没有在这么大内存的 Mac 上实测过。${sameZh}` };
}

function renderPlan(need) {
  const model = selectedModel();
  showError("plan-error", "");
  const show = !!(model && state.config);
  $("model-head").classList.toggle("hidden", !show);
  $("model-none").classList.toggle("hidden", show);
  $("setup-card").classList.toggle("hidden", !show);
  $("plan-card").classList.toggle("hidden", !show);
  for (const b of document.querySelectorAll(".preset")) b.classList.toggle("chosen", show && Number(b.dataset.need) === need);
  if (!show) { $("rec").innerHTML = ""; return; }
  store("ctx_tool_model", model.ollama_name);
  state.need = need == null ? null : need;
  const p = Calc.plan(model, state.config.gpu_usable_gb, state.need, state.os);
  const mlx = p.runner === "mlx";
  renderModelHead(p, mlx);
  $("setup-title").textContent = mlx ? L("Download and run it", "下载并运行") : L("Set the context length", "设置上下文长度");
  $("task-box").classList.toggle("hidden", mlx);
  const fact = (k, v, s, cls) => `<div class="fact ${cls || ""}"><div class="k">${k}</div><div class="v">${v}</div>` +
                                 (s ? `<div class="s">${s}</div>` : "") + `</div>`;
  const pct = Math.round(state.hw.gpu_usable.fraction * 100);
  $("plan-sub").innerHTML =
    fact(L("Model", "模型"), esc(p.model), esc(p.hf_name), "wide") +
    fact(L("Engine", "运行方式"), mlx ? "MLX" : "GGUF / llama.cpp") +
    fact(L("Model size", "模型大小"), gb(p.weights_gb + (p.projector_gb || 0)),
         (p.projector_gb ? L(`incl. vision part ${gb(p.projector_gb)} · `, `含视觉部分 ${gb(p.projector_gb)} · `) : "") +
         L(`+ runtime ${gb(p.overhead_gb)}`, `+ 运行开销 ${gb(p.overhead_gb)}`)) +
    fact(L("Supports up to", "最多支持"), `${p.native_ctx ? num(p.native_ctx) : "?"} tokens`) +
    fact(L("The GPU can use", "GPU 可用"), gb(p.gpu_limit_gb),
         state.config.gpu_usable_measured ? L("measured on this Mac type", "在这种 Mac 上实测")
                                          : L(`about ${pct}%, not tested`, `约 ${pct}%，未测试`));

  $("plan-engine").innerHTML = mlx
    ? L(`<strong class="big">With this model you don't need to set a context length.</strong>
         It reads your whole input. But memory still grows with the text in the conversation, and long inputs are
         slow: on a Mac with little memory, don't paste very long documents in one go.
         <div class="small" style="margin-top:6px">Measured on a 16 GB M4: with nothing set, Gemma 4 12B (MLX) read a
         20,664-token document and answered correctly. At about 32,750 tokens of input it took about 7.5 minutes
         before answering, and its memory grew from 7.7 to 9.2 GiB.</div>`,
        `<strong class="big">这个模型不用设置上下文长度。</strong>它会完整读取你的输入。但内存仍会随对话里的内容增长，长输入也会很慢：内存小的 Mac 不要一次贴入很长的文档。<div class="small" style="margin-top:6px">在 16 GB 的 M4 上实测：什么都不设，Gemma 4 12B（MLX）读完了 20,664 token 的文档，并回答正确。输入约 32,750 token 时，它要等约 7.5 分钟才开始回答，内存从 7.7 GiB 涨到 9.2 GiB。</div>`)
    : L(`<strong class="big">This model needs a context length.</strong>
         It takes the memory for the whole context length as soon as it loads, however short your input is. So set
         it just big enough for your task: choose your task below and you get one command that sets it up.
         <div class="small" style="margin-top:6px">${defaultCtxNote(p.gpu_limit_gb).en}</div>`,
        `<strong class="big">这个模型需要设置上下文长度。</strong>它一加载就按整个上下文长度占用内存，不管你的输入有多短。所以要设得刚好够你的任务用：在下面选择你的任务，就会得到一条完成设置的命令。<div class="small" style="margin-top:6px">${defaultCtxNote(p.gpu_limit_gb).zh}</div>`);
  $("plan-layout").innerHTML = !p.layout ? "" :
    `<details class="more"><summary>${L("Model details", "模型结构")}</summary><ul class="layout small">` +
    layoutLines(p.layout).map((l) => `<li>${esc(l)}</li>`).join("") + `</ul></details>`;

  const predicted = p.memory_predicted;
  $("plan-mem").classList.toggle("hidden", !predicted);
  $("plan-nomem").classList.toggle("hidden", predicted);
  renderMeasured(predicted ? null : p.mlx_measured);
  const notes = p.note_ids.map(noteText);
  if (!predicted) {
    $("plan-nomem").innerHTML = `<details><summary><strong>${L("Memory is not predicted for MLX models yet. Why?", "MLX 模型的内存暂不预测。为什么？")}</strong></summary><p style="margin:6px 0 0">${esc(notes[0])}</p></details>`;
    $("plan-notes").innerHTML = moreNotes(notes.slice(1));
  } else {
    const kvLabel = { f16: L("f16 (default)", "f16（默认）"), q8_0: "q8_0", q4_0: "q4_0" };
    let html = `<thead><tr><th>${L("Context length (what you set)", "上下文长度（你设置的）")}</th>` +
      p.kv_types.map((k) => `<th>${kvLabel[k]}</th>`).join("") + "</tr></thead><tbody>";
    for (const row of p.table) {
      html += `<tr><td><strong>${esc(row.label)}</strong><span class="tok">${num(row.tokens)} tokens</span></td>`;
      for (const k of p.kv_types) {
        const c = row.cells[k];
        const cls = row.beyond_native ? "beyond" : (c.fits ? "fit" : "nofit");
        const pctBar = Math.min(100, 100 * c.total_gb / p.gpu_limit_gb);
        html += `<td><div class="cell ${cls}"><div class="t">${gb(c.total_gb)}</div>` +
                `<div class="d">${L("KV cache", "KV 缓存")} ${gb(c.kv_gb)}</div><div class="bar"><i style="width:${pctBar.toFixed(0)}%"></i></div></div></td>`;
      }
      html += "</tr>";
    }
    $("plan-table").innerHTML = html + "</tbody>";
    $("plan-capacity").innerHTML = `<div class="cap-title">${L("Largest context length that fits", "放得下的最大上下文长度")}</div><div class="cap-row">` +
      p.kv_types.map((k) => `<div class="cap ${p.capacity[k] ? "" : "none"}"><div class="k">${kvLabel[k]}</div>` +
        `<div class="v">${p.capacity[k] ? num(p.capacity[k]) + " tokens" : L("none", "放不下")}</div></div>`).join("") +
      "</div>";
    const big = p.note_ids.map((n, i) => n.id === "model_too_big" ? i : -1).filter((i) => i >= 0);
    $("plan-notes").innerHTML = big.map((i) => `<li>${esc(notes[i])}</li>`).join("") +
      moreNotes(notes.filter((_, i) => !big.includes(i)));
    const anyRed = p.table.some((row) => !row.beyond_native && p.kv_types.some((k) => !row.cells[k].fits));
    $("offload-warning").classList.toggle("hidden", !anyRed);
  }
  if (mlx) $("rec").innerHTML = `<div class="rec ok">${commandBox(model.ollama_name, null, null)}</div>`;
  else renderRecommendation(p.recommendation);
  if (need != null && $("rec").firstElementChild) $("rec").scrollIntoView({ behavior: "smooth", block: "start" });
}

function moreNotes(list) {
  return list.length ? `<li style="list-style:none;margin-left:-18px"><details class="more"><summary>${L("More notes", "更多说明")}</summary><ul>` +
    list.map((n) => `<li>${esc(n)}</li>`).join("") + `</ul></details></li>` : "";
}

// One command to paste into Terminal (Mac) or PowerShell (Windows): checks Ollama, downloads the model and (llama.cpp models)
// makes a copy of it with num_ctx set. It never changes Ollama's own settings (KV cache type).
function copyName(model, numCtx) {
  const tag = kLabel(numCtx).toLowerCase();
  return model.includes(":") ? `${model}-${tag}` : `${model}:${tag}`;
}
// PowerShell treats curly quotes as string quotes, so the messages here must not contain any.
function setupCommandWindows(model, numCtx) {
  const say = (en, zh) => `Write-Host "${L(en, zh)}"`;
  const lines = [
    "& {",
    "  if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {",
    "    " + say("Ollama is not installed. Download it from https://ollama.com/download, then run this again in a new PowerShell window.",
                 "没有安装 Ollama。请先从 https://ollama.com/download 下载安装，然后打开新的 PowerShell 窗口再运行一次。"),
    "    return",
    "  }",
    '  cmd /c "ollama list >nul 2>&1"',
    "  if ($LASTEXITCODE -ne 0) {",
    "    " + say("Ollama is not running. Open the Ollama app, then run this again.",
                 "Ollama 没有在运行。请先打开 Ollama 应用，然后再运行一次。"),
    "    return",
    "  }",
    `  ollama pull ${model}`,
    "  if ($LASTEXITCODE -ne 0) { return }",
  ];
  if (numCtx == null) {
    lines.push("  " + say(`Done. Start it with: ollama run ${model}`, `完成。用这条命令启动：ollama run ${model}`));
  } else {
    const name = copyName(model, numCtx);
    lines.push(`  $file = Join-Path $env:TEMP "Modelfile-${name.replace(/[^A-Za-z0-9._-]/g, "-")}"`,
               `  Set-Content -Path $file -Encoding ascii -Value "FROM ${model}", "PARAMETER num_ctx ${numCtx}"`,
               `  ollama create ${name} -f $file`,
               "  if ($LASTEXITCODE -ne 0) { return }",
               "  " + say(`Done. Start it with: ollama run ${name}  (num_ctx ${numCtx})`,
                          `完成。用这条命令启动：ollama run ${name}（num_ctx ${numCtx}）`));
  }
  lines.push("}");
  return lines.join("\n") + "\n";
}
function setupCommand(model, numCtx) {
  if (isWin()) return setupCommandWindows(model, numCtx);
  const say = (en, zh) => `echo "${L(en, zh)}"`;
  const lines = [
    "if ! command -v ollama >/dev/null 2>&1; then",
    "  " + say("Ollama is not installed. Download it from https://ollama.com/download, then run this again.",
               "没有安装 Ollama。请先从 https://ollama.com/download 下载安装，然后再运行一次。"),
    "elif ! ollama list >/dev/null 2>&1; then",
    "  " + say("Ollama is not running. Open the Ollama app, then run this again.",
               "Ollama 没有在运行。请先打开 Ollama 应用，然后再运行一次。"),
    "else",
  ];
  if (numCtx == null) {
    lines.push(`  ollama pull ${model} &&`,
               "  " + say(`Done. Start it with: ollama run ${model}`, `完成。用这条命令启动：ollama run ${model}`));
  } else {
    const name = copyName(model, numCtx);
    const file = `/tmp/Modelfile-${name.replace(/[^A-Za-z0-9._-]/g, "-")}`;
    lines.push(`  ollama pull ${model} &&`,
               `  printf 'FROM ${model}\\nPARAMETER num_ctx ${numCtx}\\n' > ${file} &&`,
               `  ollama create ${name} -f ${file} &&`,
               "  " + say(`Done. Start it with: ollama run ${name}  (num_ctx ${numCtx})`,
                          `完成。用这条命令启动：ollama run ${name}（num_ctx ${numCtx}）`));
  }
  lines.push("fi");
  return lines.join("\n");
}
// The four steps from "nothing installed" to a chat, for the chosen system. The command itself is folded.
function commandBox(model, numCtx, kvType) {
  const win = isWin();
  const cmd = setupCommand(model, numCtx);
  const name = numCtx == null ? model : copyName(model, numCtx);
  const run = `ollama run ${name}`;
  const size = (selectedModel() || {}).download_gb;
  const gbText = size == null ? "" : `${Number(size).toFixed(1)} GB`;
  const key = (k) => `<kbd>${k}</kbd>`;
  const what = numCtx == null
    ? L("It checks that Ollama is installed and running, then downloads the model.",
        "它会检查 Ollama 是否已安装并在运行，然后下载模型。")
    : L(`It checks that Ollama is installed and running, downloads the model, and makes a copy named ${name} with the context length set to ${num(numCtx)} (Ollama calls this setting num_ctx), so you do not have to set it again.`,
        `它会检查 Ollama 是否已安装并在运行，下载模型，再生成一个名为 ${name}、上下文长度为 ${num(numCtx)} 的副本（Ollama 里这个设置叫 num_ctx），以后就不用再设置了。`);
  const kvWarn = kvType && kvType !== "f16"
    ? `<div class="kv-warn">${L(`This setting also needs a ${esc(kvType)} KV cache. The command does not change it, because it is a setting of the whole of Ollama (all models). Set it with the manual steps below.`,
                                 `这个设置还需要 ${esc(kvType)} KV 缓存。命令不会改它，因为这是整个 Ollama 的设置（对所有模型都有效）。请按下面的手动步骤设置。`)}</div>` : "";
  const open = win
    ? { title: L("Open PowerShell", "打开 PowerShell"),
        text: L(`Click the <strong>Start</strong> menu, type <strong>PowerShell</strong> and press ${key("Enter")}. If you have only just installed Ollama, open a new PowerShell window.`,
                `点<strong>开始</strong>菜单，输入 <strong>PowerShell</strong>，按 ${key("Enter")}。如果刚刚才装好 Ollama，请打开一个新的 PowerShell 窗口。`) }
    : { title: L("Open Terminal", "打开“终端”"),
        text: L(`Press ${key("&#8984; Command")} + ${key("Space")}, type <strong>Terminal</strong> and press ${key("Return")}.`,
                `按 ${key("&#8984; Command")} + ${key("空格")}，输入<strong>终端</strong>（或 Terminal），按 ${key("回车")}。`) };
  const paste = win
    ? L(`Click in the PowerShell window, press ${key("Ctrl")} + ${key("V")}, then ${key("Enter")}. If Windows warns about pasting several lines, choose to paste anyway.`,
        `点一下 PowerShell 窗口，按 ${key("Ctrl")} + ${key("V")}，再按 ${key("Enter")}。如果 Windows 提醒你正在粘贴多行内容，选择仍然粘贴。`)
    : L(`Click in the Terminal window, press ${key("&#8984; Command")} + ${key("V")}, then ${key("Return")}.`,
        `点一下“终端”窗口，按 ${key("&#8984; Command")} + ${key("V")}，再按 ${key("回车")}。`);
  const wait = L(`It downloads the model${gbText ? ` (${gbText})` : ""}, which can take a while. Wait until it says <strong>Done</strong>.`,
                 `它会下载模型${gbText ? `（${gbText}）` : ""}，可能要等一会儿。看到<strong>完成</strong>两个字就好了。`);
  const untested = win ? `<p class="small muted">${L("We have not tried this command on a Windows PC yet.", "我们还没有在 Windows 电脑上试过这条命令。")}</p>` : "";
  const step = (title, body) => `<li><div class="st">${title}</div>${body}</li>`;
  return `<h4 class="cmd-title">${L(`Set it up on your ${win ? "Windows PC" : "Mac"}: 4 steps`, `在你的 ${win ? "Windows 电脑" : "Mac"} 上设置：4 步`)}</h4>${kvWarn}
    <ol class="setup-steps">` +
    step(L("Install Ollama", "安装 Ollama"),
      `<p>${L("Ollama is the app that runs the model. Install it and open it once. Already have it? Just make sure it is open.",
              "Ollama 是用来运行模型的软件。安装后打开一次。已经装过的话，确认它开着就行。")}</p>
       <a class="btn-link" href="https://ollama.com/download" target="_blank" rel="noopener">${L("Download Ollama", "下载 Ollama")} &#8599;</a>`) +
    step(open.title, `<p>${open.text}</p>`) +
    step(L("Copy this command and paste it there", "复制这条命令，粘贴进去"),
      `<button type="button" class="copy-main" data-copy="${esc(cmd)}">${L("Copy the command", "复制命令")}</button>
       <p>${paste} ${wait}</p>${untested}
       <details class="cmd-more"><summary>${L("See the command and what it does", "看看这条命令和它做了什么")}</summary>
         <p class="small">${what}</p><pre>${esc(cmd)}</pre></details>`) +
    step(L("Start chatting", "开始聊天"),
      `<p>${L("In the same window, run this, then type your question:", "在同一个窗口里运行下面这条，然后直接输入你的问题：")}</p>
       <div class="run-line"><code>${esc(run)}</code><button type="button" class="secondary" data-copy="${esc(run)}">${L("Copy", "复制")}</button></div>
       <p class="small muted">${L("Type /bye to leave. Next time you only need steps 2 and 4.", "输入 /bye 退出。下次只要做第 2 步和第 4 步。")}</p>`) +
    `</ol>`;
}

function renderRecommendation(r) {
  if (!r) { $("rec").innerHTML = ""; return; }
  if (!r.fits) {
    $("rec").innerHTML = `<div class="rec no"><strong>${L("No setting fits.", "没有能放下的设置。")}</strong> ${esc(recText(r))}</div>`;
    return;
  }
  const steps = r.steps.map((s) => `<h4>${esc(stepTitle(s.title))}</h4><pre>${esc(s.code)}</pre>`).join("");
  $("rec").innerHTML = `<div class="rec ok"><div class="small muted">${L("Recommended", "推荐")}</div>
      <div class="big">${L("Context length", "上下文长度")} = ${num(r.num_ctx)}</div>
      <p style="margin:4px 0 0">${esc(recText(r))} ${L(`Memory: about ${gb(r.total_gb)} in total (KV cache ${gb(r.kv_gb)}, ${esc(r.kv_type)}).`,
                                                     `内存：总共约 ${gb(r.total_gb)}（KV 缓存 ${gb(r.kv_gb)}，${esc(r.kv_type)}）。`)}</p>
      ${commandBox(selectedModel().ollama_name, r.num_ctx, r.kv_type)}
      <details${r.kv_type !== "f16" ? " open" : ""}><summary>${L("Don't want to use the command? Set it by hand", "不想用命令？手动设置")}</summary><div class="steps">${steps}</div></details></div>`;
}

// ---------- "Not sure?" help: how to find the chip and memory, or the graphics card ----------
// Screenshots: docs/img/mac-info-1.png, -2.png, ... (a missing picture is simply left out).
const MAC_HELP = [
  [`Click the <strong>Apple logo</strong> in the top-left corner of the screen, then choose <strong>About This Mac</strong>.`,
   `点屏幕最左上角的<strong>苹果标志</strong>，然后选择<strong>关于本机</strong>（英文系统里叫 About This Mac）。`],
  [`The window shows <strong>Chip</strong> (for example "Apple M4") and <strong>Memory</strong> (for example "16 GB"). Choose the same two on this page.`,
   `窗口里会显示<strong>芯片</strong>（Chip，例如“Apple M4”）和<strong>内存</strong>（Memory，例如“16 GB”）。在本页选择一样的芯片和内存就可以了。`],
];
const WINDOWS_HELP = [
  [`Press <strong>Ctrl + Shift + Esc</strong> to open <strong>Task Manager</strong>, then choose <strong>Performance</strong> on the left.`,
   `按 <strong>Ctrl + Shift + Esc</strong> 打开<strong>任务管理器</strong>，然后在左边选择<strong>性能</strong>。`],
  [`Click <strong>GPU</strong>. If there are two (GPU 0 and GPU 1), choose the one that says <strong>NVIDIA GeForce RTX</strong> or <strong>AMD Radeon RX</strong>. Its name is in the top-right corner, for example "NVIDIA GeForce RTX 4060 Laptop GPU" or "AMD Radeon RX 7600M XT". Choose <strong>Laptop</strong> on this page if an NVIDIA name ends with "Laptop GPU", or if an AMD number is followed by M or S (7600M XT, 7700S). A name without RX, such as "AMD Radeon Graphics" or "Radeon 780M", is a graphics chip built into the processor and is not supported yet.`,
   `点 <strong>GPU</strong>。如果有两个（GPU 0 和 GPU 1），选写着 <strong>NVIDIA GeForce RTX</strong> 或 <strong>AMD Radeon RX</strong> 的那个。右上角就是显卡型号，例如“NVIDIA GeForce RTX 4060 Laptop GPU”或“AMD Radeon RX 7600M XT”。NVIDIA 名字里有“Laptop GPU”的，或者 AMD 数字后面带 M 或 S 的（7600M XT、7700S），在本页选<strong>笔记本电脑</strong>。名字里没有 RX 的，比如“AMD Radeon Graphics”或“Radeon 780M”，是处理器自带的集成显卡，暂时还不支持。`],
  [`Below the graphs, <strong>Dedicated GPU memory</strong> shows two numbers, for example "1.2/8.0 GB". The second one is the graphics memory. Don't use "Shared GPU memory".`,
   `图表下面的<strong>专用 GPU 内存</strong>有两个数字，例如“1.2/8.0 GB”，后面那个就是显存。不要看“共享 GPU 内存”。`],
];
function renderHelp() {
  const win = isWin();
  $("mac-help-title").textContent = win ? L("How to find your graphics card", "怎么查你的显卡")
                                        : L("How to find your Mac's chip and memory", "怎么查你的 Mac 的芯片和内存");
  $("mac-help-steps").innerHTML = (win ? WINDOWS_HELP : MAC_HELP).map(([en, zh], i) =>
    `<li>${L(en, zh)}${win ? "" : `<img src="img/mac-info-${i + 1}.png" alt="" loading="lazy" onerror="this.remove()">`}</li>`).join("");
}
$("mac-help-open").addEventListener("click", (e) => { e.preventDefault(); renderHelp(); $("mac-help").showModal(); });
$("mac-help-close").addEventListener("click", () => $("mac-help").close());
$("mac-help").addEventListener("click", (e) => { if (e.target === $("mac-help")) $("mac-help").close(); });

// ---------- wiring ----------
window.addEventListener("hashchange", showPage);
for (const b of document.querySelectorAll(".langs button")) b.addEventListener("click", () => setLang(b.dataset.lang));
for (const b of document.querySelectorAll("#os-choice button")) b.addEventListener("click", () => {
  if (state.data && b.dataset.os !== state.os) setOS(b.dataset.os);
});
$("brand").addEventListener("change", () => chooseConfig(null, { brand: $("brand").value, form: $("form").value, chip: "" }));
$("form").addEventListener("change", () => chooseConfig(null, { brand: $("brand").value, form: $("form").value, chip: "" }));
$("chip").addEventListener("change", () => {
  const chip = $("chip").value, configs = chip ? configsOf(chip) : [];
  chooseConfig(configs.length ? configs[0].profile : null, { brand: $("brand").value, form: $("form").value, chip });
});
$("memory").addEventListener("change", () => chooseConfig($("memory").value || null));
$("fl-filter").addEventListener("input", renderFitList);
$("fl-more").addEventListener("click", () => { state.flAll = !state.flAll; renderFitList(); });
$("rec").addEventListener("click", async (e) => {
  const btn = e.target.closest("button[data-copy]");
  if (!btn) return;
  const label = btn.dataset.label || (btn.dataset.label = btn.textContent);
  try { await navigator.clipboard.writeText(btn.dataset.copy); btn.textContent = L("Copied", "已复制") + " \u2713"; }
  catch (err) {                                            // not allowed to copy: show the command, so it can be selected
    btn.textContent = L("Select and copy", "请手动复制");
    const more = btn.parentElement.querySelector("details.cmd-more");
    if (more) more.open = true;
  }
  clearTimeout(btn.copyTimer);
  btn.copyTimer = setTimeout(() => { btn.textContent = label; }, 2000);
});
$("recommend").addEventListener("click", () => {
  const need = parseInt($("need").value, 10);
  if (!need || need <= 0) {
    showError("plan-error", L("Enter how many tokens one request needs, e.g. 6000.", "请输入一次请求需要多少 token，例如 6000。"));
    return;
  }
  renderPlan(need);
});
for (const btn of document.querySelectorAll(".preset")) {
  btn.addEventListener("click", () => { $("need").value = btn.dataset.need; renderPlan(parseInt(btn.dataset.need, 10)); });
}
$("need").addEventListener("keydown", (e) => { if (e.key === "Enter") $("recommend").click(); });

(async function start() {
  const saved = recall("ctx_tool_lang");
  setLang(saved || ((navigator.language || "").toLowerCase().startsWith("zh") ? "zh-CN" : "en"));
  showPage();
  try {
    const [models, macs, macOurs, cards, winOurs] = await Promise.all([
      getJSON("data/models.json"),
      getJSON("data/macs.json"), getJSON("data/our_rankings.json", true),
      getJSON("data/windows.json"), getJSON("data/our_rankings_windows.json", true)]);
    state.allModels = models.models;
    state.data = { mac: { hw: macs, ours: macOurs },
                   windows: { hw: cards, ours: winOurs } };
    // Nothing is chosen on a first visit. A returning visitor gets the last choice back (before 2026-12-17 the
    // website knew only Macs and stored no os).
    const os = recall("ctx_tool_os") || (recall(OS_KEY.mac) ? "mac" : null);
    if (OS_KEY[os]) setOS(os);
    else { renderPicker(); renderAll(); }
  } catch (e) {
    showError("load-error", `${e.message}. ` + L("If you opened this file directly from disk, serve the folder instead " +
              "(python3 -m http.server -d docs) or open the GitHub Pages address.",
              "如果你是直接双击打开的文件，请改用本地服务器打开（python3 -m http.server -d docs），或打开 GitHub Pages 网址。"));
  }
})();
