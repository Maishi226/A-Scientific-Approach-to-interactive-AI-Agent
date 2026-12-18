// Local Model Config Helper calculations: which models fit a computer, memory by context length, and the num_ctx to set.
// Pure functions, no page code, so the same file runs in the browser and in Node (tools/check_calc.py
// compares every result with the Python formulas in ctx_planner.py).
//
// Units: memory in GiB (1 GiB = 1024^3 bytes). Download sizes in GB, as `ollama list` shows them.
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.Calc = factory();
}(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const GB = 1024 ** 3;
  const KV_TYPES = [["f16", 2.0], ["q8_0", 1.0625], ["q4_0", 0.5625]];
  const BPE = Object.fromEntries(KV_TYPES);
  const TABLE_LENGTHS = [4096, 8192, 16384, 32768, 65536, 131072];   // memory table: 4K to 128K
  const HEADROOM = 0.9;          // 10% of the KV budget kept spare
  const OVERHEAD = 0.5;          // GiB for the runtime
  const MIN_USEFUL_CTX = 4096;   // a llama.cpp model must hold at least this much on the GPU to be listed

  const roundDown = (n, step = 1024) => Math.floor(n / step) * step;
  const roundUp = (n, step = 1024) => Math.ceil(n / step) * step;
  const fmtK = (tokens) => { const k = tokens / 1024; return (Number.isInteger(k) ? String(k) : k.toFixed(1)) + "K"; };
  const num = (n) => Math.round(n).toLocaleString("en-US");          // 6144 -> "6,144"

  // Python rounds .5 to the even neighbour when formatting; do the same so texts match ctx_planner.py.
  function roundHalfEven(x) {
    const f = Math.floor(x), d = x - f;
    if (d > 0.5) return f + 1;
    if (d < 0.5) return f;
    return f % 2 === 0 ? f : f + 1;
  }

  // ---------------- KV cache layout (from data/models.json, read from the model files) ----------------
  function layoutOf(model) {
    const c = model.ctx || {};
    const kv = c.kv_layout;
    if (!kv) return null;
    return {
      full: kv.full, swa: kv.swa, window: kv.window, n_full: kv.n_full, n_swa: kv.n_swa, n_fixed: kv.n_fixed,
      native: c.native_context || kv.native || 0, note: kv.note || "",
    };
  }

  // KV(T) = bytes per value x (FULL x T + SWA x min(T, window))
  function kvBytes(layout, tokens, bpe) {
    return bpe * (layout.full * tokens + layout.swa * Math.min(tokens, layout.window));
  }

  // Largest context whose KV cache fits in budgetBytes (solves kvBytes for T), capped at the model's maximum.
  function maxTokens(layout, budgetBytes, bpe, cap) {
    cap = cap || layout.native || 1e9;
    if (budgetBytes <= 0) return 0;
    let tokens;
    if (layout.swa && layout.window) {
      const atWindow = kvBytes(layout, layout.window, bpe);
      if (budgetBytes <= atWindow) tokens = budgetBytes / (bpe * (layout.full + layout.swa));
      else if (layout.full) tokens = layout.window + (budgetBytes - atWindow) / (bpe * layout.full);
      else tokens = cap;
    } else if (layout.full) {
      tokens = budgetBytes / (bpe * layout.full);
    } else {
      tokens = cap;                                   // nothing grows with the input
    }
    return Math.trunc(Math.min(tokens, cap));
  }

  function describeLayout(layout, bpe, kvName) {
    const total = layout.n_full + layout.n_swa + layout.n_fixed;
    const lines = [];
    if (layout.n_swa || layout.n_fixed) {
      const parts = [`${layout.n_full} of ${total} layers keep notes for every input token`];
      if (layout.n_swa) parts.push(`${layout.n_swa} keep notes only for the last ${num(layout.window)} tokens`);
      if (layout.n_fixed) parts.push(`${layout.n_fixed} keep a fixed-size state that does not grow`);
      lines.push(parts.join("; ") + ".");
    } else {
      lines.push(`All ${total} layers keep notes for every input token.`);
    }
    lines.push(`Each extra token costs about ${roundHalfEven(bpe * layout.full / 1024).toLocaleString("en-US")} KiB ` +
               `(${kvName} KV cache) once the input is long.`);
    if (layout.note) lines.push(layout.note);
    return lines;
  }

  function measuredTop(model) {
    const m = (model.ctx || {}).mlx_measured;
    const rows = (m && m.rows) || [];
    if (!rows.length) return null;
    const top = rows.reduce((a, b) => (b.input_tokens > a.input_tokens ? b : a));
    return { input_tokens: top.input_tokens, max_gb: top.max_gb, max_gib: top.max_gib, device: m.device };
  }

  // ---------------- page 1: models that fit this computer ----------------
  // usableGb: the GPU-usable memory of the chosen Mac or graphics card (memory x 74%), in GiB.
  // scores: {Ollama name: {score, use_case}} to order the list by, or null (the website passes null and orders by
  // our own score itself; tools/check_calc.py passes llmfit's scores to test the ordering).
  function fitList(models, usableGb, scores) {
    const bpe = BPE.f16;
    const fits = [];
    let tooBig = 0;
    for (const m of models) {
      const c = m.ctx || {};
      const layout = layoutOf(m);
      if (!layout || c.weights_gib == null) continue;
      // The vision part is loaded onto the GPU together with the model, so it counts too.
      const modelGb = c.weights_gib + (c.projector_gib || 0);
      const native = c.native_context || layout.native || null;
      const runner = c.runner || "llamacpp";
      let maxCtx;
      if (runner === "mlx") {
        // MLX memory is not predicted: the model is listed when the model itself + runtime fits.
        if (usableGb - modelGb - OVERHEAD <= 0) { tooBig++; continue; }
        maxCtx = null;
      } else {
        const budget = (usableGb - modelGb - OVERHEAD) * HEADROOM * GB;
        maxCtx = budget > 0 ? roundDown(maxTokens(layout, budget, bpe, native)) : 0;
        if (maxCtx < MIN_USEFUL_CTX) { tooBig++; continue; }
      }
      const r = (scores && scores[m.ollama_name]) || {};
      fits.push({
        name: m.name, hf_name: m.hf_name || m.name, family: m.family, provider: m.provider,
        parameter_count: m.parameter_count, ollama_name: m.ollama_name, runner, based_on: c.based_on,
        download_gb: m.download_gb, native_ctx: native, max_ctx: maxCtx,
        max_ctx_is_low_estimate: maxCtx != null && (layout.note || "").includes("overestimates"),
        mlx_measured_top: runner === "mlx" ? measuredTop(m) : null,
        use_case: r.use_case == null ? null : r.use_case,
        score: r.score == null ? null : r.score,
        pull: `ollama pull ${m.ollama_name}`,
      });
    }
    // Highest score first; models without a score come last, biggest first.
    fits.sort((a, b) => ((a.score == null) - (b.score == null)) || ((b.score || 0) - (a.score || 0)) ||
                        ((b.download_gb || 0) - (a.download_gb || 0)));
    return { models: fits, too_big: tooBig, scored: fits.filter((f) => f.score != null).length };
  }

  // ---------------- page 2: memory by context length, and the num_ctx to set ----------------
  function applySteps(model, numCtx, kv, os) {
    const steps = [
      { title: "In an interactive session", code: `ollama run ${model}\n/set parameter num_ctx ${numCtx}` },
      { title: "In a Modelfile (then run ollama create)", code: `FROM ${model}\nPARAMETER num_ctx ${numCtx}` },
      { title: "In an API request body", code: `"options": {"num_ctx": ${numCtx}}` },
    ];
    if (kv !== "f16" && os === "windows") {
      // Ollama's FAQ: on Windows Ollama reads the user's environment variables; quit it from the taskbar, then start it again.
      const set = (name, value) => `[Environment]::SetEnvironmentVariable('${name}', ${value}, 'User')`;
      steps.unshift({ title: `First, set a ${kv} KV cache and restart the Ollama app`,
                      code: `# In PowerShell:\n${set("OLLAMA_FLASH_ATTENTION", "'1'")}\n${set("OLLAMA_KV_CACHE_TYPE", `'${kv}'`)}\n` +
                            `# Then quit Ollama from its icon in the taskbar, and open it again from the Start menu.\n` +
                            `# Applies to all models. To undo, run these two lines and restart Ollama the same way:\n` +
                            `# ${set("OLLAMA_FLASH_ATTENTION", "$null")}\n# ${set("OLLAMA_KV_CACHE_TYPE", "$null")}` });
    } else if (kv !== "f16") {
      // Ollama's FAQ (docs.ollama.com/faq): on macOS set variables with launchctl setenv, then restart the app.
      // Running "ollama serve" by hand would clash with the app on the same port.
      steps.unshift({ title: `First, set a ${kv} KV cache and restart the Ollama app`,
                      code: `launchctl setenv OLLAMA_FLASH_ATTENTION 1\nlaunchctl setenv OLLAMA_KV_CACHE_TYPE ${kv}\n` +
                            `osascript -e 'quit app "Ollama"'; sleep 3; open -a Ollama\n` +
                            `# Applies to all models until you restart the Mac. To undo now:\n` +
                            `# launchctl unsetenv OLLAMA_FLASH_ATTENTION; launchctl unsetenv OLLAMA_KV_CACHE_TYPE\n` +
                            `# then quit and reopen Ollama the same way.` });
    }
    return steps;
  }

  const MLX_NOT_PREDICTED = "MLX memory cannot be predicted yet. In our measurements (gemma4:12b, qwen3.5:4b, " +
    "qwen3.5:9b) it followed the formula up to about 8K tokens of input. Above 8K it no longer did: qwen3.5 grew " +
    "1.2 to 1.3 times faster than the formula, and gemma4:12b jumped in steps of 0.3125 GiB (320 MiB): repeats at " +
    "the same length sometimes landed on different steps, e.g. 7.90 vs 8.22 GiB at about 9,760 tokens; between the " +
    "steps it grew about as the formula says. We have not pinned down why, so we show no predicted figures rather " +
    "than wrong ones. Where we measured a model ourselves, the measurements are shown below.";
  const MLX_NUM_CTX = "Why num_ctx is not needed (measured): with num_ctx 2048, gemma4:12b, qwen3.5:4b and " +
    "qwen3.5:9b still read a ~4,000-token input whole, and their memory did not change with num_ctx.";
  const MLX_KV = "Ollama's KV cache setting has no effect on MLX models (measured): with OLLAMA_KV_CACHE_TYPE set " +
    "to q8_0 or q4_0, qwen3.5:9b (MLX) used exactly the same memory as with the default 16-bit cache.";

  function tooLong(numCtx, native) {
    return { fits: false, reason: "too_long", num_ctx: numCtx, native, message: `The task needs about ${fmtK(numCtx)} tokens, but this model supports at most ` +
      `${num(native)}. Shorten the input (split it, summarise it, or retrieve only the relevant parts).` };
  }

  function plan(model, usableGb, need, os) {
    const c = model.ctx || {};
    const layout = layoutOf(model);
    const runner = c.runner || "llamacpp";
    const weightsGb = c.weights_gib;
    const base = { model: model.ollama_name, hf_name: model.hf_name || model.name, runner,
                   overhead_gb: OVERHEAD, native_ctx: layout.native, gpu_limit_gb: usableGb };

    if (runner === "mlx") {
      let rec = null;
      if (need != null) {
        const numCtx = roundUp(need);
        rec = layout.native && numCtx > layout.native
          ? Object.assign({ need }, tooLong(numCtx, layout.native))
          : { need, fits: true, mlx: true, num_ctx: null, reason: "mlx",
              message: `Ollama's MLX engine takes your whole ${num(need)}-token request (input + output). There is nothing to set.` };
      }
      return Object.assign(base, {
        weights_gb: weightsGb, projector_gb: 0, memory_predicted: false, mlx_measured: c.mlx_measured || null,
        layout_lines: [], kv_types: ["f16"], capacity: {}, table: [],
        notes: [MLX_NOT_PREDICTED, MLX_NUM_CTX, MLX_KV],
        note_ids: [{ id: "mlx_not_predicted" }, { id: "mlx_num_ctx" }, { id: "mlx_kv" }], recommendation: rec,
      });
    }

    const projectorGb = c.projector_gib || 0;
    const modelGb = weightsGb + projectorGb;
    const kvBudget = (usableGb - modelGb - OVERHEAD) * HEADROOM * GB;
    const kvNames = KV_TYPES.map(([k]) => k);
    const capacity = {};
    for (const k of kvNames) capacity[k] = kvBudget > 0 ? roundDown(maxTokens(layout, kvBudget, BPE[k])) : 0;

    const table = TABLE_LENGTHS.map((tokens) => {
      const cells = {};
      for (const k of kvNames) {
        const kvGb = kvBytes(layout, tokens, BPE[k]) / GB;
        cells[k] = { kv_gb: kvGb, total_gb: modelGb + OVERHEAD + kvGb, fits: kvBudget > 0 && tokens <= capacity[k] };
      }
      return { tokens, label: fmtK(tokens), beyond_native: Boolean(layout.native && tokens > layout.native), cells };
    });

    const notes = [], noteIds = [];
    if (kvBudget <= 0) noteIds.push({ id: "model_too_big" });
    if (layout.native && layout.native < TABLE_LENGTHS[TABLE_LENGTHS.length - 1]) noteIds.push({ id: "native", native: layout.native });
    noteIds.push({ id: "kv_quant" });
    if (projectorGb) noteIds.push({ id: "vision", gb: projectorGb });
    if (kvBudget <= 0) notes.push("The model itself does not fit in the GPU memory budget, so no context length " +
                                  "fits. Pick a smaller or more compressed model.");
    if (layout.native && layout.native < TABLE_LENGTHS[TABLE_LENGTHS.length - 1]) {
      notes.push(`This model supports up to ${num(layout.native)} tokens. Longer rows are shown for memory only; ` +
                 "the model cannot use that much input.");
    }
    notes.push("q8_0 and q4_0 store the KV cache in less memory, but Ollama only uses them when started with " +
               "OLLAMA_FLASH_ATTENTION=1 and OLLAMA_KV_CACHE_TYPE. They may lower answer quality on long inputs. " +
               "Their memory figures follow llama.cpp's storage format (1.0625 and 0.5625 bytes per value instead " +
               "of 2) but have not been checked by measurement yet.");
    if (projectorGb) notes.push(`The vision part of this model (${projectorGb.toFixed(2)} GiB) is included in the ` +
                                "model size: Ollama loads it onto the GPU together with the model.");

    let rec = null;
    if (need != null) {
      const numCtx = roundUp(need);
      if (layout.native && numCtx > layout.native) {
        rec = Object.assign({ need }, tooLong(numCtx, layout.native));
      } else {
        const kv = kvNames.find((k) => capacity[k] >= numCtx);
        if (kv == null) {
          rec = { need, fits: false, reason: "too_big", num_ctx: numCtx, max: Math.max(...Object.values(capacity)),
                  message: `The task needs about ${fmtK(numCtx)} tokens, more than this computer can ` +
                  `hold for this model (at most ${num(Math.max(...Object.values(capacity)))} tokens). Shorten the ` +
                  "input or use a smaller model." };
        } else {
          const kvGb = kvBytes(layout, numCtx, BPE[kv]) / GB;
          const message = kv === "f16"
            ? `Set num_ctx to ${num(numCtx)}: enough for ${num(need)} tokens, and no bigger. llama.cpp reserves ` +
              "the whole window when the model loads, so every extra token of num_ctx costs memory even if you " +
              "never use it."
            : `Set num_ctx to ${num(numCtx)} with a ${kv} KV cache (the ${kv} memory figures follow llama.cpp's ` +
              "storage format but have not been checked by measurement yet): with the default f16 cache it would " +
              "not fit.";
          rec = { need, fits: true, reason: kv === "f16" ? "f16" : "quant", num_ctx: numCtx, kv_type: kv, kv_gb: kvGb, total_gb: modelGb + OVERHEAD + kvGb,
                  message, steps: applySteps(model.ollama_name, numCtx, kv, os) };
        }
      }
    }
    return Object.assign(base, {
      weights_gb: weightsGb, projector_gb: projectorGb, memory_predicted: true,
      layout_lines: describeLayout(layout, BPE.f16, "f16"),
      layout: { n_full: layout.n_full, n_swa: layout.n_swa, n_fixed: layout.n_fixed, window: layout.window,
                kib_per_token: roundHalfEven(BPE.f16 * layout.full / 1024),
                window_unknown: (layout.note || "").includes("overestimates"), note: layout.note },
      kv_budget_gb: Math.max(0, kvBudget / GB),
      kv_types: kvNames, capacity, table, notes, note_ids: noteIds, recommendation: rec,
    });
  }

  return { GB, KV_TYPES, TABLE_LENGTHS, HEADROOM, OVERHEAD, MIN_USEFUL_CTX,
           roundDown, roundUp, fmtK, layoutOf, kvBytes, maxTokens, describeLayout, measuredTop, fitList, plan };
}));
