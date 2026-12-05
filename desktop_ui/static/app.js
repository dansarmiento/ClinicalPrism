/* ClinicalPrism Executive Progressive-Disclosure SPA — Strictly Escaped DOM Construction */
(function () {
  "use strict";

  const PLOTLY_CDN_URL = "https://cdn.plot.ly/plotly-2.35.2.min.js";
  const PLOTLY_CDN_SRI =
    "sha384-cCVCZkAjYNxaYKbM8lsArLznDF/SvMFr1jcZrvOpSTCa0W40ZAdLzHCEulnUa5i7";
  const THEME_STORAGE_KEY = "clinicalprism.theme";

  const CLINICAL_ACRONYMS = {
    hba1c: "HbA1c",
    bmi: "BMI",
    bp: "BP",
    sbp: "SBP",
    dbp: "DBP",
    ckd: "CKD",
    aki: "AKI",
    t2d: "T2D",
    t2dm: "T2DM",
    htn: "HTN",
    iqr: "IQR",
    sd: "SD",
    ci: "CI",
    fdr: "FDR",
    omop: "OMOP",
    ucum: "UCUM",
    snomed: "SNOMED",
    loinc: "LOINC",
    rxnorm: "RxNorm",
    id: "ID",
    n: "N",
  };

  const state = {
    sessionId: "session-" + Math.random().toString(36).slice(2, 10),
    currentTurn: null,
    activeTab: "sql",
    tableFilter: "",
    sortCol: null,
    sortAsc: true,
    plotlyLoadState: "pending",
    plotlyPromise: null,
    plotlyThemes: null,
    activePlotlyHost: null,
    visualRenderToken: 0,
    dqSummary: null,
    demoPresets: [],
    starterPrompts: [],
    m6Runs: [],
    selectedM6RunId: null,
    selectedM6RunPayload: null,
    selectedC10File: "",
    appMode: "demo",
    executionMode: "deterministic",
    llmHealth: null,
  };

  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === null || v === undefined) continue;
        if (k === "className") {
          node.className = String(v);
        } else if (k === "dataset" && typeof v === "object") {
          for (const [dk, dv] of Object.entries(v)) {
            node.dataset[dk] = String(dv);
          }
        } else if (k.startsWith("on") && typeof v === "function") {
          node.addEventListener(k.slice(2).toLowerCase(), v);
        } else {
          node.setAttribute(k, String(v));
        }
      }
    }
    for (const child of children) {
      if (child === null || child === undefined) continue;
      if (typeof child === "string" || typeof child === "number") {
        node.appendChild(document.createTextNode(String(child)));
      } else if (Array.isArray(child)) {
        for (const item of child) {
          if (item !== null && item !== undefined) {
            node.appendChild(
              typeof item === "string" || typeof item === "number"
                ? document.createTextNode(String(item))
                : item
            );
          }
        }
      } else {
        node.appendChild(child);
      }
    }
    return node;
  }

  function clearNode(node) {
    node.replaceChildren();
  }

  function readSavedTheme() {
    try {
      const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
      if (saved === "dark" || saved === "light") return saved;
    } catch (_err) {
      /* Ignore storage restrictions */
    }
    return "light";
  }

  function applyTheme(theme) {
    const resolved = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", resolved);
    const btn = document.getElementById("theme-toggle-btn");
    if (btn) {
      btn.textContent = resolved === "light" ? "Dark Mode" : "Light Mode";
    }
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, resolved);
    } catch (_err) {
      /* Ignore storage restrictions */
    }
  }

  function humanizeClinicalLabel(rawKey) {
    const raw = String(rawKey || "").trim();
    if (!raw) return "";
    const parts = raw.split(/[_\s]+/).filter(Boolean);
    if (!parts.length) return raw;
    let suffixUnit = "";
    const filtered = [];
    for (let i = 0; i < parts.length; i++) {
      const lower = parts[i].toLowerCase();
      if (lower === "pct" && i === parts.length - 1 && parts.length > 1) {
        suffixUnit = " (%)";
        continue;
      }
      if (lower === "pct") {
        filtered.push("Percent");
      } else if (CLINICAL_ACRONYMS[lower]) {
        filtered.push(CLINICAL_ACRONYMS[lower]);
      } else {
        filtered.push(lower.charAt(0).toUpperCase() + lower.slice(1));
      }
    }
    return filtered.join(" ") + suffixUnit;
  }

  function formatQuerySnippet(text, maxLen) {
    const cleaned = String(text || "").replace(/\s+/g, " ").trim();
    if (!cleaned) return "Untitled analysis";
    if (cleaned.length <= maxLen) return cleaned;
    return cleaned.slice(0, maxLen - 1).trimEnd() + "…";
  }

  function humanizeStatusLabel(status) {
    if (status === "ABSTAIN_OUT_OF_SCOPE") return "Out of Scope";
    if (status === "ZERO_COHORT") return "No Matching Patients";
    if (status === "AMBIGUOUS_CLARIFICATION") return "Clarification Needed";
    if (status === "EXECUTION_FAILED") return "Analysis Unavailable";
    if (status === "SUCCESS_WITH_CAVEATS") return "Completed with Notes";
    if (status === "SUCCESS") return "Completed";
    return String(status || "");
  }

  function statusBadgeClass(status) {
    if (status === "SUCCESS") return "status-pill status-pill--ok";
    if (status === "SUCCESS_WITH_CAVEATS") return "status-pill status-pill--warn";
    if (status === "EXECUTION_FAILED") return "status-pill status-pill--danger";
    return "status-pill status-pill--info";
  }

  function appendInlineFormatted(parent, text) {
    const tokenRe = /(\*\*[^*]+\*\*|`[^`]+`)/g;
    let lastIdx = 0;
    let match;
    while ((match = tokenRe.exec(text)) !== null) {
      if (match.index > lastIdx) {
        parent.appendChild(document.createTextNode(text.slice(lastIdx, match.index)));
      }
      const tok = match[0];
      if (tok.startsWith("**") && tok.endsWith("**")) {
        parent.appendChild(el("strong", null, tok.slice(2, -2)));
      } else if (tok.startsWith("`") && tok.endsWith("`")) {
        parent.appendChild(el("code", null, tok.slice(1, -1)));
      } else {
        parent.appendChild(document.createTextNode(tok));
      }
      lastIdx = tokenRe.lastIndex;
    }
    if (lastIdx < text.length) {
      parent.appendChild(document.createTextNode(text.slice(lastIdx)));
    }
  }

  function renderSafeMarkdown(container, markdownText) {
    clearNode(container);
    const lines = String(markdownText || "").split(/\r?\n/);
    let currentList = null;

    function flushList() {
      if (currentList) {
        container.appendChild(currentList);
        currentList = null;
      }
    }

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) {
        flushList();
        continue;
      }
      if (line.startsWith("### ")) {
        flushList();
        const h = el("h3", null);
        appendInlineFormatted(h, line.slice(4));
        container.appendChild(h);
      } else if (line.startsWith("## ")) {
        flushList();
        const h = el("h2", null);
        appendInlineFormatted(h, line.slice(3));
        container.appendChild(h);
      } else if (line.startsWith("# ")) {
        flushList();
        const h = el("h1", null);
        appendInlineFormatted(h, line.slice(2));
        container.appendChild(h);
      } else if (line.startsWith("- ") || line.startsWith("* ")) {
        if (!currentList) currentList = el("ul", null);
        const li = el("li", null);
        appendInlineFormatted(li, line.slice(2));
        currentList.appendChild(li);
      } else {
        flushList();
        const p = el("p", null);
        appendInlineFormatted(p, line);
        container.appendChild(p);
      }
    }
    flushList();
  }

  function loadScriptUrl(src, sriHash) {
    return new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = src;
      script.async = true;
      if (sriHash) {
        script.integrity = sriHash;
        script.crossOrigin = "anonymous";
      }
      script.onload = () => resolve();
      script.onerror = () => reject(new Error("Failed to load " + src));
      document.head.appendChild(script);
    });
  }

  async function ensurePlotlyLoaded() {
    if (window.Plotly) {
      if (state.plotlyLoadState === "pending") state.plotlyLoadState = "local";
      updatePlotlyBadge();
      return true;
    }
    if (!state.plotlyPromise) {
      state.plotlyPromise = (async () => {
        try {
          await loadScriptUrl("/static/vendor/plotly.min.js", null);
          if (window.Plotly) {
            state.plotlyLoadState = "local";
            return true;
          }
        } catch (_err) {
          /* Fall through to CDN */
        }
        try {
          await loadScriptUrl(PLOTLY_CDN_URL, PLOTLY_CDN_SRI);
          if (window.Plotly) {
            state.plotlyLoadState = "cdn";
            return true;
          }
        } catch (_err2) {
          /* Offline fallback */
        }
        state.plotlyLoadState = "offline";
        return false;
      })();
    }
    const ok = await state.plotlyPromise;
    updatePlotlyBadge();
    return ok;
  }

  function updatePlotlyBadge() {
    const badge = document.getElementById("plotly-status-badge");
    if (!badge) return;
    if (state.plotlyLoadState === "local") {
      badge.textContent = "Local";
      badge.className = "status-pill status-pill--ok";
    } else if (state.plotlyLoadState === "cdn") {
      badge.textContent = "CDN";
      badge.className = "status-pill status-pill--info";
    } else if (state.plotlyLoadState === "offline") {
      badge.textContent = "Offline Fallback";
      badge.className = "status-pill status-pill--warn";
    } else {
      badge.textContent = "Lazy";
      badge.className = "status-pill status-pill--neutral";
    }
  }

  function updateLLMHealthUI(health) {
    if (!health) return;
    state.appMode = health.mode || "demo";
    state.llmHealth = health.llm || null;
    const statusBadge = document.getElementById("llm-status-badge");
    const modelBadge = document.getElementById("llm-model-badge");
    const execSelect = document.getElementById("execution-mode-select");
    const llm = health.llm || null;

    if (statusBadge) {
      if (state.appMode === "demo" || (llm && llm.status === "unconfigured")) {
        statusBadge.textContent = "Demo";
        statusBadge.className = "status-pill status-pill--neutral";
      } else if (llm && llm.status === "ready") {
        statusBadge.textContent = "Ready";
        statusBadge.className = "status-pill status-pill--ok";
      } else {
        statusBadge.textContent = "Offline";
        statusBadge.className = "status-pill status-pill--danger";
        if (llm && llm.error) {
          statusBadge.title = llm.error;
        }
      }
    }

    if (modelBadge) {
      if (state.appMode === "demo") {
        modelBadge.textContent = "Offline fixtures";
        modelBadge.title = "Offline demo mode (zero outbound LLM calls)";
      } else if (llm) {
        const modelText = llm.advertised_model_id || llm.configured_model_id || "—";
        modelBadge.textContent = modelText;
        modelBadge.title = modelText + (llm.base_url ? " @ " + llm.base_url : "");
      } else {
        modelBadge.textContent = "—";
      }
    }

    if (execSelect) {
      const agenticOpt = execSelect.querySelector('option[value="agentic"]');
      if (state.appMode === "demo") {
        if (agenticOpt) agenticOpt.disabled = true;
        execSelect.value = "deterministic";
        state.executionMode = "deterministic";
      } else {
        if (agenticOpt) agenticOpt.disabled = false;
        const preferred =
          health.default_execution_mode === "deterministic" ? "deterministic" : "agentic";
        if (!execSelect.dataset.userTouched) {
          execSelect.value = preferred;
        }
        state.executionMode =
          execSelect.value === "deterministic" ? "deterministic" : "agentic";
      }
    }
  }

  function updateLastTurnLLMSummary(payload) {
    const summaryEl = document.getElementById("llm-turn-summary");
    if (!summaryEl) return;
    if (!payload) {
      summaryEl.textContent = "—";
      summaryEl.title = "";
      return;
    }
    const tel = payload.tier3 && payload.tier3.llm_telemetry;
    if (tel && tel.execution_mode === "agentic") {
      const pTok = Number(payload.c9 && payload.c9.telemetry ? payload.c9.telemetry.prompt_tokens : 0) || 0;
      const cTok = Number(payload.c9 && payload.c9.telemetry ? payload.c9.telemetry.completion_tokens : 0) || 0;
      const modeLabel = tel.thinking_escalated
        ? "Thinking ×" + tel.thinking_call_count
        : "Fast";
      let text = modeLabel + " · " + (pTok + cTok).toLocaleString() + " tok";
      if (tel.guardrail_fallback_count > 0) {
        text += " · Guardrail ×" + tel.guardrail_fallback_count;
      }
      summaryEl.textContent = text;
      summaryEl.title = text + (tel.model_id ? " (" + tel.model_id + ")" : "");
      return;
    }
    summaryEl.textContent = "Deterministic (0 tok)";
    summaryEl.title = "Deterministic execution";
  }

  async function refreshLLMHealth() {
    try {
      const health = await apiFetch("/api/health");
      updateLLMHealthUI(health);
    } catch (_err) {
      /* Preserve prior badge on transient probe error */
    }
  }

  async function apiFetch(url, options) {
    const resp = await fetch(url, options);
    const contentType = resp.headers.get("Content-Type") || "";
    const isJson = contentType.includes("application/json");
    const body = isJson ? await resp.json() : await resp.text();
    if (!resp.ok) {
      const msg =
        body && body.error && body.error.message
          ? body.error.message
          : "Request failed (" + resp.status + ")";
      throw new Error(msg);
    }
    return body;
  }

  function showError(msg) {
    const box = document.getElementById("error-banner");
    if (!msg) {
      box.classList.add("hidden");
      clearNode(box);
      return;
    }
    box.textContent = msg;
    box.classList.remove("hidden");
  }

  function setDevPopoverOpen(isOpen) {
    const popover = document.getElementById("dev-menu-popover");
    const btn = document.getElementById("dev-menu-btn");
    if (!popover || !btn) return;
    popover.classList.toggle("hidden", !isOpen);
    btn.setAttribute("aria-expanded", String(isOpen));
  }

  function openTier2Drawer(sectionId) {
    const drawer = document.getElementById("tier2-drawer");
    const btn = document.getElementById("toggle-tier2-btn");
    if (!drawer || !btn) return;
    drawer.classList.remove("hidden");
    btn.setAttribute("aria-expanded", "true");
    if (sectionId) {
      const target = document.getElementById(sectionId);
      if (target && typeof target.scrollIntoView === "function") {
        target.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    }
  }

  function openTier3Tab(tabName) {
    const panel = document.getElementById("tier3-inspector");
    const toggleBtn = document.getElementById("toggle-tier3-btn");
    if (!panel) return;
    panel.classList.remove("hidden");
    if (toggleBtn) toggleBtn.setAttribute("aria-expanded", "true");
    state.activeTab = tabName || "sql";
    for (const b of document.querySelectorAll(".tab-btn")) {
      b.classList.toggle("active", b.dataset.tab === state.activeTab);
    }
    setDevPopoverOpen(false);
    renderTier3Tab();
    if (typeof panel.scrollIntoView === "function") {
      panel.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  function renderStarterPrompts(prompts) {
    const grid = document.getElementById("starter-prompts-grid");
    if (!grid) return;
    clearNode(grid);
    for (const item of prompts || []) {
      grid.appendChild(
        el(
          "button",
          {
            type: "button",
            className: "starter-card",
            onClick: () => runQuery(item.query),
          },
          el("h3", { className: "starter-card__title" }, item.title),
          el("p", { className: "starter-card__desc" }, item.description),
          el("span", { className: "starter-card__cta" }, "Run analysis →")
        )
      );
    }
  }

  function renderScopeBar(payload) {
    const bar = document.getElementById("cohort-scope-bar");
    const body = document.getElementById("scope-body");
    clearNode(body);
    const c5 = payload.c9.telemetry.cohort_state;
    if (!c5) {
      bar.classList.add("hidden");
      return;
    }

    const chips = [];
    for (const inc of c5.inclusion_criteria || []) {
      chips.push({ label: "Included: " + inc.label, cls: "cohort-chip" });
    }
    for (const exc of c5.exclusion_criteria || []) {
      chips.push({ label: "Excluded: " + exc.label, cls: "cohort-chip cohort-chip--exclusion" });
    }
    for (const arm of c5.comparison_arms || []) {
      chips.push({ label: "Arm: " + arm.label, cls: "cohort-chip" });
    }
    const demo = c5.base_population && c5.base_population.demographics;
    if (demo && (demo.min_age !== null || demo.max_age !== null)) {
      const ageText =
        demo.min_age !== null && demo.max_age !== null
          ? "Ages " + demo.min_age + "–" + demo.max_age
          : demo.min_age !== null
            ? "Age " + demo.min_age + "+"
            : "Age ≤ " + demo.max_age;
      chips.push({ label: ageText, cls: "cohort-chip" });
    }
    if (c5.active_granularity && c5.active_granularity !== "NONE") {
      chips.push({
        label: humanizeClinicalLabel(c5.active_granularity) + " Trend",
        cls: "cohort-chip",
      });
    }
    if (!chips.length) {
      for (const cs of payload.c9.telemetry.concept_sets || []) {
        chips.push({ label: cs.entity_span, cls: "cohort-chip" });
      }
    }
    if (!chips.length) {
      chips.push({ label: "Active Patient Cohort", cls: "cohort-chip" });
    }

    bar.classList.remove("hidden");
    for (const chip of chips) {
      body.appendChild(
        el(
          "button",
          {
            type: "button",
            className: chip.cls,
            title: "Inspect cohort provenance and history",
            onClick: () => openTier2Drawer("tier2-timeline"),
          },
          chip.label
        )
      );
    }
  }

  function renderNonSuppressibleCaveats(payload) {
    const strip = document.getElementById("caveat-strip");
    clearNode(strip);

    const items = Array.isArray(payload.presented_caveats) ? payload.presented_caveats : [];
    const fallbackItems = [];
    if (!items.length && payload.c9) {
      for (const stat of payload.c9.structured_evidence.statistical_results || []) {
        for (const g of stat.guardrails || []) {
          fallbackItems.push({
            kind: "guardrail",
            severity: g === "SMALL_CELL_BLOCKED" ? "critical" : "warning",
            title: humanizeClinicalLabel(g),
            plain_english: g,
            inspect_target: "tier2_stats",
          });
        }
      }
      for (const msg of payload.c9.narrative.caveat_banners || []) {
        const isCritical =
          msg.toLowerCase().includes("small-cell") || msg.includes("SMALL_CELL_BLOCKED");
        fallbackItems.push({
          kind: isCritical ? "guardrail" : "clinical_notice",
          severity: isCritical ? "critical" : "warning",
          title: isCritical ? "Small-Cell Privacy Hold" : "Analytical Notice",
          plain_english: msg,
          inspect_target: "tier3_dq",
        });
      }
    }

    const active = items.length ? items : fallbackItems;
    if (!active.length) {
      strip.classList.add("hidden");
      return;
    }

    strip.classList.remove("hidden");
    for (const item of active) {
      const sevClass =
        item.severity === "critical"
          ? "caveat-banner caveat-banner--critical"
          : item.severity === "info"
            ? "caveat-banner caveat-banner--info"
            : "caveat-banner caveat-banner--warning";

      const textSpan = el(
        "div",
        { className: "caveat-banner__text" },
        el("span", { className: "caveat-banner__title" }, item.title + ":"),
        item.plain_english
      );

      let inspectLink = null;
      if (item.inspect_target === "tier3_dq") {
        inspectLink = el(
          "a",
          {
            href: "#tier3-dq",
            className: "caveat-inspect-link",
            onClick: (ev) => {
              ev.preventDefault();
              openTier3Tab("dq");
            },
          },
          "Inspect data quality details →"
        );
      } else if (item.inspect_target === "tier2_stats") {
        inspectLink = el(
          "a",
          {
            href: "#tier2-stats",
            className: "caveat-inspect-link",
            onClick: (ev) => {
              ev.preventDefault();
              openTier2Drawer("tier2-stats");
            },
          },
          "View statistical diagnostics →"
        );
      } else if (item.inspect_target === "tier2_logic") {
        inspectLink = el(
          "a",
          {
            href: "#tier2-logic",
            className: "caveat-inspect-link",
            onClick: (ev) => {
              ev.preventDefault();
              openTier2Drawer("tier2-logic");
            },
          },
          "Inspect clinical logic →"
        );
      }

      strip.appendChild(
        el("div", { className: sevClass, role: "status" }, textSpan, inspectLink)
      );
    }
  }

  function renderNarrativeAndChips(payload) {
    const c9 = payload.c9;
    const statusBadge = document.getElementById("turn-status-badge");
    const isStandardSuccess =
      c9.status === "SUCCESS" || c9.status === "SUCCESS_WITH_CAVEATS";
    if (isStandardSuccess) {
      statusBadge.classList.add("hidden");
    } else {
      statusBadge.textContent = humanizeStatusLabel(c9.status);
      statusBadge.className = statusBadgeClass(c9.status);
    }

    const verifiedBtn = document.getElementById("verified-badge");
    const passed = Boolean(c9.narrative.numerical_auditor_passed);
    verifiedBtn.textContent = passed ? "✓ Verified" : "! Verification Warning";
    verifiedBtn.className = passed ? "verified-pill" : "verified-pill verified-pill--warn";

    const navBody = document.getElementById("narrative-body");
    renderSafeMarkdown(navBody, c9.narrative.summary_markdown);

    const chipsHost = document.getElementById("followup-chips");
    clearNode(chipsHost);
    for (const chip of payload.follow_up_chips || []) {
      chipsHost.appendChild(
        el(
          "button",
          {
            type: "button",
            className: "preset-chip",
            onClick: () => runQuery(chip.query),
          },
          chip.label
        )
      );
    }
  }

  function setChartExportVisible(visible) {
    const controls = document.getElementById("chart-export-controls");
    if (!controls) return;
    controls.classList.toggle("hidden", !visible);
  }

  function _isDarkColorToken(color) {
    if (typeof color !== "string") return false;
    const norm = color.trim().toLowerCase().replace(/\s+/g, "");
    return norm === "#000000" || norm === "#000" || norm === "black" || norm === "rgb(0,0,0)";
  }

  function _mergeAxisConfig(themeAxis, rawAxis) {
    const base = Object.assign({}, themeAxis || {});
    const src = rawAxis || {};
    const merged = Object.assign({}, base, src);
    if (base.tickfont || src.tickfont) {
      merged.tickfont = Object.assign({}, base.tickfont || {}, src.tickfont || {});
    }
    const baseTitle = typeof base.title === "string" ? { text: base.title } : base.title || {};
    const rawTitle = typeof src.title === "string" ? { text: src.title } : src.title || {};
    if (base.title !== undefined || src.title !== undefined) {
      merged.title = Object.assign({}, baseTitle, rawTitle);
      if (baseTitle.font || rawTitle.font) {
        merged.title.font = Object.assign({}, baseTitle.font || {}, rawTitle.font || {});
      }
    }
    return merged;
  }

  function buildThemedPlotlyLayout(rawLayout) {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const themeKey = isDark ? "m3_expressive_dark" : "m3_expressive_light";
    const themeLayout =
      state.plotlyThemes && state.plotlyThemes[themeKey] && state.plotlyThemes[themeKey].layout
        ? state.plotlyThemes[themeKey].layout
        : null;

    const styles = getComputedStyle(document.documentElement);
    const computedInk = styles.getPropertyValue("--md-sys-color-on-surface").trim();
    const computedCardBg = styles.getPropertyValue("--md-sys-color-surface-container-lowest").trim();
    const opaqueBg =
      computedCardBg ||
      (themeLayout && themeLayout.paper_bgcolor) ||
      (isDark ? "#090f0e" : "#ffffff");
    const inkColor = (themeLayout && themeLayout.font && themeLayout.font.color) || computedInk || (isDark ? "#dde4e2" : "#161d1c");

    const base = {
      autosize: true,
      paper_bgcolor: opaqueBg,
      plot_bgcolor: opaqueBg,
      margin: { t: 48, r: 24, b: 56, l: 64 },
      font: Object.assign({}, (themeLayout && themeLayout.font) || { color: inkColor }),
    };
    if (themeLayout && Array.isArray(themeLayout.colorway)) {
      base.colorway = themeLayout.colorway.slice();
    }
    if (themeLayout && themeLayout.hoverlabel) {
      base.hoverlabel = Object.assign({}, themeLayout.hoverlabel);
    }

    const srcLayout = rawLayout || {};
    const merged = Object.assign({}, base, srcLayout);
    merged.paper_bgcolor = opaqueBg;
    merged.plot_bgcolor = opaqueBg;
    merged.font = Object.assign({}, base.font, srcLayout.font || {});

    if ((themeLayout && themeLayout.title) || srcLayout.title !== undefined) {
      const baseTitle =
        themeLayout && themeLayout.title
          ? typeof themeLayout.title === "string"
            ? { text: themeLayout.title }
            : themeLayout.title
          : {};
      const rawTitle =
        typeof srcLayout.title === "string" ? { text: srcLayout.title } : srcLayout.title || {};
      merged.title = Object.assign({}, baseTitle, rawTitle);
      if (baseTitle.font || rawTitle.font) {
        merged.title.font = Object.assign({}, baseTitle.font || {}, rawTitle.font || {});
      }
    }

    if ((themeLayout && themeLayout.xaxis) || srcLayout.xaxis) {
      merged.xaxis = _mergeAxisConfig(themeLayout && themeLayout.xaxis, srcLayout.xaxis);
    }
    if ((themeLayout && themeLayout.yaxis) || srcLayout.yaxis) {
      merged.yaxis = _mergeAxisConfig(themeLayout && themeLayout.yaxis, srcLayout.yaxis);
    }

    if (isDark && Array.isArray(srcLayout.shapes)) {
      merged.shapes = srcLayout.shapes.map((sh) => {
        if (!sh || typeof sh !== "object") return sh;
        const cloned = Object.assign({}, sh);
        if (cloned.line && typeof cloned.line === "object") {
          const clonedLine = Object.assign({}, cloned.line);
          if (_isDarkColorToken(clonedLine.color)) {
            clonedLine.color = inkColor;
          }
          cloned.line = clonedLine;
        }
        return cloned;
      });
    }

    if (isDark && Array.isArray(srcLayout.annotations)) {
      merged.annotations = srcLayout.annotations.map((ann) => {
        if (!ann || typeof ann !== "object") return ann;
        const cloned = Object.assign({}, ann);
        if (cloned.font && typeof cloned.font === "object") {
          const clonedFont = Object.assign({}, cloned.font);
          if (_isDarkColorToken(clonedFont.color)) {
            clonedFont.color = inkColor;
          }
          cloned.font = clonedFont;
        }
        if (_isDarkColorToken(cloned.arrowcolor)) {
          cloned.arrowcolor = inkColor;
        }
        return cloned;
      });
    }

    return merged;
  }

  function purgePlotlyStage(stage) {
    if (stage && window.Plotly && typeof window.Plotly.purge === "function") {
      for (const node of stage.querySelectorAll(".plotly-host")) {
        window.Plotly.purge(node);
      }
    }
  }

  async function renderVisualStage(payload) {
    const renderToken = ++state.visualRenderToken;
    const c9 = payload.c9;
    const stage = document.getElementById("visual-stage");
    const titleEl = document.getElementById("visual-card-title");
    purgePlotlyStage(stage);
    clearNode(stage);
    state.activePlotlyHost = null;
    setChartExportVisible(false);

    const vis = c9.visual;
    if (vis.render_mode === "KPI_CARD") {
      titleEl.textContent = "Key Metrics";
    } else if (vis.render_mode === "PLOTLY_CHART") {
      titleEl.textContent =
        vis.chart_spec && vis.chart_spec.title ? vis.chart_spec.title : "Visual Analysis";
    } else if (vis.render_mode === "TABLE_ONLY") {
      const isLineList = Boolean(
        payload.tier2 &&
          payload.tier2.query_plan &&
          payload.tier2.query_plan.plan_mode === "COHORT_LINE_LIST"
      );
      titleEl.textContent = isLineList ? "Patient-Level Chart-Review Line List" : "Tabular Summary";
    } else {
      titleEl.textContent = "Analysis Status";
    }

    if (vis.render_mode === "PLOTLY_CHART" && vis.rendered_spec) {
      const host = el("div", { className: "plotly-host" });
      stage.appendChild(host);
      const ok = await ensurePlotlyLoaded();
      if (renderToken !== state.visualRenderToken) return;
      if (ok && window.Plotly) {
        const specData = Array.isArray(vis.rendered_spec.data) ? vis.rendered_spec.data : [];
        const layout = buildThemedPlotlyLayout(vis.rendered_spec.layout || {});
        await window.Plotly.react(host, specData, layout, {
          responsive: true,
          displaylogo: false,
        });
        if (renderToken !== state.visualRenderToken) {
          if (typeof window.Plotly.purge === "function") window.Plotly.purge(host);
          return;
        }
        state.activePlotlyHost = host;
        setChartExportVisible(typeof window.Plotly.downloadImage === "function");
      } else {
        clearNode(stage);
        stage.appendChild(
          el(
            "div",
            { className: "empty-state-box" },
            el("strong", null, "Interactive chart unavailable offline"),
            el("p", null, vis.alt_text),
            el(
              "p",
              { className: "muted-text" },
              "Review the Supporting Data table below or stage local Plotly.js for offline charts."
            )
          )
        );
      }
      return;
    }

    if (vis.render_mode === "KPI_CARD") {
      const rows = c9.structured_evidence.preview_rows || [];
      const grid = el("div", { className: "kpi-grid" });
      if (rows.length) {
        const first = rows[0];
        for (const [k, v] of Object.entries(first)) {
          const isPct = k.toLowerCase().endsWith("_pct") || k.toLowerCase() === "pct";
          const formattedVal = typeof v === "number" ? v.toLocaleString() : String(v ?? "—");
          grid.appendChild(
            el(
              "div",
              { className: "kpi-tile" },
              el("div", { className: "kpi-label" }, humanizeClinicalLabel(k)),
              el(
                "div",
                { className: "kpi-metric" },
                el("span", { className: "kpi-value" }, formattedVal),
                isPct && typeof v === "number" ? el("span", { className: "kpi-unit" }, "%") : null
              )
            )
          );
        }
      } else {
        grid.appendChild(
          el("div", { className: "kpi-tile" }, el("div", null, vis.alt_text))
        );
      }
      stage.appendChild(grid);
      return;
    }

    if (vis.render_mode === "TABLE_ONLY") {
      const isLineList = Boolean(
        payload.tier2 &&
          payload.tier2.query_plan &&
          payload.tier2.query_plan.plan_mode === "COHORT_LINE_LIST"
      );
      stage.appendChild(
        el(
          "div",
          { className: "empty-state-box" },
          el(
            "strong",
            null,
            isLineList ? "Patient-Level Chart-Review Line List" : "Tabular Evidence"
          ),
          el("p", null, vis.alt_text),
          isLineList
            ? el(
                "p",
                { className: "muted-text" },
                "Review the preview table below or use Export Excel / Export CSV to download the full cached patient list."
              )
            : null
        )
      );
      return;
    }

    stage.appendChild(
      el(
        "div",
        { className: "empty-state-box" },
        el("strong", null, humanizeStatusLabel(c9.status)),
        el("p", null, vis.alt_text)
      )
    );
  }

  function renderBlock2Table(payload) {
    const container = document.getElementById("table-container");
    const countBadge = document.getElementById("table-count-badge");
    const xlsxBtn = document.getElementById("export-xlsx-btn");
    const csvBtn = document.getElementById("export-csv-btn");
    clearNode(container);

    const previewRows = payload.c9.structured_evidence.preview_rows || [];
    const tier3 = payload.tier3;
    const hasExportableRows = previewRows.length > 0 || Boolean(tier3.has_full_csv);
    xlsxBtn.disabled = !hasExportableRows;
    csvBtn.disabled = !hasExportableRows;

    if (!previewRows.length) {
      countBadge.textContent = "0 rows";
      container.appendChild(
        el("p", { className: "muted-text" }, "No structured tabular rows for this response.")
      );
      return;
    }

    const cols = Object.keys(previewRows[0]);
    const needle = state.tableFilter.trim().toLowerCase();
    let filtered = previewRows.filter((row) => {
      if (!needle) return true;
      return cols.some((c) => String(row[c] ?? "").toLowerCase().includes(needle));
    });

    if (state.sortCol && cols.includes(state.sortCol)) {
      const col = state.sortCol;
      const asc = state.sortAsc ? 1 : -1;
      filtered = [...filtered].sort((a, b) => {
        const av = a[col];
        const bv = b[col];
        if (av === bv) return 0;
        if (av === null || av === undefined) return 1;
        if (bv === null || bv === undefined) return -1;
        if (typeof av === "number" && typeof bv === "number") return (av - bv) * asc;
        return String(av).localeCompare(String(bv)) * asc;
      });
    }

    const totalCount = Math.max(previewRows.length, tier3.full_row_count || 0);
    if (totalCount > previewRows.length) {
      countBadge.textContent =
        "Showing " + filtered.length + " of " + totalCount.toLocaleString() + " rows";
    } else if (filtered.length !== previewRows.length) {
      countBadge.textContent = filtered.length + " of " + previewRows.length + " rows";
    } else {
      countBadge.textContent =
        previewRows.length + (previewRows.length === 1 ? " row" : " rows");
    }

    const theadRow = el("tr", null);
    for (const c of cols) {
      const indicator = state.sortCol === c ? (state.sortAsc ? " ▲" : " ▼") : "";
      theadRow.appendChild(
        el(
          "th",
          {
            title: c,
            onClick: () => {
              if (state.sortCol === c) {
                state.sortAsc = !state.sortAsc;
              } else {
                state.sortCol = c;
                state.sortAsc = true;
              }
              renderBlock2Table(payload);
            },
          },
          humanizeClinicalLabel(c) + indicator
        )
      );
    }

    const tbody = el("tbody", null);
    for (const row of filtered) {
      const tr = el("tr", null);
      for (const c of cols) {
        const val = row[c];
        const text =
          val === null || val === undefined
            ? "—"
            : typeof val === "number"
              ? val.toLocaleString()
              : String(val);
        tr.appendChild(el("td", null, text));
      }
      tbody.appendChild(tr);
    }

    container.appendChild(
      el("table", { className: "data-table" }, el("thead", null, theadRow), tbody)
    );
  }

  function renderTier2Drawer(payload) {
    const host = document.getElementById("tier2-content");
    clearNode(host);

    // 1. Plain-English Logic Summary
    host.appendChild(
      el(
        "div",
        { id: "tier2-logic", className: "drawer-section" },
        el("h3", null, "Plain-English Analytical Logic"),
        el("p", null, payload.tier2.logic_summary)
      )
    );

    // 2. C4 Resolved Concept Audit Card
    const c4Section = el(
      "div",
      { id: "tier2-concepts", className: "drawer-section" },
      el("h3", null, "Resolved Concept Audit (C4)")
    );
    const csets = payload.c9.telemetry.concept_sets || [];
    if (!csets.length) {
      c4Section.appendChild(el("p", { className: "muted-text" }, "No C4 concept sets attached."));
    } else {
      for (const cs of csets) {
        const card = el("div", { className: "timeline-node" });
        card.appendChild(
          el(
            "div",
            { className: "card-title-group" },
            el("strong", null, cs.entity_span),
            el("span", { className: "badge badge-info" }, cs.confidence_band),
            el(
              "span",
              { className: "badge" },
              "Descendants: " + cs.resolved_descendant_count + " · Persons: " + cs.matched_distinct_person_count
            ),
            el(
              "span",
              { className: cs.unit_homogeneity_flag ? "badge badge-ok" : "badge badge-warn" },
              cs.unit_homogeneity_flag ? "Unit Homogeneous" : "Unit Mixed"
            )
          )
        );
        for (const item of cs.concepts || []) {
          card.appendChild(
            el(
              "div",
              { className: "muted-text" },
              (item.is_excluded ? "[EXCLUDED] " : "[ANCHOR] ") +
                item.concept_name +
                " (concept_id=" +
                item.concept_id +
                ", " +
                item.vocabulary_id +
                " / " +
                item.domain_id +
                ")"
            )
          );
        }
        for (const rrf of cs.rrf_provenance || []) {
          card.appendChild(
            el(
              "div",
              { className: "muted-text" },
              "RRF: score=" +
                rrf.rrf_score +
                ", lex_rank=" +
                (rrf.lexical_rank ?? "—") +
                ", vec_rank=" +
                (rrf.vector_rank ?? "—") +
                ", synonym='" +
                rrf.matched_synonym +
                "'"
            )
          );
        }
        c4Section.appendChild(card);
      }
    }
    host.appendChild(c4Section);

    // 3. C5 Session State DAG Timeline + 1-click UNDO_STEP
    const tlSection = el(
      "div",
      { id: "tier2-timeline", className: "drawer-section" },
      el("h3", null, "C5 Session State DAG Timeline")
    );
    const tlList = el("div", { className: "timeline-list" });
    for (const node of payload.tier2.timeline || []) {
      const isViewing = node.turn_seq === payload.turn_seq;
      const box = el("div", {
        className: isViewing ? "timeline-node timeline-node-active" : "timeline-node",
      });
      const versionLabel =
        node.c5_state_version !== null && node.c5_state_version !== undefined
          ? "v" + node.c5_state_version
          : "no C5";
      const lineageBadge = node.is_branch_from
        ? el(
            "span",
            { className: "badge badge-info" },
            "v" + node.c5_state_version + " ← branched from v" + node.is_branch_from
          )
        : !node.advances_c5_state
          ? el("span", { className: "badge badge-subtle" }, "non-advancing")
          : node.parent_c5_version
            ? el("span", { className: "badge badge-subtle" }, "parent v" + node.parent_c5_version)
            : el("span", { className: "badge badge-subtle" }, "root");
      const header = el(
        "div",
        { className: "card-title-group" },
        el("strong", null, "Turn #" + node.turn_seq + " · " + versionLabel),
        lineageBadge,
        node.is_active_c5_head
          ? el("span", { className: "badge badge-accent" }, "ACTIVE C5 HEAD")
          : null,
        node.is_active_head
          ? el("span", { className: "badge badge-subtle" }, "LATEST TURN")
          : null,
        el("span", { className: statusBadgeClass(node.status) }, node.status)
      );
      box.appendChild(header);
      box.appendChild(el("div", null, node.user_query));
      box.appendChild(el("div", { className: "muted-text" }, node.turn_diff_summary));

      const actions = el("div", { className: "timeline-node-actions" });
      actions.appendChild(
        el(
          "button",
          {
            type: "button",
            className: "btn btn-sm btn-tonal",
            onClick: () => inspectHistoricalVersion(node.turn_seq),
          },
          isViewing ? "Inspecting" : "Inspect (Read-Only)"
        )
      );
      if (
        node.can_rollback &&
        !node.is_active_c5_head &&
        node.c5_state_version !== null &&
        node.c5_state_version !== undefined
      ) {
        actions.appendChild(
          el(
            "button",
            {
              type: "button",
              className: "btn btn-sm btn-primary",
              onClick: () => undoToVersion(node.c5_state_version),
            },
            "Rollback & Branch from v" + node.c5_state_version
          )
        );
      }
      box.appendChild(actions);
      tlList.appendChild(box);
    }
    tlSection.appendChild(tlList);
    host.appendChild(tlSection);

    // 4. Statistical Diagnostics Card (C7)
    const statSection = el(
      "div",
      { id: "tier2-stats", className: "drawer-section" },
      el("h3", null, "Statistical Diagnostics (C7)")
    );
    const stats = payload.c9.structured_evidence.statistical_results || [];
    if (!stats.length) {
      statSection.appendChild(
        el("p", { className: "muted-text" }, "Descriptive analysis (no inferential C7 test).")
      );
    } else {
      for (const s of stats) {
        const card = el("div", { className: "timeline-node" });
        card.appendChild(
          el(
            "div",
            { className: "card-title-group" },
            el("strong", null, s.test_family),
            ...(s.guardrails || []).map((g) =>
              el(
                "span",
                { className: g === "SMALL_CELL_BLOCKED" ? "badge badge-danger" : "badge badge-warn" },
                g
              )
            )
          )
        );
        card.appendChild(el("p", null, s.parametric_assumption_rationale));
        const pDisplay =
          (s.guardrails || []).includes("SMALL_CELL_BLOCKED")
            ? "SUPPRESSED (SMALL_CELL_BLOCKED)"
            : "raw=" + (s.raw_p_value ?? "—") + ", BH-FDR=" + (s.fdr_adjusted_p_value ?? "—");
        const effDisplay = s.effect_size
          ? s.effect_size.metric_name + "=" + s.effect_size.value
          : "—";
        const ciDisplay = s.ci_95
          ? "[" + s.ci_95.lower + ", " + s.ci_95.upper + "]"
          : "—";
        card.appendChild(
          el(
            "div",
            { className: "muted-text" },
            "Effect Size: " + effDisplay + " · 95% CI: " + ciDisplay + " · p-values: " + pDisplay
          )
        );
        for (const grp of s.group_summaries || []) {
          const statParts = ["n=" + grp.n];
          if (grp.mean !== null && grp.mean !== undefined) statParts.push("mean=" + grp.mean);
          if (grp.sd !== null && grp.sd !== undefined) statParts.push("SD=" + grp.sd);
          if (grp.median !== null && grp.median !== undefined) statParts.push("median=" + grp.median);
          if (grp.iqr !== null && grp.iqr !== undefined) statParts.push("IQR=" + grp.iqr);
          card.appendChild(
            el("div", { className: "muted-text" }, grp.group_label + ": " + statParts.join(", "))
          );
        }
        statSection.appendChild(card);
      }
    }
    host.appendChild(statSection);

    // 5. Glass-Box Receipt References (Relocated off Tier 1)
    const citations = payload.c9.narrative.evidence_citations || [];
    if (citations.length) {
      const refSection = el(
        "div",
        { className: "drawer-section" },
        el("h3", null, "Provenance Receipts"),
        el(
          "div",
          { className: "card-title-group" },
          ...citations.map((cit) => el("code", { className: "badge badge-subtle" }, cit))
        )
      );
      host.appendChild(refSection);
    }
  }

  function renderTier3Tab() {
    const host = document.getElementById("tier3-content");
    clearNode(host);
    const payload = state.currentTurn;
    const tab = state.activeTab;

    if (tab === "presets") {
      renderTier3PresetsTab(host);
      return;
    }

    if (tab === "m6") {
      renderTier3M6Tab(host);
      return;
    }

    if (tab === "dq") {
      renderTier3DQTab(host, payload);
      return;
    }

    if (!payload) {
      host.appendChild(el("p", { className: "muted-text" }, "Run an analysis to inspect Tier 3 telemetry."));
      return;
    }

    if (tab === "waterfall") {
      const stages = payload.tier3.stage_waterfall || [];
      const maxMs = Math.max(1, ...stages.map((s) => Number(s.latency_ms) || 0));
      host.appendChild(
        el(
          "div",
          { className: "card-title-group", style: "margin-bottom:12px" },
          el("span", { className: "badge badge-accent" }, "Total Latency: " + payload.c9.telemetry.total_latency_ms + " ms"),
          el("span", { className: "badge" }, "Prompt Tokens: " + payload.c9.telemetry.prompt_tokens),
          el("span", { className: "badge" }, "Completion Tokens: " + payload.c9.telemetry.completion_tokens)
        )
      );
      for (const st of stages) {
        const pct = Math.min(100, Math.round((Number(st.latency_ms) / maxMs) * 100));
        host.appendChild(
          el(
            "div",
            { className: "waterfall-row" },
            el("code", null, st.stage_name),
            el(
              "div",
              { className: "waterfall-track" },
              el("div", { className: "waterfall-fill", style: "width:" + pct + "%" })
            ),
            el(
              "span",
              { className: "muted-text" },
              st.latency_ms + " ms · " + st.prompt_tokens + "/" + st.completion_tokens + " tok"
            )
          )
        );
      }

      const llmTel = payload.tier3 && payload.tier3.llm_telemetry;
      host.appendChild(el("h3", { style: "margin-top:14px" }, "Local LLM Execution Telemetry"));
      if (!llmTel) {
        host.appendChild(
          el("p", { className: "muted-text" }, "No local LLM telemetry recorded for this turn.")
        );
      } else {
        host.appendChild(
          el(
            "div",
            { className: "card-title-group", style: "margin-bottom:10px" },
            el(
              "span",
              {
                className:
                  llmTel.execution_mode === "agentic" ? "badge badge-accent" : "badge badge-subtle",
              },
              "Mode: " + llmTel.execution_mode
            ),
            llmTel.model_id ? el("code", { className: "badge" }, llmTel.model_id) : null,
            el("span", { className: "badge" }, "Fast calls: " + llmTel.fast_call_count),
            el("span", { className: "badge" }, "Thinking calls: " + llmTel.thinking_call_count),
            llmTel.thinking_escalated
              ? el("span", { className: "badge badge-warn" }, "Thinking Escalated")
              : null,
            llmTel.guardrail_fallback_count > 0
              ? el(
                  "span",
                  { className: "badge badge-warn" },
                  "Guardrail Fallbacks: " + llmTel.guardrail_fallback_count
                )
              : null
          )
        );
        const calls = Array.isArray(llmTel.calls) ? llmTel.calls : [];
        if (calls.length) {
          host.appendChild(
            buildSimpleTable(
              [
                "Stage",
                "Method",
                "Model",
                "Thinking",
                "Reasoning",
                "Guardrail Fallback",
                "Latency (ms)",
                "Prompt / Completion",
              ],
              calls.map((c) => [
                c.stage_name,
                c.method,
                c.model_id,
                c.thinking_enabled ? "true" : "false",
                c.emitted_reasoning ? "yes" : "no",
                c.guardrail_fallback ? "YES" : "no",
                c.latency_ms,
                c.prompt_tokens + " / " + c.completion_tokens,
              ])
            )
          );
        }
      }
      return;
    }

    // Tab: sql (C6 SQL, EXPLAIN operators, retry diffs)
    const receipts = payload.c9.telemetry.sql_receipts || [];
    if (!receipts.length) {
      host.appendChild(
        el("p", { className: "muted-text" }, "Zero SQL queries were executed for this turn.")
      );
      return;
    }
    for (const r of receipts) {
      const box = el("div", { className: "drawer-section" });
      box.appendChild(
        el(
          "div",
          { className: "card-title-group" },
          el("strong", null, "Attempt #" + r.attempt_number),
          el(
            "span",
            { className: r.execution_succeeded ? "badge badge-ok" : "badge badge-danger" },
            r.execution_succeeded ? "SUCCEEDED" : r.failure_bucket || "FAILED"
          ),
          el("span", { className: "badge" }, "Role: " + r.executed_role),
          el("span", { className: "badge" }, "AST: " + (r.ast_passed ? "PASS" : "FAIL")),
          r.explain_plan
            ? el(
                "span",
                { className: "badge" },
                "Cost: " + r.explain_plan.top_total_cost + " · Est Rows: " + r.explain_plan.estimated_rows
              )
            : null,
          el("span", { className: "badge" }, r.elapsed_ms + " ms · " + r.row_count + " rows")
        )
      );
      box.appendChild(el("pre", { className: "code-block" }, r.sql_text));
      host.appendChild(box);
    }

    for (const diag of payload.tier3.attempt_diagnostics || []) {
      if (diag.refiner_feedback) {
        host.appendChild(
          el(
            "div",
            { className: "caveat-banner caveat-banner--warning" },
            "Attempt #" + diag.attempt_number + " Refiner Feedback: " + diag.refiner_feedback
          )
        );
      }
    }

    const diffs = payload.tier3.sql_retry_diffs || [];
    if (diffs.length) {
      host.appendChild(el("h3", null, "SQL Retry Unified Diffs"));
      for (const d of diffs) {
        host.appendChild(
          el("div", { className: "muted-text" }, "Attempt " + d.from_attempt + " → " + d.to_attempt)
        );
        host.appendChild(el("pre", { className: "code-block" }, d.unified_diff));
      }
    }

    const ops = payload.tier3.explain_operators || [];
    if (ops.length) {
      host.appendChild(el("h3", null, "PostgreSQL EXPLAIN Operators"));
      const opLines = ops.map(
        (o) =>
          "  ".repeat(o.depth) +
          "[Attempt " +
          o.attempt_number +
          "] " +
          o.node_type +
          (o.relation_name ? " on " + o.relation_name : "") +
          (o.total_cost !== null
            ? " (cost=" + o.total_cost + ", rows=" + (o.plan_rows ?? "?") + ")"
            : "")
      );
      host.appendChild(el("pre", { className: "code-block" }, opLines.join("\n")));
    }
  }

  function renderTier3PresetsTab(host) {
    host.appendChild(
      el(
        "p",
        { className: "muted-text" },
        "Relocated T1–T6 benchmark preset scenarios for engineering testing and demonstrations."
      )
    );
    const grid = el("div", { className: "presets-tab-grid" });
    for (const preset of state.demoPresets || []) {
      grid.appendChild(
        el(
          "button",
          {
            type: "button",
            className: "preset-chip",
            onClick: () => runQuery(preset.query),
          },
          preset.label
        )
      );
    }
    host.appendChild(grid);
  }

  function renderTier3DQTab(host, payload) {
    const activeTurnCaveats = [];
    const seenIds = new Set();
    if (payload && payload.tier3 && Array.isArray(payload.tier3.dq_caveat_details)) {
      for (const cav of payload.tier3.dq_caveat_details) {
        seenIds.add(cav.caveat_id);
        activeTurnCaveats.push({ id: cav.caveat_id, message: cav.message });
      }
    }
    if (payload && Array.isArray(payload.presented_caveats)) {
      for (const pc of payload.presented_caveats) {
        if (pc.kind === "dq_caveat") {
          const cid = pc.raw_id || "dq_note";
          if (!seenIds.has(cid)) {
            seenIds.add(cid);
            activeTurnCaveats.push({ id: cid, message: pc.raw_message || pc.plain_english });
          }
        }
      }
    }
    if (activeTurnCaveats.length) {
      host.appendChild(el("h3", null, "Active Turn DQ Caveats (Raw Check IDs)"));
      for (const cav of activeTurnCaveats) {
        host.appendChild(
          el(
            "div",
            { className: "caveat-banner caveat-banner--warning", style: "margin-bottom:8px" },
            "[" + cav.id + "] " + cav.message
          )
        );
      }
    }
    const dq = state.dqSummary;
    if (!dq) {
      host.appendChild(el("p", { className: "muted-text" }, "C2 DQAuditSummary unavailable."));
      return;
    }
    host.appendChild(
      el(
        "div",
        { className: "card-title-group", style: "margin:10px 0" },
        el("span", { className: "badge badge-warn" }, "Overall Status: " + dq.overall_status),
        el("span", { className: "badge" }, "Audit ID: " + dq.audit_id),
        el("span", { className: "badge" }, "Manifest: " + dq.manifest_id)
      )
    );
    const rows = (dq.kahn_checks || []).map((k) => [
      k.check_id,
      k.category,
      k.table_name,
      k.status,
      k.violated_row_count + " / " + k.total_row_count,
    ]);
    host.appendChild(
      buildSimpleTable(["Check ID", "Category", "Table", "Status", "Violated / Total"], rows)
    );
  }

  function buildSimpleTable(headers, rows) {
    const trHead = el("tr", null, headers.map((h) => el("th", null, h)));
    const tbody = el(
      "tbody",
      null,
      rows.map((r) => el("tr", null, r.map((cell) => el("td", null, String(cell ?? "—")))))
    );
    return el(
      "div",
      { className: "table-container" },
      el("table", { className: "data-table" }, el("thead", null, trHead), tbody)
    );
  }

  async function renderTier3M6Tab(host) {
    if (!state.m6Runs.length) {
      try {
        const res = await apiFetch("/api/m6/runs");
        state.m6Runs = res.runs || [];
        if (state.m6Runs.length && !state.selectedM6RunId) {
          state.selectedM6RunId = state.m6Runs[0].run_id;
        }
      } catch (err) {
        host.appendChild(el("div", { className: "error-banner" }, err.message));
        return;
      }
    }

    const controls = el("div", { className: "table-controls", style: "margin-bottom:12px" });
    const runSelect = el("select", { className: "select-input", "aria-label": "Select M6 run" });
    for (const r of state.m6Runs) {
      const opt = el("option", { value: r.run_id }, r.run_id + " (" + r.source + ")");
      if (r.run_id === state.selectedM6RunId) opt.selected = true;
      runSelect.appendChild(opt);
    }
    runSelect.addEventListener("change", () => {
      state.selectedM6RunId = runSelect.value;
      state.selectedC10File = "";
      state.selectedM6RunPayload = null;
      renderTier3Tab();
    });
    controls.appendChild(el("span", { className: "section-eyebrow" }, "M6 Run Artifact"));
    controls.appendChild(runSelect);
    host.appendChild(controls);

    if (!state.selectedM6RunId) return;
    if (
      !state.selectedM6RunPayload ||
      state.selectedM6RunPayload.run_id !== state.selectedM6RunId
    ) {
      const q = state.selectedC10File
        ? "?c10_file=" + encodeURIComponent(state.selectedC10File)
        : "";
      state.selectedM6RunPayload = await apiFetch(
        "/api/m6/runs/" + encodeURIComponent(state.selectedM6RunId) + q
      );
    }
    const m6 = state.selectedM6RunPayload;
    host.appendChild(
      el(
        "div",
        { className: "card-title-group", style: "margin-bottom:12px" },
        el("span", { className: "badge badge-accent" }, m6.badge),
        el("span", { className: "badge" }, "Manifest: " + m6.manifest_id)
      )
    );

    if (m6.champion_variance && Array.isArray(m6.champion_variance.passes)) {
      host.appendChild(el("h3", null, "Champion 3x Variance"));
      host.appendChild(
        buildSimpleTable(
          ["Repeat", "Cache Mode", "Cases", "EX", "Concept F1", "EHRSQL RS", "p50 (ms)", "p95 (ms)", "Hit Rate", "Vetoes"],
          m6.champion_variance.passes.map((p) => [
            p.repeat_index,
            p.cache_mode,
            p.case_count,
            p.execution_accuracy_rate,
            p.mean_concept_f1,
            p.mean_ehr_sql_rs,
            p.p50_latency_ms,
            p.p95_latency_ms,
            p.cache_hit_rate,
            p.hard_fail_veto_count,
          ])
        )
      );
    }

    if (m6.ablation_adjudication && Array.isArray(m6.ablation_adjudication.pareto_roi)) {
      host.appendChild(el("h3", { style: "margin-top:14px" }, "Pareto Latency / Token ROI"));
      host.appendChild(
        buildSimpleTable(
          ["Ablation", "Arm", "Cases", "EX", "Mean RS", "Concept F1", "Vetoes", "Cold p50 (ms)", "Warm p50 (ms)", "Pareto"],
          m6.ablation_adjudication.pareto_roi.map((r) => [
            r.ablation_id,
            r.arm_id,
            r.case_count,
            r.execution_accuracy_rate,
            r.mean_ehr_sql_rs,
            r.mean_concept_f1,
            r.hard_fail_veto_count,
            r.cold_p50_ms,
            r.warm_p50_ms ?? "—",
            r.pareto_efficient ? "TRUE" : "false",
          ])
        )
      );
    }

    if (m6.holdout_promotion_report && Array.isArray(m6.holdout_promotion_report.gates)) {
      host.appendChild(el("h3", { style: "margin-top:14px" }, "8-Gate M6 Promotion Summary"));
      host.appendChild(
        buildSimpleTable(
          ["Gate", "Threshold", "Observed", "Passed"],
          m6.holdout_promotion_report.gates.map((g) => [
            g.gate_id,
            g.threshold_description,
            g.observed_summary,
            g.passed ? "PASS" : "FAIL",
          ])
        )
      );
    }

    if (Array.isArray(m6.c10_bundles) && m6.c10_bundles.length) {
      host.appendChild(el("h3", { style: "margin-top:14px" }, "Validated C10 Case Bundles"));
      host.appendChild(
        buildSimpleTable(
          ["Case ID", "Arm", "Cache", "Status", "RS", "Root Cause", "Vetoes", "Latency (ms)", "Render"],
          m6.c10_bundles.map((b) => [
            b.case_id,
            b.arm_id,
            b.cache_mode,
            b.status,
            b.ehr_sql_reliability_score,
            b.primary_root_cause ?? "—",
            b.any_hard_fail_veto ? "YES" : "0",
            b.total_latency_ms,
            b.render_mode,
          ])
        )
      );
    }
  }

  function resetWorkspaceView() {
    state.visualRenderToken++;
    const stage = document.getElementById("visual-stage");
    purgePlotlyStage(stage);
    if (stage) clearNode(stage);
    state.activePlotlyHost = null;
    setChartExportVisible(false);

    state.currentTurn = null;
    state.sortCol = null;
    state.sortAsc = true;
    state.tableFilter = "";

    const queryInput = document.getElementById("query-input");
    if (queryInput) queryInput.value = "";
    const searchInput = document.getElementById("table-search-input");
    if (searchInput) searchInput.value = "";

    const scopeBar = document.getElementById("cohort-scope-bar");
    if (scopeBar) scopeBar.classList.add("hidden");
    const scopeBody = document.getElementById("scope-body");
    if (scopeBody) clearNode(scopeBody);

    const caveatStrip = document.getElementById("caveat-strip");
    if (caveatStrip) {
      clearNode(caveatStrip);
      caveatStrip.classList.add("hidden");
    }

    const histBanner = document.getElementById("historical-banner");
    if (histBanner) histBanner.classList.add("hidden");
    showError("");
    updateLastTurnLLMSummary(null);

    document.getElementById("turn-results-region").classList.add("hidden");
    document.getElementById("welcome-card").classList.remove("hidden");

    const tier2Host = document.getElementById("tier2-content");
    if (tier2Host) {
      clearNode(tier2Host);
      tier2Host.appendChild(
        el("p", { className: "muted-text" }, "Run an analysis to inspect clinical verification details.")
      );
    }
    renderTier3Tab();
  }

  async function renderTurnPayload(payload) {
    state.currentTurn = payload;
    state.sortCol = null;
    state.tableFilter = "";
    const searchInput = document.getElementById("table-search-input");
    if (searchInput) searchInput.value = "";

    document.getElementById("welcome-card").classList.add("hidden");
    document.getElementById("turn-results-region").classList.remove("hidden");

    const histBanner = document.getElementById("historical-banner");
    const histDetail = document.getElementById("historical-banner-detail");
    if (payload.is_historical_view) {
      const c5Text = payload.c5_state_version ? " · Cohort v" + payload.c5_state_version : "";
      histDetail.textContent =
        "Inspecting Step #" +
        payload.turn_seq +
        c5Text +
        " (read-only; active session head is unchanged).";
      histBanner.classList.remove("hidden");
    } else {
      histBanner.classList.add("hidden");
    }

    if (payload.c9 && payload.c9.status === "EXECUTION_FAILED" && payload.short_circuit_reason) {
      showError(payload.short_circuit_reason);
    } else {
      showError("");
    }

    renderScopeBar(payload);
    renderNonSuppressibleCaveats(payload);
    renderNarrativeAndChips(payload);
    await renderVisualStage(payload);
    renderBlock2Table(payload);
    renderTier2Drawer(payload);
    updateLastTurnLLMSummary(payload);
    renderTier3Tab();
    await refreshSessionsList();
  }

  async function refreshSessionsList() {
    try {
      const data = await apiFetch("/api/sessions");
      const sel = document.getElementById("session-select");
      clearNode(sel);
      const sessions = data.sessions || [];
      const seen = new Set();
      for (const s of sessions) {
        seen.add(s.session_id);
        const stepWord = s.turn_count === 1 ? "step" : "steps";
        const label =
          formatQuerySnippet(s.latest_query, 42) + " · " + s.turn_count + " " + stepWord;
        const opt = el("option", { value: s.session_id }, label);
        if (s.session_id === state.sessionId) opt.selected = true;
        sel.appendChild(opt);
      }
      if (!seen.has(state.sessionId)) {
        const opt = el("option", { value: state.sessionId }, "New analysis");
        opt.selected = true;
        sel.prepend(opt);
      }
    } catch (_err) {
      /* Ignore transient refresh error */
    }
  }

  async function runQuery(userQuery) {
    showError("");
    const submitBtn = document.getElementById("submit-query-btn");
    const queryInput = document.getElementById("query-input");
    const cacheSelect = document.getElementById("cache-mode-select");
    const cacheMode = cacheSelect ? cacheSelect.value : "WARM";
    const execSelect = document.getElementById("execution-mode-select");
    const execMode = execSelect
      ? execSelect.value === "deterministic"
        ? "deterministic"
        : "agentic"
      : state.executionMode;
    queryInput.value = userQuery;
    submitBtn.disabled = true;
    try {
      const payload = await apiFetch(
        "/api/sessions/" + encodeURIComponent(state.sessionId) + "/turns",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            user_query: userQuery,
            cache_mode: cacheMode,
            execution_mode: execMode,
          }),
        }
      );
      await renderTurnPayload(payload);
      triggerAutoDownload(payload);
      if (payload.c9 && payload.c9.status === "EXECUTION_FAILED" && state.appMode === "live") {
        await refreshLLMHealth();
      }
    } catch (err) {
      showError(err.message);
    } finally {
      submitBtn.disabled = false;
    }
  }

  async function inspectHistoricalVersion(turnSeq) {
    showError("");
    try {
      const payload = await apiFetch(
        "/api/sessions/" +
          encodeURIComponent(state.sessionId) +
          "/turns/" +
          encodeURIComponent(String(turnSeq))
      );
      await renderTurnPayload(payload);
    } catch (err) {
      showError(err.message);
    }
  }

  async function undoToVersion(targetC5Version) {
    showError("");
    const cacheSelect = document.getElementById("cache-mode-select");
    const cacheMode = cacheSelect ? cacheSelect.value : "WARM";
    const execSelect = document.getElementById("execution-mode-select");
    const execMode = execSelect
      ? execSelect.value === "deterministic"
        ? "deterministic"
        : "agentic"
      : state.executionMode;
    try {
      const payload = await apiFetch(
        "/api/sessions/" + encodeURIComponent(state.sessionId) + "/undo",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            target_c5_version: targetC5Version,
            target_version: targetC5Version,
            cache_mode: cacheMode,
            execution_mode: execMode,
          }),
        }
      );
      await renderTurnPayload(payload);
    } catch (err) {
      showError(err.message);
    }
  }

  function downloadFileUrl(url) {
    const link = document.createElement("a");
    link.href = url;
    link.setAttribute("download", "");
    link.rel = "noopener";
    link.style.display = "none";
    document.body.appendChild(link);
    link.click();
    link.remove();
  }

  function triggerAutoDownload(payload) {
    if (!payload || payload.is_historical_view) return;
    const fmt = payload.requested_export_format;
    if (fmt !== "xlsx" && fmt !== "csv") return;
    const previewRows =
      (payload.c9 &&
        payload.c9.structured_evidence &&
        payload.c9.structured_evidence.preview_rows) ||
      [];
    const hasRows =
      previewRows.length > 0 || Boolean(payload.tier3 && payload.tier3.has_full_csv);
    if (!hasRows) return;
    if (fmt === "csv") {
      triggerCsvExport();
    } else {
      triggerXlsxExport();
    }
  }

  function triggerCsvExport() {
    if (!state.currentTurn) return;
    const scope = state.currentTurn.tier3 && state.currentTurn.tier3.has_full_csv ? "full" : "preview";
    const url =
      "/api/sessions/" +
      encodeURIComponent(state.currentTurn.session_id) +
      "/turns/" +
      encodeURIComponent(String(state.currentTurn.turn_seq)) +
      "/export.csv?scope=" +
      encodeURIComponent(scope);
    downloadFileUrl(url);
  }

  function triggerXlsxExport() {
    if (!state.currentTurn) return;
    const url =
      "/api/sessions/" +
      encodeURIComponent(state.currentTurn.session_id) +
      "/turns/" +
      encodeURIComponent(String(state.currentTurn.turn_seq)) +
      "/export.xlsx";
    downloadFileUrl(url);
  }

  async function triggerChartDownload(format) {
    if (
      !state.currentTurn ||
      !state.activePlotlyHost ||
      !window.Plotly ||
      typeof window.Plotly.downloadImage !== "function"
    ) {
      return;
    }
    const baseName =
      "clinicalprism_" +
      String(state.currentTurn.session_id).replace(/[^A-Za-z0-9._-]+/g, "_") +
      "_t" +
      state.currentTurn.turn_seq;
    try {
      await window.Plotly.downloadImage(state.activePlotlyHost, {
        format: format === "svg" ? "svg" : "png",
        filename: baseName,
        width: 1200,
        height: 700,
        scale: 2,
      });
    } catch (err) {
      showError("Unable to download chart image: " + err.message);
    }
  }

  async function init() {
    applyTheme(readSavedTheme());

    document.getElementById("query-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const q = document.getElementById("query-input").value.trim();
      if (q) runQuery(q);
    });

    document.getElementById("session-select").addEventListener("change", async (e) => {
      state.sessionId = e.target.value;
      showError("");
      try {
        const tl = await apiFetch(
          "/api/sessions/" + encodeURIComponent(state.sessionId) + "/timeline"
        );
        const headSeq = tl.active_head_turn_seq ?? tl.active_head_version;
        if (headSeq) {
          await inspectHistoricalVersion(headSeq);
        } else {
          resetWorkspaceView();
        }
      } catch (err) {
        showError(err.message);
      }
    });

    document.getElementById("new-session-btn").addEventListener("click", async () => {
      state.sessionId = "session-" + Math.random().toString(36).slice(2, 10);
      resetWorkspaceView();
      await refreshSessionsList();
    });

    document.getElementById("return-head-btn").addEventListener("click", async () => {
      showError("");
      try {
        const tl = await apiFetch(
          "/api/sessions/" + encodeURIComponent(state.sessionId) + "/timeline"
        );
        const headSeq = tl.active_head_turn_seq ?? tl.active_head_version;
        if (headSeq) {
          await inspectHistoricalVersion(headSeq);
        } else {
          resetWorkspaceView();
        }
      } catch (err) {
        showError(err.message);
      }
    });

    document.getElementById("table-search-input").addEventListener("input", (e) => {
      state.tableFilter = e.target.value || "";
      if (state.currentTurn) renderBlock2Table(state.currentTurn);
    });

    document.getElementById("export-xlsx-btn").addEventListener("click", triggerXlsxExport);
    document.getElementById("export-csv-btn").addEventListener("click", triggerCsvExport);
    document.getElementById("download-png-btn").addEventListener("click", () => {
      triggerChartDownload("png");
    });
    document.getElementById("download-svg-btn").addEventListener("click", () => {
      triggerChartDownload("svg");
    });

    document.getElementById("verified-badge").addEventListener("click", () => {
      openTier2Drawer("tier2-logic");
    });

    // Developer / Inspector Popover toggle + outside-click / Escape close
    const devBtn = document.getElementById("dev-menu-btn");
    const devPopover = document.getElementById("dev-menu-popover");
    devBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const willOpen = devPopover.classList.contains("hidden");
      setDevPopoverOpen(willOpen);
    });
    document.addEventListener("click", (ev) => {
      if (!devPopover.classList.contains("hidden")) {
        const anchor = devBtn.parentElement;
        if (anchor && !anchor.contains(ev.target)) {
          setDevPopoverOpen(false);
        }
      }
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && !devPopover.classList.contains("hidden")) {
        setDevPopoverOpen(false);
        devBtn.focus();
      }
    });

    const tier2 = document.getElementById("tier2-drawer");
    const tier2Btn = document.getElementById("toggle-tier2-btn");
    tier2Btn.addEventListener("click", () => {
      const willShow = tier2.classList.contains("hidden");
      tier2.classList.toggle("hidden", !willShow);
      tier2Btn.setAttribute("aria-expanded", String(willShow));
    });
    document.getElementById("close-tier2-btn").addEventListener("click", () => {
      tier2.classList.add("hidden");
      tier2Btn.setAttribute("aria-expanded", "false");
    });

    const tier3 = document.getElementById("tier3-inspector");
    const tier3Btn = document.getElementById("toggle-tier3-btn");
    tier3Btn.addEventListener("click", () => {
      const willShow = tier3.classList.contains("hidden");
      tier3.classList.toggle("hidden", !willShow);
      tier3Btn.setAttribute("aria-expanded", String(willShow));
      setDevPopoverOpen(false);
      if (willShow) renderTier3Tab();
    });
    document.getElementById("close-tier3-btn").addEventListener("click", () => {
      tier3.classList.add("hidden");
      tier3Btn.setAttribute("aria-expanded", "false");
    });

    for (const btn of document.querySelectorAll(".tab-btn")) {
      btn.addEventListener("click", () => {
        for (const b of document.querySelectorAll(".tab-btn")) b.classList.remove("active");
        btn.classList.add("active");
        state.activeTab = btn.dataset.tab || "sql";
        renderTier3Tab();
      });
    }

    const themeBtn = document.getElementById("theme-toggle-btn");
    themeBtn.addEventListener("click", () => {
      const curr = document.documentElement.getAttribute("data-theme") || "light";
      const next = curr === "light" ? "dark" : "light";
      applyTheme(next);
      if (state.currentTurn) renderVisualStage(state.currentTurn);
    });

    const execSelect = document.getElementById("execution-mode-select");
    if (execSelect) {
      execSelect.addEventListener("change", () => {
        execSelect.dataset.userTouched = "1";
        state.executionMode =
          execSelect.value === "deterministic" ? "deterministic" : "agentic";
      });
    }

    try {
      try {
        state.plotlyThemes = await apiFetch("/static/plotly_theme.json");
      } catch (_themeErr) {
        state.plotlyThemes = null;
      }

      const health = await apiFetch("/api/health");
      const modeBadge = document.getElementById("mode-badge");
      modeBadge.textContent = health.mode === "live" ? "LIVE PG18" : "OFFLINE DEMO";
      modeBadge.className =
        health.mode === "live"
          ? "status-pill status-pill--ok"
          : "status-pill status-pill--info";
      document.getElementById("manifest-badge").textContent = health.manifest_id;
      updateLLMHealthUI(health);

      state.demoPresets = health.demo_presets || [];
      state.starterPrompts = health.starter_prompts || [];
      renderStarterPrompts(state.starterPrompts);

      const dqRes = await apiFetch("/api/dq");
      state.dqSummary = dqRes.dq_audit_summary || null;
      await refreshSessionsList();
      updatePlotlyBadge();
    } catch (err) {
      showError("Failed to initialize ClinicalPrism UI: " + err.message);
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
