/* ClinicalPrism Progressive-Disclosure SPA — Strictly Escaped DOM Construction */
(function () {
  "use strict";

  const PLOTLY_CDN_URL = "https://cdn.plot.ly/plotly-2.35.2.min.js";
  const PLOTLY_CDN_SRI =
    "sha384-cCVCZkAjYNxaYKbM8lsArLznDF/SvMFr1jcZrvOpSTCa0W40ZAdLzHCEulnUa5i7";

  const state = {
    sessionId: "session-" + Math.random().toString(36).slice(2, 10),
    currentTurn: null,
    activeTab: "sql",
    tableFilter: "",
    sortCol: null,
    sortAsc: true,
    plotlyLoadState: "pending",
    plotlyPromise: null,
    dqSummary: null,
    m6Runs: [],
    selectedM6RunId: null,
    selectedM6RunPayload: null,
    selectedC10File: "",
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
      state.plotlyLoadState = "ready";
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
      badge.textContent = "Plotly.js: Local";
      badge.className = "badge badge-ok";
    } else if (state.plotlyLoadState === "cdn") {
      badge.textContent = "Plotly.js: CDN";
      badge.className = "badge badge-info";
    } else if (state.plotlyLoadState === "offline") {
      badge.textContent = "Plotly.js: Offline Fallback";
      badge.className = "badge badge-warn";
    } else {
      badge.textContent = "Plotly.js: Lazy";
      badge.className = "badge badge-subtle";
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

  function statusBadgeClass(status) {
    if (status === "SUCCESS") return "badge badge-ok";
    if (status === "SUCCESS_WITH_CAVEATS") return "badge badge-warn";
    if (status === "EXECUTION_FAILED") return "badge badge-danger";
    return "badge badge-info";
  }

  function renderScopeBar(payload) {
    const verBadge = document.getElementById("scope-version-badge");
    const body = document.getElementById("scope-body");
    clearNode(body);
    const c5 = payload.c9.telemetry.cohort_state;
    if (!c5) {
      verBadge.textContent = "No active C5 state";
      body.appendChild(
        el("span", { className: "muted-text" }, "Short-circuit response did not mutate cohort state.")
      );
      return;
    }
    const branchLabel =
      payload.parent_c5_version && payload.parent_c5_version !== c5.state_version - 1
        ? " (branched from v" + payload.parent_c5_version + ")"
        : payload.parent_c5_version
          ? " (from v" + payload.parent_c5_version + ")"
          : "";
    verBadge.textContent =
      "Turn #" +
      payload.turn_seq +
      " · v" +
      c5.state_version +
      branchLabel +
      " · idx " +
      payload.turn_index;

    body.appendChild(el("span", { className: "badge badge-accent" }, c5.turn_diff_summary));
    if (c5.active_granularity && c5.active_granularity !== "NONE") {
      body.appendChild(el("span", { className: "badge" }, "Granularity: " + c5.active_granularity));
    }
    if (c5.active_unit_concept_id) {
      body.appendChild(
        el("span", { className: "badge" }, "Unit ID: " + c5.active_unit_concept_id)
      );
    }
    const demo = c5.base_population.demographics;
    if (demo.min_age !== null || demo.max_age !== null) {
      body.appendChild(
        el(
          "span",
          { className: "badge" },
          "Age: " + (demo.min_age ?? "*") + "–" + (demo.max_age ?? "*")
        )
      );
    }
    for (const cs of payload.c9.telemetry.concept_sets) {
      body.appendChild(
        el(
          "span",
          { className: "badge badge-subtle" },
          cs.entity_span + " (" + cs.confidence_band + ")"
        )
      );
    }
  }

  function renderNonSuppressibleCaveats(c9) {
    const strip = document.getElementById("caveat-strip");
    clearNode(strip);

    const guardrails = [];
    for (const stat of c9.structured_evidence.statistical_results || []) {
      for (const g of stat.guardrails || []) {
        if (!guardrails.includes(g)) guardrails.push(g);
      }
    }
    const banners = c9.narrative.caveat_banners || [];

    if (!guardrails.length && !banners.length) {
      strip.classList.add("hidden");
      return;
    }

    strip.classList.remove("hidden");
    if (guardrails.length) {
      const pillRow = el("div", { className: "caveat-pill-row" });
      for (const g of guardrails) {
        const cls =
          g === "SMALL_CELL_BLOCKED" ? "badge badge-danger" : "badge badge-warn";
        pillRow.appendChild(el("span", { className: cls }, "GUARDRAIL: " + g));
      }
      strip.appendChild(pillRow);
    }

    for (const msg of banners) {
      const isSmallCell =
        msg.toLowerCase().includes("small-cell") || msg.includes("SMALL_CELL_BLOCKED");
      strip.appendChild(
        el(
          "div",
          {
            className: isSmallCell
              ? "caveat-banner caveat-banner-critical"
              : "caveat-banner",
            role: "status",
          },
          msg
        )
      );
    }
  }

  function renderNarrativeAndChips(payload) {
    const c9 = payload.c9;
    const statusBadge = document.getElementById("turn-status-badge");
    statusBadge.textContent = c9.status;
    statusBadge.className = statusBadgeClass(c9.status);

    const audBadge = document.getElementById("auditor-badge");
    const passed = Boolean(c9.narrative.numerical_auditor_passed);
    audBadge.textContent = passed ? "Numerical Auditor: PASSED" : "Numerical Auditor: FAILED";
    audBadge.className = passed ? "badge badge-ok" : "badge badge-danger";

    const citStrip = document.getElementById("citation-strip");
    clearNode(citStrip);
    for (const cit of c9.narrative.evidence_citations || []) {
      citStrip.appendChild(el("span", { className: "badge badge-subtle" }, cit));
    }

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

  async function renderVisualStage(c9) {
    const stage = document.getElementById("visual-stage");
    const modeBadge = document.getElementById("visual-mode-badge");
    clearNode(stage);
    const vis = c9.visual;
    modeBadge.textContent =
      vis.render_mode + (vis.chart_spec ? " (" + vis.chart_spec.chart_type + ")" : "");

    if (vis.render_mode === "PLOTLY_CHART" && vis.rendered_spec) {
      const host = el("div", { className: "plotly-host" });
      stage.appendChild(host);
      const ok = await ensurePlotlyLoaded();
      if (ok && window.Plotly) {
        const specData = Array.isArray(vis.rendered_spec.data) ? vis.rendered_spec.data : [];
        const isDark = document.documentElement.getAttribute("data-theme") === "dark";
        const layout = Object.assign(
          {
            autosize: true,
            paper_bgcolor: "transparent",
            plot_bgcolor: "transparent",
            font: { color: isDark ? "#e2e8f0" : "#0f172a" },
            margin: { t: 44, r: 24, b: 56, l: 60 },
          },
          vis.rendered_spec.layout || {}
        );
        window.Plotly.react(host, specData, layout, {
          responsive: true,
          displaylogo: false,
        });
      } else {
        clearNode(stage);
        stage.appendChild(
          el(
            "div",
            { className: "empty-state-box" },
            el("strong", null, "Plotly Chart Offline Fallback"),
            el("p", null, vis.alt_text),
            el(
              "p",
              { className: "muted-text" },
              "Stage local plotly.min.js via scripts/stage_plotly_js.py for offline rendering."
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
          grid.appendChild(
            el(
              "div",
              { className: "kpi-tile" },
              el("div", { className: "kpi-label" }, k),
              el(
                "div",
                { className: "kpi-value" },
                typeof v === "number" ? v.toLocaleString() : String(v ?? "—")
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
      stage.appendChild(
        el(
          "div",
          { className: "empty-state-box" },
          el("strong", null, "Tabular Evidence Mode"),
          el("p", null, vis.alt_text)
        )
      );
      return;
    }

    stage.appendChild(
      el(
        "div",
        { className: "empty-state-box" },
        el("strong", null, c9.status),
        el("p", null, vis.alt_text)
      )
    );
  }

  function renderBlock2Table(payload) {
    const container = document.getElementById("table-container");
    const countBadge = document.getElementById("table-count-badge");
    const fullCsvBtn = document.getElementById("export-full-csv-btn");
    const previewCsvBtn = document.getElementById("export-preview-csv-btn");
    clearNode(container);

    const previewRows = payload.c9.structured_evidence.preview_rows || [];
    const tier3 = payload.tier3;

    if (tier3.has_full_csv && tier3.full_row_count > tier3.preview_row_count) {
      fullCsvBtn.textContent = "Export Full Result CSV (" + tier3.full_row_count + " rows)";
      fullCsvBtn.classList.remove("hidden");
    } else {
      fullCsvBtn.classList.add("hidden");
    }

    if (!previewRows.length) {
      previewCsvBtn.disabled = true;
      countBadge.textContent = "0 rows";
      container.appendChild(
        el("p", { className: "muted-text" }, "No structured Block 2 rows for this response.")
      );
      return;
    }

    previewCsvBtn.disabled = false;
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

    countBadge.textContent =
      "Showing " + filtered.length + " of " + previewRows.length + " preview rows" +
      (tier3.full_row_count > previewRows.length
        ? " (total " + tier3.full_row_count + ")"
        : "");

    const theadRow = el("tr", null);
    for (const c of cols) {
      const indicator =
        state.sortCol === c ? (state.sortAsc ? " ▲" : " ▼") : "";
      theadRow.appendChild(
        el(
          "th",
          {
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
          c + indicator
        )
      );
    }

    const tbody = el("tbody", null);
    for (const row of filtered) {
      const tr = el("tr", null);
      for (const c of cols) {
        const val = row[c];
        tr.appendChild(el("td", null, val === null || val === undefined ? "—" : String(val)));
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
        { className: "drawer-section" },
        el("h3", null, "Plain-English Analytical Logic"),
        el("p", null, payload.tier2.logic_summary)
      )
    );

    // 2. C4 Resolved Concept Audit Card
    const c4Section = el("div", { className: "drawer-section" }, el("h3", null, "Resolved Concept Audit (C4)"));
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
      { className: "drawer-section" },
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
            className: "btn btn-sm btn-secondary",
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
      { className: "drawer-section" },
      el("h3", null, "Statistical Diagnostics (C7)")
    );
    const stats = payload.c9.structured_evidence.statistical_results || [];
    if (!stats.length) {
      statSection.appendChild(
        el("p", { className: "muted-text" }, "Tier 1 descriptive turn (no inferential C7 test).")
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
  }

  function renderTier3Tab() {
    const host = document.getElementById("tier3-content");
    clearNode(host);
    const payload = state.currentTurn;
    const tab = state.activeTab;

    if (tab === "m6") {
      renderTier3M6Tab(host);
      return;
    }

    if (tab === "dq") {
      renderTier3DQTab(host, payload);
      return;
    }

    if (!payload) {
      host.appendChild(el("p", { className: "muted-text" }, "Run a query to inspect Tier 3 telemetry."));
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
          el("span", { className: r.execution_succeeded ? "badge badge-ok" : "badge badge-danger" }, r.execution_succeeded ? "SUCCEEDED" : (r.failure_bucket || "FAILED")),
          el("span", { className: "badge" }, "Role: " + r.executed_role),
          el("span", { className: "badge" }, "AST: " + (r.ast_passed ? "PASS" : "FAIL")),
          r.explain_plan
            ? el("span", { className: "badge" }, "Cost: " + r.explain_plan.top_total_cost + " · Est Rows: " + r.explain_plan.estimated_rows)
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
            { className: "caveat-banner" },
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
          (o.total_cost !== null ? " (cost=" + o.total_cost + ", rows=" + (o.plan_rows ?? "?") + ")" : "")
      );
      host.appendChild(el("pre", { className: "code-block" }, opLines.join("\n")));
    }
  }

  function renderTier3DQTab(host, payload) {
    if (payload && payload.tier3.dq_caveat_details.length) {
      host.appendChild(el("h3", null, "Active Turn DQ Caveats"));
      for (const cav of payload.tier3.dq_caveat_details) {
        host.appendChild(
          el("div", { className: "caveat-banner" }, "[" + cav.caveat_id + "] " + cav.message)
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
    return el("div", { className: "table-container" }, el("table", { className: "data-table" }, el("thead", null, trHead), tbody));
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
    const stage = document.getElementById("visual-stage");
    if (stage && window.Plotly && typeof window.Plotly.purge === "function") {
      for (const host of stage.querySelectorAll(".plotly-host")) {
        window.Plotly.purge(host);
      }
    }
    if (stage) clearNode(stage);

    state.currentTurn = null;
    state.sortCol = null;
    state.sortAsc = true;
    state.tableFilter = "";

    const queryInput = document.getElementById("query-input");
    if (queryInput) queryInput.value = "";
    const searchInput = document.getElementById("table-search-input");
    if (searchInput) searchInput.value = "";

    const verBadge = document.getElementById("scope-version-badge");
    if (verBadge) verBadge.textContent = "No active cohort";
    const scopeBody = document.getElementById("scope-body");
    if (scopeBody) {
      clearNode(scopeBody);
      scopeBody.appendChild(
        document.createTextNode(
          "Submit a clinical query or choose a preset above to initialize a governed cohort session."
        )
      );
    }

    const caveatStrip = document.getElementById("caveat-strip");
    if (caveatStrip) {
      clearNode(caveatStrip);
      caveatStrip.classList.add("hidden");
    }

    const histBanner = document.getElementById("historical-banner");
    if (histBanner) histBanner.classList.add("hidden");
    showError("");

    document.getElementById("turn-results-region").classList.add("hidden");
    document.getElementById("welcome-card").classList.remove("hidden");

    const tier2Host = document.getElementById("tier2-content");
    if (tier2Host) {
      clearNode(tier2Host);
      tier2Host.appendChild(
        el("p", { className: "muted-text" }, "Run a query to inspect clinical verification artifacts.")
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
      const c5Text = payload.c5_state_version ? " · C5 v" + payload.c5_state_version : "";
      histDetail.textContent =
        "Inspecting Turn #" +
        payload.turn_seq +
        c5Text +
        " (read-only; active session head is unchanged).";
      histBanner.classList.remove("hidden");
    } else {
      histBanner.classList.add("hidden");
    }

    renderScopeBar(payload);
    renderNonSuppressibleCaveats(payload.c9);
    renderNarrativeAndChips(payload);
    await renderVisualStage(payload.c9);
    renderBlock2Table(payload);
    renderTier2Drawer(payload);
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
        const verPart =
          s.latest_c5_version !== null && s.latest_c5_version !== undefined
            ? "v" + s.latest_c5_version + ", "
            : "";
        const opt = el(
          "option",
          { value: s.session_id },
          s.session_id + " (" + verPart + s.turn_count + " turns)"
        );
        if (s.session_id === state.sessionId) opt.selected = true;
        sel.appendChild(opt);
      }
      if (!seen.has(state.sessionId)) {
        const opt = el("option", { value: state.sessionId }, state.sessionId + " (new)");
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
    const cacheMode = document.getElementById("cache-mode-select").value;
    queryInput.value = userQuery;
    submitBtn.disabled = true;
    try {
      const payload = await apiFetch(
        "/api/sessions/" + encodeURIComponent(state.sessionId) + "/turns",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ user_query: userQuery, cache_mode: cacheMode }),
        }
      );
      await renderTurnPayload(payload);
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
    const cacheMode = document.getElementById("cache-mode-select").value;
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
          }),
        }
      );
      await renderTurnPayload(payload);
    } catch (err) {
      showError(err.message);
    }
  }

  function triggerCsvExport(scope) {
    if (!state.currentTurn) return;
    const url =
      "/api/sessions/" +
      encodeURIComponent(state.currentTurn.session_id) +
      "/turns/" +
      encodeURIComponent(String(state.currentTurn.turn_seq)) +
      "/export.csv?scope=" +
      encodeURIComponent(scope);
    window.location.assign(url);
  }

  async function init() {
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

    document.getElementById("export-preview-csv-btn").addEventListener("click", () => {
      triggerCsvExport("preview");
    });
    document.getElementById("export-full-csv-btn").addEventListener("click", () => {
      triggerCsvExport("full");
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
      document.documentElement.setAttribute("data-theme", next);
      themeBtn.textContent = next === "light" ? "Dark Mode" : "Light Mode";
      if (state.currentTurn) renderVisualStage(state.currentTurn.c9);
    });

    try {
      const health = await apiFetch("/api/health");
      const modeBadge = document.getElementById("mode-badge");
      modeBadge.textContent = health.mode === "live" ? "LIVE PG18" : "OFFLINE DEMO";
      modeBadge.className = health.mode === "live" ? "badge badge-ok" : "badge badge-info";
      document.getElementById("manifest-badge").textContent = "manifest: " + health.manifest_id;

      const presetStrip = document.getElementById("preset-strip");
      clearNode(presetStrip);
      for (const preset of health.demo_presets || []) {
        presetStrip.appendChild(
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

      const dqRes = await apiFetch("/api/dq");
      state.dqSummary = dqRes.dq_audit_summary || null;
      await refreshSessionsList();
      updatePlotlyBadge();
    } catch (err) {
      showError("Failed to initialize Desktop UI: " + err.message);
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
