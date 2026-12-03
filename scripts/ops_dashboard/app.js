"use strict";

(() => {
  const TOKEN_KEY = "tf_hive_status_token";
  const DEFAULT_SPARK_ROSTER = [
    { node: "banana", role: "DGX Spark GB10" },
    { node: "bliss", role: "DGX Spark GB10" },
    { node: "blossom", role: "DGX Spark GB10" },
    { node: "breeze", role: "DGX Spark GB10" },
    { node: "bubbles", role: "DGX Spark GB10" },
    { node: "bunny", role: "DGX Spark GB10" },
    { node: "buttercup", role: "DGX Spark GB10" },
    { node: "fat-karen", role: "Mac Studio" },
  ];

  const DEFAULT_BENCHMARKS = [
    {
      name: "Herb-380M v3",
      score: "48.64 DI 0.3 (o4)",
      detail: "47.92 o1 · +5.90 vs Herb-150M · 5.24ms BF16",
      badge: "FLAGSHIP",
    },
    {
      name: "Herb-150M v1.1.4",
      score: "42.94 DI 0.3",
      detail: "2.32ms CUDA-Graph L4 · 4/4 Span modes + Router + Guardrail",
      badge: "SUB-4MS",
    },
    {
      name: "Herb-Omni v3",
      score: "0.5950 mIoU",
      detail: "70.0% Acc@50 SEALED150 · 0.5471 REAL60 · 91.7% Audio · 0% absent FP",
      badge: "MULTIMODAL",
    },
  ];

  let streamAbort = null;
  let reconnectTimer = null;
  let finopsPollTimer = null;
  let reconnectAttempts = 0;
  let lastHeartbeatAt = null;
  let insecureDevMode = false;

  const $ = (id) => document.getElementById(id);

  function getToken() {
    try {
      return (sessionStorage.getItem(TOKEN_KEY) || "").trim();
    } catch (_) {
      return "";
    }
  }

  function setToken(tok) {
    try {
      if (tok) sessionStorage.setItem(TOKEN_KEY, tok.trim());
      else sessionStorage.removeItem(TOKEN_KEY);
    } catch (_) {
      // sessionStorage unavailable
    }
  }

  function authHeaders() {
    const tok = getToken();
    return tok ? { Authorization: "Bearer " + tok } : {};
  }

  function setSseState(state, label) {
    const pill = $("sse-pill");
    const lbl = $("sse-label");
    if (!pill || !lbl) return;
    pill.className = "pill pill-" + state;
    lbl.textContent = label;
  }

  function updateHeartbeatAge() {
    const el = $("sse-age");
    if (!el) return;
    if (!lastHeartbeatAt) {
      el.textContent = "";
      return;
    }
    const sec = Math.max(0, Math.floor((Date.now() - lastHeartbeatAt) / 1000));
    el.textContent = sec < 60 ? sec + "s" : Math.floor(sec / 60) + "m";
  }

  function showAuthModal(errMsg) {
    const modal = $("auth-modal");
    const err = $("auth-error");
    if (modal) modal.hidden = false;
    if (err) {
      if (errMsg) {
        err.textContent = errMsg;
        err.hidden = false;
      } else {
        err.hidden = true;
      }
    }
    const input = $("auth-token-input");
    if (input) input.focus();
  }

  function hideAuthModal() {
    const modal = $("auth-modal");
    const err = $("auth-error");
    if (modal) modal.hidden = true;
    if (err) err.hidden = true;
  }

  function fmtUsd(val, digits = 2) {
    const n = Number(val || 0);
    return "$" + n.toFixed(digits);
  }

  function fmtUsdNullable(val, digits = 2) {
    if (val === null || val === undefined || val === "") return "—";
    const n = Number(val);
    if (!Number.isFinite(n)) return "—";
    if (n < 0) return "-$" + Math.abs(n).toFixed(digits);
    return "$" + n.toFixed(digits);
  }

  function setBar(id, ratio) {
    const el = $(id);
    if (!el) return;
    const pct = Math.max(0, Math.min(100, ratio * 100));
    el.style.width = pct.toFixed(1) + "%";
    el.classList.remove("is-warn", "is-danger");
    if (pct >= 85) el.classList.add("is-danger");
    else if (pct >= 60) el.classList.add("is-warn");
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clearNode(node) {
    while (node && node.firstChild) node.removeChild(node.firstChild);
  }

  function renderFinOps(snap) {
    const fs = snap.fleet_spend || {};
    const sp = snap.spend || {};
    const vastDph = Number(sp.temporary_training_dph ?? fs.vast_dph ?? 0);
    const hfDph = Number(fs.hf_endpoints_dph ?? 0);
    const hubDph = Number(sp.gcp_hub_dph ?? 0.07);
    const sparksDph = Number(sp.sparks_dph ?? 0.0);
    const steadyDph = Number(sp.steady_state_dph ?? (hfDph + hubDph + sparksDph));
    const totalDph = Number(sp.total_dph ?? (steadyDph + vastDph));
    const daily = Number(sp.projected_daily_usd ?? (totalDph * 24));
    const monthly = Number(sp.projected_monthly_usd ?? (totalDph * 730));

    $("kpi-total-dph").textContent = fmtUsd(totalDph) + "/hr";
    $("kpi-total-sub").textContent = "HF " + fmtUsd(hfDph) + " · Hub " + fmtUsd(hubDph) + " · Vast " + fmtUsd(vastDph);
    $("kpi-split-dph").textContent = fmtUsd(steadyDph) + " / " + fmtUsd(vastDph);
    $("kpi-split-sub").textContent = "Steady-state vs temporary training";
    $("kpi-runrate").textContent = fmtUsd(daily, 0) + "/day";
    $("kpi-runrate-sub").textContent = fmtUsd(monthly, 0) + "/mo projected (730h)";

    const hfList = Array.isArray(fs.hf_endpoints) ? fs.hf_endpoints : [];
    const runningHf = hfList.filter((e) => String(e.status || "").toLowerCase() === "running").length;
    $("kpi-infra-mix").textContent = runningHf + " HF · 7 Sparks";
    $("kpi-infra-sub").textContent = "Hub " + fmtUsd(hubDph) + "/hr · Sparks " + fmtUsd(sparksDph) + "/hr";

    const gr = sp.vast_guardrails || {};
    const maxClusterCap = Number(gr.max_cluster_dph ?? 18.0);
    const maxTotalCap = Number(gr.max_total_dph ?? 45.0);
    const maxClustersCap = Number(gr.max_clusters ?? 4);
    const vastClusters = Array.isArray(fs.vast_clusters) ? fs.vast_clusters : [];
    const activeVast = vastClusters.filter((c) =>
      ["running", "loading", "created", "starting"].includes(String(c.status || "").toLowerCase())
    );
    const topClusterDph = activeVast.reduce((mx, c) => Math.max(mx, Number(c.dph_total || 0)), 0);

    $("gr-cluster-val").textContent = fmtUsd(topClusterDph) + " / " + fmtUsd(maxClusterCap) + "/hr";
    setBar("gr-cluster-bar", maxClusterCap > 0 ? topClusterDph / maxClusterCap : 0);

    $("gr-total-val").textContent = fmtUsd(vastDph) + " / " + fmtUsd(maxTotalCap) + "/hr";
    setBar("gr-total-bar", maxTotalCap > 0 ? vastDph / maxTotalCap : 0);

    $("gr-count-val").textContent = activeVast.length + " / " + maxClustersCap;
    setBar("gr-count-bar", maxClustersCap > 0 ? activeVast.length / maxClustersCap : 0);

    const hintsWrap = $("optimization-hints");
    clearNode(hintsWrap);
    const hints = Array.isArray(sp.optimization_hints) ? sp.optimization_hints : [];
    if (hints.length) {
      hintsWrap.hidden = false;
      hints.forEach((h) => {
        const text = typeof h === "string" ? h : (h.message || h.title || JSON.stringify(h));
        hintsWrap.appendChild(el("div", "hint-chip", "⚡ " + text));
      });
    } else {
      hintsWrap.hidden = true;
    }
  }

  function renderEndpoints(snap) {
    const list = $("endpoints-list");
    clearNode(list);
    const hf = (snap.fleet_spend && Array.isArray(snap.fleet_spend.hf_endpoints))
      ? snap.fleet_spend.hf_endpoints
      : [];
    const edgeHealth = snap.edge_health || {};
    const edgeByModel = {};
    if (Array.isArray(edgeHealth)) {
      edgeHealth.forEach((item) => {
        if (item && item.model) edgeByModel[item.model] = item;
      });
    } else if (edgeHealth && typeof edgeHealth === "object") {
      Object.entries(edgeHealth).forEach(([k, v]) => {
        if (v && typeof v === "object") edgeByModel[k] = v;
      });
    }

    const runningCount = hf.filter((e) => String(e.status || "").toLowerCase() === "running").length;
    const badge = $("endpoints-badge");
    badge.textContent = runningCount + " / " + hf.length + " running";
    badge.className = "badge " + (runningCount === hf.length && hf.length > 0 ? "badge-ok" : "badge-warn");

    if (!hf.length) {
      list.appendChild(el("div", "empty-state", "No Hugging Face inference endpoints reported."));
      return;
    }

    hf.forEach((ep) => {
      const card = el("div", "row-card");
      const left = el("div", "row-main");
      left.appendChild(el("div", "row-title", ep.name || "endpoint"));
      const hw = [ep.instance_type || ep.accelerator, (ep.ready_replica ?? 0) + "/" + (ep.min_replica ?? 0) + "–" + (ep.max_replica ?? 0) + " rep", ep.model]
        .filter(Boolean)
        .join(" · ");
      left.appendChild(el("div", "row-meta mono", hw));

      const right = el("div", "row-right");
      const st = String(ep.status || "unknown").toLowerCase();
      right.appendChild(el("span", "badge " + (st === "running" ? "badge-ok" : "badge-warn"), st.toUpperCase()));
      right.appendChild(el("span", "badge badge-neutral mono", fmtUsd(ep.est_dph) + "/hr"));

      const modelSlug = String(ep.name || "").replace(/-rs$/, "");
      const probe = edgeByModel[modelSlug] || edgeByModel[ep.name] || null;
      if (probe) {
        const ok = probe.ok === true || Number(probe.http_status || probe.status_code) === 200 || String(probe.status || "").toLowerCase() === "ok";
        const rtt = probe.rtt_ms != null ? Math.round(Number(probe.rtt_ms)) + "ms" : (ok ? "200" : "ERR");
        right.appendChild(el("span", "badge " + (ok ? "badge-sky" : "badge-coral") + " mono", "edge " + rtt));
      }

      card.appendChild(left);
      card.appendChild(right);
      list.appendChild(card);
    });
  }

  function renderBenchmarks(snap) {
    const grid = $("benchmarks-grid");
    clearNode(grid);
    const raw = snap.benchmarks;
    let items = [];
    if (Array.isArray(raw) && raw.length) {
      items = raw.map((b) => ({
        name: b.name || b.model || "Model",
        score: b.headline || b.score || "Certified",
        detail: b.detail || b.summary || "",
        badge: b.badge || b.tier || "CERTIFIED",
      }));
    } else if (raw && typeof raw === "object" && Object.keys(raw).length) {
      items = Object.entries(raw).map(([k, v]) => {
        if (v && typeof v === "object") {
          return {
            name: v.name || k,
            score: v.headline || v.score || v.di_03 || "Certified",
            detail: v.detail || v.summary || "",
            badge: v.badge || "CERTIFIED",
          };
        }
        return { name: k, score: String(v), detail: "", badge: "CERTIFIED" };
      });
    } else {
      items = DEFAULT_BENCHMARKS;
    }

    items.forEach((b) => {
      const card = el("div", "bench-card");
      const head = el("div", "spark-head");
      head.appendChild(el("span", "spark-name", b.name));
      head.appendChild(el("span", "badge badge-lime", b.badge));
      card.appendChild(head);
      card.appendChild(el("div", "bench-score mono", b.score));
      if (b.detail) card.appendChild(el("div", "bench-detail", b.detail));
      grid.appendChild(card);
    });
  }

  function renderVast(snap) {
    const list = $("vast-list");
    clearNode(list);
    const clusters = (snap.fleet_spend && Array.isArray(snap.fleet_spend.vast_clusters))
      ? snap.fleet_spend.vast_clusters
      : [];
    const vastDph = Number(snap.fleet_spend?.vast_dph ?? 0);
    const badge = $("vast-badge");
    badge.textContent = fmtUsd(vastDph) + "/hr";
    badge.className = "badge " + (vastDph > 0 ? "badge-warn" : "badge-ok");

    if (!clusters.length) {
      list.appendChild(el("div", "empty-state", "$0.00/hr — Zero active Vast.ai training clusters."));
      return;
    }

    clusters.forEach((c) => {
      const card = el("div", "row-card");
      const left = el("div", "row-main");
      left.appendChild(el("div", "row-title", c.label || ("Cluster #" + c.id)));
      left.appendChild(el("div", "row-meta mono", (c.num_gpus || 0) + "× " + (c.gpu_name || "GPU") + " · ID " + (c.id || "—")));
      const right = el("div", "row-right");
      const st = String(c.status || "unknown").toLowerCase();
      right.appendChild(el("span", "badge " + (st === "running" ? "badge-ok" : "badge-warn"), st.toUpperCase()));
      right.appendChild(el("span", "badge badge-coral mono", fmtUsd(c.dph_total) + "/hr"));
      card.appendChild(left);
      card.appendChild(right);
      list.appendChild(card);
    });
  }

  const DEFAULT_DIAGNOSTICS = [
    {
      id: "diagnostic_1",
      title: "Diagnostic 1 · Sealed Invariance & Repeatability",
      status: "running",
      headline: "Slot reorder/rename, paraphrase, UUID noise, counterfactuals & 1,500-pair exact repeatability",
      metrics: [
        { k: "Scope", v: "Choice · Noul · Score" },
        { k: "Compare", v: "o1 vs o4 (150M & 380M)" },
        { k: "Nodes", v: "buttercup · blossom" },
      ],
    },
    {
      id: "diagnostic_2",
      title: "Diagnostic 2 · 1Q vs 4Q Packing & 32K Needle",
      status: "running",
      headline: "1Q vs 4Q serial/concurrent/packed latency, cross-Q isolation & 32,768-tok needle",
      metrics: [
        { k: "150M Catch", v: "16K silent trunc" },
        { k: "Targets", v: "150M · 380M · Omni v3" },
        { k: "Nodes", v: "banana · bubbles" },
      ],
    },
  ];

  function renderDiagnostics(snap) {
    const grid = $("diagnostics-grid");
    if (!grid) return;
    clearNode(grid);

    const raw = snap.diagnostics;
    let items = [];
    if (Array.isArray(raw) && raw.length) {
      items = raw;
    } else if (raw && typeof raw === "object" && Object.keys(raw).length) {
      items = Object.entries(raw).map(([k, v]) => {
        if (v && typeof v === "object") {
          return Object.assign({ id: k, title: v.title || k }, v);
        }
        return { id: k, title: k, status: "info", headline: String(v), metrics: [] };
      });
    } else {
      items = DEFAULT_DIAGNOSTICS;
    }

    const doneCount = items.filter((d) => ["pass", "done", "complete", "go"].includes(String(d.status || "").toLowerCase())).length;
    const badge = $("diag-badge");
    if (badge) {
      badge.textContent = doneCount + " / " + items.length + " complete";
      badge.className = "badge " + (doneCount === items.length && items.length > 0 ? "badge-ok" : "badge-sky");
    }

    items.forEach((d) => {
      const st = String(d.status || "running").toLowerCase();
      const cardCls = st === "pass" || st === "go" || st === "done" || st === "complete"
        ? "is-pass"
        : (st === "warn" || st === "fail" || st === "no-go" ? "is-warn" : "is-running");
      const badgeCls = cardCls === "is-pass" ? "badge-ok" : (cardCls === "is-warn" ? "badge-coral" : "badge-sky");

      const card = el("div", "diag-card " + cardCls);
      const head = el("div", "spark-head");
      head.appendChild(el("span", "spark-name", d.name || d.title || d.id || "Diagnostic"));
      head.appendChild(el("span", "badge " + badgeCls, st.toUpperCase()));
      card.appendChild(head);

      const subLine = d.headline || d.summary || (d.owner ? ("Owner: " + d.owner) : "");
      if (subLine) {
        card.appendChild(el("div", "diag-headline", subLine));
      }

      const metricsRow = el("div", "diag-metrics");
      const mList = Array.isArray(d.metrics)
        ? d.metrics
        : (d.metrics && typeof d.metrics === "object"
          ? Object.entries(d.metrics).map(([k, v]) => ({ k, v }))
          : []);
      mList.forEach((m) => {
        const chip = el("span", "diag-chip mono");
        chip.appendChild(document.createTextNode((m.k || m.label || "") + " "));
        chip.appendChild(el("strong", "", m.v ?? m.value ?? "—"));
        metricsRow.appendChild(chip);
      });
      if (metricsRow.childNodes.length) card.appendChild(metricsRow);
      grid.appendChild(card);
    });
  }

  function renderPodActivity(snap) {
    const list = $("pods-list");
    if (!list) return;
    clearNode(list);

    let pods = Array.isArray(snap.pod_activity) ? snap.pod_activity : [];
    if (!pods.length) {
      // Derive live pod activity cleanly from claimed Sparks + active Vast runs
      const claims = Array.isArray(snap.sparks?.claims) ? snap.sparks.claims : [];
      const vast = Array.isArray(snap.fleet_spend?.vast_clusters) ? snap.fleet_spend.vast_clusters : [];
      pods = [];
      vast.forEach((c) => {
        if (["running", "loading", "created", "starting"].includes(String(c.status || "").toLowerCase())) {
          pods.push({
            pod: "Vast Cluster",
            owner: c.label || ("#" + c.id),
            node: (c.num_gpus || 0) + "× " + (c.gpu_name || "GPU"),
            status: "active",
            summary: fmtUsd(c.dph_total) + "/hr · " + (c.status || "running"),
          });
        }
      });
      claims.forEach((c) => {
        if (c && c.node && !String(c.node).toLowerCase().includes("bolt")) {
          pods.push({
            pod: c.owner || "spark-job",
            owner: c.owner || "ops",
            node: c.node,
            status: "active",
            summary: c.note || "Active Spark workload",
          });
        }
      });
    }

    const badge = $("pods-badge");
    if (badge) {
      badge.textContent = pods.length + " active";
      badge.className = "badge " + (pods.length > 0 ? "badge-lime" : "badge-neutral");
    }

    if (!pods.length) {
      list.appendChild(el("div", "empty-state", "All compute pods parked cleanly on $0/hr wait."));
      return;
    }

    pods.slice(0, 8).forEach((p) => {
      const card = el("div", "row-card");
      const left = el("div", "row-main");
      left.appendChild(el("div", "row-title", p.pod || p.owner || "Pod"));
      left.appendChild(el("div", "row-meta", p.headline || p.summary || p.note || ""));
      const right = el("div", "row-right");
      const targetNode = p.spark || p.node;
      if (targetNode) right.appendChild(el("span", "badge badge-neutral mono", targetNode));
      const st = String(p.status || "active").toLowerCase();
      const bCls = st === "done" || st === "pass" ? "badge-ok" : (st === "blocked" ? "badge-coral" : "badge-sky");
      right.appendChild(el("span", "badge " + bCls, st.toUpperCase()));
      card.appendChild(left);
      card.appendChild(right);
      list.appendChild(card);
    });
  }

  function renderSparks(snap) {
    const grid = $("sparks-grid");
    clearNode(grid);
    const spObj = snap.sparks || {};
    const claims = Array.isArray(spObj.claims) ? spObj.claims : [];
    const claimByNode = {};
    claims.forEach((c) => {
      if (c && c.node && !String(c.node).toLowerCase().includes("bolt")) {
        claimByNode[String(c.node).toLowerCase()] = c;
      }
    });

    let roster = [];
    if (Array.isArray(spObj.roster) && spObj.roster.length) {
      roster = spObj.roster.filter((r) => !String(r.node || r.name || "").toLowerCase().includes("bolt"));
    } else {
      roster = DEFAULT_SPARK_ROSTER.map((d) => {
        const c = claimByNode[d.node];
        return {
          node: d.node,
          role: d.role,
          status: c ? "claimed" : "idle",
          owner: c ? c.owner : "",
          note: c ? c.note : "",
        };
      });
    }

    const claimedCount = roster.filter((r) => String(r.status || "").toLowerCase() === "claimed").length;
    const badge = $("sparks-badge");
    badge.textContent = claimedCount + " / " + roster.length + " claimed";
    badge.className = "badge " + (claimedCount > 0 ? "badge-coral" : "badge-ok");

    roster.forEach((r) => {
      const node = r.node || r.name || "node";
      const st = String(r.status || "idle").toLowerCase();
      const tile = el("div", "spark-tile" + (st === "claimed" ? " is-claimed" : (st === "resident" ? " is-resident" : "")));
      const head = el("div", "spark-head");
      head.appendChild(el("span", "spark-name mono", node));
      const bCls = st === "claimed" ? "badge-coral" : (st === "resident" ? "badge-sky" : "badge-ok");
      head.appendChild(el("span", "badge " + bCls, st.toUpperCase()));
      tile.appendChild(head);
      const sub = r.owner ? ("@" + r.owner + (r.note ? " · " + r.note : "")) : (r.note || r.role || "Available");
      tile.appendChild(el("div", "spark-note", sub));

      // Live GPU Util % & VRAM / Unified Mem Telemetry (15s TTL SSH probe)
      const util = r.gpu_util_pct;
      const vUsedMib = r.vram_used_mb ?? r.vram_used_mib;
      const vTotMib = r.vram_total_mb ?? r.vram_total_mib;
      const mUsedGib = r.mem_used_gib;
      const mTotGib = r.mem_total_gib;
      const hasTelemetry = typeof util === "number" || typeof vUsedMib === "number" || typeof mUsedGib === "number";
      if (hasTelemetry) {
        const metrics = el("div", "spark-metrics");
        const pct = typeof util === "number" ? Math.max(0, Math.min(100, Math.round(util))) : 0;
        const row = el("div", "spark-metric-row mono");
        row.appendChild(el("span", "", "GPU " + (typeof util === "number" ? pct + "%" : "—")));
        let memTxt = "";
        if (typeof vUsedMib === "number" && typeof vTotMib === "number" && vTotMib > 0) {
          memTxt = (vUsedMib / 1024).toFixed(1) + "/" + (vTotMib / 1024).toFixed(0) + "G";
        } else if (typeof mUsedGib === "number" && typeof mTotGib === "number" && mTotGib > 0) {
          memTxt = mUsedGib.toFixed(1) + "/" + mTotGib.toFixed(0) + "G";
        } else if (typeof vUsedMib === "number") {
          memTxt = Math.round(vUsedMib) + " MiB";
        }
        if (typeof r.gpu_temp_c === "number") {
          memTxt = (memTxt ? memTxt + " · " : "") + Math.round(r.gpu_temp_c) + "°C";
        }
        row.appendChild(el("span", "", memTxt));
        metrics.appendChild(row);

        const track = el("div", "spark-bar-track");
        const fill = el("div", "spark-bar-fill" + (pct >= 85 ? " is-danger" : (pct >= 55 ? " is-warn" : "")));
        fill.style.width = pct + "%";
        track.appendChild(fill);
        metrics.appendChild(track);
        tile.appendChild(metrics);
      } else if (r.gpu_probe_status === "unreachable") {
        const metrics = el("div", "spark-metrics");
        const row = el("div", "spark-metric-row mono");
        row.appendChild(el("span", "", "GPU probe"));
        row.appendChild(el("span", "", "unreachable"));
        metrics.appendChild(row);
        tile.appendChild(metrics);
      }

      grid.appendChild(tile);
    });
  }

  function renderOpsFeed(snap) {
    const feed = $("ops-feed");
    clearNode(feed);
    const items = Array.isArray(snap.board_headlines) ? snap.board_headlines : [];
    $("feed-badge").textContent = items.length + " recent";
    if (!items.length) {
      feed.appendChild(el("div", "empty-state", "No recent Ops Board messages."));
      return;
    }
    items.forEach((m) => {
      const card = el("div", "feed-item");
      const meta = el("div", "feed-meta mono");
      meta.appendChild(el("span", "", (m.from || "ops") + " → " + (m.to || "all")));
      meta.appendChild(el("span", "", String(m.timestamp || "").replace("T", " ").replace("Z", " UTC")));
      card.appendChild(meta);
      card.appendChild(el("div", "feed-msg", m.headline || m.msg || ""));
      feed.appendChild(card);
    });
  }

  function renderSnapshot(snap) {
    if (!snap || typeof snap !== "object") return;
    lastHeartbeatAt = Date.now();
    updateHeartbeatAge();

    const git = snap.git || {};
    $("git-head").textContent = (git.branch || "main") + " · " + (git.short_head || "—");
    if (git.subject) $("git-pill").title = git.subject;
    $("snapshot-ts").textContent = "Updated " + String(snap.timestamp || "").replace("T", " ").replace("Z", " UTC");

    renderFinOps(snap);
    renderDiagnostics(snap);
    renderPodActivity(snap);
    renderEndpoints(snap);
    renderBenchmarks(snap);
    renderVast(snap);
    renderSparks(snap);
    renderOpsFeed(snap);
  }

  function finopsBasisBadge(basis) {
    const map = {
      settled_invoice: ["SETTLED", "badge-ok"],
      zero_marginal_spark: ["$0 SPARK", "badge-sky"],
      estimated_only: ["ESTIMATED", "badge-warn"],
      estimated_rate_x_duration: ["ESTIMATED", "badge-warn"],
      estimated_declared: ["ESTIMATED", "badge-warn"],
      mixed_settled_and_estimated: ["MIXED", "badge-warn"],
      partially_unattributed: ["PARTIAL", "badge-coral"],
      unattributed: ["UNATTRIBUTED", "badge-neutral"],
    };
    return map[basis] || [String(basis || "unknown").toUpperCase(), "badge-neutral"];
  }

  function renderFinOpsLedger(data) {
    if (!data || typeof data !== "object") return;
    const pr = data.provider_rates || {};
    const obs = pr.observed || {};
    const quoted = pr.quoted_steady_state || {};
    const eff = data.campaign_efficiency || {};
    const effSum = eff.summary || {};
    const stor = data.bucket_storage || {};
    const cache = data.cache || {};

    const obsStatus = String(obs.status || "unknown").toLowerCase();
    const badge = $("finops-api-badge");
    if (badge) {
      let badgeCls = "badge-ok";
      let badgeText = "OBSERVED";
      if (obsStatus === "rate_limited") {
        badgeCls = "badge-coral";
        badgeText = "RATE LIMITED";
      } else if (obsStatus === "partial" || obsStatus === "unavailable" || obsStatus === "warming") {
        badgeCls = "badge-warn";
        badgeText = obsStatus.toUpperCase();
      }
      const agePart = cache.age_s !== undefined ? " · " + Math.round(Number(cache.age_s)) + "s/" + Math.round(Number(cache.ttl_s || 60)) + "s" : "";
      badge.className = "badge " + badgeCls + " mono";
      badge.textContent = badgeText + agePart;
    }

    const directDph = (obs.direct_observed_compute || {}).dph_usd;
    const quotedDph = quoted.dph_usd;
    const quotedDaily = quoted.daily_usd;
    const quotedMo = quoted.monthly_30d_usd;
    const prov = obs.providers || {};
    const vastObj = prov.vast || {};
    const hfObj = prov.hf_endpoints || {};

    if ($("finops-obs-dph")) {
      $("finops-obs-dph").textContent = (directDph !== null && directDph !== undefined ? fmtUsdNullable(directDph) + "/hr" : "—") + " vs " + fmtUsdNullable(quotedDph) + "/hr";
    }
    if ($("finops-obs-sub")) {
      const vastStr = vastObj.observed_dph !== null && vastObj.observed_dph !== undefined
        ? fmtUsdNullable(vastObj.observed_dph) + " (" + (vastObj.active_instances ?? 0) + ")"
        : String(vastObj.status || "unavailable");
      const hfStr = hfObj.observed_dph !== null && hfObj.observed_dph !== undefined
        ? fmtUsdNullable(hfObj.observed_dph)
        : String(hfObj.status || "unavailable");
      $("finops-obs-sub").textContent = "Vast " + vastStr + " · HF " + hfStr + " · Quoted " + fmtUsdNullable(quotedDaily) + "/d · " + fmtUsdNullable(quotedMo) + "/30d";
    }

    if ($("finops-cpg")) {
      $("finops-cpg").textContent = fmtUsdNullable(effSum.blended_cost_per_cert_gate_usd);
    }
    if ($("finops-cpg-sub")) {
      $("finops-cpg-sub").textContent = "Settled-only " + fmtUsdNullable(effSum.settled_only_cost_per_cert_gate_usd) + " · " + (effSum.total_cert_gates_passed ?? 0) + "/" + (effSum.total_cert_gates_total ?? 0) + " gates";
    }

    if ($("finops-cpp")) {
      $("finops-cpp").textContent = fmtUsdNullable(effSum.blended_cost_per_pp_usd);
    }
    if ($("finops-cpp-sub")) {
      const dpp = Number(effSum.total_positive_delta_pp || 0);
      $("finops-cpp-sub").textContent = "Settled " + fmtUsdNullable(effSum.settled_cost_usd) + " · Est " + fmtUsdNullable(effSum.estimated_cost_usd) + " (+" + dpp.toFixed(2) + "pp)";
    }

    if ($("finops-bucket-gib")) {
      const gib = stor.total_gib;
      $("finops-bucket-gib").textContent = gib !== null && gib !== undefined ? Number(gib).toFixed(3) + " GiB" : "—";
    }
    if ($("finops-bucket-sub")) {
      $("finops-bucket-sub").textContent = String(stor.status || "unknown") + " (" + String(stor.source || "none") + ") · " + (stor.total_objects ?? 0) + " objs";
    }

    const tbody = $("finops-campaigns-body");
    if (tbody) {
      clearNode(tbody);
      const campaigns = Array.isArray(eff.campaigns) ? eff.campaigns : [];
      if (!campaigns.length) {
        const tr = document.createElement("tr");
        const td = el("td", "muted", "No campaigns attached to ledger.");
        td.colSpan = 9;
        tr.appendChild(td);
        tbody.appendChild(tr);
      } else {
        campaigns.forEach((c) => {
          const tr = document.createElement("tr");
          const [bText, bCls] = finopsBasisBadge(c.cost_basis);
          tr.appendChild(el("td", "", c.label || c.campaign_id));
          const basisTd = document.createElement("td");
          basisTd.appendChild(el("span", "badge " + bCls, bText));
          tr.appendChild(basisTd);
          tr.appendChild(el("td", "num mono", fmtUsdNullable(c.settled_cost_usd)));
          tr.appendChild(el("td", "num mono", fmtUsdNullable(c.estimated_cost_usd)));
          tr.appendChild(el("td", "num mono", (c.cert_gates_passed ?? 0) + "/" + (c.cert_gates_total ?? 0)));
          const gainStr = c.capability_delta_pp !== null && c.capability_delta_pp !== undefined
            ? (Number(c.capability_delta_pp) >= 0 ? "+" : "") + Number(c.capability_delta_pp).toFixed(2) + "pp"
            : "—";
          tr.appendChild(el("td", "num mono", gainStr));
          tr.appendChild(el("td", "num mono", fmtUsdNullable(c.cost_per_cert_gate_usd)));
          tr.appendChild(el("td", "num mono", fmtUsdNullable(c.cost_per_pp_usd)));
          const gibStr = c.retained_gib !== null && c.retained_gib !== undefined ? Number(c.retained_gib).toFixed(3) : "—";
          tr.appendChild(el("td", "num mono", gibStr));
          tbody.appendChild(tr);
        });
      }
    }

    const chips = $("finops-storage-chips");
    if (chips) {
      clearNode(chips);
      const groups = Array.isArray(stor.by_campaign) && stor.by_campaign.length
        ? stor.by_campaign
        : (Array.isArray(stor.by_top_prefix) ? stor.by_top_prefix : []);
      groups.slice(0, 8).forEach((g) => {
        const chip = el("span", "diag-chip mono", "");
        const strong = document.createElement("strong");
        strong.textContent = g.campaign_id || g.group || "group";
        chip.appendChild(strong);
        chip.appendChild(document.createTextNode(" " + Number(g.retained_gib || 0).toFixed(3) + " GiB"));
        chips.appendChild(chip);
      });
    }
  }

  async function fetchFinOpsOnce() {
    if (!getToken() && !insecureDevMode) return false;
    try {
      const resp = await fetch("/api/finops", {
        method: "GET",
        headers: authHeaders(),
        cache: "no-store",
      });
      if (resp.status === 401) {
        return false;
      }
      if (!resp.ok) {
        throw new Error("HTTP " + resp.status);
      }
      const data = await resp.json();
      renderFinOpsLedger(data);
      return true;
    } catch (_) {
      const badge = $("finops-api-badge");
      if (badge) {
        badge.className = "badge badge-warn mono";
        badge.textContent = "UNAVAILABLE";
      }
      return false;
    }
  }

  async function fetchSnapshotOnce() {
    const resp = await fetch("/v1/hive/status", {
      method: "GET",
      headers: authHeaders(),
      cache: "no-store",
    });
    if (resp.status === 401) {
      stopStream();
      setSseState("locked", "LOCKED");
      showAuthModal(getToken() ? "Token rejected (HTTP 401). Please re-enter HIVE_STATUS_TOKEN." : "");
      return false;
    }
    if (!resp.ok) {
      throw new Error("HTTP " + resp.status);
    }
    const snap = await resp.json();
    hideAuthModal();
    renderSnapshot(snap);
    return true;
  }

  function stopStream() {
    if (reconnectTimer) {
      clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
    if (streamAbort) {
      streamAbort.abort();
      streamAbort = null;
    }
  }

  function scheduleReconnect() {
    if (!getToken() && !insecureDevMode) return;
    const delayMs = Math.min(15000, 1000 * Math.pow(2, reconnectAttempts));
    reconnectAttempts += 1;
    setSseState("reconnecting", "RECONNECTING");
    reconnectTimer = setTimeout(() => {
      void startStream();
    }, delayMs);
  }

  async function startStream() {
    stopStream();
    if (!getToken() && !insecureDevMode) {
      setSseState("locked", "LOCKED");
      showAuthModal("");
      return;
    }

    streamAbort = new AbortController();
    setSseState("reconnecting", "CONNECTING");

    try {
      const resp = await fetch("/v1/hive/stream", {
        method: "GET",
        headers: Object.assign({ Accept: "text/event-stream" }, authHeaders()),
        cache: "no-store",
        signal: streamAbort.signal,
      });

      if (resp.status === 401) {
        setSseState("locked", "LOCKED");
        showAuthModal("Session unauthorized (HTTP 401). Enter HIVE_STATUS_TOKEN.");
        return;
      }
      if (!resp.ok || !resp.body) {
        throw new Error("SSE HTTP " + resp.status);
      }

      reconnectAttempts = 0;
      setSseState("live", "LIVE");
      hideAuthModal();

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const chunk = await reader.read();
        if (chunk.done) break;
        buffer += decoder.decode(chunk.value, { stream: true });
        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          let eventName = "message";
          const dataLines = [];
          for (const line of frame.split("\n")) {
            if (line.startsWith("event:")) eventName = line.slice(6).trim();
            else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
          }
          if (!dataLines.length) continue;
          try {
            const parsed = JSON.parse(dataLines.join("\n"));
            lastHeartbeatAt = Date.now();
            updateHeartbeatAge();
            if (eventName === "snapshot" || eventName === "delta") {
              renderSnapshot(parsed);
            }
          } catch (_) {
            // ignore malformed SSE frame
          }
        }
      }

      scheduleReconnect();
    } catch (err) {
      if (err && err.name === "AbortError") return;
      scheduleReconnect();
    }
  }

  function fmtAgeShort(ageS) {
    if (ageS === null || ageS === undefined || !Number.isFinite(Number(ageS))) return "";
    const sec = Math.max(0, Math.floor(Number(ageS)));
    if (sec < 60) return sec + "s";
    if (sec < 3600) return Math.floor(sec / 60) + "m";
    return Math.floor(sec / 3600) + "h";
  }

  function sloPresentation(slo) {
    const st = String(slo?.status || "unconfigured");
    const summary = slo?.summary || null;
    const counts = summary ? `${summary.passed ?? 0}/${summary.total ?? 0}` : "";
    if (st === "ok") {
      return {
        pillState: "live",
        pillLabel: counts ? `SLO ${counts}` : "SLO OK",
        badgeClass: "badge badge-ok mono",
        badgeText: `/api/slo · ok${counts ? " (" + counts + ")" : ""}`,
      };
    }
    if (st === "stale") {
      return {
        pillState: "reconnecting",
        pillLabel: counts ? `SLO STALE ${counts}` : "SLO STALE",
        badgeClass: "badge badge-warn mono",
        badgeText: "/api/slo · stale (>30m)",
      };
    }
    if (st === "degraded") {
      return {
        pillState: "locked",
        pillLabel: counts ? `SLO ${counts}` : "SLO DEGRADED",
        badgeClass: "badge badge-coral mono",
        badgeText: `/api/slo · degraded${counts ? " (" + counts + ")" : ""}`,
      };
    }
    if (st === "error") {
      return {
        pillState: "locked",
        pillLabel: "SLO ERROR",
        badgeClass: "badge badge-coral mono",
        badgeText: "/api/slo · error",
      };
    }
    return {
      pillState: "neutral",
      pillLabel: "SLO UNCONFIGURED",
      badgeClass: "badge badge-neutral mono",
      badgeText: "/api/slo · unconfigured",
    };
  }

  function renderSloSummary(slo) {
    const pres = sloPresentation(slo);
    const pill = $("slo-pill");
    const pillLabel = $("slo-label");
    const pillAge = $("slo-age");
    if (pill && pillLabel) {
      pill.className = "pill pill-" + pres.pillState;
      pillLabel.textContent = pres.pillLabel;
    }
    const ageLabel = fmtAgeShort(slo?.age_s);
    if (pillAge) pillAge.textContent = ageLabel;

    const badge = $("slo-strip-badge");
    if (badge) {
      badge.className = pres.badgeClass;
      badge.textContent = pres.badgeText;
    }

    const summaryEl = $("slo-strip-summary");
    if (summaryEl) {
      const st = String(slo?.status || "unconfigured");
      if (st === "unconfigured") {
        summaryEl.textContent = "No fleet_slo_latest.json receipt yet (timer inactive).";
      } else if (st === "error") {
        summaryEl.textContent = String(slo?.error || "Unable to parse SLO receipt.");
      } else {
        const s = slo?.summary || {};
        const ageText = ageLabel ? `age ${ageLabel}` : "age —";
        const tsText = slo?.generated_at_utc ? ` · ${slo.generated_at_utc}` : "";
        summaryEl.textContent = `${s.passed ?? 0}/${s.total ?? 0} passed · ${ageText}${tsText}`;
      }
    }

    const chips = $("slo-checks-chips");
    if (!chips) return;
    clearNode(chips);
    const checks = Array.isArray(slo?.checks) ? slo.checks : [];
    for (const c of checks) {
      const label = String(c?.model || c?.name || c?.service || "check");
      let metric = c?.status_code ? `HTTP ${c.status_code}` : "—";
      if (c?.infer_dur_ms !== null && c?.infer_dur_ms !== undefined && Number.isFinite(Number(c.infer_dur_ms))) {
        metric = Number(c.infer_dur_ms).toFixed(2) + "ms";
      } else if (c?.wall_ms !== null && c?.wall_ms !== undefined && Number.isFinite(Number(c.wall_ms))) {
        metric = Math.round(Number(c.wall_ms)) + "ms";
      }
      const cls = c?.passed ? "badge badge-ok mono" : "badge badge-coral mono";
      chips.appendChild(el("span", cls, `${label}: ${metric}`));
    }
  }

  async function fetchSloOnce() {
    const resp = await fetch("/api/slo", {
      headers: authHeaders(),
      cache: "no-store",
    });
    if (resp.status === 401) return false;
    if (!resp.ok) {
      renderSloSummary({ status: "error", error: "HTTP " + resp.status, checks: [] });
      return false;
    }
    const payload = await resp.json();
    renderSloSummary(payload);
    return true;
  }

  function startSlowPollers() {
    void fetchFinOpsOnce().catch(() => {});
    void fetchSloOnce().catch(() => {});
    if (!finopsPollTimer) {
      finopsPollTimer = setInterval(() => {
        void fetchFinOpsOnce().catch(() => {});
        void fetchSloOnce().catch(() => {});
      }, 60000);
    }
  }

  async function bootstrap() {
    $("btn-refresh")?.addEventListener("click", () => {
      void fetchSnapshotOnce().catch(() => {});
      void fetchFinOpsOnce().catch(() => {});
      void fetchSloOnce().catch(() => {});
    });

    $("btn-lock")?.addEventListener("click", () => {
      stopStream();
      if (finopsPollTimer) {
        clearInterval(finopsPollTimer);
        finopsPollTimer = null;
      }
      setToken("");
      insecureDevMode = false;
      lastHeartbeatAt = null;
      updateHeartbeatAge();
      setSseState("locked", "LOCKED");
      renderSloSummary({ status: "unconfigured", checks: [] });
      showAuthModal("");
    });

    $("auth-form")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const input = $("auth-token-input");
      const tok = (input?.value || "").trim();
      if (!tok) return;
      setToken(tok);
      if (input) input.value = "";
      try {
        const ok = await fetchSnapshotOnce();
        if (ok) {
          startSlowPollers();
          void startStream();
        }
      } catch (err) {
        showAuthModal("Connection failed: " + (err instanceof Error ? err.message : String(err)));
      }
    });

    setInterval(updateHeartbeatAge, 1000);

    try {
      const ok = await fetchSnapshotOnce();
      if (ok) {
        if (!getToken()) insecureDevMode = true;
        startSlowPollers();
        void startStream();
      }
    } catch (_) {
      showAuthModal("Unable to reach /v1/hive/status.");
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => void bootstrap());
  } else {
    void bootstrap();
  }
})();
