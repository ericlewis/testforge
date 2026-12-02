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
    renderEndpoints(snap);
    renderBenchmarks(snap);
    renderVast(snap);
    renderSparks(snap);
    renderOpsFeed(snap);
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

  async function bootstrap() {
    $("btn-refresh")?.addEventListener("click", () => {
      void fetchSnapshotOnce().catch(() => {});
    });

    $("btn-lock")?.addEventListener("click", () => {
      stopStream();
      setToken("");
      insecureDevMode = false;
      lastHeartbeatAt = null;
      updateHeartbeatAge();
      setSseState("locked", "LOCKED");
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
        if (ok) void startStream();
      } catch (err) {
        showAuthModal("Connection failed: " + (err instanceof Error ? err.message : String(err)));
      }
    });

    setInterval(updateHeartbeatAge, 1000);

    try {
      const ok = await fetchSnapshotOnce();
      if (ok) {
        if (!getToken()) insecureDevMode = true;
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
