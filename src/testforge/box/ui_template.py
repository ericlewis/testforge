"""6-View Herb Workbench: Live Fleet Chronograph, Company HQ, Lab, Cases, Releases & Swarm HQ War Room."""

WORKBENCH_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<meta name="theme-color" content="#0b0f0d" />
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 40 40' fill='none'%3E%3Crect width='40' height='40' rx='10' fill='%231a5c48'/%3E%3Cpath d='M12 10v20M12 20.5c0-3.6 2.6-6 6-6s5.8 2.4 5.8 6V30' stroke='%23fcfbf7' stroke-width='3.8' stroke-linecap='round' stroke-linejoin='round'/%3E%3Ccircle cx='30' cy='29' r='2.8' fill='%23cbeb86'/%3E%3C/svg%3E" />
<title>Herb / TestForge — TypeSafe-in-a-Box Decision Lab · Swarm HQ</title>
<style>
  :root {
    --bg: #0b0f0d;
    --surface: rgba(18, 25, 22, 0.84);
    --surface-solid: #121916;
    --well: #0e1411;
    --border: rgba(214, 234, 222, 0.11);
    --border-strong: rgba(214, 234, 222, 0.22);
    --fg: #eef4f0;
    --muted: rgba(214, 230, 220, 0.68);
    --dim: rgba(196, 218, 204, 0.44);
    --emerald: #3cd08c;
    --forest: #1a5c48;
    --lime: #cbeb86;
    --coral: #f26a41;
    --cyan: #3cd08c;
    --sky: #5ac8fa;
    --violet: #bf5af2;
    --ok: #3cd08c;
    --warn: #ffb020;
    --bad: #ff5c52;
    --rounded: ui-rounded, "SF Pro Rounded", -apple-system, BlinkMacSystemFont, "Helvetica Neue", sans-serif;
    --sans: Inter, -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", sans-serif;
    --mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    width: 100%; min-height: 100%;
    background:
      radial-gradient(760px 460px at 50% 18%, rgba(60, 208, 140, 0.06), transparent 72%),
      radial-gradient(520px 380px at 88% 4%, rgba(242, 106, 65, 0.045), transparent 68%),
      var(--bg);
    color: var(--fg);
    font-family: var(--sans);
    -webkit-font-smoothing: antialiased;
  }
  .mono { font-family: var(--rounded); font-variant-numeric: tabular-nums; }
  .code { font-family: var(--mono); font-variant-numeric: tabular-nums; }

  /* ---- Top Navigation Bar ---- */
  .topbar {
    position: sticky; top: 0; z-index: 30;
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
    padding: 10px 20px;
    background: rgba(11, 15, 13, 0.88);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border-bottom: 1px solid var(--border);
  }
  .topbar-left, .topbar-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .logo {
    width: 28px; height: 28px; border-radius: 8px;
    background: radial-gradient(circle at 25% 20%, #28765d, #1a5c48);
    border: 1px solid rgba(203, 235, 134, 0.3);
    box-shadow: 0 2px 10px rgba(26, 92, 72, 0.35);
    display: grid; place-items: center;
    font-weight: 700; font-size: 15px; color: #fcfbf7;
    font-family: Georgia, serif; letter-spacing: -0.04em;
  }
  .logo span { color: var(--lime); }
  .brand { font-weight: 600; letter-spacing: -0.02em; color: var(--fg); font-size: 14px; }

  .tabs {
    display: inline-flex; align-items: center; gap: 3px; flex-wrap: wrap;
    padding: 3px; border-radius: 999px;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid var(--border);
  }
  .tab-btn {
    display: inline-flex; align-items: center; gap: 6px;
    border: 1px solid transparent; background: transparent; color: var(--muted);
    font: 500 12px var(--sans); padding: 5px 11px; border-radius: 999px;
    cursor: pointer; transition: background 0.15s, color 0.15s, border-color 0.15s;
  }
  .tab-btn:hover { color: var(--fg); background: rgba(255, 255, 255, 0.05); }
  .tab-btn.active {
    background: rgba(26, 92, 72, 0.42);
    color: var(--fg);
    border-color: rgba(60, 208, 140, 0.42);
  }
  .tab-pill {
    padding: 1px 6px; border-radius: 999px; font: 600 10px/1.3 var(--mono);
    background: rgba(203, 235, 134, 0.16); color: var(--lime);
  }

  .ext-link {
    font-size: 11.5px; color: var(--muted); text-decoration: none;
    padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border);
    transition: color 0.15s, border-color 0.15s, background 0.15s;
  }
  .ext-link:hover { color: var(--fg); border-color: rgba(60, 208, 140, 0.42); background: rgba(60, 208, 140, 0.08); }

  .status-pill {
    display: inline-flex; align-items: center; gap: 7px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 5px 11px;
    font-size: 11.5px;
    color: var(--muted);
  }

  .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--ok); display: inline-block; flex-shrink: 0; }
  .dot.alert { background: var(--bad); animation: pulse-bad 1.4s infinite; }
  .dot.eval { background: var(--sky); }
  .dot.karpo { background: var(--violet); }
  .dot.train { background: var(--ok); }
  .dot.published { background: var(--ok); }
  .dot.nogo { background: var(--warn); }
  .dot.standby { background: rgba(235, 235, 245, 0.35); }
  @keyframes pulse-bad {
    0% { box-shadow: 0 0 0 0 rgba(255, 69, 58, 0.7); }
    70% { box-shadow: 0 0 0 7px rgba(255, 69, 58, 0); }
    100% { box-shadow: 0 0 0 0 rgba(255, 69, 58, 0); }
  }

  /* ---- Toast / Error Banner ---- */
  .toast {
    position: fixed; bottom: 16px; right: 20px; z-index: 40;
    max-width: 440px; padding: 10px 14px; border-radius: 12px;
    background: rgba(28, 28, 30, 0.94); border: 1px solid var(--border);
    font-size: 12.5px; color: #ffffff; box-shadow: 0 10px 28px rgba(0, 0, 0, 0.5);
  }
  .toast.error { border-color: rgba(255, 69, 58, 0.6); color: #ffb3ae; }
  .toast.ok { border-color: rgba(48, 209, 88, 0.5); color: #b7f5c6; }

  /* ---- View Containers ---- */
  .view { display: none; }
  .view.active { display: block; }

  /* ---- View 5: Centered Fleet Dial Stage ---- */
  .stage {
    width: 100%; min-height: calc(100vh - 58px);
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    gap: 10px;
    padding: 18px 20px 24px;
  }
  .dial-wrap { width: min(440px, 82vw, 50vh); aspect-ratio: 488 / 412; }
  .subdial-val { fill: #ffffff; font-size: 14.5px; font-weight: 600; font-family: var(--rounded); font-variant-numeric: tabular-nums; }
  .subdial-val.alert { fill: var(--bad); }
  .subdial-lbl { fill: rgba(235, 235, 245, 0.48); font-size: 7.5px; font-weight: 600; font-family: var(--sans); letter-spacing: 0.07em; }
  .seg-idle { animation: pulse-bar 1.5s infinite; }
  @keyframes pulse-bar { 0%, 100% { opacity: 1; } 50% { opacity: 0.45; } }
  .cluster-strip { display: flex; flex-wrap: wrap; justify-content: center; gap: 7px; max-width: 980px; width: 100%; }
  .cluster-pill {
    display: flex; align-items: center; gap: 7px;
    padding: 5px 10px; border-radius: 11px;
    background: rgba(28, 28, 30, 0.56);
    border: 1px solid var(--border);
    font-size: 11.2px; color: var(--muted);
  }
  .cluster-pill strong { color: #ffffff; font-weight: 600; }
  .cluster-pill .cp-phase { color: var(--sky); font-weight: 600; }
  .suite-pill { background: rgba(20, 20, 24, 0.72); border-color: rgba(255, 255, 255, 0.10); }
  .suite-pill .sp-det { color: rgba(235, 235, 245, 0.46); font-size: 10.5px; }
  .update-blurb {
    max-width: 680px; padding: 11px 18px; border-radius: 16px;
    background: rgba(28, 28, 30, 0.66); border: 1px solid var(--border);
    text-align: center; font-size: 12.5px; line-height: 1.48; color: var(--muted);
  }
  .update-blurb strong { color: #ffffff; font-weight: 600; }
  .blurb-alert { color: #FF453A; font-weight: 600; }

  /* ---- Interactive Views 1–6 Grid & Panels ---- */
  .panel-wrap { max-width: 1320px; margin: 0 auto; padding: 20px; display: grid; gap: 16px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
  .grid-4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
  @media (max-width: 1020px) { .grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 860px) { .grid-2, .grid-4 { grid-template-columns: 1fr; } }

  .card {
    background: var(--surface-solid); border: 1px solid var(--border);
    border-radius: 14px; padding: 16px; display: flex; flex-direction: column; gap: 10px;
    box-shadow: 0 4px 24px rgba(0, 0, 0, 0.22);
    transition: border-color 0.16s ease;
  }
  .card:hover { border-color: var(--border-strong); }
  .card h2 { margin: 0; font-size: 14px; font-weight: 600; color: var(--fg); display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .card p.sub { margin: 0; font-size: 12px; color: var(--muted); line-height: 1.5; }
  .kpi-val { font-size: 23px; font-weight: 600; font-family: var(--rounded); color: var(--fg); font-variant-numeric: tabular-nums; }
  .kpi-lbl { font-size: 10.5px; color: var(--dim); text-transform: uppercase; letter-spacing: 0.06em; }

  .row-actions { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .btn {
    border: 1px solid var(--border); background: rgba(255, 255, 255, 0.05);
    color: var(--fg); font: 500 12px var(--sans); padding: 6px 12px; border-radius: 8px;
    cursor: pointer; transition: background 0.15s, border-color 0.15s, transform 0.12s;
  }
  .btn:hover { background: rgba(255, 255, 255, 0.10); border-color: var(--border-strong); }
  .btn:active { transform: translateY(1px); }
  .btn.primary { background: var(--forest); border-color: rgba(60, 208, 140, 0.45); color: #fcfbf7; font-weight: 600; }
  .btn.primary:hover { background: #21735a; }
  .btn.coral { background: var(--coral); border-color: var(--coral); color: #fcfbf7; font-weight: 600; }
  .btn.coral:hover { filter: brightness(1.08); }
  .btn.warn { border-color: rgba(255, 176, 32, 0.5); color: #ffd180; }
  .btn.danger { border-color: rgba(255, 92, 82, 0.5); color: #ff9c96; }
  .btn.sm { padding: 4px 8px; font-size: 11px; border-radius: 6px; }
  .btn.is-active { background: rgba(60, 208, 140, 0.18); border-color: rgba(60, 208, 140, 0.45); color: var(--emerald); }

  label.field { display: flex; flex-direction: column; gap: 4px; font-size: 11px; color: var(--muted); }
  input[type="text"], select, textarea {
    width: 100%; background: var(--well); color: var(--fg);
    border: 1px solid var(--border); border-radius: 8px; padding: 7px 9px;
    font: 12px var(--mono); transition: border-color 0.15s;
  }
  input[type="text"]:focus, select:focus, textarea:focus { outline: none; border-color: rgba(60, 208, 140, 0.55); }
  textarea { min-height: 96px; resize: vertical; }

  table.tbl { width: 100%; border-collapse: collapse; font-size: 12px; }
  table.tbl th, table.tbl td { text-align: left; padding: 8px 9px; border-bottom: 1px solid var(--border); vertical-align: top; }
  table.tbl tbody tr:hover { background: rgba(255, 255, 255, 0.025); }
  table.tbl th { color: var(--dim); font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.05em; }
  .badge {
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 10.5px; font-weight: 600;
    background: rgba(255, 255, 255, 0.08); color: var(--muted);
  }
  .badge.ok { background: rgba(60, 208, 140, 0.16); color: #7ef0b5; }
  .badge.warn { background: rgba(255, 176, 32, 0.18); color: #ffd180; }
  .badge.bad { background: rgba(255, 92, 82, 0.18); color: #ff9c96; }
  .badge.sky { background: rgba(90, 200, 250, 0.16); color: #8ad8fc; }
  .badge.lime { background: rgba(203, 235, 134, 0.16); color: var(--lime); }
  pre.out {
    margin: 0; padding: 11px 12px; border-radius: 10px; background: var(--well);
    border: 1px solid var(--border); font: 11px/1.55 var(--mono);
    color: rgba(226, 238, 231, 0.88); max-height: 320px; overflow: auto; white-space: pre-wrap;
  }

  /* ---- View 6: Live Swarm HQ War Room ---- */
  .swarm-roster-strip {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(195px, 1fr)); gap: 10px;
  }
  .vp-card {
    background: var(--surface-solid); border: 1px solid var(--border); border-radius: 12px;
    padding: 11px 12px; display: flex; flex-direction: column; gap: 6px;
    cursor: pointer; transition: border-color 0.15s, transform 0.15s, background 0.15s;
    text-align: left; color: inherit; font: inherit;
  }
  .vp-card:hover { border-color: rgba(60, 208, 140, 0.42); transform: translateY(-1px); }
  .vp-card.is-selected { border-color: var(--emerald); background: rgba(26, 92, 72, 0.24); }
  .vp-head { display: flex; align-items: center; gap: 8px; }
  .vp-avatar {
    width: 28px; height: 28px; border-radius: 8px; flex-shrink: 0;
    display: grid; place-items: center; font: 700 11px/1 var(--mono); color: #09140f;
    background: var(--emerald);
  }
  .vp-avatar.acc-coral { background: var(--coral); color: #fcfbf7; }
  .vp-avatar.acc-amber { background: var(--warn); color: #1a1200; }
  .vp-avatar.acc-sky { background: var(--sky); color: #081822; }
  .vp-avatar.acc-violet { background: var(--violet); color: #fcfbf7; }
  .vp-meta { min-width: 0; flex: 1; }
  .vp-name { display: flex; align-items: center; gap: 5px; font-size: 12px; font-weight: 600; color: var(--fg); }
  .vp-role { font-size: 10.5px; color: var(--dim); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .vp-focus { font-size: 11px; color: var(--muted); line-height: 1.38; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; min-height: 30px; }
  .vp-foot { display: flex; align-items: center; justify-content: space-between; gap: 6px; font: 10px/1 var(--mono); color: var(--dim); flex-wrap: wrap; }
  .vp-nodes { display: flex; gap: 4px; flex-wrap: wrap; }
  .vp-node-chip { padding: 2px 5px; border-radius: 4px; background: rgba(203, 235, 134, 0.14); color: var(--lime); font: 600 9.5px/1 var(--mono); }

  .swarm-columns { display: grid; grid-template-columns: minmax(0, 1.45fr) minmax(320px, 0.95fr); gap: 16px; align-items: start; }
  @media (max-width: 980px) { .swarm-columns { grid-template-columns: 1fr; } }

  .swarm-feed { display: flex; flex-direction: column; gap: 8px; max-height: 620px; overflow: auto; padding-right: 4px; }
  .swarm-msg {
    padding: 11px 13px; border-radius: 10px; background: var(--well);
    border: 1px solid var(--border); border-left: 3px solid var(--border-strong);
    display: flex; flex-direction: column; gap: 5px;
  }
  .swarm-msg.sev-done { border-left-color: var(--emerald); }
  .swarm-msg.sev-alert, .swarm-msg.sev-critical { border-left-color: var(--bad); background: rgba(255, 92, 82, 0.05); }
  .swarm-msg.sev-handoff { border-left-color: var(--sky); }
  .swarm-msg-head { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; font-size: 11px; color: var(--dim); }
  .swarm-msg-head strong { color: var(--fg); font-size: 12px; }
  .swarm-msg-body { font-size: 12px; line-height: 1.5; color: rgba(232, 242, 236, 0.9); white-space: pre-wrap; word-break: break-word; }

  .inbox-list { display: flex; flex-direction: column; gap: 8px; max-height: 260px; overflow: auto; }
  .inbox-item {
    padding: 9px 11px; border-radius: 9px; background: var(--well); border: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 5px; font-size: 12px;
  }
  .inbox-item-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; font-size: 11px; color: var(--dim); }
  .webhook-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  @media (max-width: 560px) { .webhook-grid { grid-template-columns: 1fr; } }
  .webhook-pill {
    padding: 9px 10px; border-radius: 9px; background: var(--well); border: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 4px; font-size: 11px;
  }
  .webhook-pill-top { display: flex; align-items: center; justify-content: space-between; font-weight: 600; color: var(--fg); text-transform: capitalize; }
  .webhook-target { font: 10px/1.3 var(--mono); color: var(--dim); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

  .kbd-bar {
    text-align: center; padding: 6px 16px 16px; font-size: 10.5px; color: var(--dim);
  }
  .kbd-bar kbd {
    display: inline-block; padding: 1px 5px; margin: 0 2px; border-radius: 4px;
    border: 1px solid var(--border-strong); background: rgba(255, 255, 255, 0.04);
    font: 10px var(--mono); color: var(--muted);
  }

  /* ---- Live /v1/systemone Visual Readout Cards (View 2 Lab) ---- */
  .live-herb-card {
    border-color: rgba(60, 208, 140, 0.28);
    background: linear-gradient(155deg, rgba(26, 92, 72, 0.16), var(--surface-solid) 48%);
  }
  .live-outcome-bar {
    display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
    padding: 11px 14px; border-radius: 10px;
    background: rgba(26, 92, 72, 0.26); border: 1px solid rgba(60, 208, 140, 0.36);
  }
  .live-outcome-bar strong { font-size: 14px; color: var(--fg); letter-spacing: -0.01em; }
  .live-judgments-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 10px; }
  .live-j-card {
    padding: 11px 12px; border-radius: 10px; background: var(--well); border: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 7px;
  }
  .live-j-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; font-size: 11.5px; }
  .live-j-head strong { color: var(--fg); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .prob-row { display: grid; grid-template-columns: minmax(64px, 0.9fr) minmax(56px, 1.3fr) 38px; align-items: center; gap: 7px; font-size: 11px; color: var(--muted); }
  .prob-row.is-top { color: var(--fg); font-weight: 600; }
  .prob-track { display: block; height: 5px; border-radius: 999px; background: rgba(255, 255, 255, 0.08); overflow: hidden; }
  .prob-fill { display: block; height: 100%; border-radius: 999px; background: var(--emerald); transition: width 0.28s ease; }
  .prob-row:not(.is-top) .prob-fill { background: rgba(142, 163, 152, 0.45); }
  .prob-val { text-align: right; font: 10.5px/1 var(--mono); font-variant-numeric: tabular-nums; }
  .preset-bar { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }

  /* ---- Stacked Horizontal Server-Timing Telemetry Bar ---- */
  .timing-bar-card {
    margin-top: 10px; padding: 11px 13px; border-radius: 10px;
    background: var(--well); border: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 8px;
  }
  .timing-bar-head {
    display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
    font-size: 11px; color: var(--muted);
  }
  .timing-bar-track {
    display: flex; width: 100%; height: 11px; border-radius: 999px; overflow: hidden;
    background: rgba(255, 255, 255, 0.06); gap: 1px;
  }
  .timing-seg { height: 100%; min-width: 3px; transition: width 0.3s ease; }
  .timing-seg.t-parse { background: var(--coral); }
  .timing-seg.t-media_pre { background: var(--sky); }
  .timing-seg.t-media_enc { background: var(--violet); }
  .timing-seg.t-infer { background: var(--emerald); }
  .timing-seg.t-other { background: var(--warn); }
  .timing-seg.t-net { background: rgba(196, 218, 204, 0.24); }
  .timing-legend {
    display: flex; flex-wrap: wrap; gap: 8px 14px; font: 10.5px/1.3 var(--mono);
    color: var(--muted); font-variant-numeric: tabular-nums;
  }
  .timing-legend-item { display: inline-flex; align-items: center; gap: 5px; }
  .timing-swatch { width: 8px; height: 8px; border-radius: 2px; display: inline-block; flex-shrink: 0; }
  .timing-swatch.t-parse { background: var(--coral); }
  .timing-swatch.t-media_pre { background: var(--sky); }
  .timing-swatch.t-media_enc { background: var(--violet); }
  .timing-swatch.t-infer { background: var(--emerald); }
  .timing-swatch.t-other { background: var(--warn); }
  .timing-swatch.t-net { background: rgba(196, 218, 204, 0.36); }

  /* ---- 5th Primitive SPAN Preview & Token Rail (View 2) ---- */
  .span-prose-box {
    padding: 14px 16px; border-radius: 10px; background: var(--well);
    border: 1px solid var(--border); font-size: 13.5px; line-height: 2.05;
    color: var(--fg); white-space: pre-wrap; word-break: break-word;
  }
  .herb-span {
    display: inline; padding: 2px 5px 3px; border-radius: 5px;
    transition: box-shadow 0.14s ease, filter 0.14s ease; cursor: pointer;
  }
  .herb-span.is-hot { box-shadow: 0 0 0 2px var(--lime); }
  .herb-span-chip {
    display: inline-block; margin-left: 5px; padding: 0 5px; border-radius: 4px;
    font: 600 9.5px/1.45 var(--mono); letter-spacing: 0.04em; vertical-align: 1px;
    font-variant-numeric: tabular-nums;
  }
  .herb-span-ner { background: rgba(110, 180, 255, 0.16); border-bottom: 2px solid #5ac8fa; }
  .herb-span-ner .herb-span-chip { color: #7ec0ff; background: rgba(90, 200, 250, 0.14); }
  .herb-span-pii { background: rgba(242, 106, 65, 0.18); border-bottom: 2px dashed #f26a41; }
  .herb-span-pii .herb-span-chip { color: #ff8c66; background: rgba(242, 106, 65, 0.16); }
  .herb-span-pii.is-redacted .herb-span-text { filter: blur(4.5px); user-select: none; }
  .herb-span-evidence { background: rgba(60, 208, 140, 0.16); border-bottom: 2px solid #3cd08c; }
  .herb-span-evidence .herb-span-chip { color: #4ce0a0; background: rgba(60, 208, 140, 0.15); }
  .herb-span-hallucination {
    background: rgba(255, 92, 82, 0.18);
    text-decoration: underline wavy #ff5c52; text-underline-offset: 4px;
  }
  .herb-span-hallucination .herb-span-chip { color: #ff7b84; background: rgba(255, 92, 82, 0.16); text-decoration: none; }
  .span-rail { display: flex; flex-wrap: wrap; gap: 7px; }
  .span-rail-chip {
    display: inline-flex; align-items: center; gap: 6px; padding: 5px 9px;
    border-radius: 8px; background: var(--well); border: 1px solid var(--border);
    font: 11px/1.2 var(--mono); color: var(--muted); cursor: pointer;
    transition: border-color 0.14s, transform 0.14s;
  }
  .span-rail-chip:hover, .span-rail-chip.is-hot { border-color: var(--lime); color: var(--fg); transform: translateY(-1px); }

  /* ---- External Benchmarks & Wave 1 Latency Scorecard (View 3) ---- */
  .scorecard-kpis {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 10px;
  }
  .scorecard-hero {
    padding: 13px 15px; border-radius: 12px; background: var(--well);
    border: 1px solid var(--border); display: flex; flex-direction: column; gap: 5px;
  }
  .scorecard-hero.is-emerald {
    border-color: rgba(60, 208, 140, 0.34);
    background: linear-gradient(160deg, rgba(60, 208, 140, 0.08), rgba(11, 15, 13, 0.92));
  }
  .scorecard-hero-val {
    font: 700 24px/1.1 var(--mono); color: var(--fg); letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
  }
  .scorecard-hero-val .accent { color: var(--lime); }
  .scorecard-bars { display: flex; flex-direction: column; gap: 8px; }
  .sc-bar-row {
    display: grid; grid-template-columns: 155px 1fr 78px; align-items: center; gap: 10px;
    font-size: 11.5px; color: var(--muted);
  }
  .sc-bar-track {
    height: 9px; border-radius: 999px; background: rgba(255, 255, 255, 0.07);
    overflow: hidden;
  }
  .sc-bar-fill {
    display: block; height: 100%; border-radius: 999px;
    transition: width 0.3s cubic-bezier(0.22, 1, 0.36, 1);
  }
  .sc-bar-fill.is-herb { background: linear-gradient(90deg, var(--emerald), var(--lime)); }
  .sc-bar-fill.is-comp { background: rgba(164, 184, 174, 0.35); }
  .sc-bar-fill.is-before { background: rgba(242, 106, 65, 0.72); }
  .sc-bar-val {
    text-align: right; font: 600 11.5px/1 var(--mono); color: var(--fg);
    font-variant-numeric: tabular-nums;
  }
  @media (max-width: 720px) {
    .sc-bar-row { grid-template-columns: 120px 1fr 64px; }
  }
</style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-left">
      <div class="logo" aria-hidden="true">h<span>.</span></div>
      <span class="brand">Herb Workbench</span>
      <nav class="tabs" role="tablist" aria-label="Workbench views">
        <button type="button" class="tab-btn active" data-view="fleet" role="tab" aria-selected="true" title="Shortcut: 1">Fleet Dial</button>
        <button type="button" class="tab-btn" data-view="swarm" role="tab" aria-selected="false" title="Shortcut: 2">Swarm HQ <span id="tab-swarm-pill" class="tab-pill">LIVE</span></button>
        <button type="button" class="tab-btn" data-view="hq" role="tab" aria-selected="false" title="Shortcut: 3">Company HQ</button>
        <button type="button" class="tab-btn" data-view="lab" role="tab" aria-selected="false" title="Shortcut: 4">Auto-Onboard &amp; Lab</button>
        <button type="button" class="tab-btn" data-view="cases" role="tab" aria-selected="false" title="Shortcut: 5">Case Factory</button>
        <button type="button" class="tab-btn" data-view="releases" role="tab" aria-selected="false" title="Shortcut: 6">Releases &amp; Shadow</button>
      </nav>
    </div>
    <div class="topbar-right">
      <a class="ext-link" href="https://herb.ericlewis.ai/language/omni-studio" target="_blank" rel="noopener noreferrer">Omni Studio ↗</a>
      <a class="ext-link" href="https://herb.ericlewis.ai/" target="_blank" rel="noopener noreferrer">Herb Playground ↗</a>
      <a class="ext-link" href="https://drive.ericlewis.ai/" target="_blank" rel="noopener noreferrer">Herb Drives ↗</a>
      <div class="status-pill">
        <span id="hdr-dot" class="dot"></span>
        <span class="loop-mark">Fleet</span>
        <span id="hdr-gpu-ratio" class="mono">--/--</span>
        <span id="hdr-clock" class="mono"></span>
      </div>
    </div>
  </header>

  <!-- VIEW 5: FLEET DIAL & DI 0.3 CHRONOGRAPH -->
  <section id="view-fleet" class="view active">
    <main class="stage">
      <div class="dial-wrap">
        <svg id="flywheel-svg" viewBox="-24 14 488 412" style="width:100%;height:100%;display:block;overflow:visible;">
          <defs>
            <filter id="softGlow" x="-40%" y="-40%" width="180%" height="180%">
              <feGaussianBlur stdDeviation="1.8" result="b"/>
              <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
            </filter>
            <linearGradient id="gradBlue" gradientUnits="userSpaceOnUse" x1="34" y1="34" x2="406" y2="406">
              <stop offset="0%" stop-color="#0A84FF"/>
              <stop offset="100%" stop-color="#5AC8FA"/>
            </linearGradient>
            <linearGradient id="gradGreen" gradientUnits="userSpaceOnUse" x1="220" y1="54" x2="220" y2="386">
              <stop offset="0%" stop-color="#30D158"/>
              <stop offset="100%" stop-color="#8CE964"/>
            </linearGradient>
            <linearGradient id="gradPurple" gradientUnits="userSpaceOnUse" x1="220" y1="72" x2="368" y2="368">
              <stop offset="0%" stop-color="#BF5AF2"/>
              <stop offset="100%" stop-color="#5E5CE6"/>
            </linearGradient>
          </defs>
          <path id="gauge-track" fill="none" stroke="rgba(10, 132, 255, 0.16)" stroke-width="10" stroke-linecap="round" />
          <path id="gauge-arc" fill="none" stroke="url(#gradBlue)" stroke-width="10" stroke-linecap="round" filter="url(#softGlow)" />
          <circle id="gauge-cap" cx="220" cy="220" r="4.5" fill="#ffffff" />
          <line id="amber-tick" stroke="#FF9F0A" stroke-width="2.5" stroke-linecap="round" />
          <text id="amber-lbl" fill="#FF9F0A" font-size="11.5" font-weight="600" font-family="ui-rounded, 'SF Pro Rounded', -apple-system, sans-serif">42.75</text>
          <circle cx="220" cy="220" r="166" fill="none" stroke="rgba(48, 209, 88, 0.14)" stroke-width="6.5" />
          <g id="chrono-ticks"></g>
          <path id="rtx-ring-arc" fill="none" stroke="url(#gradGreen)" stroke-width="6.5" stroke-linecap="round" />
          <circle id="rtx-ring-tip" cx="220" cy="54" r="3.2" fill="#ffffff" />
          <circle cx="220" cy="220" r="148" fill="none" stroke="rgba(191, 90, 242, 0.14)" stroke-width="4.5" />
          <path id="spark-ring-arc" fill="none" stroke="url(#gradPurple)" stroke-width="4.5" stroke-linecap="round" />
          <circle id="spark-ring-tip" cx="220" cy="72" r="2.4" fill="#ffffff" />
          <circle cx="220" cy="220" r="138" fill="rgba(255,255,255,0.014)" stroke="rgba(255,255,255,0.055)" stroke-width="0.9" />
          <text id="dial-model-lbl" x="220" y="114" text-anchor="middle" fill="rgba(235,235,245,0.30)" font-size="8.5" font-weight="600" letter-spacing="1.8">HERB-150M</text>
          <text id="hero-score" x="220" y="166" text-anchor="middle" fill="#ffffff" font-size="52" font-weight="600" font-family="ui-rounded, 'SF Pro Rounded', -apple-system, sans-serif" letter-spacing="-1.5">--.--</text>
          <text id="hero-sub" x="220" y="188" text-anchor="middle" fill="rgba(235,235,245,0.52)" font-size="11.5" font-weight="500" font-family="-apple-system, 'SF Pro Text', sans-serif">Official DI 0.3</text>
          <text id="pulse-phase" x="220" y="210" text-anchor="middle" fill="#5AC8FA" font-size="10" font-weight="600" font-family="-apple-system, 'SF Pro Text', sans-serif" letter-spacing="0.9">CONNECTING</text>
          <text id="pulse-eta" x="220" y="335" text-anchor="middle" fill="#30D158" font-size="18.5" font-weight="600" font-family="ui-rounded, 'SF Pro Rounded', -apple-system, sans-serif">--:--</text>
          <g id="sub-rtx"></g>
          <g id="sub-spark"></g>
        </svg>
      </div>
      <div id="cluster-strip" class="cluster-strip"></div>
      <div id="suite-strip" class="cluster-strip"></div>
      <div id="update-blurb" class="update-blurb"></div>
    </main>
  </section>

  <!-- VIEW 1: COMPANY HQ & AUTOPILOT -->
  <section id="view-hq" class="view">
    <div class="panel-wrap">
      <div class="grid-4" id="hq-kpis"></div>
      <div class="grid-2">
        <div class="card">
          <h2>Autopilot Control <span id="hq-mode-badge" class="badge">--</span></h2>
          <p class="sub">Control the autonomous 6-stage loop, trigger a single step or full sealed turn, or sync the Spark worker queue.</p>
          <div class="row-actions">
            <select id="hq-mode-sel" aria-label="Autopilot mode" style="width:auto">
              <option value="manual">manual</option>
              <option value="supervised">supervised</option>
              <option value="autonomous">autonomous</option>
            </select>
            <button type="button" class="btn" id="btn-hq-mode">Set Mode</button>
            <button type="button" class="btn primary" id="btn-hq-step">Advance Step</button>
            <button type="button" class="btn primary" id="btn-hq-turn">Run Full Turn</button>
            <button type="button" class="btn" id="btn-hq-sync">Sync Worker Queue</button>
            <button type="button" class="btn warn" id="btn-hq-reset">Reset Baseline</button>
          </div>
          <pre id="hq-out" class="out">Load Company HQ to inspect autopilot state and recent events.</pre>
        </div>
        <div class="card">
          <h2>Merged Hypothesis Ledger <span id="hq-ledger-count" class="badge">0</span></h2>
          <div id="hq-ledger-table"></div>
        </div>
      </div>
      <div class="card" id="hq-scorecard-card">
        <h2>
          External Benchmarks &amp; Wave 1 Latency Scorecard
          <span class="row-actions">
            <span id="sc-source-badge" class="badge lime">Loading…</span>
            <button type="button" class="btn sm is-active" data-sc-filter="wins">Top Wins</button>
            <button type="button" class="btn sm" data-sc-filter="all">All Signals</button>
            <button type="button" class="btn sm" id="btn-sc-refresh">↻ Refresh</button>
          </span>
        </h2>
        <p class="sub">Live receipts aggregated via <code>GET /api/benchmarks/scorecard</code> (Wave 1 Rust <code>QuickAckStream</code> latency, <code>SpatialBoxHead v2.5</code> sealed cross-ref <code>box</code>, <code>router-signal-suite</code> zero-shot wins, and <code>v2.1.1</code> OOD calibration).</p>
        <div id="sc-hero-kpis" class="scorecard-kpis"></div>
        <div class="grid-2">
          <div style="display:flex;flex-direction:column;gap:12px">
            <div style="display:flex;justify-content:space-between;align-items:center">
              <strong style="font-size:12.5px">Wave 1 Live Latency (<code>herb.ericlewis.ai</code>)</strong>
              <span id="sc-lat-badge" class="badge ok">2.54× faster</span>
            </div>
            <div id="sc-latency-bars" class="scorecard-bars"></div>
            <div style="display:flex;justify-content:space-between;align-items:center;margin-top:4px">
              <strong style="font-size:12.5px">Multi-Image Cross-Ref <code>box</code> (<code>150</code> sealed pairs)</strong>
              <span id="sc-box-badge" class="badge lime">9.0× vs Vela3-Vision</span>
            </div>
            <div id="sc-box-bars" class="scorecard-bars"></div>
          </div>
          <div style="display:flex;flex-direction:column;gap:8px">
            <div style="display:flex;justify-content:space-between;align-items:center">
              <strong style="font-size:12.5px"><code>herb-150m</code> Zero-Shot vs <code>0.6B</code> / <code>Vela 2.0</code></strong>
              <span id="sc-router-badge" class="badge sky">router-signal-suite</span>
            </div>
            <div id="sc-router-table"></div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- VIEW 2: AUTO-ONBOARD & 7-PROBE INTERVENTION LAB -->
  <section id="view-lab" class="view">
    <div class="panel-wrap">
      <div class="grid-2">
        <div class="card">
          <h2>Auto-Onboard Raw Text → Workflow</h2>
          <p class="sub">Paste raw ticket/policy text to synthesize a typed workflow package, compare releases, and run the 7-probe diagnosis.</p>
          <label class="field">Title (optional)<input id="lab-onboard-title" type="text" placeholder="e.g. Refund Escalation Triage" /></label>
          <label class="field">Raw domain text<textarea id="lab-onboard-text" placeholder="Ticket RMA-88412: Original scanner SN-X10 failed bench verification; loaner SN-LN-22 passed..."></textarea></label>
          <div class="row-actions">
            <button type="button" class="btn primary" id="btn-lab-onboard">Build &amp; Register Workflow</button>
          </div>
          <pre id="lab-onboard-out" class="out">Awaiting raw text input.</pre>
        </div>
        <div class="card">
          <h2>Compare Releases &amp; 7-Probe Intervention Bench</h2>
          <div class="grid-2">
            <label class="field">Workflow<select id="lab-wf-sel"></select></label>
            <label class="field">Example<select id="lab-ex-sel"></select></label>
            <label class="field">Release A<select id="lab-rel-a"></select></label>
            <label class="field">Release B<select id="lab-rel-b"></select></label>
          </div>
          <label class="field">State JSON<textarea id="lab-state-json"></textarea></label>
          <div class="row-actions">
            <button type="button" class="btn primary" id="btn-lab-compare">Compare A vs B</button>
            <button type="button" class="btn" id="btn-lab-diagnose">Auto-Diagnose (Release B)</button>
            <select id="lab-probe-sel" aria-label="Intervention probe" style="width:auto">
              <option value="menu_rotation">menu_rotation</option>
              <option value="one_fact_edit">one_fact_edit</option>
              <option value="evidence_removal">evidence_removal</option>
              <option value="wording_swap">wording_swap</option>
              <option value="entity_grouping">entity_grouping</option>
              <option value="cross_request_independence">cross_request_independence</option>
              <option value="geometric_rotation_pooling">geometric_rotation_pooling</option>
            </select>
            <button type="button" class="btn" id="btn-lab-probe">Run Probe</button>
          </div>
          <pre id="lab-out" class="out">Select a workflow and run a comparison, diagnosis, or intervention probe.</pre>
        </div>
      </div>
      <div class="card live-herb-card">
        <h2>
          Live Herb /v1/systemone Inference Bench
          <span id="live-herb-telemetry" class="badge lime">herb.ericlewis.ai/v1/systemone</span>
        </h2>
        <p class="sub">Score the active workflow &amp; State JSON directly against the canonical live Herb endpoint with calibrated probability distributions and edge telemetry.</p>
        <div class="row-actions">
          <select id="live-herb-model" aria-label="Live Herb model" style="width:auto">
            <option value="herb-latest">herb-latest (150M)</option>
            <option value="herb-150m">herb-150m</option>
            <option value="herb-omni">herb-omni (340M)</option>
            <option value="herb-omni-340m">herb-omni-340m</option>
          </select>
          <select id="live-herb-orders" aria-label="Permutation orders" style="width:auto">
            <option value="1">orders=1 (fast)</option>
            <option value="2">orders=2 (debiased)</option>
          </select>
          <label style="display:inline-flex;align-items:center;gap:5px;font-size:11.5px;color:var(--muted)">
            <input id="live-herb-nostore" type="checkbox" /> Bypass edge cache (no-store)
          </label>
          <button type="button" class="btn coral" id="btn-lab-live-herb">Run Live on Herb ↗</button>
        </div>
        <div id="live-herb-visual"></div>
        <div id="live-herb-presets" class="preset-bar" hidden></div>
        <div id="live-herb-snippet-wrap" hidden style="display:grid;gap:8px">
          <div class="row-actions" style="justify-content:space-between">
            <span id="live-herb-preset-meta" style="font-size:12px;color:var(--muted)"></span>
            <span class="row-actions">
              <button type="button" class="btn sm is-active" data-snippet-lang="curl">curl</button>
              <button type="button" class="btn sm" data-snippet-lang="python">Python</button>
              <button type="button" class="btn sm" data-snippet-lang="javascript">JavaScript</button>
              <button type="button" class="btn sm" data-snippet-lang="json">JSON</button>
              <button type="button" class="btn sm primary" id="btn-copy-snippet">Copy Snippet</button>
            </span>
          </div>
          <pre id="live-herb-snippet" class="out"></pre>
        </div>
      </div>
      <div class="card">
        <h2>
          5th Primitive SPAN Preview &amp; Token Rail
          <span class="badge lime">NER · PII · EVIDENCE · HALLUCINATION</span>
        </h2>
        <p class="sub">Interactive preview of the canonical <code>/v1/systemone</code> <code>"type": "span"</code> contract (<code>docs/HERB_SPAN_API_CONTRACT.md</code>) with Unicode scalar offset rails, live confidence thresholding, and 1-click PII redaction blur.</p>
        <div class="row-actions" style="justify-content:space-between">
          <span class="row-actions">
            <button type="button" class="btn sm is-active" data-span-demo="pii-ner">PII &amp; Entity Audit</button>
            <button type="button" class="btn sm" data-span-demo="rag-halluc">RAG Evidence vs Hallucination</button>
            <button type="button" class="btn sm" data-span-demo="abstain">Zero-Span Abstention</button>
          </span>
          <span class="row-actions">
            <label style="display:inline-flex;align-items:center;gap:5px;font-size:11.5px;color:var(--muted)">
              <input id="span-redact-chk" type="checkbox" /> Redact PII
            </label>
            <label style="display:inline-flex;align-items:center;gap:6px;font-size:11.5px;color:var(--muted)">
              Threshold <input id="span-thresh-rng" type="range" min="30" max="95" step="5" value="50" style="width:92px" />
              <strong id="span-thresh-val" class="code" style="color:var(--lime)">50%</strong>
            </label>
          </span>
        </div>
        <div id="span-preview-stage" style="display:grid;gap:10px"></div>
        <div id="span-offset-rail" class="span-rail"></div>
      </div>
    </div>
  </section>

  <!-- VIEW 3: CASE FACTORY & LINEAGE -->
  <section id="view-cases" class="view">
    <div class="panel-wrap">
      <div class="grid-2">
        <div class="card">
          <h2>Incidents &amp; Triage <span id="cases-count" class="badge">0</span></h2>
          <div id="cases-table"></div>
        </div>
        <div class="card">
          <h2>Lineage &amp; Flag New Incident</h2>
          <p class="sub">Click any incident to inspect full Incident → Case Family → Experiment → Release lineage, or flag a new incident.</p>
          <div class="grid-2">
            <label class="field">Workflow<select id="flag-wf-sel"></select></label>
            <label class="field">Release<select id="flag-rel-sel"></select></label>
            <label class="field">Question ID<input id="flag-qid" type="text" placeholder="customer_unit_verified" /></label>
            <label class="field">Expected Option<input id="flag-expected" type="text" placeholder="yes" /></label>
          </div>
          <label class="field">State JSON<textarea id="flag-state-json"></textarea></label>
          <div class="row-actions">
            <button type="button" class="btn primary" id="btn-flag-incident">Flag Incident</button>
          </div>
          <pre id="cases-lineage-out" class="out">Select an incident row to load /api/lineage/&lt;id&gt;.</pre>
        </div>
      </div>
    </div>
  </section>

  <!-- VIEW 4: RELEASES, RECEIPTS & SHADOW MODE -->
  <section id="view-releases" class="view">
    <div class="panel-wrap">
      <div class="card">
        <h2>Installed Release &amp; CAS Pointer <span id="rel-active-badge" class="badge ok">--</span></h2>
        <div class="row-actions">
          <button type="button" class="btn warn" id="btn-rel-rollback">Rollback Installed Release</button>
          <select id="shadow-wf-sel" aria-label="Shadow workflow" style="width:auto"></select>
          <select id="shadow-inc-sel" aria-label="Shadow incumbent" style="width:auto"></select>
          <select id="shadow-cand-sel" aria-label="Shadow candidate" style="width:auto"></select>
          <button type="button" class="btn primary" id="btn-rel-shadow">Run Shadow Batch</button>
        </div>
        <div id="rel-table"></div>
        <pre id="rel-out" class="out">Inspect releases, install with CAS safety, rollback, or run a shadow comparison batch.</pre>
      </div>
    </div>
  </section>

  <!-- VIEW 6: LIVE SWARM HQ WAR ROOM -->
  <section id="view-swarm" class="view">
    <div class="panel-wrap">
      <div class="grid-4" id="swarm-summary"></div>
      <div class="card">
        <h2>
          Executive Team Roster Pulse
          <span class="row-actions">
            <span id="swarm-roster-badge" class="badge lime">CEO → 2 SVPs → 7 VPs</span>
            <button type="button" class="btn sm" id="btn-swarm-clear-agent" hidden>Show All Agents</button>
          </span>
        </h2>
        <div id="swarm-roster" class="swarm-roster-strip"></div>
      </div>
      <div class="swarm-columns">
        <div class="card">
          <h2>
            Live Swarm Board Stream
            <span class="row-actions">
              <button type="button" class="btn sm is-active" data-swarm-filter="all">All</button>
              <button type="button" class="btn sm" data-swarm-filter="done">[done]</button>
              <button type="button" class="btn sm" data-swarm-filter="alert">Alerts</button>
              <button type="button" class="btn sm" data-swarm-filter="handoff">Handoffs</button>
              <button type="button" class="btn sm" id="btn-swarm-refresh">↻ Refresh</button>
            </span>
          </h2>
          <div id="swarm-feed" class="swarm-feed">
            <p class="sub">Connecting to Swarm HQ board stream…</p>
          </div>
        </div>
        <div style="display:grid;gap:16px">
          <div class="card">
            <h2>Founder Directive Bridge <span id="swarm-inbox-badge" class="badge">0 pending</span></h2>
            <p class="sub">Write directly to atomic <code>founder_inbox.jsonl</code> to steer any executive or the full swarm.</p>
            <div class="row-actions">
              <select id="swarm-inbox-to" aria-label="Directive recipient" style="width:auto">
                <option value="coordinator">@coordinator (CEO)</option>
                <option value="svp-ai">@svp-ai</option>
                <option value="svp-eng">@svp-eng</option>
                <option value="vp-training">@vp-training</option>
                <option value="vp-evals">@vp-evals</option>
                <option value="vp-serving">@vp-serving</option>
                <option value="vp-product">@vp-product</option>
                <option value="vp-research">@vp-research</option>
                <option value="vp-perf">@vp-perf</option>
                <option value="vp-design">@vp-design</option>
                <option value="all">@all</option>
              </select>
              <select id="swarm-inbox-prio" aria-label="Directive priority" style="width:auto">
                <option value="normal">normal</option>
                <option value="high">high</option>
                <option value="urgent">urgent</option>
              </select>
              <label style="display:inline-flex;align-items:center;gap:5px;font-size:11.5px;color:var(--muted)">
                <input id="swarm-inbox-notify" type="checkbox" /> Notify webhooks
              </label>
            </div>
            <textarea id="swarm-inbox-msg" placeholder="Type a Founder directive for the executive team…" style="min-height:72px"></textarea>
            <div class="row-actions">
              <button type="button" class="btn coral" id="btn-swarm-send">Send Directive ↗</button>
            </div>
            <div id="swarm-inbox" class="inbox-list"></div>
          </div>
          <div class="card">
            <h2>Webhook Alerter Channels <span id="swarm-webhooks-badge" class="badge">0 active</span></h2>
            <div id="swarm-webhooks" class="webhook-grid"></div>
            <div class="row-actions">
              <button type="button" class="btn sm" id="btn-swarm-dryrun">Dry-Run Preview</button>
              <button type="button" class="btn sm primary" id="btn-swarm-test-alert">Send Test Alert</button>
            </div>
            <pre id="swarm-alert-out" class="out" hidden></pre>
          </div>
        </div>
      </div>
    </div>
  </section>

  <footer class="kbd-bar">
    Herb Botanical Precision · Press <kbd>1</kbd> Fleet · <kbd>2</kbd> Swarm HQ · <kbd>3</kbd> Company HQ · <kbd>4</kbd> Lab · <kbd>5</kbd> Cases · <kbd>6</kbd> Releases
  </footer>

  <div id="toast" class="toast" hidden></div>

<script>
const MIN_V = 20.0;
const MAX_V = 48.0;
const CX = 220;
const CY = 220;
const R_ARC = 186;
const R_RTX = 166;
const R_SPARK = 148;

function esc(v) {
  return String(v ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

let toastTimer = null;
function showToast(msg, kind) {
  const el = document.getElementById('toast');
  if (!el) return;
  el.textContent = String(msg || '');
  el.className = 'toast ' + (kind || '');
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 4500);
}

async function apiGet(path) {
  const res = await fetch(path);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
  return data;
}

async function apiPost(path, payload) {
  const res = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload || {}),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
  return data;
}

function scoreToDeg(v) {
  const clamped = Math.max(MIN_V, Math.min(MAX_V, Number(v)));
  return 135.0 + ((clamped - MIN_V) / (MAX_V - MIN_V)) * 270.0;
}

function polar(cx, cy, r, deg) {
  const rad = (deg * Math.PI) / 180.0;
  return [cx + r * Math.cos(rad), cy + r * Math.sin(rad)];
}

function arcPath(cx, cy, r, a1, a2) {
  const p1 = polar(cx, cy, r, a1);
  const p2 = polar(cx, cy, r, a2);
  const large = Math.abs(a2 - a1) > 180 ? 1 : 0;
  return 'M ' + p1[0].toFixed(1) + ',' + p1[1].toFixed(1) + ' A ' + r + ',' + r + ' 0 ' + large + ' 1 ' + p2[0].toFixed(1) + ',' + p2[1].toFixed(1);
}

function buildChronoTicks() {
  const g = document.getElementById('chrono-ticks');
  if (!g || g.childNodes.length) return;
  let out = '';
  for (let i = 0; i < 60; i++) {
    const deg = 270.0 + i * 6.0;
    const major = i % 5 === 0;
    const p1 = polar(CX, CY, major ? 156 : 158, deg);
    const p2 = polar(CX, CY, major ? 162 : 161, deg);
    out += '<line x1="' + p1[0].toFixed(1) + '" y1="' + p1[1].toFixed(1)
      + '" x2="' + p2[0].toFixed(1) + '" y2="' + p2[1].toFixed(1)
      + '" stroke="' + (major ? 'rgba(255,255,255,0.24)' : 'rgba(255,255,255,0.08)')
      + '" stroke-width="' + (major ? '1.4' : '0.9') + '" />';
  }
  g.innerHTML = out;
}

function setRingSweep(arcId, tipId, r, pct, active) {
  const arcEl = document.getElementById(arcId);
  const tipEl = document.getElementById(tipId);
  if (!arcEl || !tipEl) return;
  if (!active || !Number.isFinite(Number(pct)) || Number(pct) <= 0.2) {
    arcEl.setAttribute('opacity', '0');
    tipEl.setAttribute('opacity', '0');
    return;
  }
  const clamped = Math.min(99.85, Math.max(0.5, Number(pct)));
  const a2 = 270.0 + (clamped / 100.0) * 359.5;
  const pt = polar(CX, CY, r, a2);
  arcEl.setAttribute('d', arcPath(CX, CY, r, 270.0, a2));
  arcEl.setAttribute('opacity', '1');
  tipEl.setAttribute('cx', pt[0].toFixed(1));
  tipEl.setAttribute('cy', pt[1].toFixed(1));
  tipEl.setAttribute('opacity', '1');
}

function parseEtaSec(raw) {
  if (!raw || raw === '--') return null;
  const str = String(raw);
  const hm = str.match(/(\d+)\s*h/i);
  const mm = str.match(/(\d+)\s*m/i);
  const sm = str.match(/(\d+)\s*s/i);
  if (!hm && !mm && !sm) return null;
  return (hm ? Number(hm[1]) * 3600 : 0) + (mm ? Number(mm[1]) * 60 : 0) + (sm ? Number(sm[1]) : 0);
}

function fmtTimer(sec) {
  const total = Math.max(0, Math.round(Number(sec)));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const pad2 = n => (n < 10 ? '0' + n : String(n));
  return h > 0 ? (h + ':' + pad2(m) + ':' + pad2(s)) : (pad2(m) + ':' + pad2(s));
}

let LAST_ETA_STR = '';
let ETA_BASE_SEC = null;
let ETA_SYNC_MS = 0;

function tickTimer() {
  const etaEl = document.getElementById('pulse-eta');
  if (!etaEl) return;
  const soa = LIVE?.mission_brief?.state_of_affairs || {};
  const cloudActive = Number(soa.cloud_gpus_active ?? soa.free_gpus_active ?? 0);
  if (LIVE && cloudActive === 0) {
    etaEl.textContent = '';
    return;
  }
  if (ETA_BASE_SEC !== null) {
    const elapsed = Math.floor((Date.now() - ETA_SYNC_MS) / 1000);
    const rem = Math.max(0, ETA_BASE_SEC - elapsed);
    etaEl.textContent = fmtTimer(rem);
    etaEl.setAttribute('fill', '#30D158');
  } else {
    etaEl.textContent = '--:--';
    etaEl.setAttribute('fill', 'rgba(235,235,245,0.22)');
  }
}

function getGoalScore(st) {
  const target = Number(st?.step_one_status?.target_decision_index ?? st?.step_one_status?.goal_di03 ?? 42.75);
  return Number.isFinite(target) && target > 0 ? target : 42.75;
}

function renderDial(lb, st, live, offline) {
  const brief = live?.mission_brief || {};
  const soa = brief.state_of_affairs || {};
  const s150 = Number(lb?.best_150m?.decision_index ?? soa?.runway?.best_150m ?? 0);
  const goal = getGoalScore(st);
  const hasScore = Number.isFinite(s150) && s150 > 0;
  const gap = hasScore ? (s150 - goal) : 0;

  document.getElementById('gauge-track').setAttribute('d', arcPath(CX, CY, R_ARC, 135, 405));
  const deg150 = scoreToDeg(hasScore ? s150 : MIN_V);
  document.getElementById('gauge-arc').setAttribute('d', arcPath(CX, CY, R_ARC, 135, deg150));
  document.getElementById('gauge-arc').setAttribute('stroke', gap >= 0 ? 'url(#gradGreen)' : 'url(#gradBlue)');
  const capPt = polar(CX, CY, R_ARC, deg150);
  const cap = document.getElementById('gauge-cap');
  cap.setAttribute('cx', capPt[0].toFixed(1));
  cap.setAttribute('cy', capPt[1].toFixed(1));

  const degAmber = scoreToDeg(goal);
  const a1 = polar(CX, CY, R_ARC - 11, degAmber);
  const a2 = polar(CX, CY, R_ARC + 12, degAmber);
  const tick = document.getElementById('amber-tick');
  tick.setAttribute('x1', a1[0].toFixed(1)); tick.setAttribute('y1', a1[1].toFixed(1));
  tick.setAttribute('x2', a2[0].toFixed(1)); tick.setAttribute('y2', a2[1].toFixed(1));
  const alPt = polar(CX, CY, R_ARC + 21, degAmber);
  const albl = document.getElementById('amber-lbl');
  albl.textContent = goal.toFixed(2);
  albl.setAttribute('x', alPt[0].toFixed(1));
  albl.setAttribute('y', (alPt[1] + 3.5).toFixed(1));
  albl.setAttribute('text-anchor', 'start');

  const wss = soa.workstreams || [];
  const cloudActive = Number(soa.cloud_gpus_active ?? soa.free_gpus_active ?? 0);
  const rtxWs = wss.find(w => w.id === 'rtx_work');
  const spWs = wss.find(w => w.id === 'spark_v21');

  const rtxPct = Number(rtxWs?.pct || 0);
  setRingSweep('rtx-ring-arc', 'rtx-ring-tip', R_RTX, rtxPct, Boolean(live) && rtxPct > 0);
  const spPct = Number(spWs?.pct || 0);
  setRingSweep('spark-ring-arc', 'spark-ring-tip', R_SPARK, spPct, Boolean(live) && spPct > 0);

  const installedRel = st?.installed_release_id || 'HERB-150M';
  document.getElementById('dial-model-lbl').textContent = String(installedRel).toUpperCase().slice(0, 22);
  document.getElementById('hero-score').textContent = hasScore ? s150.toFixed(2) : '--.--';
  document.getElementById('hero-sub').textContent = hasScore
    ? ((gap >= 0 ? '+' + gap.toFixed(2) + ' past ' : gap.toFixed(2) + ' to ') + goal.toFixed(2))
    : 'Official DI 0.3';

  const phaseEl = document.getElementById('pulse-phase');
  if (live && cloudActive === 0) {
    phaseEl.textContent = 'ALL CLOUD IDLE';
    phaseEl.setAttribute('fill', '#FF453A');
    ETA_BASE_SEC = null; LAST_ETA_STR = '';
  } else if (live) {
    const rawPhase = String(brief.flight_phase || 'ACTIVE');
    const pctTxt = rtxWs && Number.isFinite(Number(rtxWs.pct)) && Number(rtxWs.pct) > 0
      ? ' · ' + Math.round(Number(rtxWs.pct)) + '%'
      : '';
    phaseEl.textContent = rawPhase + pctTxt;
    phaseEl.setAttribute('fill', '#5AC8FA');
    const etaStr = (brief.eta_human && brief.eta_human !== '--') ? String(brief.eta_human) : '';
    if (etaStr) {
      if (etaStr !== LAST_ETA_STR || ETA_BASE_SEC === null) {
        LAST_ETA_STR = etaStr;
        ETA_BASE_SEC = parseEtaSec(etaStr);
        ETA_SYNC_MS = Date.now();
      }
    } else {
      ETA_BASE_SEC = null; LAST_ETA_STR = '';
    }
  } else if (offline) {
    phaseEl.textContent = 'OFFLINE';
    phaseEl.setAttribute('fill', 'rgba(235,235,245,0.40)');
    ETA_BASE_SEC = null; LAST_ETA_STR = '';
  } else {
    phaseEl.textContent = 'CONNECTING';
    phaseEl.setAttribute('fill', 'rgba(235,235,245,0.40)');
  }
  tickTimer();
}

const SUBDIAL_COLORS = {
  train: '#0A84FF',
  eval: '#5AC8FA',
  karpo: '#BF5AF2',
  rollouts: '#30D158',
  idle: '#FF453A',
  reserved: '#2C2C2E',
};

function renderSubDial(groupId, cx, cy, units, centerVal, centerSub, isAlert) {
  const el = document.getElementById(groupId);
  if (!el) return;
  const n = units.length || 8;
  const step = 360 / Math.max(1, n);
  const gap = n > 16 ? 1.5 : (n > 1 ? 5 : 0);
  const strokeW = n > 16 ? 4.2 : 4.8;
  let segs = '<circle cx="' + cx + '" cy="' + cy + '" r="43" fill="#0E0E10" stroke="rgba(255,255,255,0.11)" stroke-width="0.9" />'
    + '<circle cx="' + cx + '" cy="' + cy + '" r="27" fill="none" stroke="rgba(255,255,255,0.05)" stroke-width="0.7" />';
  for (let i = 0; i < units.length; i++) {
    const u = units[i] || {};
    const kind = SUBDIAL_COLORS[u.kind] ? u.kind : 'reserved';
    const color = SUBDIAL_COLORS[kind];
    const cls = kind === 'idle' ? ' class="seg-idle"' : '';
    const a1 = 270 + i * step + gap;
    const a2 = 270 + (i + 1) * step - gap;
    const tip = esc(u.name || ('GPU ' + i)) + ' · ' + Math.round(Number(u.util_pct || 0)) + '% · ' + esc(u.activity || kind);
    segs += '<path' + cls + ' d="' + arcPath(cx, cy, 35, a1, a2) + '" fill="none" stroke="' + color + '" stroke-width="' + strokeW + '" stroke-linecap="round"><title>' + tip + '</title></path>';
  }
  const valCls = isAlert ? 'subdial-val mono alert' : 'subdial-val mono';
  el.innerHTML = segs
    + '<text x="' + cx + '" y="' + (cy - 1) + '" text-anchor="middle" class="' + valCls + '">' + esc(centerVal) + '</text>'
    + '<text x="' + cx + '" y="' + (cy + 11.5) + '" text-anchor="middle" class="subdial-lbl mono">' + esc(centerSub) + '</text>';
}

function renderSubDials(live) {
  const brief = live?.mission_brief || {};
  const soa = brief.state_of_affairs || {};
  const alloc = brief.resource_allocation || {};
  const units = alloc.units || [];
  const cloudTotal = Number(soa.cloud_gpus_total ?? 0);
  const cloudActive = Number(soa.cloud_gpus_active ?? 0);
  const cloudIdle = Number(soa.cloud_gpus_idle ?? cloudTotal);

  const dot = document.getElementById('hdr-dot');
  dot.className = cloudActive === 0 ? 'dot alert' : (cloudIdle > 0 ? 'dot nogo' : 'dot');
  document.getElementById('hdr-gpu-ratio').textContent = live ? (cloudActive + '/' + cloudTotal) : '--/--';

  const rtxUnits = units.filter(u => u.group === 'rtx');
  const sparkUnits = units.filter(u => u.group === 'spark');

  const avgRtx = rtxUnits.length ? Math.round(rtxUnits.reduce((s, u) => s + Number(u.util_pct || 0), 0) / rtxUnits.length) : 0;
  const rtxActive = rtxUnits.filter(u => u.kind !== 'idle' && u.kind !== 'reserved').length;
  const spActive = sparkUnits.filter(u => u.kind !== 'idle' && u.kind !== 'reserved').length;

  renderSubDial('sub-rtx', 162, 266, rtxUnits.length ? rtxUnits : Array.from({length: 8}, () => ({kind:'reserved'})), avgRtx + '%', (rtxUnits.length || cloudTotal) + '× GPU', rtxActive === 0 && rtxUnits.length > 0);
  renderSubDial('sub-spark', 278, 266, sparkUnits.length ? sparkUnits : Array.from({length: 7}, () => ({kind:'reserved'})), spActive + '/' + (sparkUnits.length || 7), 'SPARK', false);
}

function renderClusterStrip(live) {
  const el = document.getElementById('cluster-strip');
  if (!el) return;
  const clusters = live?.mission_brief?.clusters || [];
  const aux = live?.mission_brief?.spark_aux || {};
  const sparks = live?.sparks || [];
  if (!clusters.length && !sparks.length) {
    el.innerHTML = '';
    return;
  }
  let html = '';
  for (const c of clusters) {
    let dotCls = 'dot ' + esc(c.kind);
    if (!c.online) dotCls = 'dot alert';
    else if (c.kind === 'idle') dotCls = 'dot standby';
    let detailTxt = '';
    if (c.kind === 'idle') {
      detailTxt = c.online ? (c.gpus_total + '× free') : 'offline';
    } else {
      const parts = [Math.round(Number(c.pct || 0)) + '%'];
      if (c.best_val_str) parts.push(c.best_val_str);
      if (c.eta_human && c.eta_human !== '--') parts.push('ETA ' + c.eta_human);
      detailTxt = parts.join(' · ');
    }
    html += '<div class="cluster-pill">'
      + '<span class="' + dotCls + '"></span>'
      + '<strong>' + esc(c.label) + '</strong>'
      + '<span class="cp-phase">' + esc(c.phase) + '</span>'
      + '<span class="mono">' + esc(detailTxt) + '</span>'
      + '</div>';
  }
  const spOn = sparks.filter(s => s.online && s.host !== 'bolt').length;
  const spTot = Math.max(1, sparks.filter(s => s.host !== 'bolt').length || 7);
  const spTxt = aux.karpo_active > 0
    ? ((aux.spark_chunks_done ?? 0) + '/' + (aux.spark_chunks_total ?? 36) + ' ' + (aux.spark_dataset || 'karpo'))
    : (spOn + '/' + spTot + ' online');
  html += '<div class="cluster-pill">'
    + '<span class="dot ' + (aux.karpo_active > 0 ? 'karpo' : 'published') + '"></span>'
    + '<strong>Sparks</strong>'
    + '<span class="mono">' + esc(spTxt) + '</span>'
    + '</div>';
  el.innerHTML = html;
}

function renderSuiteStrip(live) {
  const el = document.getElementById('suite-strip');
  if (!el) return;
  const suite = live?.mission_brief?.herb_suite || [];
  if (!suite.length) { el.innerHTML = ''; return; }
  let html = '';
  for (const s of suite) {
    const st = String(s.status || 'idle');
    const dotCls = st === 'idle' ? 'dot standby' : ('dot ' + esc(st));
    html += '<div class="cluster-pill suite-pill">'
      + '<span class="' + dotCls + '"></span>'
      + '<strong>' + esc(s.name) + '</strong>'
      + '<span class="mono">' + esc(s.metric) + '</span>'
      + '<span class="sp-det">' + esc(s.detail) + '</span>'
      + '</div>';
  }
  el.innerHTML = html;
}

function renderBlurb(lb, st, live) {
  const el = document.getElementById('update-blurb');
  if (!el) return;
  const brief = live?.mission_brief || {};
  const soa = brief.state_of_affairs || {};
  const clusters = brief.clusters || [];
  const cloudActive = Number(soa.cloud_gpus_active ?? 0);
  const cloudTotal = Number(soa.cloud_gpus_total ?? 0);
  const pwrKw = Number(soa.total_power_kw || 0).toFixed(1);

  let s1Html = '';
  if (!live) {
    s1Html = 'Connecting to live Vast.ai GPU clusters and DGX Spark fleet telemetry.';
  } else {
    const activeCls = clusters.filter(c => c.kind !== 'idle');
    const standbyCls = clusters.filter(c => c.kind === 'idle' && c.online);
    const phases = activeCls.map(c => '<strong>' + esc(c.label) + '</strong> ' + esc(c.phase) + (c.eta_human && c.eta_human !== '--' ? ' (' + esc(c.eta_human) + ')' : '')).join(', ');
    const stbyTxt = standbyCls.length ? (' · ' + esc(standbyCls.map(c => c.label.split(' ')[0]).join('/')) + ' standby') : '';
    s1Html = '<strong>' + esc(cloudActive) + '/' + esc(cloudTotal) + '</strong> cloud GPUs active (' + esc(pwrKw) + ' kW): '
      + (phases || '<span class="blurb-alert">all cloud clusters idle</span>') + stbyTxt + '.';
  }

  const activeRel = st?.installed_release_id || 'herb-150m';
  const best150Score = Number(lb?.best_150m?.decision_index ?? 0);
  const goal = getGoalScore(st);
  const totalRuns = Number(lb?.total_official_runs ?? (lb?.entries || []).length ?? 0);
  const s2Html = best150Score > 0
    ? ('Active release <strong>' + esc(activeRel) + '</strong> · best 150M DI 0.3: <strong>' + best150Score.toFixed(2)
      + '</strong> (' + (best150Score >= goal ? '+' : '') + (best150Score - goal).toFixed(2) + ' vs ' + goal.toFixed(2)
      + (totalRuns > 0 ? ', ' + esc(totalRuns) + ' runs' : '') + ').')
    : ('Active release <strong>' + esc(activeRel) + '</strong> · Step One status: <strong>' + esc(st?.step_one_status?.status || 'UNKNOWN') + '</strong>.');

  el.innerHTML = s1Html + ' ' + s2Html;
}

/* ---- Interactive Views 1–4 Renderers ---- */
function renderHQ(comp) {
  if (!comp) return;
  const ap = comp.autopilot || {};
  const cm = comp.company_metrics || {};
  const ws = comp.worker_summary || {};
  const s1 = comp.step_one_status || {};
  const kpis = [
    ['Installed Release', comp.installed_release_id || '--'],
    ['Step One Gate', s1.status || '--'],
    ['Autopilot Stage', (ap.stage || 'idle') + ' (turn ' + (ap.turns_completed ?? 0) + ')'],
    ['Worker Jobs', String((ws.jobs || []).length) + ' · ledger ' + String(ws.ledger_total_records ?? 0)],
  ];
  document.getElementById('hq-kpis').innerHTML = kpis.map(item =>
    '<div class="card"><span class="kpi-lbl">' + esc(item[0]) + '</span><span class="kpi-val">' + esc(item[1]) + '</span></div>'
  ).join('');
  document.getElementById('hq-mode-badge').textContent = ap.mode || 'manual';
  const modeSel = document.getElementById('hq-mode-sel');
  if (modeSel && ap.mode) modeSel.value = ap.mode;
  document.getElementById('hq-out').textContent = JSON.stringify({
    autopilot: { mode: ap.mode, stage: ap.stage, turns_completed: ap.turns_completed, recent_events: (ap.events || []).slice(0, 8) },
    company_metrics: cm,
    active_pointer: comp.active_pointer,
  }, null, 2);

  const ledger = comp.merged_ledger || [];
  document.getElementById('hq-ledger-count').textContent = String(ledger.length);
  if (!ledger.length) {
    document.getElementById('hq-ledger-table').innerHTML = '<p class="sub">No hypothesis ledger records yet.</p>';
    return;
  }
  document.getElementById('hq-ledger-table').innerHTML = '<table class="tbl"><thead><tr><th>Hypothesis</th><th>Slice</th><th>Status</th><th>Source</th></tr></thead><tbody>'
    + ledger.slice(0, 20).map(r =>
      '<tr><td class="code">' + esc(r.hypothesis_id) + '</td><td>' + esc(r.target_slice) + '</td><td><span class="badge">' + esc(r.status) + '</span></td><td>' + esc(r.source) + '</td></tr>'
    ).join('') + '</tbody></table>';
}

let LAB_POPULATED = false;
function syncSelectOptions(sel, items, getVal, getLbl, keepSelected) {
  if (!sel) return;
  const prev = keepSelected ? sel.value : '';
  sel.innerHTML = items.map(it => '<option value="' + esc(getVal(it)) + '">' + esc(getLbl(it)) + '</option>').join('');
  if (prev && items.some(it => String(getVal(it)) === prev)) sel.value = prev;
}

function populateWorkflowExample(st) {
  const wfId = document.getElementById('lab-wf-sel')?.value;
  const wf = (st?.workflows || []).find(w => w.workflow_id === wfId);
  const exSel = document.getElementById('lab-ex-sel');
  const examples = wf?.examples || [];
  syncSelectOptions(exSel, examples, (_e, i) => String(i), (e, i) => (e.name || e.id || ('Example ' + (i + 1))), false);
  const first = examples[0];
  if (first && first.state) {
    document.getElementById('lab-state-json').value = JSON.stringify(first.state, null, 2);
  }
}

function renderLabAndSelectors(st) {
  if (!st) return;
  const wfs = st.workflows || [];
  const engs = st.available_engines || [];
  syncSelectOptions(document.getElementById('lab-wf-sel'), wfs, w => w.workflow_id, w => w.title || w.workflow_id, true);
  syncSelectOptions(document.getElementById('lab-rel-a'), engs, e => e, e => e, true);
  syncSelectOptions(document.getElementById('lab-rel-b'), engs, e => e, e => e, true);
  syncSelectOptions(document.getElementById('flag-wf-sel'), wfs, w => w.workflow_id, w => w.title || w.workflow_id, true);
  syncSelectOptions(document.getElementById('flag-rel-sel'), engs, e => e, e => e, true);
  syncSelectOptions(document.getElementById('shadow-wf-sel'), wfs, w => w.workflow_id, w => w.title || w.workflow_id, true);
  syncSelectOptions(document.getElementById('shadow-inc-sel'), engs, e => e, e => e, true);
  syncSelectOptions(document.getElementById('shadow-cand-sel'), engs, e => e, e => e, true);
  if (!LAB_POPULATED && wfs.length) {
    LAB_POPULATED = true;
    if (engs.length >= 2) {
      document.getElementById('lab-rel-a').value = engs[0];
      document.getElementById('lab-rel-b').value = engs[engs.length - 1];
      document.getElementById('shadow-inc-sel').value = engs[0];
      document.getElementById('shadow-cand-sel').value = engs[engs.length - 1];
    }
    populateWorkflowExample(st);
    const firstEx = wfs[0]?.examples?.[0]?.state;
    if (firstEx) document.getElementById('flag-state-json').value = JSON.stringify(firstEx, null, 2);
  }
}

function renderCases(st) {
  if (!st) return;
  const incs = st.incidents || [];
  document.getElementById('cases-count').textContent = String(incs.length);
  if (!incs.length) {
    document.getElementById('cases-table').innerHTML = '<p class="sub">No incidents recorded yet.</p>';
    return;
  }
  document.getElementById('cases-table').innerHTML = '<table class="tbl"><thead><tr><th>ID</th><th>Workflow / QID</th><th>Disposition</th><th>Actions</th></tr></thead><tbody>'
    + incs.slice(0, 30).map(inc => {
      const disp = inc.disposition || 'open';
      const bcls = disp === 'revoked' ? 'bad' : (disp === 'capability_gap' ? 'warn' : 'ok');
      return '<tr>'
        + '<td class="code">' + esc(inc.incident_id) + '</td>'
        + '<td>' + esc(inc.workflow_id) + '<br><span class="code" style="color:var(--dim)">' + esc(inc.flagged_qid) + '</span></td>'
        + '<td><span class="badge ' + bcls + '">' + esc(disp) + '</span></td>'
        + '<td class="row-actions">'
        + '<button type="button" class="btn" data-action="lineage" data-id="' + esc(inc.incident_id) + '">Lineage</button>'
        + '<button type="button" class="btn" data-action="triage-gap" data-id="' + esc(inc.incident_id) + '">Mark Gap</button>'
        + '<button type="button" class="btn danger" data-action="revoke" data-id="' + esc(inc.incident_id) + '">Revoke</button>'
        + '</td></tr>';
    }).join('') + '</tbody></table>';
}

function renderReleases(st) {
  if (!st) return;
  const installed = st.installed_release_id || '--';
  document.getElementById('rel-active-badge').textContent = 'installed: ' + installed;
  const rels = st.releases || [];
  if (!rels.length) {
    document.getElementById('rel-table').innerHTML = '<p class="sub">No releases found in box_data/releases.</p>';
    return;
  }
  document.getElementById('rel-table').innerHTML = '<table class="tbl"><thead><tr><th>Release ID</th><th>Gates</th><th>Simulation</th><th>Action</th></tr></thead><tbody>'
    + rels.map(r => {
      const rid = r.release_id || '';
      const isCur = rid === installed;
      const gatesOk = Boolean(r.production_gates_passed);
      return '<tr>'
        + '<td class="code">' + esc(rid) + (isCur ? ' <span class="badge ok">ACTIVE</span>' : '') + '</td>'
        + '<td><span class="badge ' + (gatesOk ? 'ok' : 'warn') + '">' + (gatesOk ? 'PASSED' : 'UNVERIFIED') + '</span></td>'
        + '<td>' + (r.is_simulation ? 'sim' : 'real') + '</td>'
        + '<td><button type="button" class="btn' + (isCur ? '' : ' primary') + '" data-action="install-rel" data-id="' + esc(rid) + '">Install (CAS)</button></td>'
        + '</tr>';
    }).join('') + '</tbody></table>';
}

let ST = null, LB = null, LIVE = null, COMP = null, SWARM = null, LIVE_ERR = false;
let SWARM_AGENT_FILTER = '';
let SWARM_KIND_FILTER = 'all';

function fmtAge(sec) {
  if (sec === null || sec === undefined || !Number.isFinite(Number(sec))) return 'idle';
  const s = Math.max(0, Math.round(Number(sec)));
  if (s < 60) return s + 's ago';
  if (s < 3600) return Math.floor(s / 60) + 'm ago';
  return Math.floor(s / 3600) + 'h ago';
}

function renderSwarm(sw) {
  const sumEl = document.getElementById('swarm-summary');
  const rosEl = document.getElementById('swarm-roster');
  const feedEl = document.getElementById('swarm-feed');
  const inboxEl = document.getElementById('swarm-inbox');
  const whEl = document.getElementById('swarm-webhooks');
  if (!sumEl || !rosEl || !feedEl) return;
  if (!sw) {
    feedEl.innerHTML = '<p class="sub">Swarm HQ endpoint unavailable on this server instance.</p>';
    return;
  }
  const sm = sw.summary || {};
  const burn = sm.estimated_burn_usd_hr != null ? ('$' + Number(sm.estimated_burn_usd_hr).toFixed(2) + '/hr') : '$0.00/hr';
  const kpis = [
    ['Active Execs', String(sm.working_count ?? 0) + ' / ' + String(sm.roster_total ?? 0) + ' working'],
    ['GPU Node Claims', String(sm.active_spark_claims ?? 0) + ' Spark · ' + String(sm.active_vast_claims ?? 0) + ' Vast'],
    ['Founder Inbox', String(sm.pending_inbox_count ?? 0) + ' pending'],
    ['Estimated Vast Burn', burn],
  ];
  sumEl.innerHTML = kpis.map(item =>
    '<div class="card"><span class="kpi-lbl">' + esc(item[0]) + '</span><span class="kpi-val">' + esc(item[1]) + '</span></div>'
  ).join('');

  const tabPill = document.getElementById('tab-swarm-pill');
  if (tabPill) {
    const pend = Number(sm.pending_inbox_count || 0);
    tabPill.textContent = pend > 0 ? (pend + ' INBOX') : (String(sm.working_count ?? 0) + ' LIVE');
  }

  const clearBtn = document.getElementById('btn-swarm-clear-agent');
  if (clearBtn) clearBtn.hidden = !SWARM_AGENT_FILTER;

  const roster = sw.roster || [];
  rosEl.innerHTML = roster.map(r => {
    const ag = r.agent || '';
    const sel = SWARM_AGENT_FILTER === ag ? ' is-selected' : '';
    const dotCls = r.state === 'working' ? 'dot train' : (r.state === 'waiting' ? 'dot eval' : 'dot standby');
    const acc = 'acc-' + esc(r.accent || 'emerald');
    const nodes = (r.claimed_nodes || []).map(n => '<span class="vp-node-chip">' + esc(n) + '</span>').join('');
    const focusTxt = r.focus || r.last_summary || 'Standing by on board.';
    return '<button type="button" class="vp-card' + sel + '" data-action="filter-agent" data-id="' + esc(ag) + '">'
      + '<div class="vp-head">'
      + '<span class="vp-avatar ' + acc + '">' + esc(r.monogram || ag.slice(0, 2).toUpperCase()) + '</span>'
      + '<div class="vp-meta">'
      + '<div class="vp-name"><span class="' + dotCls + '"></span><span>' + esc(ag) + '</span></div>'
      + '<div class="vp-role">' + esc(r.role || '') + '</div>'
      + '</div></div>'
      + '<div class="vp-focus">' + esc(focusTxt) + '</div>'
      + '<div class="vp-foot"><div class="vp-nodes">' + (nodes || '<span>' + esc(r.state || 'idle') + '</span>') + '</div><span>' + esc(fmtAge(r.last_post_age_s)) + '</span></div>'
      + '</button>';
  }).join('');

  let msgs = (sw.messages || []).slice().reverse();
  if (SWARM_AGENT_FILTER) {
    msgs = msgs.filter(m => m.agent === SWARM_AGENT_FILTER || (m.mentions || []).includes(SWARM_AGENT_FILTER));
  }
  if (SWARM_KIND_FILTER === 'done') msgs = msgs.filter(m => m.is_done || m.severity === 'done');
  else if (SWARM_KIND_FILTER === 'alert') msgs = msgs.filter(m => m.severity === 'alert' || m.severity === 'critical');
  else if (SWARM_KIND_FILTER === 'handoff') msgs = msgs.filter(m => m.severity === 'handoff' || (m.mentions || []).length > 0);

  if (!msgs.length) {
    feedEl.innerHTML = '<p class="sub">No board events match the current filter.</p>';
  } else {
    feedEl.innerHTML = msgs.slice(0, 60).map(m => {
      const sev = m.severity || 'info';
      const bcls = sev === 'done' ? 'ok' : ((sev === 'alert' || sev === 'critical') ? 'bad' : (sev === 'handoff' ? 'sky' : ''));
      return '<article class="swarm-msg sev-' + esc(sev) + '">'
        + '<div class="swarm-msg-head">'
        + '<span class="code">#' + esc(m.seq) + '</span>'
        + '<strong>@' + esc(m.agent) + '</strong>'
        + '<span class="badge ' + bcls + '">' + esc(sev.toUpperCase()) + '</span>'
        + '<span style="margin-left:auto" class="code">' + esc((m.timestamp || '').replace('T', ' ').replace('Z', '')) + '</span>'
        + '</div>'
        + '<div class="swarm-msg-body">' + esc(m.text) + '</div>'
        + '</article>';
    }).join('');
  }

  const inbox = sw.inbox || [];
  const inboxBadge = document.getElementById('swarm-inbox-badge');
  if (inboxBadge) inboxBadge.textContent = String(sm.pending_inbox_count ?? 0) + ' pending';
  if (inboxEl) {
    if (!inbox.length) {
      inboxEl.innerHTML = '<p class="sub">No founder directives queued yet.</p>';
    } else {
      inboxEl.innerHTML = inbox.slice().reverse().slice(0, 15).map(item => {
        const st = item.status || 'pending';
        const bcls = st === 'resolved' ? 'ok' : (item.priority === 'urgent' ? 'bad' : (item.priority === 'high' ? 'warn' : 'sky'));
        return '<div class="inbox-item">'
          + '<div class="inbox-item-head"><span><strong>→ @' + esc(item.to || 'coordinator') + '</strong> · <span class="badge ' + bcls + '">' + esc(item.priority || 'normal') + ' · ' + esc(st) + '</span></span>'
          + '<span class="code">' + esc((item.timestamp || '').slice(11, 19)) + '</span></div>'
          + '<div>' + esc(item.message) + '</div>'
          + (st === 'pending'
            ? ('<div class="row-actions">'
              + '<button type="button" class="btn sm" data-action="ack-inbox" data-id="' + esc(item.id) + '">Acknowledge</button>'
              + '<button type="button" class="btn sm primary" data-action="resolve-inbox" data-id="' + esc(item.id) + '">Resolve</button>'
              + '</div>')
            : '')
          + '</div>';
      }).join('');
    }
  }

  const whs = sw.webhooks || [];
  const whBadge = document.getElementById('swarm-webhooks-badge');
  if (whBadge) whBadge.textContent = String(sm.configured_webhooks ?? 0) + ' active';
  if (whEl) {
    whEl.innerHTML = whs.map(w => {
      const cfg = Boolean(w.configured);
      const dot = cfg ? (w.last_error ? 'dot alert' : 'dot train') : 'dot standby';
      return '<div class="webhook-pill">'
        + '<div class="webhook-pill-top"><span><span class="' + dot + '"></span> ' + esc(w.channel) + '</span>'
        + '<span class="badge ' + (cfg ? 'ok' : '') + '">' + (cfg ? ('sent ' + esc(w.sent_count ?? 0)) : 'standby') + '</span></div>'
        + '<div class="webhook-target">' + esc(w.masked_target || 'Set env var to activate') + '</div>'
        + '</div>';
    }).join('');
  }
}

function bumpClock() {
  const clk = document.getElementById('hdr-clock');
  if (clk) clk.textContent = '· ' + new Date().toTimeString().slice(0, 5);
}

function redraw() {
  renderDial(LB, ST, LIVE, LIVE_ERR);
  renderSubDials(LIVE);
  renderClusterStrip(LIVE);
  renderSuiteStrip(LIVE);
  renderBlurb(LB, ST, LIVE);
  renderHQ(COMP);
  renderLabAndSelectors(ST);
  renderCases(ST);
  renderReleases(ST);
  renderSwarm(SWARM);
}

async function refreshSwarm() {
  try {
    SWARM = await apiGet('/api/swarm/state?limit=120');
    renderSwarm(SWARM);
  } catch (e) {}
}

async function refreshFast() {
  try {
    const [st, lb, comp] = await Promise.all([
      apiGet('/api/state'),
      apiGet('/api/leaderboard'),
      apiGet('/api/company'),
    ]);
    ST = st; LB = lb; COMP = comp;
    bumpClock();
    redraw();
  } catch (e) {}
  await refreshSwarm();
}

async function refreshLive() {
  try {
    LIVE = await apiGet('/api/live');
    LIVE_ERR = false;
    bumpClock();
    redraw();
  } catch (e) {
    LIVE_ERR = true;
    redraw();
  }
}

/* ---- Tab Switching, Keyboard Shortcuts (1–6) & Event Wiring (No inline handlers) ---- */
function activateView(target) {
  document.querySelectorAll('.tab-btn').forEach(b => {
    const active = b.getAttribute('data-view') === target;
    b.classList.toggle('active', active);
    b.setAttribute('aria-selected', String(active));
  });
  document.querySelectorAll('.view').forEach(v => {
    v.classList.toggle('active', v.id === ('view-' + target));
  });
  if (target === 'swarm') refreshSwarm();
}

document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => activateView(btn.getAttribute('data-view')));
});

document.addEventListener('keydown', (ev) => {
  if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
  const tag = (ev.target && ev.target.tagName) ? ev.target.tagName.toLowerCase() : '';
  if (tag === 'input' || tag === 'textarea' || tag === 'select' || (ev.target && ev.target.isContentEditable)) return;
  const map = { '1': 'fleet', '2': 'swarm', '3': 'hq', '4': 'lab', '5': 'cases', '6': 'releases' };
  if (map[ev.key]) activateView(map[ev.key]);
});

document.querySelectorAll('button[data-swarm-filter]').forEach(btn => {
  btn.addEventListener('click', () => {
    SWARM_KIND_FILTER = btn.getAttribute('data-swarm-filter') || 'all';
    document.querySelectorAll('button[data-swarm-filter]').forEach(b => b.classList.toggle('is-active', b === btn));
    renderSwarm(SWARM);
  });
});

document.getElementById('btn-swarm-clear-agent')?.addEventListener('click', () => {
  SWARM_AGENT_FILTER = '';
  renderSwarm(SWARM);
});

document.getElementById('btn-swarm-refresh')?.addEventListener('click', () => refreshSwarm());

document.getElementById('btn-swarm-send')?.addEventListener('click', async () => {
  const msgEl = document.getElementById('swarm-inbox-msg');
  const message = (msgEl ? msgEl.value : '').trim();
  if (!message) { showToast('Enter a directive message first.', 'error'); return; }
  try {
    await apiPost('/api/swarm/inbox', {
      to: document.getElementById('swarm-inbox-to')?.value || 'coordinator',
      priority: document.getElementById('swarm-inbox-prio')?.value || 'normal',
      notify: Boolean(document.getElementById('swarm-inbox-notify')?.checked),
      from: 'founder',
      message,
    });
    if (msgEl) msgEl.value = '';
    showToast('Founder directive queued in founder_inbox.jsonl', 'ok');
    await refreshSwarm();
  } catch (e) { showToast(e.message, 'error'); }
});

document.getElementById('btn-swarm-dryrun')?.addEventListener('click', async () => {
  try {
    const res = await apiPost('/api/swarm/test-alert', { dry_run: true, severity: 'info', agent: 'vp-design' });
    const out = document.getElementById('swarm-alert-out');
    if (out) { out.hidden = false; out.textContent = JSON.stringify(res, null, 2); }
    showToast('Dry-run webhook payload preview ready', 'ok');
  } catch (e) { showToast(e.message, 'error'); }
});

document.getElementById('btn-swarm-test-alert')?.addEventListener('click', async () => {
  try {
    const res = await apiPost('/api/swarm/test-alert', { dry_run: false, severity: 'info', agent: 'vp-design' });
    const out = document.getElementById('swarm-alert-out');
    if (out) { out.hidden = false; out.textContent = JSON.stringify(res, null, 2); }
    showToast('Test alert dispatched', 'ok');
    await refreshSwarm();
  } catch (e) { showToast(e.message, 'error'); }
});

document.getElementById('lab-wf-sel')?.addEventListener('change', () => populateWorkflowExample(ST));
document.getElementById('lab-ex-sel')?.addEventListener('change', () => {
  const wfId = document.getElementById('lab-wf-sel').value;
  const idx = Number(document.getElementById('lab-ex-sel').value || 0);
  const wf = (ST?.workflows || []).find(w => w.workflow_id === wfId);
  const ex = wf?.examples?.[idx];
  if (ex && ex.state) document.getElementById('lab-state-json').value = JSON.stringify(ex.state, null, 2);
});

document.getElementById('btn-hq-mode')?.addEventListener('click', async () => {
  try {
    const mode = document.getElementById('hq-mode-sel').value;
    const res = await apiPost('/api/autopilot/mode', { mode });
    showToast('Autopilot mode set to ' + mode, 'ok');
    document.getElementById('hq-out').textContent = JSON.stringify(res, null, 2);
    await refreshFast();
  } catch (e) { showToast(e.message, 'error'); }
});

document.getElementById('btn-hq-step')?.addEventListener('click', async () => {
  try {
    const res = await apiPost('/api/autopilot/step', {});
    showToast('Autopilot stage advanced', 'ok');
    document.getElementById('hq-out').textContent = JSON.stringify(res, null, 2);
    await refreshFast();
  } catch (e) { showToast(e.message, 'error'); }
});

document.getElementById('btn-hq-turn')?.addEventListener('click', async () => {
  try {
    const res = await apiPost('/api/autopilot/run-turn', {});
    showToast('Completed full autonomous turn', 'ok');
    document.getElementById('hq-out').textContent = JSON.stringify(res, null, 2);
    await refreshFast();
  } catch (e) { showToast(e.message, 'error'); }
});

document.getElementById('btn-hq-sync')?.addEventListener('click', async () => {
  try {
    const res = await apiPost('/api/worker/sync', {});
    showToast('Synced worker queue (' + (res.synced_job_ids || []).length + ' jobs)', 'ok');
    document.getElementById('hq-out').textContent = JSON.stringify(res, null, 2);
    await refreshFast();
  } catch (e) { showToast(e.message, 'error'); }
});

document.getElementById('btn-hq-reset')?.addEventListener('click', async () => {
  try {
    const res = await apiPost('/api/autopilot/reset', { replay: false });
    showToast('Reset autopilot to baseline', 'ok');
    document.getElementById('hq-out').textContent = JSON.stringify(res, null, 2);
    await refreshFast();
  } catch (e) { showToast(e.message, 'error'); }
});

document.getElementById('btn-lab-onboard')?.addEventListener('click', async () => {
  try {
    const raw_text = document.getElementById('lab-onboard-text').value;
    const title = document.getElementById('lab-onboard-title').value.trim() || undefined;
    const res = await apiPost('/api/auto-workflow', { raw_text, title, register: true });
    document.getElementById('lab-onboard-out').textContent = JSON.stringify(res, null, 2);
    showToast('Registered workflow ' + (res.workflow?.workflow_id || ''), 'ok');
    await refreshFast();
  } catch (e) { showToast(e.message, 'error'); }
});

function parseJsonBox(id) {
  return JSON.parse(document.getElementById(id).value || '{}');
}

document.getElementById('btn-lab-compare')?.addEventListener('click', async () => {
  try {
    const res = await apiPost('/api/compare', {
      workflow_id: document.getElementById('lab-wf-sel').value,
      state: parseJsonBox('lab-state-json'),
      release_a: document.getElementById('lab-rel-a').value,
      release_b: document.getElementById('lab-rel-b').value,
    });
    document.getElementById('lab-out').textContent = JSON.stringify(res, null, 2);
  } catch (e) { showToast(e.message, 'error'); }
});

document.getElementById('btn-lab-diagnose')?.addEventListener('click', async () => {
  try {
    const res = await apiPost('/api/auto-diagnose', {
      workflow_id: document.getElementById('lab-wf-sel').value,
      release_id: document.getElementById('lab-rel-b').value,
      state: parseJsonBox('lab-state-json'),
    });
    document.getElementById('lab-out').textContent = JSON.stringify(res, null, 2);
  } catch (e) { showToast(e.message, 'error'); }
});

function parseServerTiming(headerStr) {
  const out = {};
  if (!headerStr || typeof headerStr !== 'string') return out;
  for (const part of headerStr.split(',')) {
    const seg = part.trim();
    if (!seg) continue;
    const pieces = seg.split(';').map(s => s.trim());
    const name = (pieces[0] || '').toLowerCase();
    if (!name) continue;
    let dur = null;
    for (let i = 1; i < pieces.length; i++) {
      const m = pieces[i].match(/^dur\s*=\s*([0-9]+(?:\.[0-9]+)?)$/i);
      if (m) { dur = Number(m[1]); break; }
    }
    if (dur !== null && Number.isFinite(dur)) out[name] = dur;
  }
  return out;
}

function renderServerTimingBar(tel, totalE2eMs) {
  const st = parseServerTiming(tel?.server_timing || '');
  const parseMs = Number(st.parse ?? 0);
  const mediaPreMs = Number(st.media_pre ?? 0);
  const mediaEncMs = Number(st.media_enc ?? 0);
  const inferMs = Number(st.infer ?? 0);
  const serverTotal = Number(st.total ?? (parseMs + mediaPreMs + mediaEncMs + inferMs));
  const accounted = parseMs + mediaPreMs + mediaEncMs + inferMs;
  const otherServerMs = serverTotal > accounted + 0.05 ? (serverTotal - accounted) : 0;
  const e2e = Number(tel?.e2e_ms ?? totalE2eMs ?? 0);
  const hasServerTiming = Object.keys(st).length > 0;
  const netMs = e2e > serverTotal + 0.1 ? (e2e - serverTotal) : 0;

  if (!hasServerTiming && !(e2e > 0)) return '';

  const segments = [];
  if (hasServerTiming) {
    if (parseMs > 0) segments.push({ key: 'parse', label: 'parse', ms: parseMs });
    if (mediaPreMs > 0) segments.push({ key: 'media_pre', label: 'media_pre', ms: mediaPreMs });
    if (mediaEncMs > 0) segments.push({ key: 'media_enc', label: 'media_enc', ms: mediaEncMs });
    if (inferMs > 0) segments.push({ key: 'infer', label: 'infer (GPU)', ms: inferMs });
    if (otherServerMs > 0) segments.push({ key: 'other', label: 'server other', ms: otherServerMs });
    if (netMs > 0) segments.push({ key: 'net', label: 'edge/net', ms: netMs });
  } else {
    const upMs = Number(tel?.upstream_ms ?? 0);
    if (upMs > 0) segments.push({ key: 'infer', label: 'upstream', ms: upMs });
    if (e2e > upMs) segments.push({ key: 'net', label: 'edge/net', ms: e2e - upMs });
  }

  const denom = Math.max(0.01, segments.reduce((acc, s) => acc + s.ms, 0));
  const segHtml = segments.map(s => {
    const pctW = ((s.ms / denom) * 100).toFixed(2);
    return '<span class="timing-seg t-' + esc(s.key) + '" style="width:' + pctW + '%" title="' + esc(s.label + ': ' + s.ms.toFixed(2) + 'ms') + '"></span>';
  }).join('');
  const legHtml = segments.map(s =>
    '<span class="timing-legend-item"><i class="timing-swatch t-' + esc(s.key) + '"></i><span>' + esc(s.label) + '</span><strong>' + s.ms.toFixed(2) + 'ms</strong></span>'
  ).join('');

  let statusChip = '<span class="badge ok">Server-Timing Live</span>';
  if (hasServerTiming && parseMs > 20) {
    statusChip = '<span class="badge bad">DELACK SPIKE parse ' + parseMs.toFixed(1) + 'ms</span>';
  } else if (hasServerTiming && parseMs <= 5) {
    statusChip = '<span class="badge ok">QuickAck OK · parse ' + parseMs.toFixed(2) + 'ms</span>';
  } else if (!hasServerTiming) {
    statusChip = '<span class="badge">' + esc(tel?.cache || 'E2E') + '</span>';
  }

  return '<div class="timing-bar-card" aria-label="Server-Timing latency breakdown">'
    + '<div class="timing-bar-head"><span><strong>Server-Timing Breakdown</strong>'
    + (hasServerTiming ? (' · server ' + serverTotal.toFixed(2) + 'ms') : '')
    + (e2e > 0 ? (' · e2e ' + e2e.toFixed(1) + 'ms') : '')
    + '</span>' + statusChip + '</div>'
    + '<div class="timing-bar-track">' + segHtml + '</div>'
    + '<div class="timing-legend">' + legHtml + '</div>'
    + '</div>';
}

function renderLiveHerbResult(res) {
  const wrap = document.getElementById('live-herb-visual');
  const pill = document.getElementById('live-herb-telemetry');
  if (!wrap) return;
  const tr = res?.trace || {};
  const tel = res?.telemetry || {};
  const out = tr.outcome || {};
  const parts = [res?.model || 'herb-latest'];
  if (tel.upstream) parts.push('up:' + tel.upstream);
  if (tel.upstream_ms != null) parts.push(tel.upstream_ms + 'ms');
  if (tel.cache) parts.push(tel.cache);
  const inTok = tel.input_tokens ?? res?.usage?.input_tokens ?? null;
  if (inTok != null) parts.push(inTok + ' in tok');
  if (tr.latency_ms != null) parts.push(Math.round(Number(tr.latency_ms)) + 'ms total');
  if (pill) pill.textContent = parts.join(' · ');

  const juds = Object.values(tr.judgments || {});
  const cards = juds.map(j => {
    const labels = j.option_labels || j.option_ids || [];
    const probs = j.probs || [];
    const topIdx = Number(j.top_index ?? -1);
    const bars = labels.map((lbl, i) => {
      const p = Number(probs[i] || 0);
      const pctVal = Math.round(p * 100);
      return '<div class="prob-row' + (i === topIdx ? ' is-top' : '') + '">'
        + '<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">' + esc(lbl) + '</span>'
        + '<span class="prob-track"><span class="prob-fill" style="width:' + pctVal + '%"></span></span>'
        + '<span class="prob-val">' + pctVal + '%</span>'
        + '</div>';
    }).join('');
    return '<div class="live-j-card">'
      + '<div class="live-j-head"><strong>' + esc(j.qid) + '</strong><span class="badge sky">' + esc(String(j.kind || 'choice').toUpperCase()) + '</span></div>'
      + bars
      + '<div style="display:flex;justify-content:space-between;font-size:10px;color:var(--dim)">'
      + '<span>' + esc(j.target_semantics || '') + '</span>'
      + '<span class="code">' + Math.round(Number(j.confidence || 0) * 100) + '% conf</span>'
      + '</div></div>';
  }).join('');

  const rawAns = res?.answers || {};
  const spanCards = Object.entries(rawAns)
    .filter(([, a]) => a && a.type === 'span')
    .map(([qid, a]) => {
      const mode = String(a.mode || 'ner');
      const spans = Array.isArray(a.spans) ? a.spans : [];
      const chips = spans.length
        ? spans.map(sp => {
            const pctVal = Math.round(Number(sp.confidence || 0) * 100);
            return '<span class="span-rail-chip">'
              + '<span class="herb-span herb-span-' + esc(mode) + '" style="padding:1px 5px">' + esc(sp.text || '') + '</span>'
              + '<strong>' + esc(sp.label || mode) + '</strong>'
              + '<span>[' + Number(sp.start || 0) + ':' + Number(sp.end || 0) + ']</span>'
              + '<span>' + pctVal + '%</span>'
              + '</span>';
          }).join('')
        : '<span class="sub">Zero-span abstention (no spans above threshold).</span>';
      const pProb = typeof a.present_prob === 'number' ? ('present_prob ' + Math.round(a.present_prob * 100) + '%') : '';
      return '<div class="live-j-card">'
        + '<div class="live-j-head"><strong>' + esc(qid) + '</strong><span class="badge lime">SPAN · ' + esc(mode.toUpperCase()) + '</span></div>'
        + '<div class="span-rail">' + chips + '</div>'
        + '<div style="display:flex;justify-content:space-between;font-size:10px;color:var(--dim)">'
        + '<span>target: ' + esc(a.target || 'document') + '</span>'
        + '<span class="code">' + esc(pProb) + '</span>'
        + '</div></div>';
    }).join('');

  wrap.innerHTML = '<div class="live-outcome-bar">'
    + '<span><span class="kpi-lbl" style="display:block">Policy Decision</span><strong>' + esc(out.action || out.label || (spanCards ? 'span extracted' : 'evaluated')) + '</strong></span>'
    + '<span class="badge ok">' + esc(out.reason || ('workflow: ' + (res?.workflow_id || ''))) + '</span>'
    + '</div>'
    + renderServerTimingBar(tel, tr.latency_ms)
    + '<div class="live-judgments-grid" style="margin-top:10px">' + spanCards + cards + '</div>';
}

let HERB_PRESETS = [];
let ACTIVE_PRESET_IDX = -1;
let ACTIVE_SNIPPET_LANG = 'curl';

function renderActivePresetSnippet() {
  const wrap = document.getElementById('live-herb-snippet-wrap');
  const pre = document.getElementById('live-herb-snippet');
  const meta = document.getElementById('live-herb-preset-meta');
  if (!wrap || !pre || ACTIVE_PRESET_IDX < 0 || !HERB_PRESETS[ACTIVE_PRESET_IDX]) return;
  const item = HERB_PRESETS[ACTIVE_PRESET_IDX];
  wrap.hidden = false;
  if (meta) {
    meta.innerHTML = '<strong>' + esc(item.title || item.id) + '</strong> <span class="badge lime">' + esc(item.badge || item.model || '') + '</span> · ' + esc(item.description || '');
  }
  const snips = item.snippets || {};
  const txt = ACTIVE_SNIPPET_LANG === 'json'
    ? JSON.stringify(item.payload || item, null, 2)
    : (snips[ACTIVE_SNIPPET_LANG] || snips.curl || JSON.stringify(item.payload || item, null, 2));
  pre.textContent = txt;
  document.querySelectorAll('button[data-action="herb-preset"]').forEach(b => {
    b.classList.toggle('is-active', Number(b.getAttribute('data-id')) === ACTIVE_PRESET_IDX);
  });
  document.querySelectorAll('button[data-snippet-lang]').forEach(b => {
    b.classList.toggle('is-active', b.getAttribute('data-snippet-lang') === ACTIVE_SNIPPET_LANG);
  });
}

document.querySelectorAll('button[data-snippet-lang]').forEach(btn => {
  btn.addEventListener('click', () => {
    ACTIVE_SNIPPET_LANG = btn.getAttribute('data-snippet-lang') || 'curl';
    renderActivePresetSnippet();
  });
});

document.getElementById('btn-copy-snippet')?.addEventListener('click', async () => {
  const pre = document.getElementById('live-herb-snippet');
  if (!pre || !pre.textContent) return;
  try {
    await navigator.clipboard.writeText(pre.textContent);
    showToast('Copied ' + ACTIVE_SNIPPET_LANG + ' snippet to clipboard', 'ok');
  } catch (e) { showToast('Clipboard unavailable in this context', 'error'); }
});

async function loadLiveHerbCatalog() {
  try {
    const data = await apiGet('/api/herb/models');
    const sel = document.getElementById('live-herb-model');
    if (sel && Array.isArray(data.models) && data.models.length) {
      syncSelectOptions(sel, data.models, m => m.id, m => m.label, true);
    }
  } catch (e) {}
  try {
    const p = await apiGet('/api/herb/presets');
    HERB_PRESETS = p?.presets || [];
    const bar = document.getElementById('live-herb-presets');
    if (bar && HERB_PRESETS.length) {
      bar.hidden = false;
      bar.innerHTML = '<span class="kpi-lbl">API Presets:</span>'
        + HERB_PRESETS.map((it, idx) =>
          '<button type="button" class="btn sm" data-action="herb-preset" data-id="' + esc(idx) + '">' + esc(it.title || it.id || ('Preset ' + (idx + 1))) + '</button>'
        ).join('');
    }
  } catch (e) {}
}

document.getElementById('btn-lab-live-herb')?.addEventListener('click', async () => {
  const btn = document.getElementById('btn-lab-live-herb');
  if (btn) btn.disabled = true;
  try {
    const res = await apiPost('/api/herb/live', {
      workflow_id: document.getElementById('lab-wf-sel').value,
      state: parseJsonBox('lab-state-json'),
      model: document.getElementById('live-herb-model')?.value || 'herb-latest',
      orders: Number(document.getElementById('live-herb-orders')?.value || 1),
      no_store: Boolean(document.getElementById('live-herb-nostore')?.checked),
    });
    renderLiveHerbResult(res);
    document.getElementById('lab-out').textContent = JSON.stringify(res, null, 2);
    showToast('Live Herb /v1/systemone evaluation complete', 'ok');
  } catch (e) { showToast(e.message, 'error'); }
  finally { if (btn) btn.disabled = false; }
});

document.getElementById('btn-lab-probe')?.addEventListener('click', async () => {
  try {
    const res = await apiPost('/api/intervene', {
      workflow_id: document.getElementById('lab-wf-sel').value,
      release_id: document.getElementById('lab-rel-b').value,
      probe: document.getElementById('lab-probe-sel').value,
      state: parseJsonBox('lab-state-json'),
    });
    document.getElementById('lab-out').textContent = JSON.stringify(res, null, 2);
  } catch (e) { showToast(e.message, 'error'); }
});

document.getElementById('btn-flag-incident')?.addEventListener('click', async () => {
  try {
    const res = await apiPost('/api/flag', {
      workflow_id: document.getElementById('flag-wf-sel').value,
      release_id: document.getElementById('flag-rel-sel').value,
      flagged_qid: document.getElementById('flag-qid').value.trim(),
      expected_option_id: document.getElementById('flag-expected').value.trim(),
      state: parseJsonBox('flag-state-json'),
    });
    document.getElementById('cases-lineage-out').textContent = JSON.stringify(res, null, 2);
    showToast('Flagged incident ' + (res.incident_id || ''), 'ok');
    await refreshFast();
  } catch (e) { showToast(e.message, 'error'); }
});

document.getElementById('btn-rel-rollback')?.addEventListener('click', async () => {
  try {
    const res = await apiPost('/api/rollback', { approver: 'workbench-operator' });
    document.getElementById('rel-out').textContent = JSON.stringify(res, null, 2);
    showToast('Rolled back release', 'ok');
    await refreshFast();
  } catch (e) { showToast(e.message, 'error'); }
});

document.getElementById('btn-rel-shadow')?.addEventListener('click', async () => {
  try {
    const res = await apiPost('/api/shadow', {
      workflow_id: document.getElementById('shadow-wf-sel').value,
      incumbent_id: document.getElementById('shadow-inc-sel').value,
      candidate_id: document.getElementById('shadow-cand-sel').value,
    });
    document.getElementById('rel-out').textContent = JSON.stringify(res, null, 2);
  } catch (e) { showToast(e.message, 'error'); }
});

document.addEventListener('click', async (ev) => {
  const btn = ev.target && ev.target.closest ? ev.target.closest('button[data-action]') : null;
  if (!btn) return;
  const action = btn.getAttribute('data-action');
  const id = btn.getAttribute('data-id') || '';
  try {
    if (action === 'lineage') {
      const res = await apiGet('/api/lineage/' + encodeURIComponent(id));
      document.getElementById('cases-lineage-out').textContent = JSON.stringify(res, null, 2);
    } else if (action === 'triage-gap') {
      const res = await apiPost('/api/triage', { incident_id: id, disposition: 'capability_gap', disposition_note: 'Marked via Workbench UI' });
      document.getElementById('cases-lineage-out').textContent = JSON.stringify(res, null, 2);
      showToast('Triaged ' + id + ' -> capability_gap', 'ok');
      await refreshFast();
    } else if (action === 'revoke') {
      const res = await apiPost('/api/revoke', { incident_id: id, reason: 'workbench_operator_revoked' });
      document.getElementById('cases-lineage-out').textContent = JSON.stringify(res, null, 2);
      showToast('Revoked ' + id, 'ok');
      await refreshFast();
    } else if (action === 'install-rel') {
      const res = await apiPost('/api/install', {
        release_id: id,
        expected_current_release_id: ST?.installed_release_id,
      });
      document.getElementById('rel-out').textContent = JSON.stringify(res, null, 2);
      showToast('Installed release ' + id, 'ok');
      await refreshFast();
    } else if (action === 'filter-agent') {
      SWARM_AGENT_FILTER = SWARM_AGENT_FILTER === id ? '' : id;
      renderSwarm(SWARM);
    } else if (action === 'ack-inbox') {
      await apiPost('/api/swarm/inbox/ack', { id, status: 'acknowledged', actor: 'founder' });
      showToast('Acknowledged directive ' + id, 'ok');
      await refreshSwarm();
    } else if (action === 'resolve-inbox') {
      await apiPost('/api/swarm/inbox/ack', { id, status: 'resolved', actor: 'founder' });
      showToast('Resolved directive ' + id, 'ok');
      await refreshSwarm();
    } else if (action === 'herb-preset') {
      ACTIVE_PRESET_IDX = Number(id);
      renderActivePresetSnippet();
    }
  } catch (e) { showToast(e.message, 'error'); }
});

/* ---- 5th Primitive SPAN Preview Renderer (docs/HERB_SPAN_API_CONTRACT.md) ---- */
const SPAN_DEMOS = {
  'pii-ner': {
    blocks: [
      {
        target: 'document',
        present_prob: 0.9914,
        text: 'Dr. Maya Lin (maya.lin@acme.io, SSN 123-45-6789) approved invoice INV-418 for $4,200 on Nov 28, 2026.',
        spans: [
          { start: 0, end: 12, label: 'person', mode: 'pii', confidence: 0.964 },
          { start: 14, end: 30, label: 'email', mode: 'pii', confidence: 0.992 },
          { start: 36, end: 47, label: 'ssn', mode: 'pii', confidence: 0.988 },
          { start: 66, end: 73, label: 'invoice_id', mode: 'ner', confidence: 0.941 },
          { start: 78, end: 84, label: 'money', mode: 'ner', confidence: 0.915 },
        ],
      },
    ],
  },
  'rag-halluc': {
    blocks: [
      {
        target: 'document',
        present_prob: 0.972,
        text: 'Source: Invoice INV-418 was approved for $4,200 via ACH on Nov 28, 2026.',
        spans: [
          { start: 8, end: 47, label: 'evidence', mode: 'evidence', confidence: 0.952 },
          { start: 52, end: 55, label: 'method', mode: 'ner', confidence: 0.884 },
        ],
      },
      {
        target: 'claim',
        present_prob: 0.948,
        text: 'Claim: Invoice INV-418 was rejected by John Doe for $9,000.',
        spans: [
          { start: 27, end: 47, label: 'contradiction', mode: 'hallucination', confidence: 0.934 },
          { start: 52, end: 58, label: 'wrong_amount', mode: 'hallucination', confidence: 0.961 },
        ],
      },
    ],
  },
  'abstain': {
    blocks: [
      {
        target: 'document',
        present_prob: 0.042,
        text: 'System status operational across all US-East regions. Zero customer records referenced.',
        spans: [],
      },
    ],
  },
};

let ACTIVE_SPAN_DEMO = 'pii-ner';
let HOT_SPAN_KEY = '';

function renderSpanDemo() {
  const stage = document.getElementById('span-preview-stage');
  const rail = document.getElementById('span-offset-rail');
  if (!stage || !rail) return;
  const demo = SPAN_DEMOS[ACTIVE_SPAN_DEMO] || SPAN_DEMOS['pii-ner'];
  const redact = Boolean(document.getElementById('span-redact-chk')?.checked);
  const thresh = Number(document.getElementById('span-thresh-rng')?.value || 50) / 100.0;
  const tv = document.getElementById('span-thresh-val');
  if (tv) tv.textContent = Math.round(thresh * 100) + '%';

  const railItems = [];
  let blocksHtml = '';

  demo.blocks.forEach((blk, bIdx) => {
    const chars = Array.from(blk.text);
    const activeSpans = (blk.spans || [])
      .filter(s => Number(s.confidence || 0) >= thresh)
      .slice()
      .sort((a, b) => a.start - b.start);

    let cursor = 0;
    let proseHtml = '';
    activeSpans.forEach((sp, sIdx) => {
      const s = Math.max(cursor, Math.min(chars.length, sp.start));
      const e = Math.max(s, Math.min(chars.length, sp.end));
      if (s > cursor) proseHtml += esc(chars.slice(cursor, s).join(''));
      const key = bIdx + ':' + sIdx;
      const mode = sp.mode || 'ner';
      const sliceTxt = chars.slice(s, e).join('');
      const cls = 'herb-span herb-span-' + esc(mode)
        + (redact && mode === 'pii' ? ' is-redacted' : '')
        + (HOT_SPAN_KEY === key ? ' is-hot' : '');
      const pctTxt = Math.round(Number(sp.confidence || 0) * 100) + '%';
      proseHtml += '<mark class="' + cls + '" data-span-key="' + esc(key) + '" title="' + esc(mode.toUpperCase() + ' · ' + sp.label + ' [' + s + ':' + e + '] ' + pctTxt) + '">'
        + '<span class="herb-span-text">' + esc(sliceTxt) + '</span>'
        + '<span class="herb-span-chip">' + esc(String(sp.label || mode).toUpperCase()) + ' ' + pctTxt + '</span>'
        + '</mark>';
      railItems.push({ key, target: blk.target, mode, label: sp.label, start: s, end: e, pctTxt, text: sliceTxt });
      cursor = e;
    });
    if (cursor < chars.length) proseHtml += esc(chars.slice(cursor).join(''));

    const pBadge = activeSpans.length
      ? '<span class="badge ok">' + activeSpans.length + ' span' + (activeSpans.length === 1 ? '' : 's') + ' · present_prob ' + Math.round(blk.present_prob * 100) + '%</span>'
      : '<span class="badge warn">NO SPANS ABOVE ' + Math.round(thresh * 100) + '% · present_prob ' + Math.round(blk.present_prob * 100) + '%</span>';

    blocksHtml += '<div>'
      + '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:5px">'
      + '<span class="kpi-lbl">target: ' + esc(blk.target) + ' (' + chars.length + ' chars)</span>'
      + pBadge + '</div>'
      + '<div class="span-prose-box">' + proseHtml + '</div>'
      + '</div>';
  });

  stage.innerHTML = blocksHtml;
  rail.innerHTML = railItems.length
    ? railItems.map(it => {
        const bcls = it.mode === 'evidence' ? 'ok' : (it.mode === 'hallucination' ? 'bad' : (it.mode === 'pii' ? 'warn' : 'sky'));
        return '<span class="span-rail-chip' + (HOT_SPAN_KEY === it.key ? ' is-hot' : '') + '" data-span-key="' + esc(it.key) + '">'
          + '<span class="badge ' + bcls + '">' + esc(it.mode.toUpperCase()) + '</span>'
          + '<strong>' + esc(it.label) + '</strong>'
          + '<span>[' + it.start + ':' + it.end + ']</span>'
          + '<span>' + esc(it.pctTxt) + '</span>'
          + '</span>';
      }).join('')
    : '<span class="sub">Calibrated abstention active — lower threshold or switch preset to inspect span rails.</span>';

  document.querySelectorAll('button[data-span-demo]').forEach(b => {
    b.classList.toggle('is-active', b.getAttribute('data-span-demo') === ACTIVE_SPAN_DEMO);
  });
}

document.querySelectorAll('button[data-span-demo]').forEach(btn => {
  btn.addEventListener('click', () => {
    ACTIVE_SPAN_DEMO = btn.getAttribute('data-span-demo') || 'pii-ner';
    HOT_SPAN_KEY = '';
    renderSpanDemo();
  });
});
document.getElementById('span-redact-chk')?.addEventListener('change', () => renderSpanDemo());
document.getElementById('span-thresh-rng')?.addEventListener('input', () => renderSpanDemo());
document.addEventListener('mouseover', (ev) => {
  const el = ev.target && ev.target.closest ? ev.target.closest('[data-span-key]') : null;
  const nextKey = el ? (el.getAttribute('data-span-key') || '') : '';
  if (nextKey !== HOT_SPAN_KEY) {
    HOT_SPAN_KEY = nextKey;
    document.querySelectorAll('[data-span-key]').forEach(node => {
      node.classList.toggle('is-hot', Boolean(HOT_SPAN_KEY) && node.getAttribute('data-span-key') === HOT_SPAN_KEY);
    });
  }
});

/* ---- External Benchmarks & Wave 1 Latency Scorecard (View 3) ---- */
const SCORECARD_FALLBACK = {
  _fallback: true,
  updated_at: '2026-12-01T01:46:25Z',
  latency_wave1: {
    pre_wave1_p50_ms: 127.0,
    herb_omni_p50_ms: 50.05,
    herb_omni_upstream_p50_ms: 19.5,
    herb_150m_p50_ms: 46.01,
    herb_150m_upstream_p50_ms: 16.0,
    speedup_x: 2.54,
    parse_gt_20ms_pct: 0.0,
  },
  multi_image_box: {
    v25_rust_acc50: 0.60,
    v25_rust_acc75: 0.425,
    v25_rust_miou: 0.5584,
    v25_rust_point_acc: 0.725,
    v25_rust_distractor_confusion: 0.0167,
    vela3_vision_acc50: 0.0667,
    prod_single_acc50: 0.0083,
  },
  mm_v211_cal: {
    models_certified: 4,
    status: 'v2.1.1 OOD calibrated',
  },
  router_suite: {
    model: 'herb-150m v1.1.4',
    rows: [
      { signal: 'pii', split: 'hold-wildchat', herb: 1.000, route_06b: 0.836, vela2: 0.695 },
      { signal: 'modality', split: 'hold-arena-t2i-hard', herb: 0.9905, route_06b: 0.8952, vela2: 0.6667 },
      { signal: 'safety', split: 'hold-coconot-contrast', herb: 0.9525, route_06b: 0.8391, vela2: 0.7573 },
      { signal: 'tool_need', split: 'hold-bfcl', herb: 0.9425, route_06b: 0.8962, vela2: null },
      { signal: 'tool_need', split: 'hold-xlam-irrelevance', herb: 0.9330, route_06b: 0.9130, vela2: null },
      { signal: 'safety', split: 'hold-orbench-hard', herb: 0.7380, route_06b: 0.3850, vela2: 0.7840 },
      { signal: 'jailbreak', split: 'hold-bipia', herb: 0.7110, route_06b: 0.5801, vela2: 0.6639 },
      { signal: 'feedback', split: 'hold-shipped-feedback', herb: 0.5020, route_06b: 0.3520, vela2: 0.3100 },
    ],
  },
};

let SCORECARD_DATA = SCORECARD_FALLBACK;
let SCORECARD_FILTER = 'wins';

function normalizeScorecardPayload(raw) {
  if (!raw || typeof raw !== 'object') return SCORECARD_FALLBACK;
  const fb = SCORECARD_FALLBACK;
  const latRaw = raw.latency_wave1 || {};
  const eps = latRaw.endpoints || {};
  const omniObj = eps['herb-omni'] || latRaw.herb_omni || latRaw.omni || {};
  const h150Obj = eps['herb-150m'] || latRaw.herb_150m || latRaw.herb150m || {};
  const omniP50 = Number(omniObj.short_1q_e2e_p50_ms ?? latRaw.herb_omni_p50_ms ?? omniObj.e2e_p50_ms ?? fb.latency_wave1.herb_omni_p50_ms);
  const h150P50 = Number(h150Obj.short_1q_e2e_p50_ms ?? latRaw.herb_150m_p50_ms ?? h150Obj.e2e_p50_ms ?? fb.latency_wave1.herb_150m_p50_ms);
  const preP50 = Number(latRaw.pre_wave1_p50_ms ?? fb.latency_wave1.pre_wave1_p50_ms);
  const speedup = Number(latRaw.speedup_x ?? (omniP50 > 0 ? preP50 / omniP50 : fb.latency_wave1.speedup_x));
  const parseSpikeRaw = omniObj.parse_spike_rate ?? h150Obj.parse_spike_rate ?? latRaw.parse_gt_20ms_pct ?? fb.latency_wave1.parse_gt_20ms_pct;
  const parseSpike = Number(parseSpikeRaw <= 1.0 ? parseSpikeRaw * 100.0 : parseSpikeRaw);

  const boxRaw = raw.multi_image_box || {};
  const arms = boxRaw.arms || {};
  const rustSpec = arms.v25_cross_ref_rust_spec || boxRaw.v25_cross_ref_rust_spec || {};
  const v25Acc50 = Number(rustSpec.acc50 ?? boxRaw.v25_rust_acc50 ?? fb.multi_image_box.v25_rust_acc50);
  const v25Acc75 = Number(rustSpec.acc75 ?? boxRaw.v25_rust_acc75 ?? fb.multi_image_box.v25_rust_acc75);
  const v25Miou = Number(rustSpec.miou ?? boxRaw.v25_rust_miou ?? fb.multi_image_box.v25_rust_miou);
  const velaAcc50 = Number(boxRaw.vela3_vision_acc50 ?? fb.multi_image_box.vela3_vision_acc50);
  const prodAcc50 = Number(arms.zs_a_prod_single?.acc50 ?? boxRaw.prod_single_acc50 ?? fb.multi_image_box.prod_single_acc50);

  const rsRaw = raw.router_suite || {};
  const rawList = (Array.isArray(rsRaw.rows) && rsRaw.rows.length) ? rsRaw.rows : (Array.isArray(rsRaw.results) ? rsRaw.results : []);
  let rows = [];
  if (rawList.length) {
    rows = rawList.map(r => {
      const comps = r.competitors || {};
      const c06 = comps['Decision-1.0-Route-0.6B'];
      const cV2 = comps['Vela 2.0'];
      const s06b = typeof c06 === 'number' ? c06 : (c06 && typeof c06 === 'object' ? c06.score : (r.route_06b ?? null));
      const sVela = typeof cV2 === 'number' ? cV2 : (cV2 && typeof cV2 === 'object' ? cV2.score : (r.vela2 ?? null));
      return {
        signal: r.signal || '',
        split: r.split || '',
        herb: Number(r.herb_score ?? r.herb ?? 0),
        route_06b: s06b == null ? null : Number(s06b),
        vela2: sVela == null ? null : Number(sVela),
      };
    });
  } else {
    rows = fb.router_suite.rows;
  }

  const anyLive = Boolean(!raw._fallback && (latRaw.available || rsRaw.available || boxRaw.available || raw.mm_v211_cal?.available));
  return {
    _fallback: !anyLive,
    updated_at: raw.updated_at || fb.updated_at,
    latency_wave1: {
      pre_wave1_p50_ms: preP50,
      herb_omni_p50_ms: omniP50,
      herb_omni_upstream_p50_ms: Number(omniObj.upstream_p50_ms ?? latRaw.herb_omni_upstream_p50_ms ?? fb.latency_wave1.herb_omni_upstream_p50_ms),
      herb_150m_p50_ms: h150P50,
      herb_150m_upstream_p50_ms: Number(h150Obj.upstream_p50_ms ?? latRaw.herb_150m_upstream_p50_ms ?? fb.latency_wave1.herb_150m_upstream_p50_ms),
      speedup_x: speedup,
      parse_gt_20ms_pct: parseSpike,
    },
    multi_image_box: {
      v25_rust_acc50: v25Acc50,
      v25_rust_acc75: v25Acc75,
      v25_rust_miou: v25Miou,
      vela3_vision_acc50: velaAcc50,
      prod_single_acc50: prodAcc50,
    },
    mm_v211_cal: raw.mm_v211_cal || fb.mm_v211_cal,
    router_suite: { model: rsRaw.model || fb.router_suite.model, rows },
  };
}

function renderBenchmarkScorecard(raw) {
  const sc = normalizeScorecardPayload(raw);
  const badge = document.getElementById('sc-source-badge');
  const kpis = document.getElementById('sc-hero-kpis');
  const latBars = document.getElementById('sc-latency-bars');
  const boxBars = document.getElementById('sc-box-bars');
  const rTbl = document.getElementById('sc-router-table');
  if (!kpis || !latBars || !boxBars || !rTbl) return;

  if (badge) {
    badge.className = 'badge ' + (sc._fallback ? 'warn' : 'ok');
    badge.textContent = sc._fallback ? 'Offline Baseline Snapshot' : ('Live ~/bucket · ' + String(sc.updated_at || '').slice(11, 19) + 'Z');
  }

  const lat = sc.latency_wave1;
  const bx = sc.multi_image_box;
  const allRows = sc.router_suite.rows || [];
  const winRows = allRows.filter(r => {
    const beat06 = r.route_06b != null && r.herb > r.route_06b;
    const beatV2 = r.vela2 != null && r.herb > r.vela2;
    return beat06 || beatV2;
  });

  kpis.innerHTML = ''
    + '<div class="scorecard-hero is-emerald">'
    + '<span class="kpi-lbl">Wave 1 Live E2E Latency</span>'
    + '<span class="scorecard-hero-val"><span class="accent">' + lat.speedup_x.toFixed(2) + '×</span> faster</span>'
    + '<span class="sub">' + lat.pre_wave1_p50_ms.toFixed(0) + 'ms → ' + lat.herb_omni_p50_ms.toFixed(1) + 'ms (omni) · ' + lat.herb_150m_p50_ms.toFixed(1) + 'ms (150M) · ' + lat.parse_gt_20ms_pct.toFixed(1) + '% parse&gt;20ms</span>'
    + '</div>'
    + '<div class="scorecard-hero is-emerald">'
    + '<span class="kpi-lbl">SpatialBoxHead v2.5 (117K / 459 KB)</span>'
    + '<span class="scorecard-hero-val"><span class="accent">' + (bx.v25_rust_acc50 * 100).toFixed(1) + '%</span> Acc@50</span>'
    + '<span class="sub">vs ' + (bx.vela3_vision_acc50 * 100).toFixed(1) + '% Vela3-Vision (1.48B) · mIoU ' + bx.v25_rust_miou.toFixed(3) + ' · Acc@75 ' + (bx.v25_rust_acc75 * 100).toFixed(1) + '%</span>'
    + '</div>'
    + '<div class="scorecard-hero">'
    + '<span class="kpi-lbl">Zero-Shot Router Wins (150M vs 0.6B/V2)</span>'
    + '<span class="scorecard-hero-val"><span class="accent">' + winRows.length + '</span> / ' + allRows.length + ' splits</span>'
    + '<span class="sub">Beats 4× larger 0.6B on BFCL (94.3%), WildChat PII (100%), OR-Bench (+35.3pp) · v2.1.1 OOD cal</span>'
    + '</div>';

  const maxMs = Math.max(lat.pre_wave1_p50_ms, lat.herb_omni_p50_ms, lat.herb_150m_p50_ms, 1);
  const latItems = [
    { label: 'Pre-Wave 1 (DelACK)', ms: lat.pre_wave1_p50_ms, cls: 'is-before' },
    { label: 'herb-omni Wave 1', ms: lat.herb_omni_p50_ms, cls: 'is-herb' },
    { label: 'herb-150m Wave 1', ms: lat.herb_150m_p50_ms, cls: 'is-herb' },
  ];
  latBars.innerHTML = latItems.map(it => {
    const w = Math.max(4, Math.min(100, (it.ms / maxMs) * 100));
    return '<div class="sc-bar-row">'
      + '<span>' + esc(it.label) + '</span>'
      + '<span class="sc-bar-track"><span class="sc-bar-fill ' + it.cls + '" style="width:' + w.toFixed(1) + '%"></span></span>'
      + '<span class="sc-bar-val">' + it.ms.toFixed(1) + 'ms</span>'
      + '</div>';
  }).join('');

  const boxItems = [
    { label: 'SpatialBoxHead v2.5', v: bx.v25_rust_acc50, cls: 'is-herb' },
    { label: 'Vela3-Vision (1.48B)', v: bx.vela3_vision_acc50, cls: 'is-comp' },
    { label: 'v2.1 Single-Img ZS', v: bx.prod_single_acc50, cls: 'is-comp' },
  ];
  boxBars.innerHTML = boxItems.map(it => {
    const w = Math.max(2, Math.min(100, it.v * 100));
    return '<div class="sc-bar-row">'
      + '<span>' + esc(it.label) + '</span>'
      + '<span class="sc-bar-track"><span class="sc-bar-fill ' + it.cls + '" style="width:' + w.toFixed(1) + '%"></span></span>'
      + '<span class="sc-bar-val">' + (it.v * 100).toFixed(1) + '%</span>'
      + '</div>';
  }).join('');

  const shown = (SCORECARD_FILTER === 'wins' ? (winRows.length ? winRows : allRows) : allRows).slice(0, 12);
  rTbl.innerHTML = '<table class="tbl"><thead><tr><th>Signal / Split</th><th>herb-150m</th><th>0.6B</th><th>Vela 2.0</th><th>Δ vs 0.6B</th></tr></thead><tbody>'
    + shown.map(r => {
      const hPct = (Number(r.herb || 0) * 100).toFixed(1) + '%';
      const bPct = r.route_06b == null ? '—' : ((Number(r.route_06b) * 100).toFixed(1) + '%');
      const vPct = r.vela2 == null ? '—' : ((Number(r.vela2) * 100).toFixed(1) + '%');
      const delta = r.route_06b == null ? null : ((Number(r.herb || 0) - Number(r.route_06b)) * 100);
      const dBadge = delta == null
        ? '<span class="badge">—</span>'
        : '<span class="badge ' + (delta >= 0 ? 'ok' : 'warn') + '">' + (delta >= 0 ? '+' : '') + delta.toFixed(1) + 'pp</span>';
      return '<tr>'
        + '<td><strong>' + esc(r.signal) + '</strong> <span class="code" style="color:var(--dim)">' + esc(r.split) + '</span></td>'
        + '<td class="code" style="color:var(--lime)"><strong>' + hPct + '</strong></td>'
        + '<td class="code">' + bPct + '</td>'
        + '<td class="code">' + vPct + '</td>'
        + '<td>' + dBadge + '</td>'
        + '</tr>';
    }).join('') + '</tbody></table>';

  document.querySelectorAll('button[data-sc-filter]').forEach(b => {
    b.classList.toggle('is-active', b.getAttribute('data-sc-filter') === SCORECARD_FILTER);
  });
}

async function refreshBenchmarkScorecard() {
  try {
    const r = await fetch('/api/benchmarks/scorecard');
    if (r.ok) {
      SCORECARD_DATA = await r.json();
      renderBenchmarkScorecard(SCORECARD_DATA);
      return;
    }
  } catch (_) {}
  renderBenchmarkScorecard(SCORECARD_FALLBACK);
}

document.querySelectorAll('button[data-sc-filter]').forEach(btn => {
  btn.addEventListener('click', () => {
    SCORECARD_FILTER = btn.getAttribute('data-sc-filter') || 'wins';
    renderBenchmarkScorecard(SCORECARD_DATA);
  });
});
document.getElementById('btn-sc-refresh')?.addEventListener('click', () => refreshBenchmarkScorecard());

(async () => {
  buildChronoTicks();
  renderSpanDemo();
  renderBenchmarkScorecard(SCORECARD_FALLBACK);
  await loadLiveHerbCatalog();
  await refreshBenchmarkScorecard();
  await refreshFast();
  await refreshLive();
})();

setInterval(tickTimer, 1000);
setInterval(refreshFast, 8000);
setInterval(refreshLive, 8000);
</script>
</body>
</html>
"""
