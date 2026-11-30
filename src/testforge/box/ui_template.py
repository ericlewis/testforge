"""Purely Observational, Monumental, Symbolic Single-Screen Instrument for Tern / TestForge."""

WORKBENCH_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>TestForge — TypeSafe-in-a-Box Decision Lab</title>
<style>
  :root {
    --bg: #000000;
    --surface: rgba(28, 28, 30, 0.72);
    --well: #141416;
    --fg: #ffffff;
    --muted: rgba(235, 235, 245, 0.64);
    --dim: rgba(235, 235, 245, 0.38);
    --cyan: #0A84FF;
    --sky: #5AC8FA;
    --violet: #BF5AF2;
    --ok: #30D158;
    --warn: #FF9F0A;
    --bad: #FF453A;
    --rounded: ui-rounded, "SF Pro Rounded", -apple-system, BlinkMacSystemFont, "Helvetica Neue", sans-serif;
    --sans: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "Helvetica Neue", sans-serif;
    --mono: ui-monospace, "SF Mono", Menlo, monospace;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    width: 100%; height: 100%;
    overflow: hidden;
    background:
      radial-gradient(620px 620px at 50% 40%, rgba(255, 255, 255, 0.032), transparent 70%),
      var(--bg);
    color: var(--fg);
    font-family: var(--sans);
    user-select: none;
    -webkit-font-smoothing: antialiased;
  }
  .mono { font-family: var(--rounded); font-variant-numeric: tabular-nums; }

  /* ---- Cupertino Minimal Corner Marks ---- */
  .corner-tl, .corner-tr {
    position: fixed; top: 14px; z-index: 20;
    display: flex; align-items: center; gap: 8px;
    font-size: 12.5px; color: var(--muted);
  }
  .corner-tl { left: 20px; }
  .corner-tr {
    right: 20px;
    background: var(--surface);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 999px;
    padding: 5px 11px;
    font-size: 11.5px;
    color: var(--muted);
  }

  .logo {
    width: 22px; height: 22px; border-radius: 6px;
    background: linear-gradient(145deg, #0A84FF, #5E5CE6);
    box-shadow: inset 0 0.5px 0 rgba(255, 255, 255, 0.35);
    display: grid; place-items: center;
    font-weight: 700; font-size: 11px; color: #ffffff;
    font-family: var(--rounded);
  }
  .brand { font-weight: 600; letter-spacing: -0.02em; color: rgba(255, 255, 255, 0.88); font-size: 13.5px; }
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

  /* ---- Centered Void Stage ---- */
  .stage {
    width: 100%; height: 100vh;
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    gap: 10px;
    padding: 36px 20px 14px;
  }

  /* ---- Monumental Chronograph Dial ---- */
  .dial-wrap {
    width: min(440px, 82vw, 50vh);
    aspect-ratio: 488 / 412;
  }

  /* ---- Integrated Bicompax Chronograph Complications ---- */
  .subdial-val { fill: #ffffff; font-size: 14.5px; font-weight: 600; font-family: var(--rounded); font-variant-numeric: tabular-nums; }
  .subdial-val.alert { fill: var(--bad); }
  .subdial-lbl { fill: rgba(235, 235, 245, 0.48); font-size: 7.5px; font-weight: 600; font-family: var(--sans); letter-spacing: 0.07em; }
  .seg-idle { animation: pulse-bar 1.5s infinite; }
  @keyframes pulse-bar { 0%, 100% { opacity: 1; } 50% { opacity: 0.45; } }

  /* ---- Live Telemetry & Suite Strips ---- */
  .cluster-strip {
    display: flex; flex-wrap: wrap; justify-content: center; gap: 7px;
    max-width: 980px; width: 100%;
  }
  .cluster-pill {
    display: flex; align-items: center; gap: 7px;
    padding: 5px 10px;
    border-radius: 11px;
    background: rgba(28, 28, 30, 0.56);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    font-size: 11.2px;
    color: var(--muted);
  }
  .cluster-pill strong { color: #ffffff; font-weight: 600; }
  .cluster-pill .cp-phase { color: var(--sky); font-weight: 600; }
  .suite-pill { background: rgba(20, 20, 24, 0.72); border-color: rgba(255, 255, 255, 0.10); }
  .suite-pill .sp-det { color: rgba(235, 235, 245, 0.46); font-size: 10.5px; }

  /* ---- Minimalist Observational Update Blurb ---- */
  .update-blurb {
    max-width: 680px;
    padding: 11px 18px;
    border-radius: 16px;
    background: rgba(28, 28, 30, 0.66);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    text-align: center;
    font-size: 12.5px;
    line-height: 1.48;
    letter-spacing: -0.01em;
    color: var(--muted);
  }
  .update-blurb strong { color: #ffffff; font-weight: 600; }
  .blurb-alert { color: #FF453A; font-weight: 600; }
</style>
</head>
<body>
  <div class="corner-tl">
    <div class="logo">H</div>
    <span class="brand">Herb</span>
  </div>

  <div class="corner-tr">
    <span id="hdr-dot" class="dot"></span>
    <span class="loop-mark">Fleet</span>
    <span id="hdr-gpu-ratio" class="mono">--/--</span>
    <span id="hdr-clock" class="mono"></span>
  </div>

  <main class="stage">
    <!-- CENTERPIECE: MULTI-RING CHRONOGRAPH DIAL -->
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

        <!-- Ring 1: Outer 270° Benchmark Arc (r = 186, 20.0 -> 48.0, 135° -> 405°) -->
        <path id="gauge-track" fill="none" stroke="rgba(10, 132, 255, 0.16)" stroke-width="10" stroke-linecap="round" />
        <path id="gauge-arc" fill="none" stroke="url(#gradBlue)" stroke-width="10" stroke-linecap="round" filter="url(#softGlow)" />
        <circle id="gauge-cap" cx="220" cy="220" r="4.5" fill="#ffffff" />

        <!-- Golden Target Notch @ 42.75 -->
        <line id="amber-tick" stroke="#FF9F0A" stroke-width="2.5" stroke-linecap="round" />
        <text id="amber-lbl" fill="#FF9F0A" font-size="11.5" font-weight="600" font-family="ui-rounded, 'SF Pro Rounded', -apple-system, sans-serif">42.75</text>

        <!-- Ring 2: 60-Tick Chronograph Watch Bezel & Live Primary RTX Cluster Sweep (r = 166) -->
        <circle cx="220" cy="220" r="166" fill="none" stroke="rgba(48, 209, 88, 0.14)" stroke-width="6.5" />
        <g id="chrono-ticks"></g>
        <path id="rtx-ring-arc" fill="none" stroke="url(#gradGreen)" stroke-width="6.5" stroke-linecap="round" />
        <circle id="rtx-ring-tip" cx="220" cy="54" r="3.2" fill="#ffffff" />

        <!-- Ring 3: Live Spark Karpo-31B v21_v10_s2 Data Ring (r = 148) -->
        <circle cx="220" cy="220" r="148" fill="none" stroke="rgba(191, 90, 242, 0.14)" stroke-width="4.5" />
        <path id="spark-ring-arc" fill="none" stroke="url(#gradPurple)" stroke-width="4.5" stroke-linecap="round" />
        <circle id="spark-ring-tip" cx="220" cy="72" r="2.4" fill="#ffffff" />

        <!-- Inner Dial Plate & Typography -->
        <circle cx="220" cy="220" r="138" fill="rgba(255,255,255,0.014)" stroke="rgba(255,255,255,0.055)" stroke-width="0.9" />
        <text x="220" y="114" text-anchor="middle" fill="rgba(235,235,245,0.30)" font-size="8.5" font-weight="600" letter-spacing="1.8">HERB-150M</text>

        <!-- Upper-Center Readout & 6:00 Chronograph Timer -->
        <text id="hero-score" x="220" y="166" text-anchor="middle" fill="#ffffff" font-size="52" font-weight="600" font-family="ui-rounded, 'SF Pro Rounded', -apple-system, sans-serif" letter-spacing="-1.5">--.--</text>
        <text id="hero-sub" x="220" y="188" text-anchor="middle" fill="rgba(235,235,245,0.52)" font-size="11.5" font-weight="500" font-family="-apple-system, 'SF Pro Text', sans-serif">Official DI 0.3</text>
        <text id="pulse-phase" x="220" y="210" text-anchor="middle" fill="#5AC8FA" font-size="10" font-weight="600" font-family="-apple-system, 'SF Pro Text', sans-serif" letter-spacing="0.9">CONNECTING</text>
        <text id="pulse-eta" x="220" y="335" text-anchor="middle" fill="#30D158" font-size="18.5" font-weight="600" font-family="ui-rounded, 'SF Pro Rounded', -apple-system, sans-serif">--:--</text>

        <!-- Integrated Bicompax Complications (8:00 32x RTX & 4:00 8x Spark) -->
        <g id="sub-rtx"></g>
        <g id="sub-spark"></g>
      </svg>
    </div>

    <!-- CLOUD + SPARK LIVE STRIP -->
    <div id="cluster-strip" class="cluster-strip"></div>

    <!-- HERB SUITE & EXPERIMENT STRIP -->
    <div id="suite-strip" class="cluster-strip"></div>

    <!-- OBSERVATIONAL UPDATE BLURB -->
    <div id="update-blurb" class="update-blurb"></div>
  </main>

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

async function apiGet(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error('HTTP ' + res.status);
  return res.json();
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

function renderDial(lb, st, live, offline) {
  const brief = live?.mission_brief || {};
  const soa = brief.state_of_affairs || {};
  const s150 = Number(lb?.best_150m?.decision_index ?? soa?.runway?.best_150m ?? 43.14);
  const goal = 42.75;
  const gap = s150 - goal;

  document.getElementById('gauge-track').setAttribute('d', arcPath(CX, CY, R_ARC, 135, 405));
  const deg150 = scoreToDeg(s150);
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

  document.getElementById('hero-score').textContent = s150.toFixed(2);
  document.getElementById('hero-sub').textContent = (gap >= 0 ? '+' + gap.toFixed(2) + ' past ' : gap.toFixed(2) + ' to ') + goal.toFixed(2);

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
  const cloudTotal = Number(soa.cloud_gpus_total ?? 33);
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

  renderSubDial('sub-rtx', 162, 266, rtxUnits.length ? rtxUnits : Array.from({length: 33}, () => ({kind:'reserved'})), avgRtx + '%', (rtxUnits.length || 33) + '× GPU', rtxActive === 0 && rtxUnits.length > 0);
  renderSubDial('sub-spark', 278, 266, sparkUnits.length ? sparkUnits : Array.from({length: 8}, () => ({kind:'reserved'})), spActive + '/' + (sparkUnits.length || 8), 'SPARK', false);
}

function renderClusterStrip(live) {
  const el = document.getElementById('cluster-strip');
  if (!el) return;
  const clusters = live?.mission_brief?.clusters || [];
  const aux = live?.mission_brief?.spark_aux || {};
  const sparks = live?.sparks || [];
  if (!clusters.length) {
    el.innerHTML = '';
    return;
  }
  let html = '';
  for (const c of clusters) {
    let dotCls = 'dot ' + esc(c.kind);
    if (!c.online) {
      dotCls = 'dot alert';
    } else if (c.kind === 'idle') {
      dotCls = 'dot standby';
    }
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
    : (spOn + '/' + spTot + ' online · bubbles GB10');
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
  if (!suite.length) {
    el.innerHTML = '';
    return;
  }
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
  const cloudTotal = Number(soa.cloud_gpus_total ?? 33);
  const pwrKw = Number(soa.total_power_kw || 0).toFixed(1);

  let s1Html = '';
  if (!live) {
    s1Html = 'Connecting to <strong>4× RTX PRO 6000</strong> (32 GPUs), <strong>RunPod 1× H100</strong>, and <strong>DGX Sparks</strong>.';
  } else {
    const activeCls = clusters.filter(c => c.kind !== 'idle');
    const standbyCls = clusters.filter(c => c.kind === 'idle' && c.online);
    const phases = activeCls.map(c => '<strong>' + esc(c.label) + '</strong> ' + esc(c.phase) + (c.eta_human && c.eta_human !== '--' ? ' (' + esc(c.eta_human) + ')' : '')).join(', ');
    const stbyTxt = standbyCls.length ? (' · ' + esc(standbyCls.map(c => c.label.split(' ')[0]).join('/')) + ' standby') : '';
    s1Html = '<strong>' + esc(cloudActive) + '/' + esc(cloudTotal) + '</strong> cloud GPUs active (' + esc(pwrKw) + ' kW): '
      + (phases || '<span class="blurb-alert">all cloud clusters idle</span>') + stbyTxt + '.';
  }

  const best150Score = Number(lb?.best_150m?.decision_index ?? 43.14);
  const goal = 42.75;
  const gap = best150Score - goal;
  const totalRuns = Number(lb?.total_official_runs ?? (lb?.entries || []).length ?? 0);
  const s2Html = 'Published <strong>Herb-150M v1.1.1</strong> holds <strong>' + best150Score.toFixed(2)
    + '</strong> DI 0.3 (+' + gap.toFixed(2) + ' past ' + goal.toFixed(2) + (totalRuns > 0 ? ', ' + esc(totalRuns) + ' runs' : '') + ').';

  el.innerHTML = s1Html + ' ' + s2Html;
}

let ST = null, LB = null, LIVE = null, LIVE_ERR = false;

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
}

async function refreshFast() {
  try {
    const [st, lb] = await Promise.all([apiGet('/api/state'), apiGet('/api/leaderboard')]);
    ST = st; LB = lb;
    bumpClock();
    redraw();
  } catch (e) {}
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

(async () => {
  buildChronoTicks();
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
