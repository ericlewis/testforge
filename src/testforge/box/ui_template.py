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
      radial-gradient(620px 620px at 50% 42%, rgba(255, 255, 255, 0.032), transparent 70%),
      var(--bg);
    color: var(--fg);
    font-family: var(--sans);
    user-select: none;
    -webkit-font-smoothing: antialiased;
  }
  .mono { font-family: var(--rounded); font-variant-numeric: tabular-nums; }

  /* ---- Cupertino Minimal Corner Marks ---- */
  .corner-tl, .corner-tr {
    position: fixed; top: 16px; z-index: 20;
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
  .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--ok); display: inline-block; }
  .dot.alert { background: var(--bad); animation: pulse-bad 1.4s infinite; }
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
    gap: 22px;
    padding: 44px 20px 24px;
  }

  /* ---- Monumental Symbolic Dial ---- */
  .dial-wrap {
    width: min(540px, 86vw, 68vh);
    aspect-ratio: 496 / 476;
  }
  .sym-node .sym-ring { transition: stroke 0.35s ease, filter 0.35s ease; }
  .sym-node.active-cyan .sym-ring { stroke: var(--sky); filter: drop-shadow(0 0 4px rgba(90,200,250,0.5)); }
  .sym-node.active-violet .sym-ring { stroke: var(--violet); filter: drop-shadow(0 0 4px rgba(191,90,242,0.5)); }
  .sym-node.active-ok .sym-ring { stroke: var(--ok); filter: drop-shadow(0 0 4px rgba(48,209,88,0.45)); }
  .sym-node.active-gold .sym-ring { stroke: var(--warn); filter: drop-shadow(0 0 4px rgba(255,159,10,0.5)); }
  .sym-node.dim .sym-ring { stroke: rgba(255, 255, 255, 0.12); }

  /* ---- Integrated Chronograph Complications ---- */
  .subdial-val { fill: #ffffff; font-size: 16.5px; font-weight: 600; font-family: var(--rounded); font-variant-numeric: tabular-nums; }
  .subdial-val.alert { fill: var(--bad); }
  .subdial-lbl { fill: rgba(235, 235, 245, 0.48); font-size: 8.5px; font-weight: 600; font-family: var(--sans); letter-spacing: 0.06em; }
  .seg-idle { animation: pulse-bar 1.5s infinite; }
  @keyframes pulse-bar { 0%, 100% { opacity: 1; } 50% { opacity: 0.45; } }

  /* ---- Minimalist Observational Update Blurb ---- */
  .update-blurb {
    max-width: 600px;
    padding: 12px 20px;
    border-radius: 18px;
    background: rgba(28, 28, 30, 0.66);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    text-align: center;
    font-size: 13px;
    line-height: 1.5;
    letter-spacing: -0.01em;
    color: var(--muted);
  }
  .update-blurb strong { color: #ffffff; font-weight: 600; }
  .blurb-alert { color: #FF453A; font-weight: 600; }
</style>
</head>
<body>
  <div class="corner-tl">
    <div class="logo">T</div>
    <span class="brand">Tern</span>
  </div>

  <div class="corner-tr">
    <span id="hdr-dot" class="dot"></span>
    <span class="loop-mark">Loop</span>
    <span id="hdr-gpu-ratio" class="mono">15/16</span>
    <span id="hdr-clock" class="mono"></span>
  </div>

  <main class="stage">
    <!-- CENTERPIECE: MULTI-RING CHRONOGRAPH DIAL -->
    <div class="dial-wrap">
      <svg id="flywheel-svg" viewBox="-28 10 496 476" style="width:100%;height:100%;display:block;overflow:visible;">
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

        <!-- Ring 2: 60-Tick Chronograph Watch Bezel & Live RTX Job Sweep (r = 166) -->
        <circle cx="220" cy="220" r="166" fill="none" stroke="rgba(48, 209, 88, 0.14)" stroke-width="6.5" />
        <g id="chrono-ticks"></g>
        <path id="rtx-ring-arc" fill="none" stroke="url(#gradGreen)" stroke-width="6.5" stroke-linecap="round" />
        <circle id="rtx-ring-tip" cx="220" cy="54" r="3.2" fill="#ffffff" />

        <!-- Ring 3: Live Spark Teacher Data Ring (r = 148) -->
        <circle cx="220" cy="220" r="148" fill="none" stroke="rgba(191, 90, 242, 0.14)" stroke-width="4.5" />
        <path id="spark-ring-arc" fill="none" stroke="url(#gradPurple)" stroke-width="4.5" stroke-linecap="round" />
        <circle id="spark-ring-tip" cx="220" cy="72" r="2.4" fill="#ffffff" />

        <!-- Ring 4: Inner Concentric Autonomous Loop Track (r = 120) -->
        <path id="flywheel-track" d="M 220,100 A 120,120 0 1 1 219.99,100 Z"
              fill="none" stroke="rgba(255,255,255,0.085)" stroke-width="1.2" stroke-dasharray="3 5" />

        <!-- Orbiting Loop Pulses -->
        <g id="flywheel-pulses">
          <circle r="2.6" fill="#5AC8FA" filter="url(#softGlow)">
            <animateMotion dur="9s" repeatCount="indefinite" begin="0s"><mpath href="#flywheel-track"/></animateMotion>
          </circle>
          <circle r="2.4" fill="#BF5AF2">
            <animateMotion dur="9s" repeatCount="indefinite" begin="-4.5s"><mpath href="#flywheel-track"/></animateMotion>
          </circle>
        </g>

        <!-- Monumental Center Readout & Chronograph Countdown -->
        <text id="hero-score" x="220" y="190" text-anchor="middle" fill="#ffffff" font-size="56" font-weight="600" font-family="ui-rounded, 'SF Pro Rounded', -apple-system, sans-serif" letter-spacing="-1.5">38.62</text>
        <text id="hero-sub" x="220" y="213" text-anchor="middle" fill="rgba(235,235,245,0.52)" font-size="11.5" font-weight="500" font-family="-apple-system, 'SF Pro Text', sans-serif">-4.13 to 42.75</text>
        <text id="pulse-phase" x="220" y="244" text-anchor="middle" fill="#5AC8FA" font-size="10.5" font-weight="600" font-family="-apple-system, 'SF Pro Text', sans-serif" letter-spacing="0.9">PROBING</text>
        <text id="pulse-eta" x="220" y="274" text-anchor="middle" fill="#30D158" font-size="26" font-weight="600" font-family="ui-rounded, 'SF Pro Rounded', -apple-system, sans-serif">--:--</text>

        <!-- 4 Pure Geometric Symbol Nodes on Ring 4 (N / E / S / W) -->
        <!-- N: Diamond (Data / Teacher) -->
        <g id="sym-data" class="sym-node dim" transform="translate(220,100)">
          <title>Data &amp; Teacher Synthesis</title>
          <circle class="sym-ring" r="13" fill="#141416" stroke-width="1.6" />
          <polygon points="0,-5 5,0 0,5 -5,0" fill="none" stroke="#BF5AF2" stroke-width="1.5" stroke-linejoin="round" />
        </g>

        <!-- E: Delta (Training) -->
        <g id="sym-train" class="sym-node dim" transform="translate(340,220)">
          <title>150M Training</title>
          <circle class="sym-ring" r="13" fill="#141416" stroke-width="1.6" />
          <polygon points="0,-4.8 4.8,4 -4.8,4" fill="none" stroke="#5AC8FA" stroke-width="1.5" stroke-linejoin="round" />
        </g>

        <!-- S: Bullseye (Evaluation) -->
        <g id="sym-eval" class="sym-node dim" transform="translate(220,340)">
          <title>Benchmark Evaluation</title>
          <circle class="sym-ring" r="13" fill="#141416" stroke-width="1.6" />
          <circle r="4.8" fill="none" stroke="#30D158" stroke-width="1.4" />
          <circle r="1.6" fill="#30D158" />
        </g>

        <!-- W: Hexagon (Qualified Model) -->
        <g id="sym-ship" class="sym-node dim" transform="translate(100,220)">
          <title>Qualified Release</title>
          <circle class="sym-ring" r="13" fill="#141416" stroke-width="1.6" />
          <polygon points="0,-5.2 4.5,-2.6 4.5,2.6 0,5.2 -4.5,2.6 -4.5,-2.6" fill="none" stroke="#FF9F0A" stroke-width="1.4" stroke-linejoin="round" />
        </g>

        <!-- Integrated Chronograph Complications (7:00 RTX & 5:00 Spark) -->
        <line x1="149.3" y1="370.2" x2="146.7" y2="375.7" stroke="rgba(255,255,255,0.14)" stroke-width="1.2" stroke-linecap="round" />
        <line x1="290.7" y1="370.2" x2="293.3" y2="375.7" stroke="rgba(255,255,255,0.14)" stroke-width="1.2" stroke-linecap="round" />
        <g id="sub-rtx"></g>
        <g id="sub-spark"></g>
      </svg>
    </div>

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
  const idleFree = Number(LIVE?.mission_brief?.state_of_affairs?.idle_free_gpus ?? 0);
  if (idleFree > 0) {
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
  const s1 = st?.step_one_status || {};
  const s150 = Number(lb?.best_150m?.decision_index ?? s1?.frontier_150m?.candidate?.score ?? 38.62);
  const goal = 42.75;
  const gap = s150 - goal;

  // Ring 1: Outer gauge track + active cyan arc
  document.getElementById('gauge-track').setAttribute('d', arcPath(CX, CY, R_ARC, 135, 405));
  const deg150 = scoreToDeg(s150);
  document.getElementById('gauge-arc').setAttribute('d', arcPath(CX, CY, R_ARC, 135, deg150));
  document.getElementById('gauge-arc').setAttribute('stroke', gap >= 0 ? 'url(#gradGreen)' : 'url(#gradBlue)');
  const capPt = polar(CX, CY, R_ARC, deg150);
  const cap = document.getElementById('gauge-cap');
  cap.setAttribute('cx', capPt[0].toFixed(1));
  cap.setAttribute('cy', capPt[1].toFixed(1));
  cap.setAttribute('fill', '#ffffff');

  // Amber 42.75 notch & label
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

  // Ring 2 & Ring 3: Live RTX & Spark progress sweeps
  const brief = live?.mission_brief || {};
  const soa = brief.state_of_affairs || {};
  const wss = soa.workstreams || [];
  const idleFree = Number(soa.idle_free_gpus ?? 0);
  const rtxWs = wss.find(w => w.id === 'rtx_work') || wss.find(w => !/w17|rollout/i.test(w.id || ''));
  const w17Ws = wss.find(w => /w17|expansion/i.test(w.id || w.title || ''));
  const rollWs = wss.find(w => /rollout/i.test(w.id || w.title || ''));

  const rtxActive = Boolean(live) && idleFree < 8 && Boolean(rtxWs && !/rollout/i.test(rtxWs.id || ''));
  const rtxPct = rtxActive ? Number(rtxWs.pct || 0) : 0;
  setRingSweep('rtx-ring-arc', 'rtx-ring-tip', R_RTX, rtxPct, rtxActive);

  const spPct = (w17Ws && Number(w17Ws.active_count || 0) > 0)
    ? Number(w17Ws.pct || 0)
    : ((rollWs && Number(rollWs.active_count || 0) > 0) ? 100 : 0);
  setRingSweep('spark-ring-arc', 'spark-ring-tip', R_SPARK, spPct, Boolean(live) && spPct > 0);

  // Monumental center readout & chronograph timer sync
  document.getElementById('hero-score').textContent = s150.toFixed(2);
  document.getElementById('hero-sub').textContent = (gap >= 0 ? '+' + gap.toFixed(2) + ' past ' : gap.toFixed(2) + ' to ') + goal.toFixed(2);

  const phaseEl = document.getElementById('pulse-phase');
  if (idleFree > 0) {
    phaseEl.textContent = idleFree + ' IDLE ALERT';
    phaseEl.setAttribute('fill', '#FF453A');
    ETA_BASE_SEC = null; LAST_ETA_STR = '';
  } else if (live) {
    const rawPhase = String(brief.flight_phase || 'ACTIVE').replace('WAVE ', 'W');
    const pctTxt = rtxWs && Number.isFinite(Number(rtxWs.pct)) && !/rollout/i.test(rtxWs.id || '')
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

  // Symbolic node activation states
  const alloc = brief.resource_allocation || {};
  const counts = alloc.counts || {};
  const hasData = (counts.karpo || 0) + (counts.rollouts || 0) > 0;
  const hasTrain = (counts.train || 0) > 0;
  const hasEval = (counts.eval || 0) > 0;

  document.getElementById('sym-data').setAttribute('class', 'sym-node ' + (hasData ? 'active-violet' : 'dim'));
  document.getElementById('sym-train').setAttribute('class', 'sym-node ' + (hasTrain ? 'active-cyan' : 'dim'));
  document.getElementById('sym-eval').setAttribute('class', 'sym-node ' + (hasEval ? 'active-cyan' : ((lb?.total_official_runs || 0) > 0 ? 'active-ok' : 'dim')));
  document.getElementById('sym-ship').setAttribute('class', 'sym-node ' + (gap >= 0 ? 'active-gold' : 'dim'));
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
  const gap = n > 1 ? 5 : 0;
  let segs = '<circle cx="' + cx + '" cy="' + cy + '" r="49" fill="#141416" stroke="rgba(255,255,255,0.10)" stroke-width="1" />'
    + '<circle cx="' + cx + '" cy="' + cy + '" r="32" fill="none" stroke="rgba(255,255,255,0.05)" stroke-width="0.75" />';
  for (let i = 0; i < units.length; i++) {
    const u = units[i] || {};
    const kind = SUBDIAL_COLORS[u.kind] ? u.kind : 'reserved';
    const color = SUBDIAL_COLORS[kind];
    const cls = kind === 'idle' ? ' class="seg-idle"' : '';
    const a1 = 270 + i * step + gap;
    const a2 = 270 + (i + 1) * step - gap;
    const tip = esc(u.name || ('GPU ' + i)) + ' · ' + Math.round(Number(u.util_pct || 0)) + '% · ' + esc(u.activity || kind);
    segs += '<path' + cls + ' d="' + arcPath(cx, cy, 40, a1, a2) + '" fill="none" stroke="' + color + '" stroke-width="5.5" stroke-linecap="round"><title>' + tip + '</title></path>';
  }
  const valCls = isAlert ? 'subdial-val mono alert' : 'subdial-val mono';
  el.innerHTML = segs
    + '<text x="' + cx + '" y="' + (cy - 1) + '" text-anchor="middle" class="' + valCls + '">' + esc(centerVal) + '</text>'
    + '<text x="' + cx + '" y="' + (cy + 13) + '" text-anchor="middle" class="subdial-lbl mono">' + esc(centerSub) + '</text>';
}

function renderSubDials(live) {
  const brief = live?.mission_brief || {};
  const soa = brief.state_of_affairs || {};
  const alloc = brief.resource_allocation || {};
  const units = alloc.units || [];
  const total = alloc.total || units.length || 16;
  const idleFree = Number(soa.idle_free_gpus ?? 0);
  const activeCount = units.length
    ? units.filter(u => u.kind !== 'idle' && u.kind !== 'reserved').length
    : Number(soa.free_gpus_active ?? 15);

  const dot = document.getElementById('hdr-dot');
  dot.className = idleFree > 0 ? 'dot alert' : 'dot';
  document.getElementById('hdr-gpu-ratio').textContent = activeCount + '/' + total;

  const rtxUnits = units.length ? units.filter(u => /^RTX/i.test(u.name)) : Array.from({length: 8}, (_, i) => ({name: 'RTX ' + i, util_pct: 92, kind: 'train', activity: 'Train'}));
  const sparkUnits = units.length ? units.filter(u => !/^RTX/i.test(u.name)) : Array.from({length: 8}, (_, i) => ({name: 'Spark ' + i, util_pct: i === 0 ? 0 : 94, kind: i === 0 ? 'reserved' : 'karpo', activity: 'Worker'}));

  const avgRtx = rtxUnits.length ? Math.round(rtxUnits.reduce((s, u) => s + Number(u.util_pct || 0), 0) / rtxUnits.length) : 0;
  const rtxActive = rtxUnits.filter(u => u.kind !== 'idle' && u.kind !== 'reserved').length;
  const spActive = sparkUnits.filter(u => u.kind !== 'idle' && u.kind !== 'reserved').length;

  renderSubDial('sub-rtx', 126, 420, rtxUnits, avgRtx + '%', rtxUnits.length + '× RTX', rtxActive === 0 && rtxUnits.length > 0);
  renderSubDial('sub-spark', 314, 420, sparkUnits, spActive + '/' + sparkUnits.length, 'SPARK', false);
}

function renderBlurb(lb, st, live) {
  const el = document.getElementById('update-blurb');
  if (!el) return;

  const s1 = st?.step_one_status || {};
  const brief = live?.mission_brief || {};
  const soa = brief.state_of_affairs || {};
  const alloc = brief.resource_allocation || {};
  const units = alloc.units || [];
  const wss = soa.workstreams || [];
  const sm = live?.rtx6k?.stage_markers || {};
  const eta = brief.eta_human;
  const flightPhase = String(brief.flight_phase || '');

  // Sentence 1: Live Cluster Activity
  let s1Html = '';
  if (!live) {
    s1Html = 'Connecting to <strong>8× RTX 6000</strong> and <strong>8× Spark</strong> cluster.';
  } else {
    const rtxUnits = units.filter(u => /^RTX/i.test(u.name));
    const idleFree = Number(soa.idle_free_gpus ?? 0);
    const rtxIdle = rtxUnits.length ? rtxUnits.every(u => u.kind === 'idle') : idleFree >= 8;
    const primaryWs = wss.find(w => w.id === 'rtx_work') || wss.find(w => !/w17|rollout/i.test(w.id || ''));

    let rtxPart = '';
    if (rtxIdle) {
      const portCount = Number(sm.v16_portables || 0);
      rtxPart = portCount > 0
        ? '<strong>8× RTX 6000</strong> are <span class="blurb-alert">idle</span> after saving <strong>' + esc(portCount) + '</strong> Wave 16 checkpoint' + (portCount === 1 ? '' : 's')
        : '<strong>8× RTX 6000</strong> are <span class="blurb-alert">idle</span> and awaiting the next job';
    } else if (primaryWs) {
      const pct = Math.round(Number(primaryWs.pct || 0));
      const etaNote = (eta && eta !== '--') ? ', ETA ' + esc(eta) : '';
      if (/EVAL|DI 0\.3/i.test(flightPhase) || /di03|eval/i.test(primaryWs.title || '')) {
        rtxPart = '<strong>8× RTX 6000</strong> are scoring 140k benchmark evals (<strong>' + esc(pct) + '%</strong>' + etaNote + ')';
      } else if (/SCREEN/i.test(flightPhase) || /screen/i.test(primaryWs.title || '')) {
        rtxPart = '<strong>8× RTX 6000</strong> are screening Wave 16 checkpoints (<strong>' + esc(pct) + '%</strong>)';
      } else if (/KARPO/i.test(flightPhase) || /karpo/i.test(primaryWs.title || '')) {
        rtxPart = '<strong>8× RTX 6000</strong> are distilling Karpo-31B teacher data (<strong>' + esc(pct) + '%</strong>' + etaNote + ')';
      } else {
        const m = String(primaryWs.title || flightPhase).match(/(?:Wave\s*|W|v)(\d+)/i);
        const wTag = m ? ' Wave ' + m[1] : '';
        rtxPart = '<strong>8× RTX 6000</strong> are training Tern-150M' + esc(wTag) + ' (<strong>' + esc(pct) + '%</strong>' + etaNote + ')';
      }
    } else {
      rtxPart = '<strong>8× RTX 6000</strong> are active';
    }

    const w17Ws = wss.find(w => /w17|expansion/i.test(w.id || w.title || ''));
    const rollWs = wss.find(w => /rollout/i.test(w.id || w.title || ''));
    const spClauses = [];
    if (w17Ws && Number(w17Ws.active_count || 0) > 0) {
      spClauses.push('<strong>' + esc(w17Ws.active_count) + '× Spark</strong> generate Wave 17 teacher data (<strong>' + Math.round(Number(w17Ws.pct || 0)) + '%</strong>)');
    }
    if (rollWs && Number(rollWs.active_count || 0) > 0) {
      spClauses.push('<strong>' + esc(rollWs.active_count) + '× Spark</strong> run on-policy rollouts');
    }
    s1Html = spClauses.length
      ? rtxPart + ', while ' + spClauses.join(' and ') + '.'
      : rtxPart + '.';
  }

  // Sentence 2: Latest Benchmark & Frontier Update
  const entries = (lb?.entries || []).slice();
  const s150List = entries
    .filter(e => e.size_class === '150M')
    .sort((a, b) => String(b.generated_utc || '').localeCompare(String(a.generated_utc || '')));
  const latest150 = s150List[0] || lb?.best_150m || null;
  const best150Score = Number(lb?.best_150m?.decision_index ?? s1?.frontier_150m?.candidate?.score ?? 38.62);
  const totalRuns = Number(lb?.total_official_runs ?? entries.length ?? 56);
  const latestNote = String(soa.runway?.latest_note || '').trim();
  const goal = 42.75;
  const remGap = goal - best150Score;

  const goalPart = remGap > 0
    ? '<strong>' + best150Score.toFixed(2) + '</strong> trails 42.75 by <strong>' + remGap.toFixed(2) + '</strong>'
    : '<strong>' + best150Score.toFixed(2) + '</strong> passed 42.75 (+' + Math.abs(remGap).toFixed(2) + ')';

  let s2Html = '';
  if (latest150) {
    let cleanName = String(latest150.model_id || 'Tern-150M').replace(/_q1_o1$/i, '').replace(/^v14_soup_3way_eq$/i, 'v14 3-Way Soup');
    if (/rlcd/i.test(cleanName)) cleanName = 'RLCD Soup50';
    const latestScore = Number(latest150.decision_index);
    const sameAsBest = Math.abs(latestScore - best150Score) < 0.005 && latest150.model_id === lb?.best_150m?.model_id;
    const notePart = (!sameAsBest && latestNote) ? ' (' + esc(latestNote) + ')' : '';
    s2Html = sameAsBest
      ? 'Latest eval <strong>' + esc(cleanName) + '</strong> hit <strong>' + latestScore.toFixed(2) + '</strong> across ' + esc(totalRuns) + ' runs — ' + goalPart + '.'
      : 'Latest 150M eval <strong>' + esc(cleanName) + '</strong> scored <strong>' + latestScore.toFixed(2) + '</strong>' + notePart + ' across ' + esc(totalRuns) + ' runs; ' + goalPart + '.';
  } else {
    s2Html = 'Across ' + esc(totalRuns) + ' public 140k evals, ' + goalPart + '.';
  }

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
