#!/usr/bin/env python3
"""
Package the 100-Star Pleiades Touchscreen & Sonification Suite into:
  1. `docs/` — Self-contained 3.7 MB static website for GitHub Pages (zero external CDN/JS dependencies).
  2. `dist/pleiades_sounds_standalone.html` (+ `.zip`) — 100% offline single-file HTML export for Dropbox,
     embedding the 1000x800 conditioned David Malin `UKS 18` plate, all 100 calibrated light curves and
     shared-axis amplitude spectra, and all 12 studio 48 kHz `.m4a` audio renders as `data:` URIs.
  3. `app/index.html` & `/tmp/pleiades_sidepane_source.html` — Updated with the same zero-dependency CSS.
"""

from __future__ import annotations

import base64
import json
import shutil
import zipfile
from pathlib import Path

PROJECT_DIR = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
TOUCH_JSON = PROJECT_DIR / "catalogs" / "touchscreen_stars.json"
SONIFY_INDEX_JSON = PROJECT_DIR / "audio" / "sonification_examples_index.json"
MALIN_JPG = PROJECT_DIR / "images" / "malin_uks018_srgb_conditioned.jpg"
ENSEMBLE_M4A = PROJECT_DIR / "audio" / "seven_sisters_progression.m4a"

DOCS_DIR = PROJECT_DIR / "docs"
DIST_DIR = PROJECT_DIR / "dist"
APP_DIR = PROJECT_DIR / "app"

ZERO_DEP_KIOSK_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Sounds of the Seven Sisters — Macquarie University · AAO-MQ Pleiades Touchscreen</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      background: #060a12;
      color: #f1f5f9;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      -webkit-font-smoothing: antialiased;
      -moz-osx-font-smoothing: grayscale;
      overscroll-behavior: none;
      user-select: none;
      -webkit-user-select: none;
    }
    body { padding: 8px; }
    @media (min-width: 768px) { body { padding: 12px; } }
    button { font-family: inherit; cursor: pointer; border: none; outline: none; }
    .hidden { display: none !important; }

    .kiosk-shell {
      max-width: 1400px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .kiosk-header {
      background: rgba(15, 23, 42, 0.95);
      border: 1px solid rgba(51, 65, 85, 0.85);
      border-radius: 12px;
      padding: 8px 14px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .header-left {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .brand-badge {
      padding: 3px 8px;
      border-radius: 5px;
      background: #A6192E;
      color: #ffffff;
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      white-space: nowrap;
    }
    .header-title {
      margin: 0;
      font-size: 14px;
      font-weight: 700;
      letter-spacing: -0.01em;
      color: #ffffff;
      line-height: 1.25;
    }
    @media (min-width: 768px) { .header-title { font-size: 16px; } }
    .header-sub {
      margin: 1px 0 0 0;
      font-size: 11px;
      color: #94a3b8;
      line-height: 1.3;
    }
    .header-actions {
      display: flex;
      align-items: center;
      gap: 6px;
      font-size: 12px;
    }
    .btn-tour {
      padding: 5px 12px;
      border-radius: 8px;
      background: #0ea5e9;
      color: #020617;
      font-size: 12px;
      font-weight: 600;
      transition: background 0.14s ease;
    }
    .btn-tour:hover { background: #38bdf8; }
    .btn-stop {
      padding: 5px 10px;
      border-radius: 8px;
      background: #1e293b;
      color: #e2e8f0;
      border: 1px solid #475569;
      font-size: 12px;
      font-weight: 500;
      transition: background 0.14s ease;
    }
    .btn-stop:hover { background: #334155; }

    .sky-wrap {
      position: relative;
      width: 100%;
      margin: 0 auto;
      overflow: hidden;
      border-radius: 12px;
      border: 1px solid rgba(51, 65, 85, 0.9);
      background: #000000;
      aspect-ratio: 1000 / 800;
    }
    .sky-img, .sky-svg {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
    }
    .sky-img { object-fit: cover; pointer-events: none; }

    .star-hit { cursor: pointer; }
    .star-ring { transition: stroke-width 0.14s ease, opacity 0.14s ease; }
    .star-hit:hover .star-ring { stroke-width: 3.0px !important; opacity: 1 !important; }
    @keyframes pulseTarget {
      0% { transform: scale(0.95); opacity: 0.92; }
      70% { transform: scale(1.55); opacity: 0.18; }
      100% { transform: scale(1.75); opacity: 0; }
    }
    .pulse-ring { animation: pulseTarget 1.9s infinite ease-out; transform-origin: center; transform-box: fill-box; }

    .star-popup {
      position: absolute;
      left: 12px;
      top: 12px;
      z-index: 20;
      width: 254px;
      border-radius: 12px;
      border: 2px solid #60A5FA;
      padding: 8px;
      background: rgba(9, 15, 29, 0.92);
      backdrop-filter: blur(10px);
      -webkit-backdrop-filter: blur(10px);
      box-shadow: 0 14px 34px rgba(0, 0, 0, 0.68);
      display: flex;
      flex-direction: column;
      gap: 5px;
      color: #f1f5f9;
    }
    @media (min-width: 640px) { .star-popup { width: 278px; } }
    .pop-top-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 4px;
    }
    .pop-title {
      margin: 0;
      font-size: 11.5px;
      font-weight: 700;
      color: #ffffff;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    @media (min-width: 640px) { .pop-title { font-size: 12px; } }
    .pop-btns {
      display: flex;
      align-items: center;
      gap: 4px;
      flex-shrink: 0;
    }
    .btn-replay {
      padding: 2px 6px;
      border-radius: 4px;
      background: #0ea5e9;
      color: #020617;
      font-size: 10px;
      font-weight: 700;
    }
    .btn-replay:hover { background: #38bdf8; }
    .badge-silent {
      padding: 2px 6px;
      border-radius: 4px;
      background: rgba(20, 184, 166, 0.18);
      border: 1px solid rgba(45, 212, 191, 0.55);
      color: #5eead4;
      font-size: 9.5px;
      font-weight: 700;
      white-space: nowrap;
    }
    .maia-note-box {
      margin-top: 2px;
      padding: 5px 7px;
      border-radius: 6px;
      background: rgba(4, 47, 46, 0.72);
      border: 1px solid rgba(20, 184, 166, 0.60);
      font-size: 9.4px;
      line-height: 1.32;
      color: #ccfbf1;
    }
    .maia-note-title {
      font-weight: 700;
      color: #5eead4;
      margin-bottom: 2px;
      font-size: 9.5px;
    }
    .maia-note-body {
      font-style: italic;
      color: #cbd5e1;
    }
    .btn-close {
      padding: 2px 6px;
      border-radius: 4px;
      background: #1e293b;
      color: #94a3b8;
      font-size: 10px;
      font-weight: 700;
    }
    .btn-close:hover { background: #334155; color: #e2e8f0; }
    .pop-sub {
      margin: 2px 0 0 0;
      font-size: 9.8px;
      color: #93c5fd;
      font-weight: 500;
      line-height: 1.25;
    }
    .chart-label {
      font-size: 9.8px;
      font-weight: 700;
      color: #e2e8f0;
      margin-bottom: 2px;
    }
    .chart-canvas {
      width: 100%;
      border-radius: 4px;
      border: 1px solid rgba(51, 65, 85, 0.85);
      background: #050912;
      display: block;
    }
    .chart-lc { height: 56px; }
    .chart-sp { height: 58px; }

    .sky-credit {
      position: absolute;
      bottom: 8px;
      left: 10px;
      z-index: 10;
      padding: 2px 8px;
      border-radius: 4px;
      background: rgba(9, 13, 22, 0.86);
      border: 1px solid rgba(51, 65, 85, 0.8);
      font-size: 10px;
      color: #cbd5e1;
      pointer-events: none;
    }
    .pill-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 4px;
      padding: 0 2px;
    }
    .pill-btn {
      padding: 3px 10px;
      border-radius: 9999px;
      font-size: 11px;
      font-weight: 500;
      border: 1px solid #334155;
      background: #0f172a;
      color: #e2e8f0;
      transition: background 0.14s ease;
    }
    .pill-btn:hover { background: #1e293b; }
  </style>
</head>
<body>
  <div class="kiosk-shell">
    <div class="kiosk-header">
      <div class="header-left">
        <span class="brand-badge">Macquarie · AAO-MQ</span>
        <div>
          <h1 class="header-title">Sounds of the Seven Sisters — Pleiades (M45)</h1>
          <p class="header-sub">34 verified asteroseismic pulsators (universal 2²⁵× cosmic octave scale) + Maia (silent HgMn chemical-spot star)</p>
        </div>
      </div>
      <div class="header-actions">
        <button id="btnTour" class="btn-tour">▶ Seven Sisters Progression</button>
        <button id="btnStop" class="btn-stop">■ Stop</button>
      </div>
    </div>

    <div id="skyWrap" class="sky-wrap">
      <img id="imgPrimary" alt="David Malin UKS 18 Pleiades" class="sky-img" />
      <svg id="skySvg" viewBox="0 0 1000 800" class="sky-svg"></svg>

      <div id="starPopup" class="star-popup">
        <div>
          <div class="pop-top-row">
            <h2 id="popTitle" class="pop-title">Taygeta (19 Tau) · B6IV · SPB star</h2>
            <div class="pop-btns">
              <span id="silentBadge" class="badge-silent hidden">🔇 Silent</span>
              <button id="btnReplay" title="Replay stellar sound" class="btn-replay">🔊</button>
              <button id="btnClosePop" title="Hide card" class="btn-close">✕</button>
            </div>
          </div>
          <p id="popSub" class="pop-sub">f = 0.638 / d → B 26 octaves below Middle C</p>
        </div>

        <div>
          <div id="lcHeader" class="chart-label">ΔF/F [ppm] vs Time [d from 11 Mar 2015]</div>
          <canvas id="lcCanvas" class="chart-canvas chart-lc"></canvas>
        </div>

        <div>
          <div id="specHeader" class="chart-label">Amplitude [ppm] vs Frequency f [/ d]</div>
          <canvas id="specCanvas" class="chart-canvas chart-sp"></canvas>
        </div>

        <div id="maiaNoteBox" class="maia-note-box hidden">
          <div id="maiaNoteTitle" class="maia-note-title">HgMn Chemical Spot Modulation (White et al. 2017 · SONG)</div>
          <div id="maiaNoteBody" class="maia-note-body">[Placeholder — accompanying explanatory paragraph on the HgMn star phenomenon to be contributed by Dr Tim White.]</div>
        </div>
      </div>

      <div class="sky-credit">
        East ← · North ↑ · © Australian Astronomical Observatory / ROE · UK Schmidt Telescope Photograph by David Malin (UKS 18)
      </div>
    </div>

    <div id="pillBar" class="pill-bar"></div>
  </div>

  <script>
    const CONFIG = __EMBEDDED_CONFIG_JSON__;

    const W = 1000, H = 800;
    const ALPHA_UNIV = CONFIG.alpha_univ_hz_per_cpd || 388.3614815;
    const C3_HZ = 130.8128, C6_HZ = 1046.5023;
    const SHARED_F_MIN = 0.05, SHARED_F_MAX = 65.0;
    const LOG_F_MIN = Math.log10(SHARED_F_MIN), LOG_F_MAX = Math.log10(SHARED_F_MAX);
    const AUD_LO_HZ = 28.0, AUD_HI_HZ = 18500.0;
    const RING_STROKE = "#60A5FA";
    const RING_GLOW = "rgba(96,165,250,0.22)";
    const SISTERS_NAMES = new Set(["Pleione", "Taygeta", "Merope", "Electra", "Atlas", "Alcyone"]);

    let popupVisible = true;
    let activeStar = null;
    let highlightAllSisters = false;
    let audioCtx = null;
    let activeNodes = [];
    let progTimers = [];
    let htmlAudio = null;
    let isPlaying = false;

    const skyWrap = document.getElementById("skyWrap");
    const imgPrimary = document.getElementById("imgPrimary");
    const skySvg = document.getElementById("skySvg");
    const starPopup = document.getElementById("starPopup");
    imgPrimary.src = CONFIG.malin_src;

    function ensureAudioCtx() {
      if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 48000 });
      if (audioCtx.state === "suspended") audioCtx.resume();
      return audioCtx;
    }

    function stopAllAudio() {
      isPlaying = false;
      progTimers.forEach(id => clearTimeout(id));
      progTimers = [];
      if (htmlAudio) { htmlAudio.pause(); htmlAudio.currentTime = 0; htmlAudio = null; }
      activeNodes.forEach(n => {
        try { if (n.stop) n.stop(); } catch (_) {}
        try { if (n.disconnect) n.disconnect(); } catch (_) {}
      });
      activeNodes = [];
      drawCharts();
    }

    function renderSvgStars() {
      skySvg.innerHTML = "";
      starPopup.classList.toggle("hidden", !activeStar || !popupVisible);

      if (activeStar && popupVisible) {
        const wrapRect = skyWrap.getBoundingClientRect();
        const popRect = starPopup.getBoundingClientRect();
        const popRightSvg = wrapRect.width > 0 ? ((popRect.right - wrapRect.left) / wrapRect.width) * W : 292;
        const popBotSvg   = wrapRect.height > 0 ? ((popRect.bottom - wrapRect.top) / wrapRect.height) * H : 235;
        const popLeftSvg  = 12, popTopSvg = 12;

        const targets = highlightAllSisters
          ? CONFIG.stars.filter(s => SISTERS_NAMES.has(s.name))
          : [activeStar];

        targets.forEach(tStar => {
          const sx = tStar.x_malin, sy = tStar.y_malin;
          const rStar = tStar.is_showcase ? 9.5 : Math.max(3.6, 8.2 - 0.36 * tStar.g_mag);

          let ax0, ay0;
          if (sy <= popBotSvg + 6 && sx > popRightSvg) {
            ax0 = popRightSvg;
            ay0 = Math.max(popTopSvg + 18, Math.min(popBotSvg - 14, sy));
          } else if (sy > popBotSvg && sx <= popRightSvg + 30) {
            ax0 = Math.max(popLeftSvg + 24, Math.min(popRightSvg - 18, sx));
            ay0 = popBotSvg;
          } else {
            ax0 = popRightSvg;
            ay0 = Math.min(popBotSvg - 12, Math.max(popTopSvg + 24, sy * 0.65));
          }

          const dx = sx - ax0, dy = sy - ay0;
          const dist = Math.hypot(dx, dy);
          if (dist > rStar + 6) {
            const ex = sx - (dx / dist) * (rStar * 1.45);
            const ey = sy - (dy / dist) * (rStar * 1.45);
            const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
            line.setAttribute("x1", ax0.toFixed(1));
            line.setAttribute("y1", ay0.toFixed(1));
            line.setAttribute("x2", ex.toFixed(1));
            line.setAttribute("y2", ey.toFixed(1));
            line.setAttribute("stroke", highlightAllSisters ? "#fbbf24" : RING_STROKE);
            line.setAttribute("stroke-width", highlightAllSisters ? "1.2" : "1.5");
            line.setAttribute("stroke-dasharray", "5.5 4.0");
            line.setAttribute("opacity", highlightAllSisters ? "0.62" : "0.88");
            skySvg.appendChild(line);
          }
        });
      }

      [...CONFIG.stars].reverse().forEach(s => {
        const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
        g.setAttribute("class", "star-hit");
        const rVis = s.is_showcase ? 9.2 : Math.max(3.6, 8.2 - 0.36 * s.g_mag);
        const isSel = highlightAllSisters
          ? SISTERS_NAMES.has(s.name)
          : (activeStar && activeStar.tic_id === s.tic_id);

        if (isSel) {
          const selRing = document.createElementNS("http://www.w3.org/2000/svg", "circle");
          selRing.setAttribute("cx", s.x_malin);
          selRing.setAttribute("cy", s.y_malin);
          selRing.setAttribute("r", (rVis * 1.45).toFixed(2));
          selRing.setAttribute("fill", "none");
          selRing.setAttribute("stroke", "#fbbf24");
          selRing.setAttribute("stroke-width", "2.4");
          g.appendChild(selRing);

          const pulse = document.createElementNS("http://www.w3.org/2000/svg", "circle");
          pulse.setAttribute("cx", s.x_malin);
          pulse.setAttribute("cy", s.y_malin);
          pulse.setAttribute("r", (rVis * 1.55).toFixed(2));
          pulse.setAttribute("fill", "none");
          pulse.setAttribute("stroke", "#fbbf24");
          pulse.setAttribute("stroke-width", "1.6");
          pulse.setAttribute("class", "pulse-ring");
          g.appendChild(pulse);
        }

        const hit = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        hit.setAttribute("cx", s.x_malin);
        hit.setAttribute("cy", s.y_malin);
        hit.setAttribute("r", Math.max(rVis * 1.9, 12.5).toFixed(1));
        hit.setAttribute("fill", "transparent");
        g.appendChild(hit);

        const halo = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        halo.setAttribute("cx", s.x_malin);
        halo.setAttribute("cy", s.y_malin);
        halo.setAttribute("r", rVis.toFixed(2));
        halo.setAttribute("fill", "none");
        halo.setAttribute("stroke", "rgba(4,7,15,0.72)");
        halo.setAttribute("stroke-width", s.is_showcase ? "3.2" : "2.3");
        g.appendChild(halo);

        const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        c.setAttribute("cx", s.x_malin);
        c.setAttribute("cy", s.y_malin);
        c.setAttribute("r", rVis.toFixed(2));
        c.setAttribute("fill", isSel ? RING_GLOW : "none");
        c.setAttribute("stroke", RING_STROKE);
        c.setAttribute("stroke-width", s.is_showcase ? "1.85" : "1.25");
        c.setAttribute("opacity", s.is_showcase ? "0.96" : "0.88");
        c.setAttribute("class", "star-ring");
        g.appendChild(c);

        g.addEventListener("click", (ev) => {
          ev.stopPropagation();
          popupVisible = true;
          selectAndPlay(s);
        });
        skySvg.appendChild(g);
      });
      requestAnimationFrame(drawCharts);
    }

    function playWebAudioUniversal(star, dur = 6.0) {
      if (!star || star.is_silent) return;
      const ctx = ensureAudioCtx();
      const sr = ctx.sampleRate;
      const now = ctx.currentTime;
      isPlaying = true;

      const panVal = Math.max(-0.8, Math.min(0.8, (star.x_malin / W - 0.5) * 1.6));
      const nSamp = Math.floor(sr * dur);
      const buf = ctx.createBuffer(1, nSamp, sr);
      const data = buf.getChannelData(0);
      const modes = (star.modes && star.modes.length) ? star.modes : [{ freq_cpd: star.dom_freq_cpd || 0.6384, amp_ppm: 200, phase_rad: 0 }];

      const nyqSafe = Math.min(AUD_HI_HZ, 0.46 * sr);
      let kept = modes.filter(m => m.freq_cpd * ALPHA_UNIV >= AUD_LO_HZ && m.freq_cpd * ALPHA_UNIV <= nyqSafe);
      if (!kept.length) kept = [modes[0]];
      const maxA = Math.max(...kept.map(m => m.amp_ppm), 1e-3);
      for (const m of kept) {
        const fh = Math.min(nyqSafe, Math.round(m.freq_cpd * ALPHA_UNIV * dur) / dur);
        const hfBoost = fh > 4500 ? 1.35 : 1.0;
        const w = Math.pow(m.amp_ppm / maxA, 0.65) * hfBoost;
        const phi = m.phase_rad || 0;
        const twoPiF = 2 * Math.PI * fh / sr;
        for (let i = 0; i < nSamp; i++) data[i] += w * Math.cos(twoPiF * i + phi);
      }
      const f0 = kept[0].freq_cpd * ALPHA_UNIV;
      if (f0 < 50 && kept.length === 1) {
        const twoPi2F = 2 * Math.PI * (2 * f0) / sr;
        for (let i = 0; i < nSamp; i++) data[i] += 0.25 * Math.cos(twoPi2F * i);
      }

      let peak = 1e-6;
      for (let i = 0; i < nSamp; i++) if (Math.abs(data[i]) > peak) peak = Math.abs(data[i]);
      const fadeN = Math.floor(0.08 * sr);
      for (let i = 0; i < nSamp; i++) {
        let env = 0.72 / peak;
        if (i < fadeN) env *= 0.5 * (1 - Math.cos(Math.PI * i / fadeN));
        if (i > nSamp - fadeN) env *= 0.5 * (1 - Math.cos(Math.PI * (nSamp - i) / fadeN));
        data[i] *= env;
      }

      const src = ctx.createBufferSource();
      src.buffer = buf;
      const panner = ctx.createStereoPanner();
      panner.pan.value = panVal;
      src.connect(panner).connect(ctx.destination);
      src.onended = () => { isPlaying = false; drawCharts(); };
      src.start(now);
      activeNodes.push(src, panner);
      drawCharts();
    }

    function playWebAudioProgressionFallback(prog) {
      const ctx = ensureAudioCtx();
      const now = ctx.currentTime;
      isPlaying = true;
      let bCur = 0;
      prog.forEach(ch => {
        const tOn = now + bCur * 1.0;
        const isTutti = !!ch.is_tutti;
        const durS = isTutti ? 5.8 : (ch.beats * 1.0 + (ch.note_value === "semibreve" ? 0.35 : 0.20));
        const attS = isTutti ? 0.24 : 0.06;
        const maxA = Math.max(...ch.notes.map(n => n.amp_ppm), 1);
        const normFactor = isTutti ? (0.24 / Math.sqrt(ch.notes.length)) : 0.42;

        ch.notes.forEach(n => {
          const pan = ctx.createStereoPanner();
          pan.pan.value = (n.pan !== undefined ? n.pan : ch.pan) || 0;
          const g = ctx.createGain();
          const peakG = (isTutti ? 0.30 : (ch.note_value === "semibreve" ? 0.24 : 0.20));
          g.gain.setValueAtTime(0.0001, tOn);
          g.gain.linearRampToValueAtTime(peakG, tOn + attS);
          g.gain.exponentialRampToValueAtTime(0.0005, tOn + durS);
          g.connect(pan).connect(ctx.destination);
          activeNodes.push(pan, g);

          const osc = ctx.createOscillator();
          osc.type = "sine";
          osc.frequency.value = n.freq_hz;
          const mg = ctx.createGain();
          const hiTaper = n.freq_hz > 1200 ? 0.50 : 1.0;
          mg.gain.value = normFactor * Math.pow(n.amp_ppm / maxA, isTutti ? 0.35 : 0.55) * hiTaper;
          osc.connect(mg).connect(g);
          osc.start(tOn);
          osc.stop(tOn + durS + 0.03);
          activeNodes.push(osc, mg);
          if (n.freq_hz < 45) {
            const osc2 = ctx.createOscillator();
            osc2.type = "sine";
            osc2.frequency.value = 2 * n.freq_hz;
            const mg2 = ctx.createGain();
            mg2.gain.value = isTutti ? 0.09 : 0.14;
            osc2.connect(mg2).connect(g);
            osc2.start(tOn);
            osc2.stop(tOn + durS + 0.03);
            activeNodes.push(osc2, mg2);
          }
        });
        bCur += ch.beats;
      });
    }

    function playStar(star) {
      stopAllAudio();
      if (!star || star.is_silent) {
        drawCharts();
        return;
      }
      const m4aUrl = CONFIG.audio_urls && star.showcase_slug ? CONFIG.audio_urls[star.showcase_slug] : null;
      if (m4aUrl) {
        htmlAudio = new Audio(m4aUrl);
        isPlaying = true;
        drawCharts();
        htmlAudio.play().catch(() => playWebAudioUniversal(star, 6.0));
        htmlAudio.onended = () => { isPlaying = false; drawCharts(); };
      } else {
        playWebAudioUniversal(star, 6.0);
      }
    }

    function updatePopupText(star) {
      const sptClean = (star.sp_type || "").replace(" (phot)", "");
      document.getElementById("popTitle").textContent = `${star.full_name || star.name} · ${sptClean} · ${star.var_class}`;
      const isMaia = !!star.is_maia_hgmn;
      const isSilent = !!star.is_silent;
      document.getElementById("btnReplay").classList.toggle("hidden", isSilent);
      document.getElementById("silentBadge").classList.toggle("hidden", !isSilent);
      starPopup.style.borderColor = isMaia ? "#2dd4bf" : "#60A5FA";

      const popSubEl = document.getElementById("popSub");
      const specHdrEl = document.getElementById("specHeader");
      const noteBoxEl = document.getElementById("maiaNoteBox");

      if (isMaia) {
        popSubEl.textContent = "P_rot = 10.29 d chemical spot modulation · No sound (non-asteroseismic)";
        popSubEl.style.color = "#5eead4";
        specHdrEl.textContent = `Mn II 475.6 nm EW [pm] vs Time [d from ${(star.hgmn_fig9 && star.hgmn_fig9.start_date) || "3 Nov 2016"}]`;
        specHdrEl.style.color = "#5eead4";
        if (star.hgmn_fig9) {
          document.getElementById("maiaNoteTitle").textContent = star.hgmn_fig9.placeholder_title;
          document.getElementById("maiaNoteBody").textContent = star.hgmn_fig9.placeholder_text;
        }
        noteBoxEl.classList.remove("hidden");
      } else {
        popSubEl.style.color = "#93c5fd";
        specHdrEl.textContent = "Amplitude [ppm] vs Frequency f [/ d]";
        specHdrEl.style.color = "#e2e8f0";
        noteBoxEl.classList.add("hidden");
        if (star.tic_id < 0) {
          popSubEl.textContent = `f = 0.41–4.08 / d → ${star.cosmic_desc}`;
        } else {
          const fStr = star.dom_freq_cpd >= 10 ? star.dom_freq_cpd.toFixed(2) : star.dom_freq_cpd.toFixed(3);
          popSubEl.textContent = `f = ${fStr} / d → ${star.cosmic_desc}`;
        }
      }
      document.getElementById("lcHeader").textContent =
        `ΔF/F [ppm] vs Time [d from ${star.lc_start_date || "11 Mar 2015"}]`;
    }

    function selectAndPlay(star) {
      highlightAllSisters = false;
      activeStar = star;
      updatePopupText(star);
      renderSvgStars();
      playStar(star);
    }

    function setupHiDPICanvas(canvas) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
      const w = canvas.clientWidth || 258;
      const h = canvas.clientHeight || 58;
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      return { ctx, w, h };
    }

    function mapLogX(fVal, padL, Wp) {
      const lf = Math.log10(Math.max(SHARED_F_MIN, Math.min(SHARED_F_MAX, fVal)));
      return padL + ((lf - LOG_F_MIN) / (LOG_F_MAX - LOG_F_MIN)) * Wp;
    }

    function chooseNiceTickPpm(maxVal) {
      const steps = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000];
      let best = steps[0];
      for (const s of steps) {
        if (s <= maxVal * 0.92) best = s;
      }
      return best;
    }

    function fmtPpmTick(val) {
      if (val === 0) return "0";
      const sgn = val < 0 ? "-" : "";
      const av = Math.abs(val);
      if (av >= 10000) {
        const k = av / 1000;
        return Math.abs(k - Math.round(k)) < 1e-3 ? `${sgn}${Math.round(k)}k` : `${sgn}${k.toFixed(1)}k`;
      }
      return `${sgn}${Math.round(av)}`;
    }

    function drawCharts() {
      if (!activeStar || !popupVisible) return;
      const lcEl = document.getElementById("lcCanvas");
      const spEl = document.getElementById("specCanvas");
      const { ctx: ctxL, w: wL, h: hL } = setupHiDPICanvas(lcEl);
      const { ctx: ctxS, w: wS, h: hS } = setupHiDPICanvas(spEl);
      const pad = { l: 34, r: 8, t: 6, b: 13 };
      const T_UNIFORM = 10.0;

      const ts = activeStar.lc_t || [], ys = activeStar.lc_y || [];
      if (ts.length > 2) {
        const minY = Math.min(...ys), maxY = Math.max(...ys);
        const ampHalf = Math.max(Math.abs(minY), Math.abs(maxY), 15) * 1.14;
        const Wp = wL - pad.l - pad.r, Hp = hL - pad.t - pad.b;

        ctxL.strokeStyle = "rgba(148,163,184,0.22)";
        ctxL.setLineDash([2, 2]);
        ctxL.lineWidth = 0.8;
        ctxL.beginPath(); ctxL.moveTo(pad.l, pad.t + Hp / 2); ctxL.lineTo(pad.l + Wp, pad.t + Hp / 2); ctxL.stroke();
        ctxL.setLineDash([]);

        ctxL.strokeStyle = RING_STROKE;
        ctxL.lineWidth = activeStar.dom_freq_cpd >= 10 ? 0.80 : 1.30;
        ctxL.lineJoin = "round";
        ctxL.beginPath();
        for (let i = 0; i < ts.length; i++) {
          const x = pad.l + (ts[i] / T_UNIFORM) * Wp;
          const y = pad.t + Hp / 2 - (ys[i] / ampHalf) * (Hp / 2);
          if (i === 0) ctxL.moveTo(x, y); else ctxL.lineTo(x, y);
        }
        ctxL.stroke();

        const yTick = chooseNiceTickPpm(ampHalf);
        ctxL.fillStyle = "#cbd5e1";
        ctxL.strokeStyle = "#475569";
        ctxL.lineWidth = 0.8;
        ctxL.font = "8.8px monospace";
        ctxL.textAlign = "right";
        for (const yv of [yTick, 0, -yTick]) {
          const py = pad.t + Hp / 2 - (yv / ampHalf) * (Hp / 2);
          if (py >= pad.t + 3 && py <= pad.t + Hp - 2) {
            ctxL.beginPath(); ctxL.moveTo(pad.l - 2.5, py); ctxL.lineTo(pad.l, py); ctxL.stroke();
            ctxL.fillText(fmtPpmTick(yv), pad.l - 3.5, py + 3);
          }
        }

        ctxL.textAlign = "center";
        const pxPerDay = Wp / T_UNIFORM;
        const intSteps = [1, 2, 3, 5, 10];
        let stepD = 2;
        for (const cand of intSteps) {
          if (cand * pxPerDay >= 19.5) { stepD = cand; break; }
        }
        let prevRight = -999;
        for (let dInt = stepD; dInt <= Math.floor(T_UNIFORM + 1e-6); dInt += stepD) {
          const tx = pad.l + (dInt / T_UNIFORM) * Wp;
          const lbl = `${dInt}`;
          const hw = ctxL.measureText(lbl).width * 0.5;
          if (tx - hw >= prevRight + 5 && tx + hw <= wL - 1) {
            ctxL.beginPath(); ctxL.moveTo(tx, pad.t + Hp); ctxL.lineTo(tx, pad.t + Hp + 2.2); ctxL.stroke();
            ctxL.fillText(lbl, tx, hL - 1.5);
            prevRight = tx + hw;
          }
        }
        ctxL.textAlign = "left";
      }

      // Bottom Panel: Either Maia's White et al. (2017) Fig. 9 SONG Mn II 475.6 nm EWs OR Shared-Axis Amplitude Spectrum
      if (activeStar.is_maia_hgmn && activeStar.hgmn_fig9) {
        const hg = activeStar.hgmn_fig9;
        const Wp = wS - pad.l - pad.r, Hp = hS - pad.t - pad.b;
        const tMaxH = 14.0, yMinH = 1.05, yMaxH = 2.65;
        const mapXH = (tv) => pad.l + (tv / tMaxH) * Wp;
        const mapYH = (yv) => pad.t + Hp - ((yv - yMinH) / (yMaxH - yMinH)) * Hp;

        // 31 MCMC posterior draw curves
        ctxS.strokeStyle = "rgba(94, 234, 212, 0.24)";
        ctxS.lineWidth = 0.65;
        (hg.mcmc_draws || []).forEach(dr => {
          ctxS.beginPath();
          for (let i = 0; i < dr.t.length; i++) {
            const px = mapXH(dr.t[i]), py = mapYH(dr.ew_pm[i]);
            if (i === 0) ctxS.moveTo(px, py); else ctxS.lineTo(px, py);
          }
          ctxS.stroke();
        });

        // Thick MCMC best-fit sinusoid (P = 10.34 +- 0.08 d)
        if (hg.fit_t && hg.fit_t.length > 2) {
          ctxS.strokeStyle = "#14b8a6";
          ctxS.lineWidth = 1.85;
          ctxS.lineJoin = "round";
          ctxS.beginPath();
          for (let i = 0; i < hg.fit_t.length; i++) {
            const px = mapXH(hg.fit_t[i]), py = mapYH(hg.fit_ew_pm[i]);
            if (i === 0) ctxS.moveTo(px, py); else ctxS.lineTo(px, py);
          }
          ctxS.stroke();
        }

        // 8 Nightly Hertzsprung SONG observations + 1-sigma error bars + 5-pointed star markers
        const ot = hg.obs_t || [], oy = hg.obs_ew_pm || [], oe = hg.obs_err_pm || [];
        ctxS.strokeStyle = "#e2e8f0";
        ctxS.lineWidth = 0.9;
        for (let i = 0; i < ot.length; i++) {
          const px = mapXH(ot[i]);
          const pyLo = mapYH(oy[i] - oe[i]), pyHi = mapYH(oy[i] + oe[i]);
          ctxS.beginPath(); ctxS.moveTo(px, pyLo); ctxS.lineTo(px, pyHi); ctxS.stroke();
          ctxS.beginPath(); ctxS.moveTo(px - 2.2, pyLo); ctxS.lineTo(px + 2.2, pyLo); ctxS.stroke();
          ctxS.beginPath(); ctxS.moveTo(px - 2.2, pyHi); ctxS.lineTo(px + 2.2, pyHi); ctxS.stroke();
        }
        for (let i = 0; i < ot.length; i++) {
          const px = mapXH(ot[i]), py = mapYH(oy[i]);
          ctxS.beginPath();
          for (let k = 0; k < 10; k++) {
            const rSt = (k % 2 === 0) ? 3.8 : 1.65;
            const ang = -Math.PI / 2 + (k * Math.PI) / 5;
            const sxp = px + rSt * Math.cos(ang), syp = py + rSt * Math.sin(ang);
            if (k === 0) ctxS.moveTo(sxp, syp); else ctxS.lineTo(sxp, syp);
          }
          ctxS.closePath();
          ctxS.fillStyle = "#2dd4bf";
          ctxS.fill();
          ctxS.strokeStyle = "#042f2e";
          ctxS.lineWidth = 0.65;
          ctxS.stroke();
        }

        // Axis ticks (1.5, 2.0, 2.5 pm; 2..14 d)
        ctxS.fillStyle = "#cbd5e1";
        ctxS.strokeStyle = "#475569";
        ctxS.lineWidth = 0.8;
        ctxS.font = "8.8px monospace";
        ctxS.textAlign = "right";
        [1.5, 2.0, 2.5].forEach(yv => {
          const py = mapYH(yv);
          ctxS.beginPath(); ctxS.moveTo(pad.l - 2.5, py); ctxS.lineTo(pad.l, py); ctxS.stroke();
          ctxS.fillText(yv.toFixed(1), pad.l - 3.5, py + 3);
        });
        ctxS.textAlign = "center";
        [2, 4, 6, 8, 10, 12, 14].forEach(dv => {
          const tx = mapXH(dv);
          if (tx <= wS - 5) {
            ctxS.beginPath(); ctxS.moveTo(tx, pad.t + Hp); ctxS.lineTo(tx, pad.t + Hp + 2.2); ctxS.stroke();
            ctxS.fillText(`${dv}`, tx, hS - 1.5);
          }
        });
        ctxS.textAlign = "left";
        return;
      }

      const fs = activeStar.spec_f || [], amps = activeStar.spec_a || [];
      if (fs.length > 2) {
        const maxA = Math.max(...amps, 5.0);
        const yMaxS = 1.18 * maxA;
        const Wp = wS - pad.l - pad.r, Hp = hS - pad.t - pad.b;

        const xC3 = mapLogX(C3_HZ / ALPHA_UNIV, pad.l, Wp);
        const xC6 = mapLogX(C6_HZ / ALPHA_UNIV, pad.l, Wp);
        ctxS.fillStyle = isPlaying ? "rgba(30,58,138,0.48)" : "rgba(30,58,138,0.30)";
        ctxS.fillRect(xC3, pad.t, xC6 - xC3, Hp);

        const xFirst = mapLogX(fs[0], pad.l, Wp);
        const xLast  = mapLogX(fs[fs.length - 1], pad.l, Wp);
        ctxS.fillStyle = "rgba(56,189,248,0.26)";
        ctxS.beginPath();
        ctxS.moveTo(xFirst, pad.t + Hp);
        for (let i = 0; i < fs.length; i++) {
          const x = mapLogX(fs[i], pad.l, Wp);
          const y = pad.t + Hp - (amps[i] / yMaxS) * Hp;
          ctxS.lineTo(x, y);
        }
        ctxS.lineTo(xLast, pad.t + Hp);
        ctxS.closePath();
        ctxS.fill();

        ctxS.strokeStyle = "#38bdf8";
        ctxS.lineWidth = 1.10;
        ctxS.lineJoin = "round";
        ctxS.beginPath();
        for (let i = 0; i < fs.length; i++) {
          const x = mapLogX(fs[i], pad.l, Wp);
          const y = pad.t + Hp - (amps[i] / yMaxS) * Hp;
          if (i === 0) ctxS.moveTo(x, y); else ctxS.lineTo(x, y);
        }
        ctxS.stroke();

        if (activeStar.dom_freq_cpd >= SHARED_F_MIN && activeStar.dom_freq_cpd <= SHARED_F_MAX) {
          const dx = mapLogX(activeStar.dom_freq_cpd, pad.l, Wp);
          ctxS.strokeStyle = "#fbbf24";
          ctxS.lineWidth = 1.2;
          ctxS.setLineDash([3.5, 3.0]);
          ctxS.beginPath(); ctxS.moveTo(dx, pad.t); ctxS.lineTo(dx, pad.t + Hp); ctxS.stroke();
          ctxS.setLineDash([]);

          const noteTag = `♪ ${activeStar.pitch_class || ""}`;
          ctxS.font = "bold 9px sans-serif";
          const tw = ctxS.measureText(noteTag).width + 6;
          const bx = (dx + 4 + tw <= pad.l + Wp) ? (dx + 3) : Math.max(pad.l + 2, dx - tw - 3);
          const by = pad.t + 1.5;
          ctxS.fillStyle = "rgba(15, 23, 42, 0.90)";
          ctxS.strokeStyle = "#fbbf24";
          ctxS.lineWidth = 0.85;
          ctxS.beginPath();
          ctxS.roundRect(bx, by, tw, 11.5, 3);
          ctxS.fill();
          ctxS.stroke();
          ctxS.fillStyle = "#fde68a";
          ctxS.fillText(noteTag, bx + 3, by + 8.8);
        }

        const aTick = chooseNiceTickPpm(yMaxS);
        ctxS.fillStyle = "#cbd5e1";
        ctxS.strokeStyle = "#475569";
        ctxS.lineWidth = 0.8;
        ctxS.font = "8.8px monospace";
        ctxS.textAlign = "right";
        for (const av of [aTick, 0]) {
          const py = pad.t + Hp - (av / yMaxS) * Hp;
          ctxS.beginPath(); ctxS.moveTo(pad.l - 2.5, py); ctxS.lineTo(pad.l, py); ctxS.stroke();
          ctxS.fillText(fmtPpmTick(av), pad.l - 3.5, Math.min(py + 3, pad.t + Hp));
        }
        ctxS.textAlign = "center";
        [0.1, 1, 10, 50].forEach(fv => {
          const fx = mapLogX(fv, pad.l, Wp);
          const lbl = fv < 1 ? "0.1" : `${fv}`;
          ctxS.beginPath(); ctxS.moveTo(fx, pad.t + Hp); ctxS.lineTo(fx, pad.t + Hp + 2.2); ctxS.stroke();
          ctxS.fillText(lbl, fx, hS - 1.5);
        });
        ctxS.textAlign = "left";
      }
    }

    document.getElementById("btnClosePop").onclick = (e) => { e.stopPropagation(); popupVisible = false; renderSvgStars(); };
    skyWrap.addEventListener("click", () => { popupVisible = false; renderSvgStars(); });
    starPopup.addEventListener("click", (e) => e.stopPropagation());
    window.addEventListener("resize", renderSvgStars);

    const pillBar = document.getElementById("pillBar");
    CONFIG.stars.filter(s => s.is_showcase || s.is_maia_hgmn).forEach(s => {
      const b = document.createElement("button");
      b.className = "pill-btn";
      if (s.is_maia_hgmn) {
        b.style.borderColor = "rgba(45, 212, 191, 0.55)";
        b.style.color = "#99f6e4";
        b.textContent = `🔇 ${s.name} · Silent (${s.var_class})`;
      } else {
        b.textContent = `★ ${s.name} · ${s.pitch_class} (${s.var_class})`;
      }
      b.onclick = () => { popupVisible = true; selectAndPlay(s); };
      pillBar.appendChild(b);
    });

    function startProgression() {
      stopAllAudio();
      const prog = CONFIG.progression_4_4 || [];
      let beatAcc = 0;
      prog.forEach(ch => {
        if (ch.is_tutti) {
          const tid = setTimeout(() => {
            highlightAllSisters = true;
            if (CONFIG.tutti_star) {
              activeStar = CONFIG.tutti_star;
              updatePopupText(CONFIG.tutti_star);
            }
            popupVisible = true;
            renderSvgStars();
          }, beatAcc * 1000);
          progTimers.push(tid);
        } else {
          const stMatch = CONFIG.stars.find(s => s.name === ch.name);
          if (stMatch) {
            const tid = setTimeout(() => {
              highlightAllSisters = false;
              activeStar = stMatch;
              popupVisible = true;
              updatePopupText(stMatch);
              renderSvgStars();
            }, beatAcc * 1000);
            progTimers.push(tid);
          }
        }
        beatAcc += ch.beats;
      });

      if (CONFIG.ensemble_url) {
        htmlAudio = new Audio(CONFIG.ensemble_url);
        isPlaying = true;
        htmlAudio.play().catch(() => playWebAudioProgressionFallback(prog));
        htmlAudio.onended = () => { isPlaying = false; drawCharts(); };
      } else {
        playWebAudioProgressionFallback(prog);
      }
    }

    document.getElementById("btnReplay").onclick = () => {
      if (highlightAllSisters) startProgression();
      else if (activeStar) playStar(activeStar);
    };
    document.getElementById("btnStop").onclick = stopAllAudio;
    document.getElementById("btnTour").onclick = startProgression;

    const defStar = CONFIG.stars.find(s => s.name === "Taygeta") || CONFIG.stars[0];
    if (defStar) {
      activeStar = defStar;
      updatePopupText(defStar);
      renderSvgStars();
    }
  </script>
</body>
</html>
"""


def b64_data_uri(path: Path, mime: str) -> str:
    raw = path.read_bytes()
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def main() -> None:
    touch = json.loads(TOUCH_JSON.read_text())
    sonify = json.loads(SONIFY_INDEX_JSON.read_text())
    stars = touch["stars"]
    chord_specs = sonify["progression_4_4"]
    alpha_univ = float(sonify["calibration"]["alpha_univ_hz_per_cpd"])

    # 1. Build GitHub Pages `docs/` static site bundle
    if DOCS_DIR.exists():
        shutil.rmtree(DOCS_DIR)
    (DOCS_DIR / "images").mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "audio").mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / ".nojekyll").write_text("")

    shutil.copy2(MALIN_JPG, DOCS_DIR / "images" / MALIN_JPG.name)
    shutil.copy2(ENSEMBLE_M4A, DOCS_DIR / "audio" / ENSEMBLE_M4A.name)

    pages_audio_urls: dict[str, str] = {}
    app_audio_urls: dict[str, str] = {}
    inlined_audio_urls: dict[str, str] = {}

    for sr in sonify["showcase_stars"]:
        slug = sr["slug"]
        assert slug not in ("maia", "active_k_dwarf", "hd_23642"), f"Forbidden non-asteroseismic audio slug leaked: {slug}"
        m4a_src = Path(sr["renders"]["faithful_modal_perceptual"]["m4a"])
        assert m4a_src.exists(), f"Missing studio M4A: {m4a_src}"
        dst_dir = DOCS_DIR / "audio" / slug
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(m4a_src, dst_dir / m4a_src.name)

        pages_audio_urls[slug] = f"./audio/{slug}/{m4a_src.name}"
        app_audio_urls[slug] = f"../audio/{slug}/{m4a_src.name}"
        inlined_audio_urls[slug] = b64_data_uri(m4a_src, "audio/mp4")

    tutti_star = touch.get("tutti_display_star")
    pages_cfg = {
        "alpha_univ_hz_per_cpd": round(alpha_univ, 6),
        "malin_src": f"./images/{MALIN_JPG.name}",
        "ensemble_url": f"./audio/{ENSEMBLE_M4A.name}",
        "audio_urls": pages_audio_urls,
        "progression_4_4": chord_specs,
        "tutti_star": tutti_star,
        "stars": stars,
    }
    (DOCS_DIR / "index.html").write_text(
        ZERO_DEP_KIOSK_HTML.replace("__EMBEDDED_CONFIG_JSON__", json.dumps(pages_cfg, separators=(",", ":")))
    )

    # 2. Update `app/index.html` (local server copy) and `/tmp/pleiades_sidepane_source.html`
    APP_DIR.mkdir(parents=True, exist_ok=True)
    app_cfg = {
        "alpha_univ_hz_per_cpd": round(alpha_univ, 6),
        "malin_src": f"../images/{MALIN_JPG.name}",
        "ensemble_url": f"../audio/{ENSEMBLE_M4A.name}",
        "audio_urls": app_audio_urls,
        "progression_4_4": chord_specs,
        "tutti_star": tutti_star,
        "stars": stars,
    }
    (APP_DIR / "index.html").write_text(
        ZERO_DEP_KIOSK_HTML.replace("__EMBEDDED_CONFIG_JSON__", json.dumps(app_cfg, separators=(",", ":")))
    )

    malin_data_uri = b64_data_uri(MALIN_JPG, "image/jpeg")
    sidepane_cfg = {
        "alpha_univ_hz_per_cpd": round(alpha_univ, 6),
        "malin_src": malin_data_uri,
        "ensemble_url": None,
        "audio_urls": None,
        "progression_4_4": chord_specs,
        "tutti_star": tutti_star,
        "stars": stars,
    }
    Path("/tmp/pleiades_sidepane_source.html").write_text(
        ZERO_DEP_KIOSK_HTML.replace("__EMBEDDED_CONFIG_JSON__", json.dumps(sidepane_cfg, separators=(",", ":")))
    )

    # 3. Build 100% Self-Contained Single-File Studio HTML for Dropbox (+ .zip)
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    standalone_cfg = {
        "alpha_univ_hz_per_cpd": round(alpha_univ, 6),
        "malin_src": malin_data_uri,
        "ensemble_url": b64_data_uri(ENSEMBLE_M4A, "audio/mp4"),
        "audio_urls": inlined_audio_urls,
        "progression_4_4": chord_specs,
        "tutti_star": tutti_star,
        "stars": stars,
    }
    standalone_html = ZERO_DEP_KIOSK_HTML.replace(
        "__EMBEDDED_CONFIG_JSON__", json.dumps(standalone_cfg, separators=(",", ":"))
    )
    standalone_path = DIST_DIR / "pleiades_sounds_standalone.html"
    standalone_path.write_text(standalone_html)

    zip_path = DIST_DIR / "pleiades_sounds_standalone.html.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.write(standalone_path, arcname="pleiades_sounds_standalone.html")

    # 4. Self-Verification Checks (ignoring W3C SVG XML namespace URI)
    for p_chk in [DOCS_DIR / "index.html", APP_DIR / "index.html", standalone_path]:
        txt = p_chk.read_text()
        txt_no_ns = txt.replace("http://www.w3.org/2000/svg", "")
        assert "http://" not in txt_no_ns and "https://" not in txt_no_ns, f"External URL leaked into {p_chk}!"
        assert "tailwindcss" not in txt.lower(), f"Tailwind script leaked into {p_chk}!"
        assert "Seven Sisters 4/4 Progression" not in txt, f"Old 4/4 button label found in {p_chk}!"
        assert "▶ Seven Sisters Progression" in txt, f"New button label missing in {p_chk}!"

    docs_bytes = sum(f.stat().st_size for f in DOCS_DIR.rglob("*") if f.is_file())
    print(f"[OK] Built zero-dependency GitHub Pages site in `docs/`: {docs_bytes / (1024*1024):.2f} MiB across {sum(1 for f in DOCS_DIR.rglob('*') if f.is_file())} files.")
    print(f"[OK] Built self-contained Dropbox HTML `{standalone_path}`: {standalone_path.stat().st_size / (1024*1024):.2f} MiB ({zip_path.stat().st_size / (1024*1024):.2f} MiB zipped).")
    print("[OK] Verified 0 external http/https dependencies across all HTML bundles.")


if __name__ == "__main__":
    main()
