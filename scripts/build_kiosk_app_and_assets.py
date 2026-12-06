#!/usr/bin/env python3
"""
1. Render figures/pleiades_touchscreen_wcs_overlay.png (high-res astrometric star-overlay
   map on opo0420a, East left, North up, showing all 283 in-frame K2/TESS Pleiades stars).
2. Build full local Kiosk Touchscreen App at app/index.html + scripts/serve_kiosk.py
   (playing all 56 pre-rendered M4A clips across all 5 Python tools + live WebAudio for all 284 stars).
3. Stage compact (<220 KB) self-contained HTML artifact source at /tmp/pleiades_sidepane_source.html
   for Antigravity generative_ui side-pane preview, and copy report figures to the artifact directory.
"""

from __future__ import annotations

import base64
import io
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PROJECT_DIR = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
ARTIFACT_DIR = Path("/Users/benpope/.gemini/antigravity/brain/428c3ea8-a1dd-4181-909a-64e1146cbb0f")
TOUCH_JSON = PROJECT_DIR / "catalogs" / "touchscreen_stars.json"
SONIFY_JSON = PROJECT_DIR / "audio" / "sonification_examples_index.json"
APP_DIR = PROJECT_DIR / "app"
FIG_DIR = PROJECT_DIR / "figures"


def make_wcs_overlay_figure(touch_data: dict):
    img = np.asarray(Image.open(PROJECT_DIR / "images" / "display_optical_opo0420a_2438x1758.jpg"))
    H, W = img.shape[:2]
    stars = [s for s in touch_data["stars"] if 0 <= s["x_disp"] <= W and 0 <= s["y_disp"] <= H]

    fig, ax = plt.subplots(figsize=(14.5, 10.6))
    fig.patch.set_facecolor("#090d16")
    ax.imshow(img, origin="upper", extent=[0, W, H, 0])

    styles = {
        "SPB g-mode (Seven Sisters)": ("#facc15", 210, "o", 2.0),
        "Chemical Spot (Maia)": ("#fb923c", 220, "D", 2.0),
        "Eclipsing Binary (HD 23642)": ("#e879f9", 155, "s", 1.8),
        "δ Scuti p-mode Pulsator": ("#38bdf8", 95, "^", 1.5),
        "Bright B/A Pulsator": ("#2dd4bf", 80, "o", 1.4),
        "Spotted FGKM Rotator": ("#60a5fa", 32, "o", 0.9),
        "Quiet / Weakly Variable Member": ("#cbd5e1", 16, ".", 0.6),
    }

    for reg in reversed(list(styles.keys())):
        col, sz, mk, lw = styles[reg]
        sub = [s for s in stars if s["regime"] == reg]
        if not sub:
            continue
        xs = [s["x_disp"] for s in sub]
        ys = [s["y_disp"] for s in sub]
        ax.scatter(
            xs, ys, s=sz, marker=mk, facecolors="none" if sz >= 80 else col,
            edgecolors=col, linewidths=lw, alpha=0.88, label=f"{reg} ({len(sub)})",
        )

    # Annotate showcase stars cleanly
    offsets = {
        "Alcyone": (32, -22),
        "Atlas": (28, 26),
        "Pleione": (28, -22),
        "Merope": (30, 26),
        "Maia": (28, -20),
        "Taygeta": (28, -18),
        "Electra": (-115, -22),
        "V650 Tau": (22, -16),
        "V624 Tau": (-115, 22),
        "HD 23642": (22, 22),
    }
    for s in stars:
        if s["is_showcase"]:
            dx, dy = offsets.get(s["name"], (22, -18))
            ax.annotate(
                s["name"],
                xy=(s["x_disp"], s["y_disp"]),
                xytext=(s["x_disp"] + dx, s["y_disp"] + dy),
                color="#fef08a" if s["name"] in offsets and s["g_mag"] < 5.5 else "#bae6fd",
                fontsize=9.5,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc="#090d16", ec="#475569", alpha=0.82),
                arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.9),
            )

    # 10 arcmin angular scale bar in lower-left corner + N/E compass in lower-right
    # Scale on display_aligned_2438x1758 is 2.018 arcsec/px -> 10 arcmin = 600 arcsec = 297.3 px
    bar_px = 600.0 / 2.018
    bx0, by0 = 110, H - 95
    ax.plot([bx0, bx0 + bar_px], [by0, by0], color="white", lw=3.0)
    ax.text(bx0 + bar_px / 2, by0 - 22, "10′ (0.40 pc at 136 pc)", color="white", ha="center", fontsize=10, fontweight="bold")

    # Compass (East left, North up)
    cx, cy = W - 130, H - 95
    ax.annotate("", xy=(cx, cy - 85), xytext=(cx, cy), arrowprops=dict(arrowstyle="->", color="white", lw=2.0))
    ax.annotate("", xy=(cx - 85, cy), xytext=(cx, cy), arrowprops=dict(arrowstyle="->", color="white", lw=2.0))
    ax.text(cx, cy - 95, "N", color="white", ha="center", fontsize=10.5, fontweight="bold")
    ax.text(cx - 102, cy + 5, "E", color="white", va="center", fontsize=10.5, fontweight="bold")

    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    leg = ax.legend(loc="upper left", fontsize=9.0, facecolor="#0f172a", edgecolor="#475569", labelcolor="white", framealpha=0.88)
    ax.set_title(
        "Pleiades (M45) Interactive Touchscreen Map — 283 K2 & TESS Stars Registered on NASA/ESA DSS2 (opo0420a, Median WCS 1.35″)",
        color="white", fontsize=12.2, fontweight="bold", pad=12,
    )
    out_p = FIG_DIR / "pleiades_touchscreen_wcs_overlay.png"
    fig.tight_layout()
    fig.savefig(out_p, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_p


KIOSK_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Sounds of the Seven Sisters — Pleiades K2 & TESS Interactive Sonification</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    html, body { overscroll-behavior: none; user-select: none; -webkit-user-select: none; }
    .star-hit { cursor: pointer; transition: transform 0.15s ease; }
    .star-hit:hover { transform: scale(1.25); }
    @keyframes pulseRing {
      0% { transform: scale(0.88); opacity: 0.95; }
      70% { transform: scale(1.55); opacity: 0.15; }
      100% { transform: scale(1.75); opacity: 0; }
    }
    .pulse-ring { animation: pulseRing 1.8s infinite ease-out; transform-origin: center; transform-box: fill-box; }
  </style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-3 md:p-4">
  <div class="max-w-[1600px] mx-auto space-y-3">
    <!-- Header Bar -->
    <div class="flex flex-wrap items-center justify-between gap-3 bg-[var(--card)] border border-[var(--border)] rounded-xl px-4 py-2.5">
      <div>
        <h1 class="text-base md:text-lg font-semibold tracking-tight">Sounds of the Seven Sisters — Pleiades (M45) K2 &amp; TESS Sonification Explorer</h1>
        <p class="text-xs text-[var(--muted-foreground)]">Tap any star on the sky map to hear its oscillations or rotational modulation and inspect its real K2 / TESS light curve &amp; amplitude spectrum.</p>
      </div>
      <div class="flex flex-wrap items-center gap-2 text-xs">
        <button id="btnTour" class="px-3 py-1.5 rounded-lg bg-[var(--primary)] text-[var(--primary-foreground)] font-medium hover:opacity-90 transition">
          ▶ Play Seven Sisters Tour (E → W)
        </button>
        <button id="btnStop" class="px-3 py-1.5 rounded-lg bg-[var(--secondary)] text-[var(--secondary-foreground)] border border-[var(--border)] font-medium hover:opacity-90 transition">
          ■ Stop Audio
        </button>
      </div>
    </div>

    <!-- Main 2-Column Kiosk Grid -->
    <div class="grid grid-cols-1 lg:grid-cols-12 gap-3 items-start">
      <!-- Left 7 Cols: Interactive WCS Sky Canvas -->
      <div class="lg:col-span-7 bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 space-y-2.5">
        <div class="flex flex-wrap items-center justify-between gap-3 text-xs">
          <label class="flex items-center gap-2 font-medium">
            <span>Optical (DSS2)</span>
            <input id="irSlider" type="range" min="0" max="100" value="0" class="w-28 accent-[var(--primary)]" />
            <span>Mid-IR Dust (WISE)</span>
          </label>
          <div class="flex flex-wrap items-center gap-2">
            <label class="flex items-center gap-1.5">
              <input id="chkFaint" type="checkbox" checked class="accent-[var(--primary)]" />
              <span>Show Gaia/K2/TESS cluster stars (<span id="starCountLbl">0</span>)</span>
            </label>
          </div>
        </div>

        <!-- Sky Viewport -->
        <div id="skyWrap" class="relative w-full overflow-hidden rounded-lg border border-[var(--border)] bg-black" style="aspect-ratio: 2438 / 1758;">
          <img id="imgOpt" alt="Pleiades Optical NASA/ESA DSS2" class="absolute inset-0 w-full h-full object-cover pointer-events-none" />
          <img id="imgIr" alt="Pleiades Mid-IR NASA WISE" class="absolute inset-0 w-full h-full object-cover pointer-events-none" style="opacity: 0;" />
          <svg id="skySvg" viewBox="0 0 2438 1758" class="absolute inset-0 w-full h-full"></svg>
          <div class="absolute bottom-2 left-2.5 px-2 py-0.5 rounded bg-black/70 text-white/85 text-xs pointer-events-none">
            East ← · North ↑ · FOV 1.37° × 0.99° · Credit: NASA/ESA/Palomar DSS2 &amp; WISE
          </div>
        </div>

        <!-- Quick-Select Showcase Pills -->
        <div id="pillBar" class="flex flex-wrap gap-1.5 pt-1"></div>
      </div>

      <!-- Right 5 Cols: Sonification Engine Switcher + Synchronized Light Curve & Spectrum -->
      <div class="lg:col-span-5 bg-[var(--card)] border border-[var(--border)] rounded-xl p-3.5 space-y-3">
        <div class="flex items-start justify-between gap-2 border-b border-[var(--border)] pb-2.5">
          <div>
            <div class="flex items-center gap-2">
              <h2 id="stName" class="text-base font-bold">Select a Star</h2>
              <span id="stBadge" class="px-2 py-0.5 rounded-full text-xs font-medium bg-[var(--secondary)] text-[var(--secondary-foreground)]">—</span>
            </div>
            <p id="stMeta" class="text-xs text-[var(--muted-foreground)] mt-0.5">Tap Atlas, Maia, Merope, V650 Tau, HD 23642, or any marked member.</p>
          </div>
          <button id="btnReplay" class="px-3 py-1.5 rounded-lg bg-[var(--primary)] text-[var(--primary-foreground)] text-xs font-semibold shrink-0">
            🔊 Play Star
          </button>
        </div>

        <!-- Sonification Tool Selector -->
        <div class="space-y-1.5">
          <div class="flex items-center justify-between text-xs">
            <span class="font-semibold">Sonification Tool / Engine:</span>
            <span id="engineStatus" class="font-mono text-[var(--muted-foreground)]">Ready</span>
          </div>
          <div id="toolTabs" class="grid grid-cols-2 sm:grid-cols-3 gap-1.5 text-xs"></div>
          <p id="toolExplain" class="text-xs text-[var(--muted-foreground)] leading-relaxed pt-0.5"></p>
        </div>

        <!-- Light Curve Canvas -->
        <div class="space-y-1">
          <div class="flex items-center justify-between text-xs">
            <span class="font-semibold" id="lcTitle">Spacecraft Light Curve (ΔF / F [ppm])</span>
            <span id="lcStats" class="font-mono text-[var(--muted-foreground)]"></span>
          </div>
          <canvas id="lcCanvas" width="620" height="175" class="w-full rounded-lg border border-[var(--border)] bg-[var(--background)]"></canvas>
        </div>

        <!-- Amplitude Spectrum Canvas -->
        <div class="space-y-1">
          <div class="flex items-center justify-between text-xs">
            <span class="font-semibold">Lomb–Scargle Amplitude Spectrum (ppm vs d⁻¹ &amp; Audio Hz)</span>
            <span id="specStats" class="font-mono text-[var(--muted-foreground)]"></span>
          </div>
          <canvas id="specCanvas" width="620" height="165" class="w-full rounded-lg border border-[var(--border)] bg-[var(--background)]"></canvas>
        </div>
      </div>
    </div>
  </div>

  <script>
    const CONFIG = __EMBEDDED_CONFIG_JSON__;

    const TOOL_DEFS = [
      {
        id: "modal_pedalboard",
        label: "1. Modal + Pedalboard",
        desc: "Stationary asteroseismic pre-whitened eigenmode bank (ν_k → α ν_k, γ=0.6 loudness compression, stereo pan). Preserves exact musical intervals & rotational beating."
      },
      {
        id: "strauss_spectralizer",
        label: "2. STRAUSS Spectralizer",
        desc: "Ratio-matched IFFT spectral audification (Trayford et al. 2023): transforms the full Lomb–Scargle spectrum—modes plus stellar granulation noise—directly into sound."
      },
      {
        id: "strauss_synthesizer",
        label: "3. STRAUSS Synthesizer",
        desc: "Continuous polyphonic pitch/timbre glide evolving across the light curve. Ideal on Maia's 10.29 d chemical spot & HD 23642's eclipses; creates FM modulation on fast pulsators."
      },
      {
        id: "astronify_soniseries",
        label: "4. STScI astronify",
        desc: "Standard MAST/STScI monophonic sine pitch-mapper (Brasseur et al. 2023). Tracks smooth spot & eclipse contours cleanly while illustrating FM warble on multi-mode SPB/δ Sct stars."
      },
      {
        id: "direct_audification",
        label: "5. Direct Audification",
        desc: "Raw time-compressed spacecraft waveform y(t) = δF(α t). Plays 6 s of authentic 120 s TESS acoustic waves on δ Scuti stars, and exposes the 0.6 s duration bottleneck on SPB stars."
      }
    ];

    let activeStar = null;
    let activeTool = "modal_pedalboard";
    let audioCtx = null;
    let activeNodes = [];
    let htmlAudio = null;
    let animId = null;
    let playStartCtxTime = 0;
    let playDurS = 6.0;
    let isPlaying = false;

    const imgOpt = document.getElementById("imgOpt");
    const imgIr = document.getElementById("imgIr");
    imgOpt.src = CONFIG.opt_src;
    imgIr.src = CONFIG.ir_src;

    document.getElementById("irSlider").addEventListener("input", (e) => {
      imgIr.style.opacity = (Number(e.target.value) / 100).toFixed(2);
    });

    function ensureAudioCtx() {
      if (!audioCtx) {
        audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      }
      if (audioCtx.state === "suspended") audioCtx.resume();
      return audioCtx;
    }

    function stopAllAudio() {
      isPlaying = false;
      if (animId) { cancelAnimationFrame(animId); animId = null; }
      if (htmlAudio) {
        htmlAudio.pause();
        htmlAudio.currentTime = 0;
        htmlAudio = null;
      }
      activeNodes.forEach(n => {
        try { if (n.stop) n.stop(); } catch (_) {}
        try { if (n.disconnect) n.disconnect(); } catch (_) {}
      });
      activeNodes = [];
      document.getElementById("engineStatus").textContent = "Stopped";
      drawCharts(0.0, false);
    }

    function regimeColor(reg) {
      if (reg.includes("Seven Sisters")) return "#facc15";
      if (reg.includes("Maia")) return "#fb923c";
      if (reg.includes("Eclipsing")) return "#e879f9";
      if (reg.includes("Scuti")) return "#38bdf8";
      if (reg.includes("Bright B/A")) return "#2dd4bf";
      if (reg.includes("Rotator")) return "#60a5fa";
      return "#cbd5e1";
    }

    function renderToolTabs() {
      const wrap = document.getElementById("toolTabs");
      wrap.innerHTML = "";
      TOOL_DEFS.forEach(td => {
        const b = document.createElement("button");
        const sel = td.id === activeTool;
        b.className = "px-2.5 py-1.5 rounded-lg border text-left font-medium transition " +
          (sel ? "bg-[var(--primary)] text-[var(--primary-foreground)] border-[var(--primary)]"
               : "bg-[var(--background)] text-[var(--foreground)] border-[var(--border)] hover:opacity-85");
        b.textContent = td.label;
        b.onclick = () => {
          activeTool = td.id;
          renderToolTabs();
          if (activeStar) playStar(activeStar);
        };
        wrap.appendChild(b);
      });
      const cur = TOOL_DEFS.find(t => t.id === activeTool);
      document.getElementById("toolExplain").textContent = cur ? cur.desc : "";
    }

    function renderSvgStars() {
      const svg = document.getElementById("skySvg");
      const showFaint = document.getElementById("chkFaint").checked;
      svg.innerHTML = "";
      const stars = CONFIG.stars.filter(s => showFaint || s.is_showcase || s.g_mag < 9.0);
      document.getElementById("starCountLbl").textContent = stars.length;

      // Draw faint stars first, bright showcase stars on top
      [...stars].reverse().forEach(s => {
        const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
        g.setAttribute("class", "star-hit");
        const col = regimeColor(s.regime);
        const rVis = s.is_showcase ? 18 : Math.max(5.5, 15 - 0.7 * s.g_mag);

        if (activeStar && activeStar.tic_id === s.tic_id) {
          const ring = document.createElementNS("http://www.w3.org/2000/svg", "circle");
          ring.setAttribute("cx", s.x_disp);
          ring.setAttribute("cy", s.y_disp);
          ring.setAttribute("r", rVis + 14);
          ring.setAttribute("fill", "none");
          ring.setAttribute("stroke", col);
          ring.setAttribute("stroke-width", "3.5");
          ring.setAttribute("class", "pulse-ring");
          g.appendChild(ring);
        }

        // Invisible generous touch target (minimum 34 px radius on 2438 canvas)
        const hit = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        hit.setAttribute("cx", s.x_disp);
        hit.setAttribute("cy", s.y_disp);
        hit.setAttribute("r", s.is_showcase ? 44 : 26);
        hit.setAttribute("fill", "transparent");
        g.appendChild(hit);

        const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        c.setAttribute("cx", s.x_disp);
        c.setAttribute("cy", s.y_disp);
        c.setAttribute("r", rVis);
        c.setAttribute("fill", s.is_showcase ? "rgba(250,204,21,0.14)" : col);
        c.setAttribute("fill-opacity", s.is_showcase ? "0.22" : "0.72");
        c.setAttribute("stroke", col);
        c.setAttribute("stroke-width", s.is_showcase ? "3.2" : "1.4");
        g.appendChild(c);

        if (s.is_showcase) {
          const txt = document.createElementNS("http://www.w3.org/2000/svg", "text");
          const leftSide = s.name === "Electra" || s.name === "V624 Tau";
          txt.setAttribute("x", s.x_disp + (leftSide ? -24 : 24));
          txt.setAttribute("y", s.y_disp + 6);
          txt.setAttribute("text-anchor", leftSide ? "end" : "start");
          txt.setAttribute("fill", "#fef9c3");
          txt.setAttribute("font-size", "28");
          txt.setAttribute("font-weight", "bold");
          txt.setAttribute("paint-order", "stroke");
          txt.setAttribute("stroke", "#090d16");
          txt.setAttribute("stroke-width", "6");
          txt.textContent = s.name;
          g.appendChild(txt);
        }

        g.addEventListener("click", (ev) => {
          ev.stopPropagation();
          selectAndPlay(s);
        });
        svg.appendChild(g);
      });
    }

    document.getElementById("chkFaint").addEventListener("change", renderSvgStars);

    // WebAudio synthesis fallback / live multi-tool emulator when M4A files aren't linked (e.g. side-pane mode or faint cluster stars)
    function playWebAudioStar(star, toolId, dur = 6.0) {
      const ctx = ensureAudioCtx();
      const now = ctx.currentTime;
      playStartCtxTime = now;
      playDurS = dur;
      isPlaying = true;

      const panVal = Math.max(-0.8, Math.min(0.8, (star.x_disp / 2438 - 0.5) * 1.6));
      const panner = ctx.createStereoPanner();
      panner.pan.value = panVal;
      const master = ctx.createGain();
      master.gain.setValueAtTime(0.0001, now);
      master.gain.linearRampToValueAtTime(0.65, now + 0.09);
      master.gain.setValueAtTime(0.65, now + dur - 0.30);
      master.gain.exponentialRampToValueAtTime(0.0001, now + dur);
      panner.connect(master).connect(ctx.destination);
      activeNodes.push(panner, master);

      const isDsct = star.regime.includes("Scuti");
      const isSpb = star.regime.includes("Seven Sisters") || star.regime.includes("Bright B/A");
      const alpha = isDsct ? 16.0 : (isSpb ? 220.0 : (165.0 / Math.max((star.modes[0]?.freq_cpd || 0.2), 0.04)));

      if (toolId === "modal_pedalboard" || toolId === "strauss_spectralizer") {
        const modes = (star.modes && star.modes.length) ? star.modes.slice(0, 6) : [{freq_cpd: 1.0, amp_ppm: 100}];
        const maxA = Math.max(...modes.map(m => m.amp_ppm), 1e-3);
        modes.forEach((m, idx) => {
          let fh = m.freq_cpd * alpha;
          if (fh < 55) fh *= Math.ceil(55 / fh);
          if (fh > 4200) fh = 4200;
          const osc = ctx.createOscillator();
          const g = ctx.createGain();
          osc.type = (toolId === "strauss_spectralizer") ? "triangle" : "sine";
          osc.frequency.value = fh;
          const w = Math.pow(m.amp_ppm / maxA, 0.6) * 0.26 / Math.sqrt(modes.length);
          g.gain.value = w;
          osc.connect(g).connect(panner);
          osc.start(now);
          osc.stop(now + dur + 0.02);
          activeNodes.push(osc, g);
        });
        if (toolId === "strauss_spectralizer") {
          // Add filtered granulation continuum bed
          const bufLen = Math.floor(ctx.sampleRate * dur);
          const buf = ctx.createBuffer(1, bufLen, ctx.sampleRate);
          const ch = buf.getChannelData(0);
          for (let i = 0; i < bufLen; i++) ch[i] = (Math.random() * 2 - 1) * 0.06;
          const src = ctx.createBufferSource();
          src.buffer = buf;
          const bp = ctx.createBiquadFilter();
          bp.type = "bandpass";
          bp.frequency.value = 380;
          bp.Q.value = 1.4;
          src.connect(bp).connect(panner);
          src.start(now);
          activeNodes.push(src, bp);
        }
      } else if (toolId === "astronify_soniseries" || toolId === "strauss_synthesizer") {
        const ys = (star.lc_y && star.lc_y.length > 5) ? star.lc_y : [0, 100, 0, -100];
        const minY = Math.min(...ys), maxY = Math.max(...ys);
        const osc = ctx.createOscillator();
        osc.type = (toolId === "strauss_synthesizer") ? "sawtooth" : "sine";
        const lpf = ctx.createBiquadFilter();
        lpf.type = "lowpass";
        lpf.frequency.value = (toolId === "strauss_synthesizer") ? 1100 : 3500;
        const curve = new Float32Array(ys.length);
        for (let i = 0; i < ys.length; i++) {
          const u = (ys[i] - minY) / Math.max(maxY - minY, 1e-6);
          curve[i] = 196.0 * Math.pow(4.0, u); // G3 (196 Hz) to G5 (784 Hz)
        }
        osc.frequency.setValueCurveAtTime(curve, now, dur);
        osc.connect(lpf).connect(panner);
        osc.start(now);
        osc.stop(now + dur + 0.02);
        activeNodes.push(osc, lpf);
      } else {
        // Direct audification waveform buffer synthesized from interpolated light curve / modes
        const bufLen = Math.floor(ctx.sampleRate * dur);
        const buf = ctx.createBuffer(1, bufLen, ctx.sampleRate);
        const ch = buf.getChannelData(0);
        const ys = (star.lc_y && star.lc_y.length > 10) ? star.lc_y : [0, 1, 0, -1];
        const maxAbs = Math.max(...ys.map(Math.abs), 1e-3);
        for (let i = 0; i < bufLen; i++) {
          const t = i / ctx.sampleRate;
          const pos = ((t / dur) * (ys.length - 1));
          const i0 = Math.floor(pos), frac = pos - i0;
          const env = (ys[Math.min(i0, ys.length - 1)] * (1 - frac) + ys[Math.min(i0 + 1, ys.length - 1)] * frac) / maxAbs;
          ch[i] = 0.45 * (0.45 + 0.55 * env) * (Math.sin(2 * Math.PI * 220 * t) + 0.35 * Math.sin(2 * Math.PI * 330 * t));
        }
        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.connect(panner);
        src.start(now);
        activeNodes.push(src);
      }
      document.getElementById("engineStatus").textContent = "WebAudio Live · Pan " + (panVal >= 0 ? "W+" : "E") + panVal.toFixed(2);
      startPlayheadLoop(false);
    }

    function playStar(star) {
      stopAllAudio();
      const m4aMap = CONFIG.audio_urls && star.showcase_slug ? CONFIG.audio_urls[star.showcase_slug] : null;
      if (m4aMap && m4aMap[activeTool]) {
        htmlAudio = new Audio(m4aMap[activeTool]);
        playDurS = 6.0;
        isPlaying = true;
        document.getElementById("engineStatus").textContent = "Studio M4A (" + activeTool + ")";
        htmlAudio.play().then(() => {
          startPlayheadLoop(true);
        }).catch(() => {
          playWebAudioStar(star, activeTool, 6.0);
        });
        htmlAudio.onended = () => { isPlaying = false; document.getElementById("engineStatus").textContent = "Finished"; drawCharts(1.0, false); };
      } else {
        playWebAudioStar(star, activeTool, 6.0);
      }
    }

    function startPlayheadLoop(useHtmlAudio) {
      function tick() {
        if (!isPlaying) return;
        let prog = 0;
        if (useHtmlAudio && htmlAudio) {
          prog = htmlAudio.currentTime / Math.max(htmlAudio.duration || 6.0, 0.1);
        } else if (audioCtx) {
          prog = (audioCtx.currentTime - playStartCtxTime) / playDurS;
        }
        if (prog >= 1.0) {
          isPlaying = false;
          document.getElementById("engineStatus").textContent = "Finished";
          drawCharts(1.0, false);
          return;
        }
        drawCharts(Math.max(0, Math.min(1, prog)), true);
        animId = requestAnimationFrame(tick);
      }
      animId = requestAnimationFrame(tick);
    }

    function selectAndPlay(star) {
      activeStar = star;
      document.getElementById("stName").textContent = star.name;
      document.getElementById("stBadge").textContent = star.regime;
      const pStr = star.peak_freq_cpd ? `f₁ = ${star.peak_freq_cpd.toFixed(3)} d⁻¹ (SNR ${star.peak_snr || "—"})` : "";
      document.getElementById("stMeta").textContent =
        `TIC ${star.tic_id}${star.epic_id ? " · EPIC " + star.epic_id : ""} · G = ${star.g_mag.toFixed(2)} · ${star.sp_type || "Member"} · ${star.mission_tag} · ${pStr}`;
      renderSvgStars();
      drawCharts(0, false);
      playStar(star);
    }

    function drawCharts(progress, showPlayhead) {
      const lcC = document.getElementById("lcCanvas");
      const spC = document.getElementById("specCanvas");
      const ctxL = lcC.getContext("2d");
      const ctxS = spC.getContext("2d");
      const isLight = document.documentElement.classList.contains("light");
      const fg = getComputedStyle(document.documentElement).getPropertyValue("--foreground").trim() || (isLight ? "#0f172a" : "#f8fafc");
      const muted = getComputedStyle(document.documentElement).getPropertyValue("--muted-foreground").trim() || "#94a3b8";

      ctxL.clearRect(0, 0, lcC.width, lcC.height);
      ctxS.clearRect(0, 0, spC.width, spC.height);
      if (!activeStar) return;

      const pad = {l: 54, r: 16, t: 16, b: 28};

      // 1. Light Curve Plot
      const ts = activeStar.lc_t || [], ys = activeStar.lc_y || [];
      if (ts.length > 2) {
        const minT = ts[0], maxT = ts[ts.length - 1];
        const minY = Math.min(...ys), maxY = Math.max(...ys);
        const spanY = Math.max(maxY - minY, 20);
        const Wp = lcC.width - pad.l - pad.r, Hp = lcC.height - pad.t - pad.b;

        ctxL.strokeStyle = "rgba(148,163,184,0.22)";
        ctxL.beginPath();
        ctxL.moveTo(pad.l, pad.t + Hp / 2); ctxL.lineTo(pad.l + Wp, pad.t + Hp / 2);
        ctxL.stroke();

        ctxL.strokeStyle = regimeColor(activeStar.regime);
        ctxL.lineWidth = 1.8;
        ctxL.beginPath();
        ts.forEach((t, i) => {
          const x = pad.l + ((t - minT) / Math.max(maxT - minT, 1e-5)) * Wp;
          const y = pad.t + Hp - ((ys[i] - (minY - 0.08 * spanY)) / (1.16 * spanY)) * Hp;
          if (i === 0) ctxL.moveTo(x, y); else ctxL.lineTo(x, y);
        });
        ctxL.stroke();

        if (showPlayhead) {
          const px = pad.l + progress * Wp;
          ctxL.strokeStyle = "#ef4444";
          ctxL.lineWidth = 2.0;
          ctxL.beginPath(); ctxL.moveTo(px, pad.t); ctxL.lineTo(px, pad.t + Hp); ctxL.stroke();
        }

        ctxL.fillStyle = muted;
        ctxL.font = "12px monospace";
        ctxL.fillText(`+${Math.round(maxY)} ppm`, 4, pad.t + 10);
        ctxL.fillText(`${Math.round(minY)} ppm`, 4, pad.t + Hp);
        ctxL.fillText(`0 d`, pad.l, lcC.height - 6);
        ctxL.fillText(`${maxT.toFixed(1)} d window`, pad.l + Wp - 90, lcC.height - 6);
        document.getElementById("lcStats").textContent = `ΔT = ${maxT.toFixed(1)} d · p2p = ${Math.round(spanY)} ppm`;
      }

      // 2. Amplitude Spectrum Plot
      const fs = activeStar.spec_f || [], as = activeStar.spec_a || [];
      if (fs.length > 2) {
        const minF = fs[0], maxF = fs[fs.length - 1];
        const maxA = Math.max(...as, 10);
        const Wp = spC.width - pad.l - pad.r, Hp = spC.height - pad.t - pad.b;

        ctxS.strokeStyle = "#38bdf8";
        ctxS.lineWidth = 1.6;
        ctxS.beginPath();
        fs.forEach((f, i) => {
          const x = pad.l + ((f - minF) / Math.max(maxF - minF, 1e-5)) * Wp;
          const y = pad.t + Hp - (as[i] / (1.12 * maxA)) * Hp;
          if (i === 0) ctxS.moveTo(x, y); else ctxS.lineTo(x, y);
        });
        ctxS.stroke();

        // Highlight extracted pre-whitened eigenmodes
        (activeStar.modes || []).slice(0, 5).forEach(m => {
          if (m.freq_cpd >= minF && m.freq_cpd <= maxF) {
            const mx = pad.l + ((m.freq_cpd - minF) / Math.max(maxF - minF, 1e-5)) * Wp;
            ctxS.strokeStyle = "rgba(250,204,21,0.65)";
            ctxS.setLineDash([3, 3]);
            ctxS.beginPath(); ctxS.moveTo(mx, pad.t); ctxS.lineTo(mx, pad.t + Hp); ctxS.stroke();
            ctxS.setLineDash([]);
          }
        });

        ctxS.fillStyle = muted;
        ctxS.font = "12px monospace";
        ctxS.fillText(`${Math.round(maxA)} ppm`, 4, pad.t + 10);
        ctxS.fillText(`0`, 34, pad.t + Hp);
        ctxS.fillText(`${minF.toFixed(1)} d⁻¹`, pad.l, spC.height - 6);
        ctxS.fillText(`${maxF.toFixed(1)} d⁻¹`, pad.l + Wp - 55, spC.height - 6);
        const m0 = (activeStar.modes && activeStar.modes[0]) ? activeStar.modes[0] : null;
        const alphaDisp = activeStar.regime.includes("Scuti") ? 16.0 : 220.0;
        document.getElementById("specStats").textContent = m0
          ? `f₁=${m0.freq_cpd.toFixed(2)} d⁻¹ → ${Math.round(m0.freq_cpd * alphaDisp)} Hz`
          : "";
      }
    }

    // Build showcase quick-select pills
    const pillBar = document.getElementById("pillBar");
    CONFIG.stars.filter(s => s.is_showcase).forEach(s => {
      const b = document.createElement("button");
      b.className = "px-2.5 py-1 rounded-full text-xs font-medium border border-[var(--border)] bg-[var(--background)] hover:opacity-85 transition";
      b.style.borderColor = regimeColor(s.regime);
      b.textContent = "★ " + s.name;
      b.onclick = () => selectAndPlay(s);
      pillBar.appendChild(b);
    });

    document.getElementById("btnReplay").onclick = () => { if (activeStar) playStar(activeStar); };
    document.getElementById("btnStop").onclick = stopAllAudio;
    document.getElementById("btnTour").onclick = () => {
      stopAllAudio();
      if (CONFIG.ensemble_url) {
        htmlAudio = new Audio(CONFIG.ensemble_url);
        isPlaying = true;
        document.getElementById("engineStatus").textContent = "Playing 12s Seven Sisters E→W Chord";
        htmlAudio.play().catch(() => {});
      } else {
        // Live East-to-West WebAudio staggered polyphonic cluster chord!
        const ctx = ensureAudioCtx();
        const now = ctx.currentTime;
        isPlaying = true;
        playStartCtxTime = now;
        playDurS = 9.0;
        const sisters = CONFIG.stars
          .filter(s => ["Pleione","Atlas","Alcyone","Merope","Maia","Taygeta","Electra"].includes(s.name))
          .sort((a, b) => a.x_disp - b.x_disp);
        sisters.forEach((s, idx) => {
          const tOn = now + idx * 0.85;
          const pan = ctx.createStereoPanner();
          pan.pan.value = Math.max(-0.85, Math.min(0.85, (s.x_disp / 2438 - 0.5) * 1.7));
          const g = ctx.createGain();
          g.gain.setValueAtTime(0.0001, tOn);
          g.gain.linearRampToValueAtTime(0.18, tOn + 0.35);
          g.gain.setValueAtTime(0.18, now + 8.3);
          g.gain.exponentialRampToValueAtTime(0.0001, now + 9.0);
          pan.connect(g).connect(ctx.destination);
          activeNodes.push(pan, g);
          (s.modes || [{freq_cpd: 1.0, amp_ppm: 100}]).slice(0, 3).forEach(m => {
            const osc = ctx.createOscillator();
            osc.type = "sine";
            osc.frequency.value = s.name === "Maia" ? 110.0 : Math.max(65, Math.min(2000, m.freq_cpd * 220.0));
            const mg = ctx.createGain();
            mg.gain.value = 0.45;
            osc.connect(mg).connect(pan);
            osc.start(tOn);
            osc.stop(now + 9.05);
            activeNodes.push(osc, mg);
          });
        });
        document.getElementById("engineStatus").textContent = "Live E→W Seven Sisters Polyphonic Chord";
      }
    };

    window.addEventListener("themechange", () => drawCharts(0, false));
    renderToolTabs();
    renderSvgStars();
    // Pre-select Atlas (without autoplaying before user gesture)
    const defStar = CONFIG.stars.find(s => s.name === "Atlas") || CONFIG.stars[0];
    if (defStar) {
      activeStar = defStar;
      document.getElementById("stName").textContent = defStar.name;
      document.getElementById("stBadge").textContent = defStar.regime;
      document.getElementById("stMeta").textContent =
        `TIC ${defStar.tic_id} · EPIC ${defStar.epic_id} · G = ${defStar.g_mag.toFixed(2)} · ${defStar.sp_type} · Tap 'Play Star' or any star on the sky map!`;
      renderSvgStars();
      drawCharts(0, false);
    }
  </script>
</body>
</html>
"""


def encode_resized_b64(img_path: Path, w: int, h: int, quality: int = 72) -> str:
    im = Image.open(img_path).resize((w, h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    APP_DIR.mkdir(parents=True, exist_ok=True)
    touch_data = json.loads(TOUCH_JSON.read_text())
    sonify_data = json.loads(SONIFY_JSON.read_text())

    # 1. Generate high-res WCS star overlay figure
    fig4_path = make_wcs_overlay_figure(touch_data)
    print(f"Generated {fig4_path.name}")

    # 2. Build full Kiosk Web App (app/index.html) referencing relative ../images and ../audio M4As
    audio_urls = {}
    for srec in sonify_data["showcase_stars"]:
        slug = srec["slug"]
        audio_urls[slug] = {
            k: "../audio/" + slug + "/" + Path(v["m4a"]).name
            for k, v in srec["renders"].items()
        }
    kiosk_cfg = {
        "opt_src": "../images/display_optical_opo0420a_2438x1758.jpg",
        "ir_src": "../images/display_wise_ir_aligned_2438x1758.jpg",
        "ensemble_url": "../audio/" + Path(sonify_data["ensemble_track"]["m4a"]).name,
        "audio_urls": audio_urls,
        "stars": touch_data["stars"],
    }
    kiosk_html = KIOSK_HTML_TEMPLATE.replace("__EMBEDDED_CONFIG_JSON__", json.dumps(kiosk_cfg, separators=(",", ":")))
    (APP_DIR / "index.html").write_text(kiosk_html)
    print(f"Wrote full local Kiosk App: app/index.html ({(APP_DIR / 'index.html').stat().st_size / 1e6:.2f} MB)")

    # Write lightweight local HTTP server launcher scripts/serve_kiosk.py
    (PROJECT_DIR / "scripts" / "serve_kiosk.py").write_text(
        '#!/usr/bin/env python3\n'
        '"""Serve the Pleiades Interactive Touchscreen Kiosk at http://127.0.0.1:8765/app/index.html"""\n'
        'import functools, http.server, pathlib\n'
        'root = pathlib.Path(__file__).resolve().parent.parent\n'
        'handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))\n'
        'print("Serving Pleiades Touchscreen Kiosk at http://127.0.0.1:8765/app/index.html")\n'
        'http.server.ThreadingHTTPServer(("127.0.0.1", 8765), handler).serve_forever()\n'
    )

    # 3. Build compact (<210 KB) self-contained side-pane HTML source for Antigravity generative_ui
    opt_b64 = encode_resized_b64(PROJECT_DIR / "images" / "display_optical_opo0420a_2438x1758.jpg", 860, 620, quality=68)
    ir_b64 = encode_resized_b64(PROJECT_DIR / "images" / "display_wise_ir_aligned_2438x1758.jpg", 860, 620, quality=64)

    # Keep all 11 showcase stars + top 55 brightest/highest-SNR in-frame cluster stars with downsampled 70-pt curves
    cand_faint = [s for s in touch_data["stars"] if not s["is_showcase"]]
    cand_faint.sort(key=lambda s: (-(s["peak_snr"] or 0), s["g_mag"]))
    compact_stars = []
    for s in [x for x in touch_data["stars"] if x["is_showcase"]] + cand_faint[:54]:
        sc = dict(s)
        sc["lc_t"] = sc["lc_t"][::2]
        sc["lc_y"] = sc["lc_y"][::2]
        sc["spec_f"] = sc["spec_f"][::2]
        sc["spec_a"] = sc["spec_a"][::2]
        compact_stars.append(sc)

    sidepane_cfg = {
        "opt_src": opt_b64,
        "ir_src": ir_b64,
        "ensemble_url": None,
        "audio_urls": None,
        "stars": compact_stars,
    }
    sidepane_html = KIOSK_HTML_TEMPLATE.replace("__EMBEDDED_CONFIG_JSON__", json.dumps(sidepane_cfg, separators=(",", ":")))
    tmp_html = Path("/tmp/pleiades_sidepane_source.html")
    tmp_html.write_text(sidepane_html)
    print(f"Staged self-contained side-pane HTML ({tmp_html.stat().st_size / 1024:.1f} KB)")

    # 4. Copy key figures to ARTIFACT_DIR so Markdown report embeds resolve per <artifacts> spec
    for src_fig in [
        PROJECT_DIR / "images" / "wcs_coverage_verification.png",
        FIG_DIR / "seven_sisters_k2_tess_seismology.png",
        FIG_DIR / "tool_comparison_spectrograms.png",
        FIG_DIR / "pleiades_hr_and_sky_sonification_map.png",
        FIG_DIR / "pleiades_touchscreen_wcs_overlay.png",
    ]:
        shutil.copy2(src_fig, ARTIFACT_DIR / src_fig.name)
    print("Copied all 5 figures into conversation artifact directory.")


if __name__ == "__main__":
    main()
