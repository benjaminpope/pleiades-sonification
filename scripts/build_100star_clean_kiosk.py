#!/usr/bin/env python3
"""
Build the Final Streamlined 100-Star Macquarie / AAO-MQ Pleiades Touchscreen Kiosk & Side-Pane Prototype:
  1. Rounds out the sample to the 100 brightest non-eclipsing-binary Pleiades member stars inside
     David Malin's 1983 AAO/UKST `UKS 18` FOV (covering ALL bright visible cluster stars down to G ~ 12.0,
     calibrated via our 913-star K2SC+CBV pipeline on K2 targets and multi-sector TESS SPOC/QLP on the
     bright cluster stars that missed a 2015 K2 target mask).
  2. Strips ALL eclipsing binaries (both catalogued EBs like HD 23642 = V1229 Tau and any empirical
     occultation/dipper light curves) from the 100-star display and showcase bar.
  3. Replaces pipeline/mission production tags in the popup with clean astrophysical variability
     classifications (`SPB star`, `Be / SPB star`, `HgMn star`, `δ Scuti star`, `γ Doradus star`,
     `Rotating A star`, `Spotted F dwarf`, `Solar-type rotator`, `Spotted K dwarf`, etc.).
  4. Strips the developer comparison options bar at the top and locks the exhibit to Ben's chosen
     `Image: 0` configuration: David Malin `UKS 18` + 100 Sky Blue (`#60A5FA`) circles + Compact
     Top-Left Corner Popup connected by a dashed Sky Blue leader line to the amber-highlighted star.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import astropy.io.fits as fits
from astropy.timeseries import LombScargle
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import skew

PROJECT_DIR = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
ARTIFACT_DIR = Path("/Users/benpope/.gemini/antigravity/brain/428c3ea8-a1dd-4181-909a-64e1146cbb0f")
if str(PROJECT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR / "scripts"))

from build_and_apply_ensemble_cbvs import (
    N_CBVS_PROD,
    apply_regularized_lk_cbv_corrector,
    load_archival_k2sc_exact_lc,
    load_dr25_k2sc_v2_patch_lc,
    load_halo_kepler_lc,
)
from build_cbv_examples_gallery import load_cbv_priors_lookup
from build_v3_compact_malin_kiosk import (
    clean_star_display_name,
    encode_full_b64,
    estimate_photometric_spt,
    js_tan_project,
    load_fits_lc as load_tess_fits_lc,
)
from generate_sonifications_and_plots import detrend_highpass_spline
from render_faithful_3octave_sonifications import (
    ALPHA0_HZ_PER_CPD,
    AUDIO_DIR,
    C3_HZ,
    C4_HZ,
    C6_HZ,
    SONIFY_INDEX_JSON,
    WHITE2017_FREQS_CPD,
    choose_octave_shift_m,
    fit_fourier_modes_for_star,
    freq_to_note_str,
    render_engine1_modal_linear,
    render_engine2_modal_perceptual,
    render_engine3_strauss_spectralizer_3oct,
    render_engine4_phase_vocoder_waveform,
)
from update_kiosk_79stars_from_cbv import (
    extract_native_cbv_lc_and_10x_psd,
    refresh_studio_audio_from_cbv,
    slugify_name,
)

MASTER_CSV = PROJECT_DIR / "catalogs" / "pleiades_members_master.csv"
STAR_SUMMARY_CSV = PROJECT_DIR / "catalogs" / "pleiades_stars_with_lc_summary.csv"
MANIFEST_CSV = PROJECT_DIR / "catalogs" / "pleiades_lightcurves_manifest.csv"
MALIN_WCS_JSON = PROJECT_DIR / "images" / "malin_uks018_wcs.json"
CBV_FITS = PROJECT_DIR / "data" / "k2sc_c04_pleiades_cbvs.fits"
PATCH_DIR = PROJECT_DIR / "data" / "k2sc_v2_patches"
CAL_100_NPZ = PROJECT_DIR / "data" / "k2sc_cbv_calibrated_100.npz"
TOUCH_JSON = PROJECT_DIR / "catalogs" / "touchscreen_stars.json"
FIG_DIR = PROJECT_DIR / "figures"
APP_DIR = PROJECT_DIR / "app"

# Known Pleiades eclipsing binaries (V1229 Tau = HD 23642, HCG 76, MHO 4, David+2016 / Rebull+2016 EBs)
KNOWN_EB_EPICS = {211082420, 211093684, 211059979, 210822691, 211002562, 211072441}
KNOWN_EB_TICS = {125754991, 35159657}


def is_catalog_eb(row: pd.Series) -> bool:
    ep = int(row["epic_id"]) if pd.notna(row["epic_id"]) else -1
    tic = int(row["tic_id"])
    if ep in KNOWN_EB_EPICS or tic in KNOWN_EB_TICS:
        return True
    ot = str(row.get("otype", "")).strip()
    mid = str(row.get("main_id", "")).strip()
    if any(tag in ot.lower() for tag in ("eb*", "algol", "blyr", "wuma", "ecl")):
        return True
    if any(tag in mid.lower() for tag in ("v1229 tau", "hd 23642", "et tau", "eu tau")):
        return True
    return False


def is_empirical_eclipse_dipper(y_ppm: np.ndarray) -> bool:
    """Reject any uncatalogued eclipsing binary / occultation dipper with sharp downward dips."""
    if len(y_ppm) < 200:
        return False
    med = float(np.median(y_ppm))
    p01 = float(np.percentile(y_ppm, 1.0))
    p99 = float(np.percentile(y_ppm, 99.0))
    up_ex = max(p99 - med, 20.0)
    dn_ex = med - p01
    sk = float(skew(y_ppm))
    return bool((dn_ex > 2.55 * up_ex) and (dn_ex > 800.0) and (sk < -1.35))


def classify_variability_type(
    short_name: str,
    sp_type: str,
    otype: str,
    bp_rp: float | None,
    g_mag: float,
    dom_freq_cpd: float,
    max_amp_ppm: float,
) -> str:
    """Assign a concise, astrophysically accurate stellar variability classification for the popup."""
    if short_name == "Maia":
        return "HgMn star"
    if short_name in ("Alcyone", "Electra", "Merope", "Pleione"):
        return "Be / SPB star"
    if short_name in ("Taygeta", "Atlas"):
        return "SPB star"

    spt_u = (sp_type or "").upper().strip()
    ot_u = (otype or "").strip()
    c0 = (float(bp_rp) - 0.055) if (bp_rp is not None and np.isfinite(bp_rp)) else (0.22 * (g_mag - 5.67) - 0.15)

    if ot_u == "dS*":
        return "δ Scuti star"
    if ot_u == "gD*":
        return "γ Doradus star"
    if ot_u == "Pe*" or "SI" in spt_u or "HG" in spt_u or "CR" in spt_u:
        return "Ap / Bp star"

    # B-type stars (B5 - B9.5)
    if spt_u.startswith("B") or c0 < -0.01:
        if "E" in spt_u.split("(")[0] and not spt_u.startswith("BE"):
            return "Be / SPB star"
        if 0.22 <= dom_freq_cpd <= 3.8 and max_amp_ppm >= 35.0:
            return "SPB star"
        return "Rotating B star" if max_amp_ppm >= 25.0 else "B-type star"

    # A and early-F stars (A0 - F5)
    if spt_u.startswith("A") or spt_u.startswith(("F0", "F1", "F2", "F3", "F4", "F5")) or c0 <= 0.46:
        if dom_freq_cpd >= 4.8:
            return "δ Scuti star"
        if (spt_u.startswith("F") or c0 >= 0.18) and (0.28 <= dom_freq_cpd < 4.8) and max_amp_ppm >= 50.0:
            return "γ Doradus star"
        if dom_freq_cpd >= 0.25 and max_amp_ppm >= 40.0 and c0 >= 0.08:
            return "Pulsating A/F star"
        return "Rotating A star" if spt_u.startswith("A") else "F-type star"

    # Late-F, G, K, M stars (rotational spot modulation on the 125 Myr Pleiades gyrochrone)
    if spt_u.startswith("F") or c0 <= 0.68:
        return "Spotted F dwarf"
    if spt_u.startswith("G") or c0 <= 0.98:
        return "Solar-type rotator"
    if spt_u.startswith("K") or c0 <= 1.85:
        return "Spotted K dwarf"
    return "Spotted M dwarf"


def load_best_tess_for_star(tic_id: int, row: pd.Series, manifest: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float]:
    """Load stitched TESS SPOC 120s (preferred) or TESS-SPOC/QLP light curve for TESS-only or dSct stars."""
    rows_m = manifest[(manifest["tic_id"] == tic_id) & (manifest["mission_group"] == "TESS")]
    spoc = rows_m[(rows_m["author"] == "SPOC") & (rows_m["sequence_number"].isin([42, 43, 44]))].sort_values("sequence_number")
    if spoc.empty:
        spoc = rows_m[rows_m["author"] == "SPOC"].sort_values("sequence_number").head(3)
    if not spoc.empty:
        tl_l, yl_l = [], []
        for _, sr in spoc.iterrows():
            ti, yi = load_tess_fits_lc(sr["local_path"], "SPOC")
            if len(ti) > 50:
                tl_l.append(ti)
                yl_l.append(yi - np.median(yi))
        if tl_l:
            t_cat, y_cat = np.concatenate(tl_l), np.concatenate(yl_l)
            # Remove >12 d TESS scattered-light baseline gently while preserving rotational & pulsation signals
            t_d, y_d = detrend_highpass_spline(t_cat, y_cat, window_days=8.0)
            ptp = max(1.4826 * float(np.median(np.abs(np.diff(y_d)))) / np.sqrt(2.0), 8.0)
            return t_d, y_d, ptp

    # Fallback to TESS-SPOC or QLP single-sector or stitched S42-44
    tspoc = rows_m[rows_m["author"].isin(["TESS-SPOC", "QLP"])].sort_values(["author", "sequence_number"])
    s42_44 = tspoc[tspoc["sequence_number"].isin([42, 43, 44])]
    use_rows = s42_44 if not s42_44.empty else tspoc.head(2)
    tl_l, yl_l = [], []
    for _, sr in use_rows.iterrows():
        ti, yi = load_tess_fits_lc(sr["local_path"], sr["author"])
        if len(ti) > 30:
            tl_l.append(ti)
            yl_l.append(yi - np.median(yi))
    t_cat, y_cat = np.concatenate(tl_l), np.concatenate(yl_l)
    t_d, y_d = detrend_highpass_spline(t_cat, y_cat, window_days=9.0)
    ptp = max(1.4826 * float(np.median(np.abs(np.diff(y_d)))) / np.sqrt(2.0), 10.0)
    return t_d, y_d, ptp


CLEAN_KIOSK_100_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Sounds of the Seven Sisters — Macquarie University / AAO-MQ Pleiades Touchscreen</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    html, body { overscroll-behavior: none; user-select: none; -webkit-user-select: none; }
    .star-hit { cursor: pointer; }
    .star-ring { transition: stroke-width 0.14s ease, opacity 0.14s ease; }
    .star-hit:hover .star-ring { stroke-width: 3.0px !important; opacity: 1 !important; }
    @keyframes pulseTarget {
      0% { transform: scale(0.95); opacity: 0.92; }
      70% { transform: scale(1.55); opacity: 0.18; }
      100% { transform: scale(1.75); opacity: 0; }
    }
    .pulse-ring { animation: pulseTarget 1.9s infinite ease-out; transform-origin: center; transform-box: fill-box; }
    .glass-popup {
      background: rgba(9, 15, 29, 0.92);
      backdrop-filter: blur(10px);
      -webkit-backdrop-filter: blur(10px);
      box-shadow: 0 14px 34px rgba(0, 0, 0, 0.68);
    }
  </style>
</head>
<body class="bg-[#060a12] text-slate-100 antialiased m-0 p-2 md:p-3">
  <div class="max-w-[1400px] mx-auto space-y-2">
    <!-- Clean Single-Bar Visitor Header (all prototype toggles stripped) -->
    <div class="bg-slate-900/95 border border-slate-700/80 rounded-xl px-3.5 py-2 flex flex-wrap items-center justify-between gap-2">
      <div class="flex items-center gap-2.5">
        <span class="px-2 py-0.5 rounded bg-[#A6192E] text-white text-[10px] font-bold tracking-wider uppercase">Macquarie · AAO-MQ</span>
        <div>
          <h1 class="text-sm md:text-base font-bold tracking-tight text-white">Sounds of the Seven Sisters — Pleiades (M45)</h1>
          <p class="text-[11px] text-slate-400">Touch any of the 100 cluster stars to hear its oscillation transposed around Middle C (Taygeta = 261.6 Hz)</p>
        </div>
      </div>
      <div class="flex items-center gap-1.5 text-xs">
        <button id="btnTour" class="px-3 py-1 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold transition">
          ▶ Seven Sisters Chord
        </button>
        <button id="btnStop" class="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-600 font-medium transition">
          ■ Stop
        </button>
      </div>
    </div>

    <!-- Full-Bleed David Malin UKS 18 Sky Viewport -->
    <div id="skyWrap" class="relative w-full mx-auto overflow-hidden rounded-xl border border-slate-700/90 bg-black select-none" style="aspect-ratio: 1000 / 800;">
      <img id="imgPrimary" alt="David Malin UKS 18 Pleiades" class="absolute inset-0 w-full h-full object-cover pointer-events-none" />

      <svg id="skySvg" viewBox="0 0 1000 800" class="absolute inset-0 w-full h-full"></svg>

      <!-- Compact Top-Left Corner Popup (Locked to Image: 0 layout) -->
      <div id="starPopup" class="glass-popup absolute z-20 w-[262px] sm:w-[288px] rounded-xl border-2 p-2.5 space-y-1.5 text-slate-100" style="left: 14px; top: 14px; border-color: #60A5FA;">
        <div class="flex items-start justify-between gap-1.5 pb-0.5">
          <div class="min-w-0">
            <h2 id="popTitle" class="text-[13px] sm:text-[14px] font-bold text-white truncate">Taygeta (19 Tau) · B6IV</h2>
            <p id="popSub" class="text-[11px] text-[#93c5fd] font-medium truncate mt-0.5">SPB star · ν₁ = 0.638 d⁻¹ → 262 Hz (C4)</p>
          </div>
          <div class="flex items-center gap-1 shrink-0">
            <button id="btnReplay" title="Replay stellar sound" class="px-2 py-0.5 rounded bg-sky-500 hover:bg-sky-400 text-slate-950 text-[11px] font-bold transition">🔊</button>
            <button id="btnClosePop" title="Hide card" class="px-1.5 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-400 text-[11px] font-bold">✕</button>
          </div>
        </div>

        <!-- Light Curve ΔF/F [ppm] vs Time [d] -->
        <div>
          <div class="text-[10.5px] font-bold text-slate-200 mb-0.5">Light Curve ΔF/F [ppm] vs Time [d]</div>
          <canvas id="lcCanvas" class="w-full h-[68px] rounded border border-slate-700/80 bg-[#050912] block"></canvas>
        </div>

        <!-- Power P(ν) [10⁴ ppm²] (10× oversampled) -->
        <div>
          <div class="text-[10.5px] font-bold text-slate-200 mb-0.5">Power P(ν) [10⁴ ppm²] (10× oversampled)</div>
          <canvas id="specCanvas" class="w-full h-[70px] rounded border border-slate-700/80 bg-[#050912] block"></canvas>
        </div>
      </div>

      <!-- Subtle Attribution Footer -->
      <div class="absolute bottom-2 left-2.5 z-10 px-2 py-0.5 rounded bg-[#090d16]/85 border border-slate-700/80 text-[10px] text-slate-300 pointer-events-none">
        East ← · North ↑ · © Australian Astronomical Observatory / ROE · UK Schmidt Telescope Photograph by David Malin (UKS 18)
      </div>
    </div>

    <!-- Quick-Select Bar for Featured Stars -->
    <div id="pillBar" class="flex flex-wrap items-center gap-1 px-0.5"></div>
  </div>

  <script>
    const CONFIG = __EMBEDDED_CONFIG_JSON__;

    const W = 1000, H = 800;
    const C3_HZ = 130.8128, C4_HZ = 261.6256, C6_HZ = 1046.5023;
    const RING_STROKE = "#60A5FA";
    const RING_GLOW = "rgba(96,165,250,0.22)";

    let popupVisible = true;
    let activeStar = null;
    let audioCtx = null;
    let activeNodes = [];
    let htmlAudio = null;
    let isPlaying = false;

    const skyWrap = document.getElementById("skyWrap");
    const imgPrimary = document.getElementById("imgPrimary");
    const skySvg = document.getElementById("skySvg");
    const starPopup = document.getElementById("starPopup");
    imgPrimary.src = CONFIG.malin_src;

    function ensureAudioCtx() {
      if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      if (audioCtx.state === "suspended") audioCtx.resume();
      return audioCtx;
    }

    function stopAllAudio() {
      isPlaying = false;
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

      // Dashed Sky Blue leader line from the exact right/bottom edge of the Top-Left popup to the active star!
      if (activeStar && popupVisible) {
        const wrapRect = skyWrap.getBoundingClientRect();
        const popRect = starPopup.getBoundingClientRect();
        const popRightSvg = wrapRect.width > 0 ? ((popRect.right - wrapRect.left) / wrapRect.width) * W : 298;
        const popBotSvg   = wrapRect.height > 0 ? ((popRect.bottom - wrapRect.top) / wrapRect.height) * H : 258;
        const popLeftSvg  = 14;
        const popTopSvg   = 14;

        const sx = activeStar.x_malin, sy = activeStar.y_malin;
        const rStar = activeStar.is_showcase ? 9.5 : Math.max(3.6, 8.2 - 0.36 * activeStar.g_mag);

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
          line.setAttribute("stroke", RING_STROKE);
          line.setAttribute("stroke-width", "1.5");
          line.setAttribute("stroke-dasharray", "5.5 4.0");
          line.setAttribute("opacity", "0.88");
          skySvg.appendChild(line);
        }
      }

      [...CONFIG.stars].reverse().forEach(s => {
        const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
        g.setAttribute("class", "star-hit");
        const rVis = s.is_showcase ? 9.2 : Math.max(3.6, 8.2 - 0.36 * s.g_mag);
        const isSel = activeStar && activeStar.tic_id === s.tic_id;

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

    function playWebAudio3Octave(star, dur = 6.0) {
      const ctx = ensureAudioCtx();
      const sr = ctx.sampleRate;
      const now = ctx.currentTime;
      isPlaying = true;

      const panVal = Math.max(-0.8, Math.min(0.8, (star.x_malin / W - 0.5) * 1.6));
      const nSamp = Math.floor(sr * dur);
      const buf = ctx.createBuffer(1, nSamp, sr);
      const data = buf.getChannelData(0);
      const alpha = star.alpha_hz_per_cpd || 409.8145;
      const modes = (star.modes && star.modes.length) ? star.modes : [{ freq_cpd: star.dom_freq_cpd || 0.6384, amp_ppm: 200, phase_rad: 0 }];

      let kept = modes.filter(m => m.freq_cpd * alpha >= C3_HZ && m.freq_cpd * alpha <= C6_HZ);
      if (!kept.length) kept = [{ freq_cpd: Math.min(C6_HZ, Math.max(C3_HZ, modes[0].freq_cpd * alpha)) / alpha, amp_ppm: 200, phase_rad: 0 }];
      const maxA = Math.max(...kept.map(m => m.amp_ppm), 1e-3);
      for (const m of kept) {
        const fh = Math.round(m.freq_cpd * alpha * dur) / dur;
        const w = Math.pow(m.amp_ppm / maxA, 0.65);
        const phi = m.phase_rad || 0;
        const twoPiF = 2 * Math.PI * fh / sr;
        for (let i = 0; i < nSamp; i++) data[i] += w * Math.cos(twoPiF * i + phi);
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
      const hpf = ctx.createBiquadFilter(); hpf.type = "highpass"; hpf.frequency.value = C3_HZ; hpf.Q.value = 0.707;
      const lpf = ctx.createBiquadFilter(); lpf.type = "lowpass";  lpf.frequency.value = C6_HZ; lpf.Q.value = 0.707;
      const panner = ctx.createStereoPanner(); panner.pan.value = panVal;
      src.connect(hpf).connect(lpf).connect(panner).connect(ctx.destination);
      src.onended = () => { isPlaying = false; drawCharts(); };
      src.start(now);
      activeNodes.push(src, hpf, lpf, panner);
      drawCharts();
    }

    function playStar(star) {
      stopAllAudio();
      const m4aUrl = CONFIG.audio_urls && star.showcase_slug ? CONFIG.audio_urls[star.showcase_slug] : null;
      if (m4aUrl) {
        htmlAudio = new Audio(m4aUrl);
        isPlaying = true;
        drawCharts();
        htmlAudio.play().catch(() => playWebAudio3Octave(star, 6.0));
        htmlAudio.onended = () => { isPlaying = false; drawCharts(); };
      } else {
        playWebAudio3Octave(star, 6.0);
      }
    }

    function updatePopupText(star) {
      const sptClean = (star.sp_type || "").replace(" (phot)", "");
      document.getElementById("popTitle").textContent = `${star.full_name || star.name} · ${sptClean}`;
      const noteShort = (star.musical_note || "").split("(")[0].trim();
      const fStr = star.dom_freq_cpd >= 10 ? star.dom_freq_cpd.toFixed(2) : star.dom_freq_cpd.toFixed(3);
      document.getElementById("popSub").textContent =
        `${star.var_class} · ν₁ = ${fStr} d⁻¹ → ${Math.round(star.dom_audio_hz)} Hz (${noteShort})`;
    }

    function selectAndPlay(star) {
      activeStar = star;
      updatePopupText(star);
      renderSvgStars();
      playStar(star);
    }

    function setupHiDPICanvas(canvas) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
      const w = canvas.clientWidth || 256;
      const h = canvas.clientHeight || 68;
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      return { ctx, w, h };
    }

    function drawCharts() {
      if (!activeStar || !popupVisible) return;
      const lcEl = document.getElementById("lcCanvas");
      const spEl = document.getElementById("specCanvas");
      const { ctx: ctxL, w: wL, h: hL } = setupHiDPICanvas(lcEl);
      const { ctx: ctxS, w: wS, h: hS } = setupHiDPICanvas(spEl);
      const pad = { l: 34, r: 6, t: 7, b: 14 };

      // 1. Stationary Native-Cadence Light Curve ΔF/F [ppm] vs Time [d]
      const ts = activeStar.lc_t || [], ys = activeStar.lc_y || [];
      if (ts.length > 2) {
        const minT = ts[0], maxT = ts[ts.length - 1];
        const minY = Math.min(...ys), maxY = Math.max(...ys);
        const ampHalf = Math.max(Math.abs(minY), Math.abs(maxY), 15) * 1.12;
        const Wp = wL - pad.l - pad.r, Hp = hL - pad.t - pad.b;

        ctxL.strokeStyle = "rgba(148,163,184,0.22)";
        ctxL.setLineDash([2, 2]);
        ctxL.lineWidth = 0.8;
        ctxL.beginPath(); ctxL.moveTo(pad.l, pad.t + Hp / 2); ctxL.lineTo(pad.l + Wp, pad.t + Hp / 2); ctxL.stroke();
        ctxL.setLineDash([]);

        ctxL.strokeStyle = RING_STROKE;
        ctxL.lineWidth = 1.45;
        ctxL.lineJoin = "round";
        ctxL.beginPath();
        for (let i = 0; i < ts.length; i++) {
          const x = pad.l + ((ts[i] - minT) / Math.max(maxT - minT, 1e-5)) * Wp;
          const y = pad.t + Hp / 2 - (ys[i] / ampHalf) * (Hp / 2);
          if (i === 0) ctxL.moveTo(x, y); else ctxL.lineTo(x, y);
        }
        ctxL.stroke();

        ctxL.fillStyle = "#cbd5e1";
        ctxL.font = "9.5px monospace";
        const yTick = Math.round(ampHalf / 1.12);
        ctxL.fillText(`${yTick}`, 2, pad.t + 8);
        ctxL.fillText("0", 20, pad.t + Hp / 2 + 3);
        const stepT = maxT > 14 ? 5 : (maxT > 5 ? 2 : 0.2);
        for (let tv = stepT; tv < maxT * 0.96; tv += stepT) {
          const tx = pad.l + (tv / maxT) * Wp;
          ctxL.fillText(stepT >= 1 ? `${Math.round(tv)}` : tv.toFixed(1), tx - 4, hL - 2);
        }
      }

      // 2. 10x Rayleigh-Oversampled Power Spectrum P(ν) [10⁴ ppm²]
      const fs = activeStar.spec_f || [], psRaw = activeStar.spec_p || [];
      if (fs.length > 2) {
        const ps = psRaw.map(v => v / 1e4);
        const minF = fs[0], maxF = fs[fs.length - 1];
        const maxP = Math.max(...ps, 1e-4);
        const Wp = wS - pad.l - pad.r, Hp = hS - pad.t - pad.b;

        const al = activeStar.alpha_hz_per_cpd || 409.8145;
        const xC3 = pad.l + Math.max(0, Math.min(1, (C3_HZ / al - minF) / (maxF - minF))) * Wp;
        const xC6 = pad.l + Math.max(0, Math.min(1, (C6_HZ / al - minF) / (maxF - minF))) * Wp;
        if (xC6 > xC3) {
          ctxS.fillStyle = isPlaying ? "rgba(30,58,138,0.45)" : "rgba(30,58,138,0.28)";
          ctxS.fillRect(xC3, pad.t, xC6 - xC3, Hp);
        }

        ctxS.fillStyle = "rgba(56,189,248,0.28)";
        ctxS.beginPath();
        ctxS.moveTo(pad.l, pad.t + Hp);
        for (let i = 0; i < fs.length; i++) {
          const x = pad.l + ((fs[i] - minF) / Math.max(maxF - minF, 1e-5)) * Wp;
          const y = pad.t + Hp - (ps[i] / (1.12 * maxP)) * Hp;
          ctxS.lineTo(x, y);
        }
        ctxS.lineTo(pad.l + Wp, pad.t + Hp);
        ctxS.closePath();
        ctxS.fill();

        ctxS.strokeStyle = "#38bdf8";
        ctxS.lineWidth = 1.15;
        ctxS.lineJoin = "round";
        ctxS.beginPath();
        for (let i = 0; i < fs.length; i++) {
          const x = pad.l + ((fs[i] - minF) / Math.max(maxF - minF, 1e-5)) * Wp;
          const y = pad.t + Hp - (ps[i] / (1.12 * maxP)) * Hp;
          if (i === 0) ctxS.moveTo(x, y); else ctxS.lineTo(x, y);
        }
        ctxS.stroke();

        // Dominant frequency dashed gold line (matching Image: 0!)
        if (activeStar.dom_freq_cpd >= minF && activeStar.dom_freq_cpd <= maxF) {
          const dx = pad.l + ((activeStar.dom_freq_cpd - minF) / Math.max(maxF - minF, 1e-5)) * Wp;
          ctxS.strokeStyle = "#fbbf24";
          ctxS.lineWidth = 1.15;
          ctxS.setLineDash([3.5, 3.0]);
          ctxS.beginPath(); ctxS.moveTo(dx, pad.t); ctxS.lineTo(dx, pad.t + Hp); ctxS.stroke();
          ctxS.setLineDash([]);
        }

        ctxS.fillStyle = "#cbd5e1";
        ctxS.font = "9.5px monospace";
        const pLbl = maxP >= 100 ? `${Math.round(maxP)}` : (maxP >= 1 ? maxP.toFixed(0) : maxP.toFixed(2));
        ctxS.fillText(pLbl, 2, pad.t + 8);
        ctxS.fillText("0", 20, pad.t + Hp);
        const fSpan = maxF - minF;
        const stepF = fSpan > 25 ? 10 : (fSpan > 2.2 ? 1 : 0.2);
        for (let fv = Math.ceil(minF / stepF) * stepF; fv < maxF * 0.96; fv += stepF) {
          const fx = pad.l + ((fv - minF) / fSpan) * Wp;
          ctxS.fillText(stepF >= 1 ? `${Math.round(fv)}` : fv.toFixed(1), fx - 4, hS - 2);
        }
      }
    }

    document.getElementById("btnClosePop").onclick = (e) => { e.stopPropagation(); popupVisible = false; renderSvgStars(); };
    skyWrap.addEventListener("click", () => { popupVisible = false; renderSvgStars(); });
    starPopup.addEventListener("click", (e) => e.stopPropagation());
    window.addEventListener("resize", renderSvgStars);

    const pillBar = document.getElementById("pillBar");
    CONFIG.stars.filter(s => s.is_showcase).forEach(s => {
      const b = document.createElement("button");
      b.className = "px-2.5 py-0.5 rounded-full text-[11px] font-medium border border-slate-700 bg-slate-900 hover:bg-slate-800 text-slate-200 transition";
      b.textContent = `★ ${s.name} · ${s.var_class}`;
      b.onclick = () => { popupVisible = true; selectAndPlay(s); };
      pillBar.appendChild(b);
    });

    document.getElementById("btnReplay").onclick = () => { if (activeStar) playStar(activeStar); };
    document.getElementById("btnStop").onclick = stopAllAudio;
    document.getElementById("btnTour").onclick = () => {
      stopAllAudio();
      if (CONFIG.ensemble_url) {
        htmlAudio = new Audio(CONFIG.ensemble_url);
        isPlaying = true;
        htmlAudio.play().catch(() => {});
        htmlAudio.onended = () => { isPlaying = false; drawCharts(); };
      } else {
        const ctx = ensureAudioCtx();
        const now = ctx.currentTime;
        isPlaying = true;
        const sisters = CONFIG.stars
          .filter(s => ["Pleione","Atlas","Alcyone","Merope","Maia","Taygeta","Electra"].includes(s.name))
          .sort((a, b) => a.x_malin - b.x_malin);
        sisters.forEach((s, idx) => {
          const tOn = now + idx * 0.85;
          const pan = ctx.createStereoPanner();
          pan.pan.value = Math.max(-0.85, Math.min(0.85, (s.x_malin / W - 0.5) * 1.7));
          const hpf = ctx.createBiquadFilter(); hpf.type = "highpass"; hpf.frequency.value = C3_HZ;
          const lpf = ctx.createBiquadFilter(); lpf.type = "lowpass";  lpf.frequency.value = C6_HZ;
          const g = ctx.createGain();
          g.gain.setValueAtTime(0.0001, tOn);
          g.gain.linearRampToValueAtTime(0.16, tOn + 0.35);
          g.gain.setValueAtTime(0.16, now + 8.5);
          g.gain.exponentialRampToValueAtTime(0.0001, now + 9.4);
          hpf.connect(lpf).connect(pan).connect(g).connect(ctx.destination);
          activeNodes.push(hpf, lpf, pan, g);
          const al = s.alpha_hz_per_cpd || 409.8145;
          (s.modes || []).filter(m => m.freq_cpd * al >= C3_HZ && m.freq_cpd * al <= C6_HZ).slice(0, 4).forEach(m => {
            const osc = ctx.createOscillator();
            osc.type = "sine";
            osc.frequency.value = m.freq_cpd * al;
            const mg = ctx.createGain();
            mg.gain.value = 0.40;
            osc.connect(mg).connect(hpf);
            osc.start(tOn);
            osc.stop(now + 9.45);
            activeNodes.push(osc, mg);
          });
        });
      }
    };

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


def main() -> None:
    t0 = time.perf_counter()
    master = pd.read_csv(MASTER_CSV)
    star_sum = pd.read_csv(STAR_SUMMARY_CSV)
    manifest = pd.read_csv(MANIFEST_CSV)
    malin_wcs = json.loads(MALIN_WCS_JSON.read_text())["malin_uks018_north_up_east_left"]
    with np.load(PROJECT_DIR / "data" / "k2sc_cbv_calibrated_79.npz") as cal_79_npz:
        sonify_data = refresh_studio_audio_from_cbv(cal_79_npz)

    # Remove eclipsing binary HD 23642 from showcase index & remove stale audio/hd_23642 directory;
    # add V1210 Tau (F0V gamma Doradus star) so all 11 showcase stars are authentic stellar oscillators!
    shutil.rmtree(AUDIO_DIR / "hd_23642", ignore_errors=True)
    sonify_data["showcase_stars"] = [
        r for r in sonify_data["showcase_stars"]
        if r["epic_id"] not in KNOWN_EB_EPICS and r["tic_id"] not in KNOWN_EB_TICS
    ]

    cols_m = [c for c in master.columns if c not in star_sum.columns or c == "gaia_dr3_source_id"]
    df = star_sum.merge(master[cols_m], on="gaia_dr3_source_id", how="left")
    xm, ym = js_tan_project(df["ra_deg"].values, df["dec_deg"].values, malin_wcs)
    df["x_malin"], df["y_malin"] = xm, ym
    df["in_malin_safe"] = (
        (xm >= 14) & (xm <= malin_wcs["width"] - 14)
        & (ym >= 14) & (ym <= malin_wcs["height"] - 14)
        & ~((xm > 805) & (ym > 700))
    )
    fov = df[df["in_malin_safe"] & ((df["n_k2_files"] + df["n_tess_files"]) > 0)].sort_values("g_mag").reset_index(drop=True)

    # Render studio 3-octave audio for V1210 Tau (TIC 405484093, F0V gamma Doradus star, G=8.33) so we have 11 non-EB showcase stars!
    v1210_rows = fov[fov["tic_id"] == 405484093]
    if not v1210_rows.empty and not any(r["tic_id"] == 405484093 for r in sonify_data["showcase_stars"]):
        vr = v1210_rows.iloc[0]
        tv, yv, ev_ptp = load_best_tess_for_star(405484093, vr, manifest)
        ev = np.full_like(yv, ev_ptp)
        modes_v, _, _, _, stats_v = fit_fourier_modes_for_star("V1210 Tau", tv, yv, ev, 0.25, 8.0, max_modes=20, is_k2=False)
        dom_v = modes_v[0]["freq_cpd"]
        oct_v, al_v = choose_octave_shift_m(dom_v, "spb")
        hz_v = dom_v * al_v
        pan_v = float(np.clip((vr["x_malin"] / malin_wcs["width"] - 0.5) * 1.6, -0.75, 0.75))
        sdir_v = AUDIO_DIR / "v1210_tau"
        sdir_v.mkdir(parents=True, exist_ok=True)
        e1 = render_engine1_modal_linear(modes_v, al_v, sdir_v / "v1210_tau_1_modal_linear.wav", pan=pan_v)
        e2 = render_engine2_modal_perceptual(modes_v, al_v, sdir_v / "v1210_tau_2_modal_perceptual.wav", pan=pan_v)
        e3 = render_engine3_strauss_spectralizer_3oct(tv, yv, al_v, sdir_v / "v1210_tau_3_strauss_spectralizer.wav", pan=pan_v)
        e4 = render_engine4_phase_vocoder_waveform(tv, yv, modes_v, al_v, sdir_v / "v1210_tau_4_phase_vocoder_waveform.wav", pan=pan_v)
        sonify_data["showcase_stars"].append({
            "name": "V1210 Tau", "slug": "v1210_tau", "tic_id": 405484093, "epic_id": None,
            "sp_type": "F0V", "g_mag": round(float(vr["g_mag"]), 2),
            "ra_deg": round(float(vr["ra_deg"]), 6), "dec_deg": round(float(vr["dec_deg"]), 6),
            "x_disp": 0.0, "y_disp": 0.0, "var_type": "gdor", "dataset": "TESS SPOC S42–44",
            "description": "F0V (G=8.33) — γ Doradus g-mode pulsator",
            "dom_freq_cpd": round(dom_v, 5), "octave_shift_m": int(oct_v),
            "alpha_hz_per_cpd": round(al_v, 4), "dom_audio_hz": round(hz_v, 2),
            "musical_note": freq_to_note_str(hz_v), "fit_stats": stats_v, "top_modes": modes_v[:10],
            "renders": {
                "faithful_modal_linear": e1, "faithful_modal_perceptual": e2,
                "strauss_spectralizer_3oct": e3, "phase_vocoder_waveform": e4,
            },
        })
    SONIFY_INDEX_JSON.write_text(json.dumps(sonify_data, indent=2))
    showcase_by_tic = {int(r["tic_id"]): r for r in sonify_data["showcase_stars"]}

    k2_manifest = manifest[manifest["mission_group"] == "K2"].copy()
    halo_by_epic = {int(r["epic_id"]): r for _, r in k2_manifest[k2_manifest["author"] == "HALO"].iterrows()}
    k2sc_path_by_epic = {int(r["epic_id"]): str(r["local_path"]) for _, r in k2_manifest[k2_manifest["author"] == "K2SC"].drop_duplicates("epic_id").iterrows()}

    selected_stars = []
    selected_xy: list[tuple[float, float]] = []
    cal_100_dict: dict[str, np.ndarray] = {}
    eb_rejected = []

    with fits.open(CBV_FITS, memmap=False) as cbv_hdul:
        ch_meta, valid_cadencenos, _ = load_cbv_priors_lookup(cbv_hdul)

        # Ensure Active K Dwarf showcase (`TIC 385509986 = EPIC 211063000`, G=12.30) is included alongside top brightest!
        cand_rows = pd.concat([
            fov[fov["tic_id"].isin(showcase_by_tic.keys())],
            fov[~fov["tic_id"].isin(showcase_by_tic.keys())],
        ], ignore_index=True)

        for _, row in cand_rows.iterrows():
            if len(selected_stars) >= 100:
                break
            tic_i = int(row["tic_id"])
            if any(s["tic_id"] == tic_i for s in selected_stars):
                continue

            if is_catalog_eb(row):
                eb_rejected.append((tic_i, str(row.get("main_id", "")), "catalog_EB"))
                continue

            xs, ys = float(row["x_malin"]), float(row["y_malin"])
            is_show = tic_i in showcase_by_tic
            # Only guard against unresolved <6.5 px visual binary blends on the 1000x800 plate (e.g. HD 23631A/B at 0.9 px)
            if not is_show and selected_xy:
                min_d = min(np.hypot(xs - px, ys - py) for px, py in selected_xy)
                if min_d < 6.5:
                    continue

            ep_i = int(row["epic_id"]) if (pd.notna(row["epic_id"]) and row["n_k2_files"] > 0) else None
            raw_spt = str(row["sp_type"]).strip() if pd.notna(row["sp_type"]) and str(row["sp_type"]).strip() else ""
            srec = showcase_by_tic.get(tic_i)
            if is_show and srec and srec.get("sp_type"):
                raw_spt = srec["sp_type"]
            sp_type = raw_spt if raw_spt else estimate_photometric_spt(
                float(row["bp_rp"]) if pd.notna(row["bp_rp"]) else None,
                float(row["g_mag"]) if pd.notna(row["g_mag"]) else None,
            )

            # Decide whether super-Nyquist delta Scuti requires 120s TESS SPOC, else K2SC+CBV when K2 exists!
            is_dsct_hint = (
                str(row.get("otype", "")).strip() == "dS*"
                or (pd.notna(row["lomb_scargle_peak_freq_cpd"]) and float(row["lomb_scargle_peak_freq_cpd"]) >= 16.0 and float(row["lomb_scargle_peak_snr"]) >= 9.0)
            )
            use_tess = (ep_i is None) or (is_dsct_hint and row["n_tess_files"] > 0)

            if not use_tess and ep_i is not None:
                patch_p = PATCH_DIR / f"k2sc_v2_{ep_i}.npz"
                if ep_i in halo_by_epic:
                    lc_k2 = load_halo_kepler_lc(halo_by_epic[ep_i]["local_path"])
                elif patch_p.exists():
                    lc_k2 = load_dr25_k2sc_v2_patch_lc(patch_p)
                elif ep_i in k2sc_path_by_epic:
                    lc_k2 = load_archival_k2sc_exact_lc(k2sc_path_by_epic[ep_i])
                else:
                    lc_k2 = None

                if lc_k2 is not None and len(lc_k2) >= 600:
                    ch_key = (int(lc_k2.meta["MODULE"]), int(lc_k2.meta["OUTPUT"]))
                    res_cbv = apply_regularized_lk_cbv_corrector(
                        lc_k2, cbv_hdul, ch_meta[ch_key], valid_cadencenos,
                        n_cbvs=N_CBVS_PROD, protect_slow_astro=True,
                    )
                    cm = res_cbv["clean_mask"]
                    tl = lc_k2.time.value[cm]
                    yl_cal = (res_cbv["corrected_lc"].flux.value[cm] / np.median(res_cbv["corrected_lc"].flux.value[cm]) - 1.0) * 1e6
                    cal_100_dict[f"t_{ep_i}"] = tl
                    cal_100_dict[f"ycor_{ep_i}"] = yl_cal
                else:
                    use_tess = True

            if use_tess:
                if row["n_tess_files"] <= 0:
                    continue
                tl, yl_cal, _ = load_best_tess_for_star(tic_i, row, manifest)

            # Empirical occultation / eclipsing binary rejection!
            if not is_show and is_empirical_eclipse_dipper(yl_cal):
                eb_rejected.append((tic_i, str(row.get("main_id", "")), "empirical_dipper"))
                continue

            if is_show and srec:
                disp_name = clean_star_display_name(row["main_id"], srec["name"] if srec["name"] != "Active K Dwarf" else "", row["hd_id"], ep_i, tic_i)
                if srec["name"] == "Active K Dwarf":
                    disp_name = f"EPIC {ep_i}"
                elif srec["name"] == "V650 Tau":
                    disp_name = "V650 Tau (HD 23643)"
                elif srec["name"] == "V624 Tau":
                    disp_name = "V624 Tau (HD 23156)"
                elif srec["name"] == "V1210 Tau":
                    disp_name = "V1210 Tau (HD 23585)"
                short_name = srec["name"] if srec["name"] != "Active K Dwarf" else f"EPIC {ep_i}"
            else:
                disp_name = clean_star_display_name(row["main_id"], row["common_name"], row["hd_id"], ep_i, tic_i)
                short_name = disp_name.split("(")[0].strip()

            regime_hint = "δ Scuti p-mode Pulsator" if is_dsct_hint else ("SPB g-mode" if sp_type.upper().startswith("B") else "Cluster Member")
            lc_t, lc_y, spec_f, spec_p, modes_auto = extract_native_cbv_lc_and_10x_psd(
                tl, yl_cal, regime_hint,
                is_maia=(short_name == "Maia"),
                is_merope=(short_name == "Merope"),
                is_showcase=is_show,
            )

            if is_show and srec:
                modes_compact = [
                    {"freq_cpd": round(float(m["freq_cpd"]), 5), "amp_ppm": round(float(m["amp_ppm"]), 2), "phase_rad": round(float(m.get("phase_rad", 0.0)), 4)}
                    for m in srec["top_modes"][:8]
                ]
                dom_cpd = float(srec["dom_freq_cpd"])
                oct_m = int(srec["octave_shift_m"])
                alpha_star = float(srec["alpha_hz_per_cpd"])
                dom_hz = float(srec["dom_audio_hz"])
                note_str = srec["musical_note"]
            else:
                modes_compact = modes_auto
                dom_cpd = float(modes_compact[0]["freq_cpd"]) if modes_compact else 0.6384
                vtype_short = "dsct" if dom_cpd >= 4.8 else ("rot" if not sp_type.upper().startswith(("B", "A")) else "spb")
                oct_m, alpha_star = choose_octave_shift_m(dom_cpd, vtype_short)
                dom_hz = round(dom_cpd * alpha_star, 2)
                note_str = freq_to_note_str(dom_hz)

            max_amp = float(modes_compact[0]["amp_ppm"]) if modes_compact else 0.0
            var_class = classify_variability_type(
                short_name=short_name,
                sp_type=sp_type,
                otype=str(row.get("otype", "")) if pd.notna(row.get("otype")) else "",
                bp_rp=float(row["bp_rp"]) if pd.notna(row["bp_rp"]) else None,
                g_mag=float(row["g_mag"]),
                dom_freq_cpd=dom_cpd,
                max_amp_ppm=max_amp,
            )

            selected_stars.append({
                "tic_id": tic_i,
                "epic_id": ep_i,
                "name": short_name,
                "full_name": disp_name,
                "sp_type": sp_type,
                "var_class": var_class,
                "ra_deg": round(float(row["ra_deg"]), 5),
                "dec_deg": round(float(row["dec_deg"]), 5),
                "x_malin": round(xs, 2),
                "y_malin": round(ys, 2),
                "in_malin": True,
                "g_mag": round(float(row["g_mag"]), 2),
                "dom_freq_cpd": round(dom_cpd, 4),
                "octave_shift_m": oct_m,
                "alpha_hz_per_cpd": round(alpha_star, 4),
                "dom_audio_hz": round(dom_hz, 2),
                "musical_note": note_str,
                "is_showcase": is_show,
                "showcase_slug": srec["slug"] if (is_show and srec) else None,
                "modes": modes_compact,
                "lc_t": lc_t,
                "lc_y": lc_y,
                "spec_f": spec_f,
                "spec_p": spec_p,
            })
            selected_xy.append((xs, ys))

    # Order bright-to-faint so SVG draw order (`reverse()`) puts showcase & bright stars cleanly on top
    selected_stars.sort(key=lambda s: s["g_mag"])
    assert len(selected_stars) == 100, f"Expected exact 100 stars, got {len(selected_stars)}"
    np.savez_compressed(CAL_100_NPZ, **cal_100_dict)

    pts = np.array([[s["x_malin"], s["y_malin"]] for s in selected_stars])
    dmat = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1])
    np.fill_diagonal(dmat, 1e9)
    n_k2_in_100 = sum(1 for s in selected_stars if s["epic_id"] is not None)
    print(
        f"Selected exact {len(selected_stars)} non-EB Pleiades stars in UKS 18 ({n_k2_in_100} K2SC+CBV + "
        f"{100 - n_k2_in_100} bright TESS-only; stripped {len(eb_rejected)} EBs: {eb_rejected}):\n"
        f"  G range = [{selected_stars[0]['g_mag']:.2f}, {selected_stars[-1]['g_mag']:.2f}], "
        f"median NN = {np.median(dmat.min(axis=1)):.1f} px, min NN = {dmat.min():.1f} px"
    )
    vc_counts = pd.Series([s["var_class"] for s in selected_stars]).value_counts().to_dict()
    print(f"  Variability classes across the 100 stars: {vc_counts}")

    touch_bundle = {
        "calibration": sonify_data["calibration"],
        "malin_wcs": malin_wcs,
        "star_count_total": 100,
        "star_count_malin": 100,
        "eb_stripped": [ {"tic_id": t, "name": n, "reason": r} for t, n, r in eb_rejected ],
        "stars": selected_stars,
    }
    TOUCH_JSON.write_text(json.dumps(touch_bundle, separators=(",", ":")))

    # Build local kiosk app (`app/index.html`)
    APP_DIR.mkdir(parents=True, exist_ok=True)
    audio_urls = {
        sr["slug"]: f"../audio/{sr['slug']}/{Path(sr['renders']['faithful_modal_perceptual']['m4a']).name}"
        for sr in sonify_data["showcase_stars"]
    }
    kiosk_cfg = {
        "malin_src": "../images/malin_uks018_srgb_conditioned.jpg",
        "ensemble_url": "../audio/" + Path(sonify_data["ensemble_track"]["m4a"]).name,
        "audio_urls": audio_urls,
        "stars": selected_stars,
    }
    (APP_DIR / "index.html").write_text(
        CLEAN_KIOSK_100_HTML.replace("__EMBEDDED_CONFIG_JSON__", json.dumps(kiosk_cfg, separators=(",", ":")))
    )

    # Build standalone side-pane HTML (`/tmp/pleiades_sidepane_source.html`) with ALL 100 stars!
    malin_b64 = encode_full_b64(PROJECT_DIR / "images" / "malin_uks018_srgb_conditioned.jpg", resize_wh=None, quality=85, subsampling=0)
    compact_100 = []
    for s in selected_stars:
        sc = dict(s)
        fs_a = np.asarray(sc["spec_f"], dtype=float)
        ps_a = np.asarray(sc["spec_p"], dtype=float)
        cap_n = 680 if sc["is_showcase"] else 260
        if len(fs_a) > cap_n:
            km = np.zeros(len(fs_a), dtype=bool)
            pw = ps_a.copy()
            for _ in range(10 if sc["is_showcase"] else 6):
                pk = int(np.argmax(pw))
                if pw[pk] <= 0:
                    break
                km[max(0, pk - 22) : min(len(fs_a), pk + 23)] = True
                pw[max(0, pk - 22) : min(len(fs_a), pk + 23)] = 0.0
            rem = max(cap_n - int(km.sum()), 80)
            km[np.linspace(0, len(fs_a) - 1, rem).astype(int)] = True
            ik = np.where(km)[0]
            sc["spec_f"] = [round(float(x), 4) for x in fs_a[ik]]
            sc["spec_p"] = [round(float(x), 1) for x in ps_a[ik]]
        compact_100.append(sc)

    sidepane_cfg = {
        "malin_src": malin_b64,
        "ensemble_url": None,
        "audio_urls": None,
        "stars": compact_100,
    }
    tmp_html = Path("/tmp/pleiades_sidepane_source.html")
    tmp_html.write_text(
        CLEAN_KIOSK_100_HTML.replace("__EMBEDDED_CONFIG_JSON__", json.dumps(sidepane_cfg, separators=(",", ":")))
    )

    # Render crisp static preview of the exact final 100-star Top-Left Popup Kiosk (`uks018_100star_clean_kiosk_preview.png`)
    malin_img = np.asarray(Image.open(PROJECT_DIR / "images" / "malin_uks018_srgb_conditioned.jpg"))
    H_m, W_m = malin_img.shape[:2]
    taygeta = next(s for s in selected_stars if s["name"] == "Taygeta")
    maia = next(s for s in selected_stars if s["name"] == "Maia")

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(18.0, 7.6))
    fig.subplots_adjust(wspace=0.04, top=0.88, bottom=0.05)
    fig.patch.set_facecolor("#070b14")

    for ax, st_sel, panel_ttl in [
        (ax_l, taygeta, "Final Kiosk Layout — Taygeta (19 Tau) · B6IV · SPB star"),
        (ax_r, maia,    "Final Kiosk Layout — Maia (20 Tau) · B7III · HgMn star"),
    ]:
        ax.imshow(malin_img, origin="upper", extent=[0, W_m, H_m, 0])
        for s in reversed(selected_stars):
            x, y = s["x_malin"], s["y_malin"]
            is_sh = s["is_showcase"]
            s_area = 140.0 if is_sh else max(22.0, (15.2 - 0.80 * s["g_mag"]) ** 2)
            lw = 1.85 if is_sh else 1.25
            ax.scatter([x], [y], s=s_area * 1.15, facecolors="none", edgecolors="#04070f", linewidths=lw + 1.1, alpha=0.68, zorder=7)
            ax.scatter([x], [y], s=s_area, facecolors="none", edgecolors="#60A5FA", linewidths=lw, alpha=0.96 if is_sh else 0.88, zorder=8)
            if s["tic_id"] == st_sel["tic_id"]:
                ax.scatter([x], [y], s=s_area * 2.15, facecolors="none", edgecolors="#fbbf24", linewidths=2.3, zorder=15)

        # Locked Compact Top-Left Popup matching Image: 0 with Variability Class!
        bx, by, bw, bh = 0.020, 0.650, 0.324, 0.325
        sx_f = st_sel["x_malin"] / W_m
        sy_f = 1.0 - (st_sel["y_malin"] / H_m)
        anchor_x = bx + bw
        anchor_y = np.clip(sy_f, by + 0.12 * bh, by + 0.88 * bh) if (by <= sy_f <= by + bh) else (by if sy_f < by else by + bh)
        if sy_f < by and sx_f < bx + bw:
            anchor_x = np.clip(sx_f, bx + 0.15 * bw, bx + 0.85 * bw)
        ax.plot([anchor_x, sx_f], [anchor_y, sy_f], transform=ax.transAxes, color="#60A5FA", lw=1.35, ls="--", alpha=0.88, zorder=18)

        card_bg = patches.FancyBboxPatch(
            (bx, by), bw, bh, boxstyle="round,pad=0.006,rounding_size=0.015",
            transform=ax.transAxes, facecolor="#090f1d", edgecolor="#60A5FA", linewidth=1.65, alpha=0.93, zorder=20,
        )
        ax.add_patch(card_bg)
        note_short = st_sel["musical_note"].split("(")[0].strip()
        spt_clean = st_sel["sp_type"].replace(" (phot)", "")
        ax.text(bx + 0.040 * bw, by + bh - 0.036, f"{st_sel['full_name']} · {spt_clean}", transform=ax.transAxes, color="#ffffff", fontsize=8.3, fontweight="bold", zorder=22)
        ax.text(
            bx + 0.040 * bw, by + bh - 0.065,
            f"{st_sel['var_class']} · ν₁ = {st_sel['dom_freq_cpd']:.3f} d⁻¹ → {st_sel['dom_audio_hz']:.0f} Hz ({note_short})",
            transform=ax.transAxes, color="#93c5fd", fontsize=6.5, fontweight="bold", zorder=22,
        )

        pad_l, pad_r = 0.135 * bw, 0.045 * bw
        ix, iw, ih = bx + pad_l, bw - pad_l - pad_r, 0.255 * bh
        ax_lc = ax.inset_axes([ix, by + 0.460 * bh, iw, ih], zorder=23)
        ax_sp = ax.inset_axes([ix, by + 0.082 * bh, iw, ih], zorder=23)
        for iax in (ax_lc, ax_sp):
            iax.set_facecolor("#050912")
            for spn in iax.spines.values():
                spn.set_color("#334155"); spn.set_linewidth(0.7)
            iax.tick_params(colors="#cbd5e1", labelsize=5.8, length=2.0, pad=1.0)

        ts = np.asarray(st_sel["lc_t"], dtype=float)
        ys = np.asarray(st_sel["lc_y"], dtype=float)
        ax_lc.axhline(0.0, color="#334155", lw=0.5, ls=":")
        ax_lc.plot(ts, ys, color="#60A5FA", lw=1.18)
        ax_lc.set_xlim(ts[0], ts[-1])
        ax_lc.set_title("Light Curve ΔF/F [ppm] vs Time [d]", color="#e2e8f0", fontsize=6.3, fontweight="bold", pad=2.0, loc="left")

        fs = np.asarray(st_sel["spec_f"], dtype=float)
        ps = np.asarray(st_sel["spec_p"], dtype=float) / 1e4
        nu_c3, nu_c6 = C3_HZ / st_sel["alpha_hz_per_cpd"], C6_HZ / st_sel["alpha_hz_per_cpd"]
        ax_sp.axvspan(max(fs[0], nu_c3), min(fs[-1], nu_c6), color="#1e3a8a", alpha=0.28)
        ax_sp.fill_between(fs, 0.0, ps, color="#38bdf8", alpha=0.28)
        ax_sp.plot(fs, ps, color="#38bdf8", lw=0.95)
        ax_sp.axvline(st_sel["dom_freq_cpd"], color="#fbbf24", lw=0.88, ls="--", alpha=0.92)
        ax_sp.set_xlim(fs[0], fs[-1])
        ax_sp.set_ylim(0, max(ps.max() * 1.15, 0.01))
        ax_sp.set_title("Power P(ν) [10⁴ ppm²] (10× oversampled)", color="#e2e8f0", fontsize=5.9, fontweight="bold", pad=2.0, loc="left")

        ax.text(
            0.02, 0.024,
            "East ← · North ↑ · David Malin UKS 18 · 100 Brightest Non-EB Pleiades Members in Sky Blue (#60A5FA)",
            transform=ax.transAxes, color="#e2e8f0", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.24", fc="#090d16", ec="#334155", alpha=0.88), zorder=25,
        )
        ax.set_xlim(0, W_m); ax.set_ylim(H_m, 0); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(panel_ttl, color="white", fontsize=11.0, fontweight="bold", pad=9)

    fig.suptitle(
        "Streamlined 100-Star Macquarie / AAO-MQ Pleiades Touchscreen — Top-Left Popup + Variability Classes (Eclipsing Binaries Stripped)",
        color="white", fontsize=12.3, fontweight="bold", y=0.965,
    )
    out_prev = FIG_DIR / "uks018_100star_clean_kiosk_preview.png"
    fig.savefig(out_prev, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_prev, ARTIFACT_DIR / out_prev.name)
    print(f"Completed 100-star clean kiosk + side-pane prototype + preview figure in {time.perf_counter() - t0:.1f}s!")


if __name__ == "__main__":
    main()
