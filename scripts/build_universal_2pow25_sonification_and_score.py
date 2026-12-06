#!/usr/bin/env python3
"""
Universal Power-of-Two (`f_audio = 2^25 * f`) Pleiades Sonification, Seven Sisters 4/4 Grand-Staff
Score, Shared Log-Frequency Amplitude Spectra, and Streamlined 100-Star Kiosk:

  1. Universal Frequency Scale (`f_audio = 2^25 * f_Hz = (2^25 / 86400) * f_cpd = 388.3615 Hz * d * f`):
     - Pure power-of-two transposition (+25 exact octaves above physical SI Hz), preserving each
       star's true physical musical note in space (`f = ... / d -> G 24 octaves below Middle C`).
  2. Consistent Shared Amplitude Spectrum Axis Across All Plots & All 100 Kiosk Stars:
     - All spectra are rendered as sinusoidal **Amplitude `A(f)` [ppm]** (never squared power, and
       with `10x oversampled` text stripped while retaining 10x Rayleigh evaluation resolution) on
       the **same shared logarithmic frequency axis `f in [0.05, 60] / d`** (`ticks: 0.1, 1, 10, 50`)
       so peaks visibly move left-to-right across the panel as pitch increases!
  3. Exact Observation Start Dates on Every Light Curve:
     - Light curves are labelled `vs Time [d from {date}]` (e.g. `11 Mar 2015` for K2 Campaign 4
       segments, `8 Feb 2015` for full-campaign K2 plots, `28 Sep 2021` for TESS Sector 43).
  4. Engraved 4/4 Grand Staff Chord Progression of the Seven Sisters (Faintest -> Brightest):
     - 6 minim chords (`Pleione -> Taygeta -> Merope -> Maia -> Electra -> Atlas`) landing on
       brightest `Alcyone` as a 4-beat semibreve chord across 4 bars of 4/4 time.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import astropy.io.fits as fits
from astropy.time import Time
from astropy.timeseries import LombScargle
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_DIR = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
ARTIFACT_DIR = Path("/Users/benpope/.gemini/antigravity/brain/428c3ea8-a1dd-4181-909a-64e1146cbb0f")
if str(PROJECT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR / "scripts"))

from build_100star_clean_kiosk import (
    KNOWN_EB_EPICS,
    KNOWN_EB_TICS,
    classify_variability_type,
    is_catalog_eb,
    is_empirical_eclipse_dipper,
    load_best_tess_for_star,
)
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
)
from generate_sonifications_and_plots import detrend_highpass_spline

# Exact published frequencies from White, Pope et al. (2017, MNRAS 471, 2882, Tables 4-10)
WHITE2017_FREQS_CPD = {
    "Alcyone": [0.4360, 0.1482, 0.4215, 1.6871, 0.7922, 0.8729, 1.6648, 0.8084, 0.7452, 0.8266, 0.5798, 1.6480, 1.3051, 1.7483],
    "Atlas":   [0.4119, 1.3406, 0.8237, 0.7627, 1.2365, 0.5092, 2.6827, 1.5252, 1.6504],
    "Electra": [0.9031, 0.8584, 1.9377, 1.7986, 1.9842, 1.9183, 0.9632],
    "Maia":    [0.0972, 2 * 0.0972, 3 * 0.0972, 4 * 0.0972],
    "Merope":  [2.0487, 2.0263, 4.0834, 2.0721, 2.0132, 2.0855, 0.9082, 6.1300],
    "Taygeta": [0.6384, 0.4449, 0.4184, 1.3557, 0.5577, 1.1952, 0.4795, 0.4038, 0.7618],
    "Pleione": [1.7605, 1.7324, 1.7101, 0.3200, 0.7352],
}

MASTER_CSV = PROJECT_DIR / "catalogs" / "pleiades_members_master.csv"
STAR_SUMMARY_CSV = PROJECT_DIR / "catalogs" / "pleiades_stars_with_lc_summary.csv"
MANIFEST_CSV = PROJECT_DIR / "catalogs" / "pleiades_lightcurves_manifest.csv"
METRICS_CSV = PROJECT_DIR / "catalogs" / "uks018_79stars_cbv_metrics.csv"
MALIN_WCS_JSON = PROJECT_DIR / "images" / "malin_uks018_wcs.json"
REFINED_WCS_JSON = PROJECT_DIR / "images" / "refined_display_wcs.json"
CBV_FITS = PROJECT_DIR / "data" / "k2sc_c04_pleiades_cbvs.fits"
PATCH_DIR = PROJECT_DIR / "data" / "k2sc_v2_patches"
CAL_79_NPZ = PROJECT_DIR / "data" / "k2sc_cbv_calibrated_79.npz"
CAL_100_NPZ = PROJECT_DIR / "data" / "k2sc_cbv_calibrated_100.npz"
AUDIO_DIR = PROJECT_DIR / "audio"
SONIFY_INDEX_JSON = AUDIO_DIR / "sonification_examples_index.json"
TOUCH_JSON = PROJECT_DIR / "catalogs" / "touchscreen_stars.json"
FIG_DIR = PROJECT_DIR / "figures"
APP_DIR = PROJECT_DIR / "app"

# ---------------------------------------------------------------------------
# 1. Universal Power-of-Two Musical Constants & Shared Axis Bounds
# ---------------------------------------------------------------------------

COSMIC_OCTAVES_N = 25
SPEEDUP_2POW25 = float(2 ** COSMIC_OCTAVES_N)          # 33,554,432x physical SI Hz
ALPHA_UNIV_HZ_PER_CPD = SPEEDUP_2POW25 / 86400.0       # 388.3614814814815 Hz * d
C4_HZ = 261.6255653005986
C3_HZ = 0.5 * C4_HZ                                    # 130.8128 Hz -> f = 0.33683 / d
C6_HZ = 4.0 * C4_HZ                                    # 1046.5023 Hz -> f = 2.69466 / d
SHARED_F_MIN_CPD = 0.05                                # Shared x-axis min across all spectra [/ d]
SHARED_F_MAX_CPD = 60.0                                # Shared x-axis max across all spectra [/ d]
UNIFORM_LC_DAYS = 10.0                                 # Consistent 10.0 d light-curve window across all 100 stars!
COMMON_AUD_LO_HZ = 28.0
COMMON_AUD_HI_HZ = 18500.0
SR_STUDIO = 48000
CLIP_DUR_S = 6.0

NOTE_UNICODE = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"]
MIDI_PC_TO_DIATONIC = [
    (0, False), (0, True), (1, False), (1, True), (2, False), (3, False),
    (3, True),  (4, False), (4, True),  (5, False), (5, True),  (6, False),
]
MONTH_ABBR = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def format_bjd_date(t_mission_d: float, is_tess: bool) -> str:
    """Convert K2 BKJD or TESS BTJD timestamp to human calendar date `D Mon YYYY` (e.g. `11 Mar 2015`)."""
    if t_mission_d > 2400000.0:
        bjd = float(t_mission_d)
    else:
        bjd = float(t_mission_d) + (2457000.0 if is_tess else 2454833.0)
    dt = Time(bjd, format="jd", scale="tdb").utc.to_datetime()
    return f"{dt.day} {MONTH_ABBR[dt.month]} {dt.year}"


def cosmic_pitch_info(f_cpd: float) -> dict:
    """
    Map physical stellar frequency `f_cpd` [/ d] to:
      - `pitch_class` (`C`, `D♯`, `F♯`, `G`, ...)
      - `octaves_below_c4` (integer octaves of the star's true physical oscillation below Middle C!)
      - `cosmic_desc` (e.g. `G 24 octaves below Middle C`, `D♯ 26 octaves below Middle C`)
      - `audio_note` (e.g. `G5`, `D♯3` after the +25 octave universal speedup)
    """
    f_aud_hz = max(float(f_cpd) * ALPHA_UNIV_HZ_PER_CPD, 1e-6)
    midi_exact = 69.0 + 12.0 * np.log2(f_aud_hz / 440.0)
    midi_aud = int(np.round(midi_exact))
    cents = int(np.round((midi_exact - midi_aud) * 100.0))
    pc_idx = midi_aud % 12
    pitch_class = NOTE_UNICODE[pc_idx]
    oct_aud = (midi_aud // 12) - 1
    oct_phys = oct_aud - COSMIC_OCTAVES_N
    oct_below_c4 = 4 - oct_phys  # 29 - oct_aud (exact C-rooted octave count below Middle C's octave)
    dia_in_oct, is_sh = MIDI_PC_TO_DIATONIC[pc_idx]
    step_c4 = (oct_aud - 4) * 7 + dia_in_oct
    audio_note = f"{pitch_class}{oct_aud}"
    oct_word = "octave" if oct_below_c4 == 1 else "octaves"
    cosmic_desc = f"{pitch_class} {oct_below_c4} {oct_word} below Middle C"
    return {
        "f_aud_hz": round(f_aud_hz, 2),
        "midi_aud": midi_aud,
        "cents": cents,
        "pitch_class": pitch_class,
        "octaves_below_c4": int(oct_below_c4),
        "cosmic_desc": cosmic_desc,
        "audio_note": audio_note,
        "audio_note_cents": f"{audio_note} ({cents:+d}c)" if abs(cents) >= 3 else audio_note,
        "step_c4": int(step_c4),
        "is_sharp": bool(is_sh),
    }


# ---------------------------------------------------------------------------
# 2. Dated Light Curve & Shared Log-Frequency `[0.05, 60] / d` Amplitude Spectrum Extractor
# ---------------------------------------------------------------------------

def choose_nice_tick_ppm(max_val: float) -> float:
    """Choose a clean 1-2-5 nice y-tick value [ppm] <= 0.90 * max_val."""
    steps = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000]
    best = steps[0]
    for st in steps:
        if st <= max_val * 0.92:
            best = st
    return float(best)


def fmt_ppm_tick(val: float) -> str:
    """Format ppm axis tick concisely (e.g. 500, 2000, 10k, -50k; never raw 77497)."""
    if val == 0:
        return "0"
    sgn = "-" if val < 0 else ""
    av = abs(val)
    if av >= 10000:
        k = av / 1000.0
        return f"{sgn}{int(round(k))}k" if abs(k - round(k)) < 1e-3 else f"{sgn}{k:.1f}k"
    return f"{sgn}{int(round(av))}"


def extract_dated_lc_and_shared_amp_spectrum(
    tl_in: np.ndarray,
    yl_in: np.ndarray,
    is_tess: bool,
    regime: str,
    is_maia: bool,
    is_merope: bool,
    is_showcase: bool,
) -> tuple[list[float], list[float], str, list[float], list[float], list[dict]]:
    """
    Extract:
      1. Uniform `10.0 d` (`[0.0, 10.0] d`) light-curve segment `(lc_t, lc_y)` + exact `lc_start_date`.
      2. Sinusoidal **Amplitude Spectrum `A(f)` [ppm]** across `[0.05, f_nyq] <= 60.0 / d` on the
         shared `[0.05, 60] / d` log-frequency axis.
    """
    tl = np.asarray(tl_in, dtype=np.float64)
    yl = np.asarray(yl_in, dtype=np.float64)
    yl = yl - float(np.median(yl))

    # Consistent uniform duration across all 100 stars!
    w_days = UNIFORM_LC_DAYS
    if is_tess:
        bin_k = 3 if "Scuti" in regime else 12
    else:
        bin_k = 1

    gaps = np.where(np.diff(tl) > 0.35)[0]
    starts = np.r_[0, gaps + 1]
    ends = np.r_[gaps, len(tl) - 1]
    best_b = int(np.argmax(tl[ends] - tl[starts]))
    seg_s0 = float(tl[starts[best_b]])
    seg_len = float(tl[ends[best_b]] - seg_s0)
    w_use = min(w_days, max(seg_len, 1.0))
    seg_s = seg_s0 + max(0.0, 0.5 * (seg_len - w_use))

    lc_start_date = format_bjd_date(seg_s, is_tess=is_tess)

    m_seg = (tl >= seg_s) & (tl <= seg_s + w_use)
    ts_seg = tl[m_seg] - seg_s
    ys_seg = yl[m_seg] - float(np.median(yl[m_seg]))
    if bin_k > 1 and len(ts_seg) >= 2 * bin_k:
        n_trim = (len(ts_seg) // bin_k) * bin_k
        ts_seg = np.mean(ts_seg[:n_trim].reshape(-1, bin_k), axis=1)
        ys_seg = np.mean(ys_seg[:n_trim].reshape(-1, bin_k), axis=1)

    lc_t = [round(float(x), 4) for x in ts_seg]
    lc_y = [round(float(x), 1) for x in ys_seg]

    # Evaluate 10x Rayleigh-oversampled Amplitude Spectrum up to physical Nyquist (capped at 60 / d)
    dt_med = float(np.median(np.diff(tl)))
    f_nyq = min(0.492 / max(dt_med, 1e-4), SHARED_F_MAX_CPD)
    T_tot = max(float(tl[-1] - tl[0]), 1.0)
    df_over = 1.0 / (10.0 * T_tot)
    fg_full = np.arange(SHARED_F_MIN_CPD, f_nyq, df_over)
    ls_p = LombScargle(tl - np.median(tl), yl).power(fg_full, normalization="psd", method="fast")
    amp_full = 2.0 * np.sqrt(np.maximum(ls_p, 0.0) / len(tl))

    # Extract top 8 physical oscillation modes (avoiding <0.078 / d edge drift on non-Maia stars & 4.085 / d K2 roll bin)
    modes_out = []
    amp_w = amp_full.copy()
    if not is_maia:
        amp_w[fg_full < 0.078] = 0.0
    if not is_tess and not is_merope:
        amp_w[(fg_full >= 4.04) & (fg_full <= 4.13)] = 0.0
    if "Scuti" in regime:
        amp_w[fg_full < 4.0] = 0.0

    excl_bins = max(int(round(2.5 * 10.0)), 8)
    t_ref = float(np.median(tl))
    for _ in range(8):
        pi = int(np.argmax(amp_w))
        if amp_w[pi] <= 0:
            break
        f_m = float(fg_full[pi])
        th = 2.0 * np.pi * f_m * (tl - t_ref)
        X_cs = np.column_stack([np.ones_like(tl), np.cos(th), np.sin(th)])
        b_cs = np.linalg.lstsq(X_cs, yl, rcond=None)[0]
        phi_m = float(np.arctan2(-b_cs[2], b_cs[1]))
        modes_out.append({
            "freq_cpd": round(f_m, 5),
            "amp_ppm": round(float(amp_w[pi]), 2),
            "phase_rad": round(phi_m, 4),
        })
        amp_w[max(0, pi - excl_bins) : min(len(amp_w), pi + excl_bins + 1)] = 0.0

    # Envelope-preserving logarithmic decimation + exact 10x peak neighbourhoods!
    n_log_bins = 420 if is_showcase else 260
    log_edges = np.geomspace(SHARED_F_MIN_CPD, f_nyq, n_log_bins + 1)
    edge_idx = np.searchsorted(fg_full, log_edges)
    keep_mask = np.zeros(len(fg_full), dtype=bool)
    for b_i in range(n_log_bins):
        i0, i1 = int(edge_idx[b_i]), int(edge_idx[b_i + 1])
        if i1 > i0:
            i_pk = i0 + int(np.argmax(amp_full[i0:i1]))
            keep_mask[i_pk] = True

    # Also retain dense 10x bins around top peaks so sinc line shapes are completely smooth!
    a_tmp = amp_full.copy()
    for _ in range(12 if is_showcase else 6):
        pk = int(np.argmax(a_tmp))
        if a_tmp[pk] <= 0:
            break
        keep_mask[max(0, pk - 18) : min(len(fg_full), pk + 19)] = True
        a_tmp[max(0, pk - 24) : min(len(fg_full), pk + 25)] = 0.0
    keep_mask[0] = True
    keep_mask[-1] = True

    ik = np.where(keep_mask)[0]
    spec_f = [round(float(x), 4) for x in fg_full[ik]]
    spec_a = [round(float(x), 2) for x in amp_full[ik]]
    return lc_t, lc_y, lc_start_date, spec_f, spec_a, modes_out


# ---------------------------------------------------------------------------
# 3. Engraved 4/4 Grand Staff Score + Shared-Axis Amplitude Spectra Figure
# ---------------------------------------------------------------------------

SISTERS_FAINT_TO_BRIGHT = [
    ("Pleione", 200007773, 5.09, "B8Vne", 2, "minim",     [1.7324, 1.7605]),
    ("Taygeta", 200007772, 4.30, "B6IV",  2, "minim",     [0.4184, 0.4449, 0.6384, 1.3557]),
    ("Merope",  200007770, 4.18, "B6IVe", 2, "minim",     [0.9082, 2.0487, 4.0834]),
    ("Maia",    200007771, 3.87, "B7III", 2, "minim",     [0.0972, 0.1944]),
    ("Electra", 200007769, 3.70, "B6IIIe", 2, "minim",    [0.8584, 0.9031, 1.9377]),
    ("Atlas",   200007768, 3.63, "B8III", 2, "minim",     [0.4119, 0.8237, 1.3406]),
    ("Alcyone", 200007767, 2.87, "B7IIIe", 4, "semibreve", [0.4360, 0.7922, 1.6871]),
]


def draw_hollow_notehead(ax: plt.Axes, x: float, y: float, is_semibreve: bool = False, color: str = "#0f172a") -> None:
    w = 0.30 if is_semibreve else 0.27
    h = 0.84
    ang = 0.0 if is_semibreve else 22.0
    outer = patches.Ellipse((x, y), width=w, height=h, angle=ang, facecolor=color, edgecolor=color, lw=0.8, zorder=12)
    inner = patches.Ellipse(
        (x, y), width=w * (0.54 if is_semibreve else 0.52), height=h * (0.48 if is_semibreve else 0.42),
        angle=ang if not is_semibreve else -18.0, facecolor="#fffdf9", edgecolor="none", zorder=13,
    )
    ax.add_patch(outer)
    ax.add_patch(inner)


def engrave_grand_staff_and_amplitude_spectra(chord_specs: list[dict], cal_npz: np.lib.npyio.NpzFile) -> Path:
    fig = plt.figure(figsize=(17.2, 14.4), facecolor="#f8fafc")
    gs = fig.add_gridspec(3, 4, height_ratios=[1.24, 1.0, 1.0], hspace=0.40, wspace=0.26, left=0.048, right=0.982, top=0.925, bottom=0.055)

    ax_sc = fig.add_subplot(gs[0, :])
    ax_sc.set_facecolor("#fffdf9")
    for sp in ax_sc.spines.values():
        sp.set_color("#cbd5e1"); sp.set_linewidth(1.1)

    TREB_OFFSET = 3.5
    BASS_OFFSET = -2.5
    y_treb = lambda s: TREB_OFFSET + 0.5 * s
    y_bass = lambda s: BASS_OFFSET + 0.5 * s

    x_left, x_right = 0.55, 17.65
    treb_lines_y = [y_treb(s) for s in (2, 4, 6, 8, 10)]
    bass_lines_y = [y_bass(s) for s in (-10, -8, -6, -4, -2)]
    for yl in treb_lines_y + bass_lines_y:
        ax_sc.plot([x_left, x_right], [yl, yl], color="#334155", lw=1.05, zorder=3)

    y_bot_sys, y_top_sys = bass_lines_y[0], treb_lines_y[-1]
    ax_sc.plot([x_left, x_left], [y_bot_sys, y_top_sys], color="#0f172a", lw=1.8, zorder=5)
    y_mid_sys = 0.5 * (y_bot_sys + y_top_sys)
    brace_t = np.linspace(y_bot_sys, y_top_sys, 200)
    brace_x = x_left - 0.16 - 0.14 * np.exp(-((brace_t - y_mid_sys) / 1.1) ** 2) + 0.06 * np.cos(np.pi * (brace_t - y_bot_sys) / (y_top_sys - y_bot_sys)) ** 2
    ax_sc.plot(brace_x, brace_t, color="#0f172a", lw=2.2, zorder=5)

    ax_sc.text(x_left + 0.36, treb_lines_y[1] - 0.35, "\U0001D11E", fontfamily="Apple Symbols", fontsize=43, color="#0f172a", ha="center", va="center", zorder=8)
    ax_sc.text(x_left + 0.36, bass_lines_y[3] - 0.15, "\U0001D122", fontfamily="Apple Symbols", fontsize=34, color="#0f172a", ha="center", va="center", zorder=8)

    for y_ts_c in (treb_lines_y[2], bass_lines_y[2]):
        ax_sc.text(x_left + 0.98, y_ts_c + 1.0, "4", fontsize=17, fontweight="bold", fontfamily="DejaVu Serif", color="#0f172a", ha="center", va="center", zorder=8)
        ax_sc.text(x_left + 0.98, y_ts_c - 1.0, "4", fontsize=17, fontweight="bold", fontfamily="DejaVu Serif", color="#0f172a", ha="center", va="center", zorder=8)

    ax_sc.text(
        x_left + 0.15, y_top_sys + 6.95,
        "Andante sostenuto (♩ = 60 BPM)  ·  Universal Cosmic Scale "
        + r"$f_{\mathrm{audio}} = 2^{25}\,f$ (+25 exact octaves above physical Hz)",
        fontsize=10.5, fontweight="bold", fontfamily="DejaVu Sans", color="#0f172a",
    )

    bar_x = [1.95, 6.05, 10.15, 14.25, x_right]
    for bx in bar_x[1:-1]:
        ax_sc.plot([bx, bx], [y_bot_sys, y_top_sys], color="#1e293b", lw=1.25, zorder=5)
    ax_sc.plot([x_right - 0.14, x_right - 0.14], [y_bot_sys, y_top_sys], color="#0f172a", lw=1.2, zorder=6)
    ax_sc.plot([x_right, x_right], [y_bot_sys, y_top_sys], color="#0f172a", lw=3.4, zorder=6)
    for b_idx in range(4):
        ax_sc.text(bar_x[b_idx] + 0.08, y_top_sys + 0.55, f"Bar {b_idx + 1}", fontsize=8.3, color="#64748b", style="italic")

    chord_x_positions = [
        bar_x[0] + 1.15, bar_x[0] + 2.95,
        bar_x[1] + 1.15, bar_x[1] + 2.95,
        bar_x[2] + 1.15, bar_x[2] + 2.95,
        bar_x[3] + 1.55,
    ]

    for ch, cx in zip(chord_specs, chord_x_positions):
        is_semi = ch["note_value"] == "semibreve"
        sname = ch["name"]
        use_8vb_bass = (sname == "Maia")
        treb_notes, bass_notes = [], []
        for n_it in ch["notes"]:
            st = n_it["step_c4"]
            if st >= 0:
                treb_notes.append((st, n_it["is_sharp"], n_it["note_symbol"]))
            else:
                bass_notes.append((st + 7 if use_8vb_bass else st, n_it["is_sharp"], n_it["note_symbol"]))

        for staff_notes, y_fn, line_steps in [
            (treb_notes, y_treb, (2, 4, 6, 8, 10)),
            (bass_notes, y_bass, (-10, -8, -6, -4, -2)),
        ]:
            if not staff_notes:
                continue
            staff_notes.sort(key=lambda z: z[0])
            stem_up = (np.mean([z[0] for z in staff_notes]) < line_steps[2])
            x_offsets = [0.0] * len(staff_notes)
            for idx_n in range(1, len(staff_notes)):
                if staff_notes[idx_n][0] - staff_notes[idx_n - 1][0] == 1 and x_offsets[idx_n - 1] == 0.0:
                    x_offsets[idx_n] = 0.25 if stem_up else -0.25

            ys_drawn = []
            for (st_d, is_sh, _), x_off in zip(staff_notes, x_offsets):
                yn = y_fn(st_d)
                xn = cx + x_off
                ys_drawn.append(yn)
                draw_hollow_notehead(ax_sc, xn, yn, is_semibreve=is_semi, color="#0f172a")
                if st_d > line_steps[-1] + 1:
                    for ls in range(line_steps[-1] + 2, st_d + 1, 2):
                        ax_sc.plot([xn - 0.24, xn + 0.24], [y_fn(ls), y_fn(ls)], color="#334155", lw=1.05, zorder=9)
                elif st_d < line_steps[0] - 1:
                    for ls in range(line_steps[0] - 2, st_d - 1, -2):
                        ax_sc.plot([xn - 0.24, xn + 0.24], [y_fn(ls), y_fn(ls)], color="#334155", lw=1.05, zorder=9)
                if is_sh:
                    ax_sc.text(xn - 0.30, yn - 0.03, "♯", fontfamily="DejaVu Sans", fontsize=12.5, fontweight="bold", color="#b91c1c", ha="center", va="center", zorder=14)

            if not is_semi:
                x_stem = (cx + 0.125) if stem_up else (cx - 0.125)
                y0_s = min(ys_drawn) if stem_up else (min(ys_drawn) - 2.85)
                y1_s = (max(ys_drawn) + 2.85) if stem_up else max(ys_drawn)
                ax_sc.plot([x_stem, x_stem], [y0_s, y1_s], color="#0f172a", lw=1.35, zorder=11)

        if use_8vb_bass:
            ax_sc.plot([cx - 0.44, cx + 0.44], [bass_lines_y[0] - 2.25, bass_lines_y[0] - 2.25], color="#475569", ls="--", lw=1.0)
            ax_sc.text(cx, bass_lines_y[0] - 3.35, "8vb (sounds D1, D2)", fontsize=7.5, style="italic", color="#334155", ha="center")

        note_list_str = " · ".join(n["note_symbol"] for n in ch["notes"])
        ax_sc.text(cx, y_top_sys + 5.15, f"{ch['order']}. {sname} (V={ch['v_mag']:.2f})", fontsize=9.4, fontweight="bold", color="#0f172a" if not is_semi else "#991b1b", ha="center")
        ax_sc.text(cx, y_bot_sys - (4.45 if use_8vb_bass else 1.85), f"[{note_list_str}]\n{ch['sp_type']} · {ch['note_value']}", fontsize=7.8, fontweight="bold", color="#1e3a8a" if not is_semi else "#991b1b", ha="center", va="top")

    ax_sc.set_xlim(0.0, 18.05)
    ax_sc.set_ylim(y_bot_sys - 5.6, y_top_sys + 8.3)
    ax_sc.set_xticks([]); ax_sc.set_yticks([])

    # === BOTTOM 7 AMPLITUDE SPECTRA ON IDENTICAL SHARED LOG-FREQUENCY AXIS [0.05, 60] / d ===
    f_c3, f_c6 = C3_HZ / ALPHA_UNIV_HZ_PER_CPD, C6_HZ / ALPHA_UNIV_HZ_PER_CPD
    for idx_p, ch in enumerate(chord_specs):
        r_ax, c_ax = 1 + (idx_p // 4), idx_p % 4
        ax_p = fig.add_subplot(gs[r_ax, c_ax])
        ax_p.set_facecolor("#ffffff")

        ep = ch["epic_id"]
        sname = ch["name"]
        tc = np.asarray(cal_npz[f"t_{ep}"], dtype=np.float64)
        yc = np.asarray(cal_npz[f"ycor_{ep}"], dtype=np.float64)
        f_nyq = min(0.492 / float(np.median(np.diff(tc))), SHARED_F_MAX_CPD)
        fg_loc = np.arange(SHARED_F_MIN_CPD, f_nyq, 1.0 / (10.0 * (tc[-1] - tc[0])))
        ls_p = LombScargle(tc - np.mean(tc), yc).power(fg_loc, normalization="psd", method="fast")
        amp_ppm = 2.0 * np.sqrt(np.maximum(ls_p, 0.0) / len(tc))
        ymax_v = max(float(np.max(amp_ppm)) * 1.18, float(np.max(amp_ppm[fg_loc >= 0.15])) * 1.32, 60.0)

        ax_p.axvspan(f_c3, f_c6, color="#dbeafe", alpha=0.65)
        ax_p.fill_between(fg_loc, 0.0, amp_ppm, color="#3b82f6", alpha=0.22)
        ax_p.semilogx(fg_loc, amp_ppm, color="#1d4ed8", lw=1.05)

        dom_note = max(ch["notes"], key=lambda d: d["amp_ppm"])
        for m_it in ch["notes"]:
            fm = m_it["freq_cpd"]
            is_max = (abs(fm - dom_note["freq_cpd"]) < 1e-4)
            ax_p.axvline(fm, color="#dc2626" if is_max else "#64748b", ls="--" if is_max else ":", lw=1.2 if is_max else 0.85, alpha=0.9)
            am_val = m_it["amp_ppm"]
            if is_max:
                p_inf = cosmic_pitch_info(fm)
                x_tx = fm * 1.55 if fm < 3.5 else fm / 5.5
                ax_p.annotate(
                    f"{p_inf['pitch_class']} ({p_inf['octaves_below_c4']} oct < C4)",
                    xy=(fm, min(am_val, 0.86 * ymax_v)),
                    xytext=(x_tx, 0.83 * ymax_v),
                    fontsize=7.9, fontweight="bold", color="#991b1b",
                    bbox=dict(boxstyle="round,pad=0.20", fc="#fef2f2", ec="#dc2626", lw=0.9),
                    arrowprops=dict(arrowstyle="->", color="#dc2626", lw=0.9),
                )
            else:
                ax_p.text(fm * 1.06, min(am_val * 1.04, 0.72 * ymax_v), m_it["pitch_class"], fontsize=7.3, fontweight="bold", color="#334155")

        ax_p.set_xlim(SHARED_F_MIN_CPD, SHARED_F_MAX_CPD)
        ax_p.set_xticks([0.1, 1.0, 10.0, 50.0])
        ax_p.set_xticklabels(["0.1", "1", "10", "50"])
        ax_p.set_ylim(0.0, ymax_v)
        ax_p.set_xlabel(r"Frequency $f$ [$/\,\mathrm{d}$]", fontsize=8.5)
        ax_p.set_ylabel("Amplitude [ppm]", fontsize=8.5)
        ax_p.set_title(f"({chr(97 + idx_p)}) {ch['order']}. {sname} (V={ch['v_mag']:.2f}) — {ch['note_value'].capitalize()}", fontsize=9.4, fontweight="bold", loc="left")
        ax_p.grid(True, which="both", ls=":", alpha=0.32)

    # Panel (h): 2^N Power Optimization
    ax_opt = fig.add_subplot(gs[2, 3])
    ax_opt.set_facecolor("#ffffff")
    ns_grid = np.arange(22, 28)
    fg_opt = np.linspace(0.085, 8.0, 16000)
    psd_by_s = {}
    for sname, ep, *_ in SISTERS_FAINT_TO_BRIGHT:
        tc = cal_npz[f"t_{ep}"]; yc = cal_npz[f"ycor_{ep}"]
        ls_o = LombScargle(tc - np.mean(tc), yc).power(fg_opt, normalization="psd", method="fast")
        psd_by_s[sname] = 4.0 * np.maximum(ls_o, 0.0) / len(tc)
    tot_denom = sum(np.sum(v) for v in psd_by_s.values())
    frac_tot, frac_spb = [], []
    for n_exp in ns_grid:
        al_n = (2 ** int(n_exp)) / 86400.0
        m_in = (fg_opt >= C3_HZ / al_n) & (fg_opt <= C6_HZ / al_n)
        frac_tot.append(100.0 * sum(np.sum(v[m_in]) for v in psd_by_s.values()) / tot_denom)
        frac_spb.append(100.0 * np.mean([np.sum(psd_by_s[sn][m_in]) / np.sum(psd_by_s[sn]) for sn, *_ in SISTERS_FAINT_TO_BRIGHT if sn != "Maia"]))

    ax_opt.plot(ns_grid, frac_tot, "o-", color="#1d4ed8", lw=2.0, ms=7, label="Total 7 Sisters power in [C3, C6]")
    ax_opt.plot(ns_grid, frac_spb, "s--", color="#0d9488", lw=1.7, ms=6, label="Mean 6 SPB Sisters fraction in [C3, C6]")
    ax_opt.axvline(25, color="#dc2626", ls=":", lw=1.4)
    idx_25 = int(np.where(ns_grid == 25)[0][0])
    ax_opt.annotate(
        f"Optimal N = 25 (2²⁵·f)\n{frac_tot[idx_25]:.1f}% power in [C3, C6]",
        xy=(25, frac_tot[idx_25]), xytext=(22.30, 82.0),
        fontsize=8.1, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.24", fc="#fef2f2", ec="#dc2626", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0),
    )
    ax_opt.set_xticks(ns_grid)
    ax_opt.set_xticklabels([f"$2^{{{n}}}$" for n in ns_grid])
    ax_opt.set_ylim(0.0, 100.0)
    ax_opt.set_xlabel(r"Cosmic octave multiplier $2^N$ ($\times\,f$)", fontsize=8.5)
    ax_opt.set_ylabel("Power captured in [C3, C6] [%]", fontsize=8.5)
    ax_opt.set_title("(h) Power-of-Two Scale Optimization", fontsize=9.4, fontweight="bold", loc="left")
    ax_opt.legend(loc="lower left", fontsize=7.4, framealpha=0.92)
    ax_opt.grid(True, ls=":", alpha=0.35)

    fig.suptitle(
        "Seven Sisters 4/4 Chord Progression (Faintest → Brightest) & Shared-Axis Amplitude Spectra ($f_{\\mathrm{audio}} = 2^{25}\\,f$)",
        fontsize=13.0, fontweight="bold", color="#0f172a", y=0.972,
    )
    out_score = FIG_DIR / "seven_sisters_4_4_score_and_periodograms.png"
    fig.savefig(out_score, dpi=185)
    plt.close(fig)
    shutil.copy2(out_score, ARTIFACT_DIR / out_score.name)
    return out_score


# ---------------------------------------------------------------------------
# 4. Refresh 8-Star CBV Gallery (`cbv_multistar_gallery_uks18.png`: Shared Log-f + Dated Time + No `nu`/`10x`)
# ---------------------------------------------------------------------------

def refresh_annotated_cbv_8star_gallery(cal_npz: np.lib.npyio.NpzFile) -> None:
    metrics_df = pd.read_csv(METRICS_CSV)
    master_df = pd.read_csv(MASTER_CSV)
    rebull_by_epic = {
        int(mr["epic_id"]): float(mr["prot_rebull_d"])
        for _, mr in master_df[master_df["epic_id"].notna() & master_df["prot_rebull_d"].notna()].iterrows()
        if float(mr["prot_rebull_d"]) > 0
    }
    with fits.open(CBV_FITS, memmap=False) as hdul:
        _, _, t_grid = load_cbv_priors_lookup(hdul)
        gap = np.asarray(hdul["MODOUT_15_4"].data["GAPFLAG"], dtype=bool)
        t0_ref = float(t_grid[~gap][0])
    c4_start_date = format_bjd_date(t0_ref, is_tess=False)  # `8 Feb 2015`!

    specs = [
        (200007767, "Alcyone (η Tau · B7IIIe, V=2.87)", "Alcyone", "Saturated HALO bleed column (Mod 15.4)"),
        (200007769, "Electra (17 Tau · B6IIIe, V=3.70)", "Electra", "Multi-mode SPB g-modes (Mod 15.3)"),
        (200007768, "Atlas (27 Tau · B8III, V=3.63)", "Atlas", "Opposite-edge Ch 49 SPB binary (Mod 15.1)"),
        (200007773, "Pleione (28 Tau · B8Vne, V=5.09)", "Pleione", "Shell Be + fast SPB g-modes (Mod 15.1)"),
        (211082490, "Celaeno (16 Tau · B7V, V=5.46)", None, "Quiet DR25 B-type star (Mod 15.4)"),
        (200007770, "Merope (23 Tau · B6IVe, V=4.18)", "Merope", "Fast-rotating Be / SPB star + 2f₁ harmonic (Mod 15.4)"),
        (211101761, "EPIC 211101761 (Spotted K Dwarf)", None, "Fast rotator + steep 28,000 ppm ramp (Mod 15.4)"),
        (211050847, "EPIC 211050847 (Slow Rotator, P=6.18 d)", None, "Slow spot collinearity test (Mod 15.1)"),
    ]

    fig, axes = plt.subplots(8, 2, figsize=(16.4, 22.8), constrained_layout=True)
    f_c3, f_c6 = C3_HZ / ALPHA_UNIV_HZ_PER_CPD, C6_HZ / ALPHA_UNIV_HZ_PER_CPD

    for row_i, (ep, title_lbl, w17_key, subtitle_tag) in enumerate(specs):
        ax_lc, ax_sp = axes[row_i, 0], axes[row_i, 1]
        tc = np.asarray(cal_npz[f"t_{ep}"], dtype=np.float64)
        ypos = np.asarray(cal_npz[f"ypos_{ep}"], dtype=np.float64)
        ycor = np.asarray(cal_npz[f"ycor_{ep}"], dtype=np.float64)
        sys_m = np.asarray(cal_npz[f"sys_{ep}"], dtype=np.float64)
        mrow = metrics_df[metrics_df["epic_id"] == ep].iloc[0]

        dt = tc - t0_ref
        p2_raw = float(np.percentile(ypos, 2))
        p98_cor = float(np.percentile(ycor, 98))
        span_raw = max(float(np.percentile(ypos, 98) - p2_raw), 400.0)
        offset_ppm = round((p2_raw - p98_cor - 0.32 * span_raw) / 100.0) * 100.0

        ax_lc.plot(dt, ypos, ".", color="#94a3b8", ms=1.7, alpha=0.62, label=f"Sawtooth-cleaned F_pos (RMS={mrow['rms_before_ppm']:.0f} ppm)")
        ax_lc.plot(dt, sys_m, "-", color="#dc2626", lw=1.45, label=f"CBV model (Mod {int(mrow['module'])}.{int(mrow['output'])})")
        ax_lc.axhline(offset_ppm, color="#475569", ls=":", lw=0.8)
        ax_lc.plot(dt, ycor + offset_ppm, ".", color="#0f172a", ms=1.7, alpha=0.80, label=f"Calibrated ({offset_ppm:+.0f} ppm; RMS={mrow['rms_after_ppm']:.0f}, 4.08/d={mrow['saw_4p08_after_ppm']:.0f} ppm)")
        ax_lc.set_xlim(0.0, 70.85)
        ax_lc.set_ylabel(r"$\Delta F / F$ [ppm]", fontsize=8.8)
        if row_i == 7:
            ax_lc.set_xlabel(f"Time [d from {c4_start_date}]", fontsize=9.5)
        ax_lc.set_title(f"({chr(97 + 2 * row_i)}) {title_lbl} — {subtitle_tag}", fontweight="bold", fontsize=9.5, loc="left")
        ax_lc.legend(loc="best", fontsize=7.3, framealpha=0.90)
        ax_lc.grid(True, ls=":", alpha=0.32)

        f_nyq = min(0.492 / float(np.median(np.diff(tc))), SHARED_F_MAX_CPD)
        fg = np.arange(SHARED_F_MIN_CPD, f_nyq, 1.0 / (10.0 * (tc[-1] - tc[0])))
        amp_bef = 2.0 * np.sqrt(np.maximum(LombScargle(tc - np.mean(tc), ypos).power(fg, normalization="psd", method="fast"), 0.0) / len(tc))
        amp_aft = 2.0 * np.sqrt(np.maximum(LombScargle(tc - np.mean(tc), ycor).power(fg, normalization="psd", method="fast"), 0.0) / len(tc))

        ax_sp.axvspan(f_c3, f_c6, color="#dbeafe", alpha=0.50, label="[C3, C6] 3-oct band" if row_i == 0 else None)
        ax_sp.semilogx(fg, amp_bef, color="#94a3b8", lw=0.9, alpha=0.80, label="Before CBVs (F_pos)")
        ax_sp.semilogx(fg, amp_aft, color="#1d4ed8", lw=1.15, alpha=0.95, label="After regularized CBVs")

        if w17_key and w17_key in WHITE2017_FREQS_CPD:
            for idx_w, fw in enumerate(WHITE2017_FREQS_CPD[w17_key][:4]):
                ax_sp.axvline(fw, color="#dc2626", ls="--" if idx_w == 0 else ":", lw=1.05 if idx_w == 0 else 0.85, alpha=0.8, label=f"White+2017 f₁ = {fw:.4f} / d" if idx_w == 0 else None)
        elif ep in rebull_by_epic:
            f_reb = 1.0 / rebull_by_epic[ep]
            ax_sp.axvline(f_reb, color="#dc2626", ls="--", lw=1.1, alpha=0.85, label=f"Rebull+2016 P_rot = {rebull_by_epic[ep]:.3f} d")

        m_pk = fg >= (0.22 if w17_key else (0.20 if ep == 211082490 else 0.08))
        pk_sub = int(np.argmax(amp_aft[m_pk]))
        pk_f = float(fg[m_pk][pk_sub])
        pk_a = float(amp_aft[m_pk][pk_sub])
        p_inf = cosmic_pitch_info(pk_f)
        ymax_sp = 105.0 if ep == 211082490 else max(float(np.max(amp_aft)) * 1.18, pk_a * 1.30, 65.0)

        x_txt = pk_f * 1.55 if pk_f < 3.5 else pk_f / 5.5
        ax_sp.annotate(
            f"♪ {p_inf['pitch_class']} ({p_inf['octaves_below_c4']} oct < C4)",
            xy=(pk_f, min(pk_a, 0.88 * ymax_sp)),
            xytext=(x_txt, 0.82 * ymax_sp),
            fontsize=8.2, fontweight="bold", color="#991b1b",
            bbox=dict(boxstyle="round,pad=0.22", fc="#fef2f2", ec="#dc2626", lw=0.9),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=0.9),
        )
        ax_sp.set_xlim(SHARED_F_MIN_CPD, SHARED_F_MAX_CPD)
        ax_sp.set_xticks([0.1, 1.0, 10.0, 50.0])
        ax_sp.set_xticklabels(["0.1", "1", "10", "50"])
        ax_sp.set_ylim(0.0, ymax_sp)
        ax_sp.set_ylabel("Amplitude [ppm]", fontsize=8.8)
        if row_i == 7:
            ax_sp.set_xlabel(r"Frequency $f$ [$/\,\mathrm{d}$]", fontsize=9.5)
        ax_sp.set_title(
            f"({chr(97 + 2 * row_i + 1)}) Amplitude Spectrum — f = {pk_f:.3f} / d → {p_inf['cosmic_desc']}",
            fontweight="bold", fontsize=9.3, loc="left",
        )
        ax_sp.legend(loc="upper right", fontsize=7.2, framealpha=0.90)
        ax_sp.grid(True, which="both", ls=":", alpha=0.32)

    fig.suptitle(
        "Multi-Star CBV Verification & Cosmic Musical Pitch Identification ($f_{\\mathrm{audio}} = 2^{25}\\,f$ Universal Scale)",
        fontsize=12.5, fontweight="bold",
    )
    out_gal = FIG_DIR / "cbv_multistar_gallery_uks18.png"
    fig.savefig(out_gal, dpi=175)
    plt.close(fig)
    shutil.copy2(out_gal, ARTIFACT_DIR / out_gal.name)


# ---------------------------------------------------------------------------
# 5. Streamlined 100-Star Kiosk HTML Template (Shared Log-f Amplitude + Cosmic Octaves + Start Date)
# ---------------------------------------------------------------------------

UNIVERSAL_KIOSK_100_HTML = r"""<!DOCTYPE html>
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
    <!-- Clean Visitor Header -->
    <div class="bg-slate-900/95 border border-slate-700/80 rounded-xl px-3.5 py-2 flex flex-wrap items-center justify-between gap-2">
      <div class="flex items-center gap-2.5">
        <span class="px-2 py-0.5 rounded bg-[#A6192E] text-white text-[10px] font-bold tracking-wider uppercase">Macquarie · AAO-MQ</span>
        <div>
          <h1 class="text-sm md:text-base font-bold tracking-tight text-white">Sounds of the Seven Sisters — Pleiades (M45)</h1>
          <p class="text-[11px] text-slate-400">Universal cosmic octave scale (sped up 2²⁵× = 25 octaves so every star preserves its true musical note)</p>
        </div>
      </div>
      <div class="flex items-center gap-1.5 text-xs">
        <button id="btnTour" class="px-3 py-1 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold transition">
          ▶ Seven Sisters 4/4 Progression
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

      <!-- Compact Top-Left Corner Popup -->
      <div id="starPopup" class="glass-popup absolute z-20 w-[254px] sm:w-[278px] rounded-xl border-2 p-2 space-y-1 text-slate-100" style="left: 12px; top: 12px; border-color: #60A5FA;">
        <div class="pb-0.5">
          <div class="flex items-center justify-between gap-1">
            <h2 id="popTitle" class="text-[11.5px] sm:text-[12px] font-bold text-white truncate">Taygeta (19 Tau) · B6IV · SPB star</h2>
            <div class="flex items-center gap-1 shrink-0">
              <button id="btnReplay" title="Replay stellar sound" class="px-1.5 py-0.5 rounded bg-sky-500 hover:bg-sky-400 text-slate-950 text-[10px] font-bold transition">🔊</button>
              <button id="btnClosePop" title="Hide card" class="px-1.5 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-400 text-[10px] font-bold">✕</button>
            </div>
          </div>
          <p id="popSub" class="text-[9.8px] text-[#93c5fd] font-medium leading-tight mt-0.5">f = 0.638 / d → B 26 octaves below Middle C</p>
        </div>

        <div>
          <div id="lcHeader" class="text-[9.8px] font-bold text-slate-200 mb-0.5">ΔF/F [ppm] vs Time [d from 11 Mar 2015]</div>
          <canvas id="lcCanvas" class="w-full h-[56px] rounded border border-slate-700/80 bg-[#050912] block"></canvas>
        </div>

        <div>
          <div id="specHeader" class="text-[9.8px] font-bold text-slate-200 mb-0.5">Amplitude [ppm] vs Frequency f [/ d]</div>
          <canvas id="specCanvas" class="w-full h-[58px] rounded border border-slate-700/80 bg-[#050912] block"></canvas>
        </div>
      </div>

      <div class="absolute bottom-2 left-2.5 z-10 px-2 py-0.5 rounded bg-[#090d16]/85 border border-slate-700/80 text-[10px] text-slate-300 pointer-events-none">
        East ← · North ↑ · © Australian Astronomical Observatory / ROE · UK Schmidt Telescope Photograph by David Malin (UKS 18)
      </div>
    </div>

    <div id="pillBar" class="flex flex-wrap items-center gap-1 px-0.5"></div>
  </div>

  <script>
    const CONFIG = __EMBEDDED_CONFIG_JSON__;

    const W = 1000, H = 800;
    const ALPHA_UNIV = CONFIG.alpha_univ_hz_per_cpd || 388.3614815;
    const C3_HZ = 130.8128, C6_HZ = 1046.5023;
    const SHARED_F_MIN = 0.05, SHARED_F_MAX = 60.0;
    const LOG_F_MIN = Math.log10(SHARED_F_MIN), LOG_F_MAX = Math.log10(SHARED_F_MAX);
    const AUD_LO_HZ = 28.0, AUD_HI_HZ = 18500.0;
    const RING_STROKE = "#60A5FA";
    const RING_GLOW = "rgba(96,165,250,0.22)";

    let popupVisible = true;
    let activeStar = null;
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
        const popRightSvg = wrapRect.width > 0 ? ((popRect.right - wrapRect.left) / wrapRect.width) * W : 338;
        const popBotSvg   = wrapRect.height > 0 ? ((popRect.bottom - wrapRect.top) / wrapRect.height) * H : 262;
        const popLeftSvg  = 14, popTopSvg = 14;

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

    function playWebAudioUniversal(star, dur = 6.0) {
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

    function playStar(star) {
      stopAllAudio();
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
      const fStr = star.dom_freq_cpd >= 10 ? star.dom_freq_cpd.toFixed(2) : star.dom_freq_cpd.toFixed(3);
      document.getElementById("popSub").textContent =
        `f = ${fStr} / d → ${star.cosmic_desc}`;
      document.getElementById("lcHeader").textContent =
        `ΔF/F [ppm] vs Time [d from ${star.lc_start_date || "11 Mar 2015"}]`;
    }

    function selectAndPlay(star) {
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

      // 1. Uniform 10.0-Day Light Curve ΔF/F [ppm] vs Time [d from {date}]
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

        // Clean 1-2-5 symmetric y-axis ticks (+tick, 0, -tick) at exact data coordinates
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

        // Collision-proof whole-number integer day ticks ({1, 2, 3, ...})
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

      // 2. Amplitude Spectrum A(f) [ppm] on Shared Log-Frequency Axis [0.05, 60] / d!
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
    CONFIG.stars.filter(s => s.is_showcase).forEach(s => {
      const b = document.createElement("button");
      b.className = "px-2.5 py-0.5 rounded-full text-[11px] font-medium border border-slate-700 bg-slate-900 hover:bg-slate-800 text-slate-200 transition";
      b.textContent = `★ ${s.name} · ${s.pitch_class} (${s.var_class})`;
      b.onclick = () => { popupVisible = true; selectAndPlay(s); };
      pillBar.appendChild(b);
    });

    document.getElementById("btnReplay").onclick = () => { if (activeStar) playStar(activeStar); };
    document.getElementById("btnStop").onclick = stopAllAudio;

    document.getElementById("btnTour").onclick = () => {
      stopAllAudio();
      const prog = CONFIG.progression_4_4 || [];
      let beatAcc = 0;
      prog.forEach(ch => {
        const stMatch = CONFIG.stars.find(s => s.name === ch.name);
        if (stMatch) {
          const tid = setTimeout(() => {
            activeStar = stMatch;
            popupVisible = true;
            updatePopupText(stMatch);
            renderSvgStars();
          }, beatAcc * 1000);
          progTimers.push(tid);
        }
        beatAcc += ch.beats;
      });

      if (CONFIG.ensemble_url) {
        htmlAudio = new Audio(CONFIG.ensemble_url);
        isPlaying = true;
        htmlAudio.play().catch(() => {});
        htmlAudio.onended = () => { isPlaying = false; drawCharts(); };
      } else {
        const ctx = ensureAudioCtx();
        const now = ctx.currentTime;
        isPlaying = true;
        let bCur = 0;
        prog.forEach(ch => {
          const tOn = now + bCur * 1.0;
          const durS = ch.beats * 1.0 + (ch.note_value === "semibreve" ? 1.0 : 0.18);
          const pan = ctx.createStereoPanner();
          pan.pan.value = ch.pan || 0;
          const g = ctx.createGain();
          g.gain.setValueAtTime(0.0001, tOn);
          g.gain.linearRampToValueAtTime(ch.note_value === "semibreve" ? 0.24 : 0.20, tOn + 0.06);
          g.gain.exponentialRampToValueAtTime(0.0005, tOn + durS);
          g.connect(pan).connect(ctx.destination);
          activeNodes.push(pan, g);

          const maxA = Math.max(...ch.notes.map(n => n.amp_ppm), 1);
          ch.notes.forEach(n => {
            const osc = ctx.createOscillator();
            osc.type = "sine";
            osc.frequency.value = n.freq_hz;
            const mg = ctx.createGain();
            mg.gain.value = 0.42 * Math.pow(n.amp_ppm / maxA, 0.55);
            osc.connect(mg).connect(g);
            osc.start(tOn);
            osc.stop(tOn + durS + 0.03);
            activeNodes.push(osc, mg);
            if (n.freq_hz < 45) {
              const osc2 = ctx.createOscillator();
              osc2.type = "sine";
              osc2.frequency.value = 2 * n.freq_hz;
              const mg2 = ctx.createGain();
              mg2.gain.value = 0.14;
              osc2.connect(mg2).connect(g);
              osc2.start(tOn);
              osc2.stop(tOn + durS + 0.03);
              activeNodes.push(osc2, mg2);
            }
          });
          bCur += ch.beats;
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
    sonify_data = json.loads(SONIFY_INDEX_JSON.read_text())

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

    # Enrich showcase records and 4/4 progression chord notes with cosmic pitch descriptions
    for sr in sonify_data["showcase_stars"]:
        p_inf = cosmic_pitch_info(float(sr["dom_freq_cpd"]))
        sr["pitch_class"] = p_inf["pitch_class"]
        sr["octaves_below_c4"] = p_inf["octaves_below_c4"]
        sr["cosmic_desc"] = p_inf["cosmic_desc"]
    for ch in sonify_data["progression_4_4"]:
        for n_it in ch["notes"]:
            pn = cosmic_pitch_info(float(n_it["freq_cpd"]))
            n_it["pitch_class"] = pn["pitch_class"]
            n_it["octaves_below_c4"] = pn["octaves_below_c4"]
            n_it["cosmic_desc"] = pn["cosmic_desc"]
    SONIFY_INDEX_JSON.write_text(json.dumps(sonify_data, indent=2))
    showcase_by_tic = {int(r["tic_id"]): r for r in sonify_data["showcase_stars"]}
    chord_specs = sonify_data["progression_4_4"]

    with np.load(CAL_79_NPZ) as cal_npz:
        score_path = engrave_grand_staff_and_amplitude_spectra(chord_specs, cal_npz)
        refresh_annotated_cbv_8star_gallery(cal_npz)
        print(f"[1/2] Refreshed `{score_path.name}` & `cbv_multistar_gallery_uks18.png` in {time.perf_counter()-t0:.1f}s.")

    # Rebuild all 100 stars with dated light curves & shared `[0.05, 60] / d` amplitude spectra!
    k2_manifest = manifest[manifest["mission_group"] == "K2"].copy()
    halo_by_epic = {int(r["epic_id"]): r for _, r in k2_manifest[k2_manifest["author"] == "HALO"].iterrows()}
    k2sc_path_by_epic = {int(r["epic_id"]): str(r["local_path"]) for _, r in k2_manifest[k2_manifest["author"] == "K2SC"].drop_duplicates("epic_id").iterrows()}

    selected_stars = []
    selected_xy: list[tuple[float, float]] = []
    cal_100_dict: dict[str, np.ndarray] = {}
    eb_rejected = []

    with fits.open(CBV_FITS, memmap=False) as cbv_hdul:
        ch_meta, valid_cadencenos, _ = load_cbv_priors_lookup(cbv_hdul)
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
            if not is_show and selected_xy and min(np.hypot(xs - px, ys - py) for px, py in selected_xy) < 6.5:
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

            is_dsct_hint = (
                str(row.get("otype", "")).strip() == "dS*"
                or (pd.notna(row["lomb_scargle_peak_freq_cpd"]) and float(row["lomb_scargle_peak_freq_cpd"]) >= 16.0 and float(row["lomb_scargle_peak_snr"]) >= 9.0)
            )
            use_tess = (ep_i is None) or (is_dsct_hint and row["n_tess_files"] > 0)

            if not use_tess and ep_i is not None:
                patch_p = PATCH_DIR / f"k2sc_v2_{ep_i}.npz"
                lc_k2 = (
                    load_halo_kepler_lc(halo_by_epic[ep_i]["local_path"]) if ep_i in halo_by_epic
                    else (load_dr25_k2sc_v2_patch_lc(patch_p) if patch_p.exists() else load_archival_k2sc_exact_lc(k2sc_path_by_epic[ep_i]))
                )
                if lc_k2 is not None and len(lc_k2) >= 600 and float(lc_k2.meta.get("FLFRCSAP", 1.0)) >= 0.70:
                    ch_key = (int(lc_k2.meta["MODULE"]), int(lc_k2.meta["OUTPUT"]))
                    res_cbv = apply_regularized_lk_cbv_corrector(lc_k2, cbv_hdul, ch_meta[ch_key], valid_cadencenos, n_cbvs=N_CBVS_PROD, protect_slow_astro=True)
                    cm = res_cbv["clean_mask"]
                    tl = lc_k2.time.value[cm]
                    crowd_c = float(np.clip(lc_k2.meta.get("CROWDSAP", 1.0), 0.30, 1.0))
                    yl_cal = ((res_cbv["corrected_lc"].flux.value[cm] / np.median(res_cbv["corrected_lc"].flux.value[cm]) - 1.0) / crowd_c) * 1e6
                    cal_100_dict[f"t_{ep_i}"] = tl
                    cal_100_dict[f"ycor_{ep_i}"] = yl_cal
                else:
                    use_tess = True

            if use_tess:
                if row["n_tess_files"] <= 0:
                    continue
                tl, yl_cal, _ = load_best_tess_for_star(tic_i, row, manifest)
                if is_dsct_hint:
                    tl, yl_cal = detrend_highpass_spline(tl, yl_cal, window_days=2.0)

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
            lc_t, lc_y, lc_start_date, spec_f, spec_a, modes_auto = extract_dated_lc_and_shared_amp_spectrum(
                tl, yl_cal, is_tess=use_tess, regime=regime_hint,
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
            else:
                modes_compact = modes_auto
                dom_cpd = float(modes_compact[0]["freq_cpd"]) if modes_compact else 0.6384

            p_inf = cosmic_pitch_info(dom_cpd)
            max_amp = float(modes_compact[0]["amp_ppm"]) if modes_compact else 0.0
            var_class = classify_variability_type(
                short_name=short_name, sp_type=sp_type,
                otype=str(row.get("otype", "")) if pd.notna(row.get("otype")) else "",
                bp_rp=float(row["bp_rp"]) if pd.notna(row["bp_rp"]) else None,
                g_mag=float(row["g_mag"]), dom_freq_cpd=dom_cpd, max_amp_ppm=max_amp,
            )

            selected_stars.append({
                "tic_id": tic_i, "epic_id": ep_i,
                "name": short_name, "full_name": disp_name,
                "sp_type": sp_type, "var_class": var_class,
                "ra_deg": round(float(row["ra_deg"]), 5), "dec_deg": round(float(row["dec_deg"]), 5),
                "x_malin": round(xs, 2), "y_malin": round(ys, 2), "in_malin": True,
                "g_mag": round(float(row["g_mag"]), 2),
                "dom_freq_cpd": round(dom_cpd, 4),
                "octave_shift_m": 0,
                "alpha_hz_per_cpd": round(ALPHA_UNIV_HZ_PER_CPD, 4),
                "dom_audio_hz": p_inf["f_aud_hz"],
                "pitch_class": p_inf["pitch_class"],
                "octaves_below_c4": p_inf["octaves_below_c4"],
                "cosmic_desc": p_inf["cosmic_desc"],
                "note_symbol": p_inf["audio_note"],
                "musical_note": p_inf["audio_note_cents"],
                "is_showcase": is_show,
                "showcase_slug": srec["slug"] if (is_show and srec) else None,
                "modes": modes_compact,
                "lc_start_date": lc_start_date,
                "lc_t": lc_t, "lc_y": lc_y, "spec_f": spec_f, "spec_a": spec_a,
            })
            selected_xy.append((xs, ys))

    selected_stars.sort(key=lambda s: s["g_mag"])
    assert len(selected_stars) == 100
    np.savez_compressed(CAL_100_NPZ, **cal_100_dict)

    touch_bundle = {
        "calibration": sonify_data["calibration"],
        "progression_4_4": chord_specs,
        "shared_freq_axis_cpd": [SHARED_F_MIN_CPD, SHARED_F_MAX_CPD],
        "malin_wcs": malin_wcs,
        "star_count_total": 100,
        "star_count_malin": 100,
        "eb_stripped": [{"tic_id": t, "name": n, "reason": r} for t, n, r in eb_rejected],
        "stars": selected_stars,
    }
    TOUCH_JSON.write_text(json.dumps(touch_bundle, separators=(",", ":")))

    APP_DIR.mkdir(parents=True, exist_ok=True)
    audio_urls = {
        sr["slug"]: f"../audio/{sr['slug']}/{Path(sr['renders']['faithful_modal_perceptual']['m4a']).name}"
        for sr in sonify_data["showcase_stars"]
    }
    kiosk_cfg = {
        "alpha_univ_hz_per_cpd": round(ALPHA_UNIV_HZ_PER_CPD, 6),
        "malin_src": "../images/malin_uks018_srgb_conditioned.jpg",
        "ensemble_url": "../audio/seven_sisters_4_4_chord_progression.m4a",
        "audio_urls": audio_urls,
        "progression_4_4": chord_specs,
        "stars": selected_stars,
    }
    (APP_DIR / "index.html").write_text(
        UNIVERSAL_KIOSK_100_HTML.replace("__EMBEDDED_CONFIG_JSON__", json.dumps(kiosk_cfg, separators=(",", ":")))
    )

    malin_b64 = encode_full_b64(PROJECT_DIR / "images" / "malin_uks018_srgb_conditioned.jpg", resize_wh=None, quality=85, subsampling=0)
    sidepane_cfg = {
        "alpha_univ_hz_per_cpd": round(ALPHA_UNIV_HZ_PER_CPD, 6),
        "malin_src": malin_b64,
        "ensemble_url": None,
        "audio_urls": None,
        "progression_4_4": chord_specs,
        "stars": selected_stars,
    }
    Path("/tmp/pleiades_sidepane_source.html").write_text(
        UNIVERSAL_KIOSK_100_HTML.replace("__EMBEDDED_CONFIG_JSON__", json.dumps(sidepane_cfg, separators=(",", ":")))
    )

    # Render updated 4-panel Kiosk Preview (`Merope`, `HD 23409`, `V1282 Tau`, `EPIC 211103863`)
    malin_img = np.asarray(Image.open(PROJECT_DIR / "images" / "malin_uks018_srgb_conditioned.jpg"))
    H_m, W_m = malin_img.shape[:2]
    merope_s = next(s for s in selected_stars if s["name"] == "Merope")
    hd23409_s = next(s for s in selected_stars if "23409" in s["full_name"])
    v1282_s = next(s for s in selected_stars if "V1282" in s["full_name"])
    ep863_s = next(s for s in selected_stars if s["epic_id"] == 211103863)

    fig, axes_grid = plt.subplots(2, 2, figsize=(18.0, 14.6))
    fig.subplots_adjust(wspace=0.04, hspace=0.10, top=0.935, bottom=0.03)
    fig.patch.set_facecolor("#070b14")

    f_c3, f_c6 = C3_HZ / ALPHA_UNIV_HZ_PER_CPD, C6_HZ / ALPHA_UNIV_HZ_PER_CPD
    preview_panels = [
        (axes_grid[0, 0], merope_s,  f"(a) Merope (23 Tau) · f = {merope_s['dom_freq_cpd']:.3f} / d → {merope_s['cosmic_desc']}"),
        (axes_grid[0, 1], hd23409_s, f"(b) HD 23409 · f = {hd23409_s['dom_freq_cpd']:.2f} / d → {hd23409_s['cosmic_desc']}"),
        (axes_grid[1, 0], v1282_s,   f"(c) V1282 Tau · f = {v1282_s['dom_freq_cpd']:.3f} / d → {v1282_s['cosmic_desc']}"),
        (axes_grid[1, 1], ep863_s,   f"(d) EPIC 211103863 (ΔKp = 0.132 mag) · f = {ep863_s['dom_freq_cpd']:.3f} / d → {ep863_s['cosmic_desc']}"),
    ]
    for ax, st_sel, panel_ttl in preview_panels:
        ax.imshow(malin_img, origin="upper", extent=[0, W_m, H_m, 0])
        for s in reversed(selected_stars):
            x, y = s["x_malin"], s["y_malin"]
            is_sh = s["is_showcase"]
            s_area = 135.0 if is_sh else max(20.0, (14.8 - 0.78 * s["g_mag"]) ** 2)
            lw = 1.80 if is_sh else 1.20
            ax.scatter([x], [y], s=s_area * 1.15, facecolors="none", edgecolors="#04070f", linewidths=lw + 1.1, alpha=0.68, zorder=7)
            ax.scatter([x], [y], s=s_area, facecolors="none", edgecolors="#60A5FA", linewidths=lw, alpha=0.96 if is_sh else 0.88, zorder=8)
            if s["tic_id"] == st_sel["tic_id"]:
                ax.scatter([x], [y], s=s_area * 2.15, facecolors="none", edgecolors="#fbbf24", linewidths=2.3, zorder=15)

        # Compact Top-Left Popup Box (`bw = 0.322, bh = 0.298`)
        bx, by, bw, bh = 0.018, 0.682, 0.322, 0.298
        sx_f = st_sel["x_malin"] / W_m
        sy_f = 1.0 - (st_sel["y_malin"] / H_m)
        anchor_x = bx + bw
        anchor_y = np.clip(sy_f, by + 0.12 * bh, by + 0.88 * bh) if (by <= sy_f <= by + bh) else (by if sy_f < by else by + bh)
        if sy_f < by and sx_f < bx + bw:
            anchor_x = np.clip(sx_f, bx + 0.15 * bw, bx + 0.85 * bw)
        ax.plot([anchor_x, sx_f], [anchor_y, sy_f], transform=ax.transAxes, color="#60A5FA", lw=1.30, ls="--", alpha=0.88, zorder=18)

        card_bg = patches.FancyBboxPatch(
            (bx, by), bw, bh, boxstyle="round,pad=0.005,rounding_size=0.014",
            transform=ax.transAxes, facecolor="#090f1d", edgecolor="#60A5FA", linewidth=1.55, alpha=0.93, zorder=20,
        )
        ax.add_patch(card_bg)
        spt_clean = st_sel["sp_type"].replace(" (phot)", "")
        f_lbl = f"{st_sel['dom_freq_cpd']:.2f}" if st_sel["dom_freq_cpd"] >= 10 else f"{st_sel['dom_freq_cpd']:.3f}"
        ax.text(
            bx + 0.032 * bw, by + bh - 0.033,
            f"{st_sel['full_name']} · {spt_clean} · {st_sel['var_class']}",
            transform=ax.transAxes, color="#ffffff", fontsize=6.6, fontweight="bold", zorder=22,
        )
        ax.text(
            bx + 0.032 * bw, by + bh - 0.059,
            f"f = {f_lbl} / d → {st_sel['cosmic_desc']}",
            transform=ax.transAxes, color="#93c5fd", fontsize=5.6, fontweight="bold", zorder=22,
        )

        pad_l, pad_r = 0.128 * bw, 0.038 * bw
        ix, iw, ih = bx + pad_l, bw - pad_l - pad_r, 0.232 * bh
        ax_lc = ax.inset_axes([ix, by + 0.486 * bh, iw, ih], zorder=23)
        ax_sp = ax.inset_axes([ix, by + 0.072 * bh, iw, ih], zorder=23)
        for iax in (ax_lc, ax_sp):
            iax.set_facecolor("#050912")
            for spn in iax.spines.values():
                spn.set_color("#334155"); spn.set_linewidth(0.7)
            iax.tick_params(colors="#cbd5e1", labelsize=5.4, length=2.0, pad=1.2)

        ts = np.asarray(st_sel["lc_t"], dtype=float)
        ys = np.asarray(st_sel["lc_y"], dtype=float)
        amp_half = max(float(np.max(np.abs(ys))), 15.0) * 1.14
        y_tk = choose_nice_tick_ppm(amp_half)
        ax_lc.axhline(0.0, color="#334155", lw=0.5, ls=":")
        ax_lc.plot(ts, ys, color="#60A5FA", lw=0.72 if st_sel["dom_freq_cpd"] >= 10 else 1.05)
        ax_lc.set_xlim(0.0, UNIFORM_LC_DAYS)
        ax_lc.set_ylim(-amp_half, amp_half)
        ax_lc.set_xticks(list(range(1, int(UNIFORM_LC_DAYS) + 1)))
        ax_lc.set_xticklabels([str(d) for d in range(1, int(UNIFORM_LC_DAYS) + 1)])
        ax_lc.set_yticks([-y_tk, 0.0, y_tk])
        ax_lc.set_yticklabels([fmt_ppm_tick(-y_tk), "0", fmt_ppm_tick(y_tk)])
        ax_lc.set_title(f"ΔF/F [ppm] vs Time [d from {st_sel['lc_start_date']}]", color="#e2e8f0", fontsize=5.3, fontweight="bold", pad=1.8, loc="left")

        fs = np.asarray(st_sel["spec_f"], dtype=float)
        amps = np.asarray(st_sel["spec_a"], dtype=float)
        ymax_in = max(float(amps.max()) * 1.18, 5.0)
        a_tk = choose_nice_tick_ppm(ymax_in)
        ax_sp.axvspan(f_c3, f_c6, color="#1e3a8a", alpha=0.32)
        ax_sp.fill_between(fs, 0.0, amps, color="#38bdf8", alpha=0.26)
        ax_sp.semilogx(fs, amps, color="#38bdf8", lw=0.90)
        ax_sp.axvline(st_sel["dom_freq_cpd"], color="#fbbf24", lw=0.90, ls="--", alpha=0.95)
        x_note = st_sel["dom_freq_cpd"] * 1.32 if st_sel["dom_freq_cpd"] < 14.0 else st_sel["dom_freq_cpd"] / 2.6
        ax_sp.text(
            x_note, 0.68 * ymax_in, f"♪ {st_sel['pitch_class']}",
            color="#fde68a", fontsize=5.8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="#0f172a", ec="#fbbf24", lw=0.65, alpha=0.92),
        )
        ax_sp.set_xlim(SHARED_F_MIN_CPD, SHARED_F_MAX_CPD)
        ax_sp.set_xticks([0.1, 1.0, 10.0, 50.0])
        ax_sp.set_xticklabels(["0.1", "1", "10", "50"])
        ax_sp.tick_params(axis="x", which="minor", bottom=False)
        ax_sp.set_ylim(0, ymax_in)
        ax_sp.set_yticks([0.0, a_tk])
        ax_sp.set_yticklabels(["0", fmt_ppm_tick(a_tk)])
        ax_sp.set_title("Amplitude [ppm] vs Frequency f [/ d]", color="#e2e8f0", fontsize=5.3, fontweight="bold", pad=1.8, loc="left")

        ax.text(
            0.02, 0.022,
            "East ← · North ↑ · Compact Popup · Uniform 10 d Window (1..10 d) · Shared Log-f Axis [0.05–60 / d]",
            transform=ax.transAxes, color="#e2e8f0", fontsize=6.8,
            bbox=dict(boxstyle="round,pad=0.22", fc="#090d16", ec="#334155", alpha=0.88), zorder=25,
        )
        ax.set_xlim(0, W_m); ax.set_ylim(H_m, 0); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(panel_ttl, color="white", fontsize=9.6, fontweight="bold", pad=7)

    fig.suptitle(
        "Compact Popup, Uniform 10-Day Integer Axes & Verified K2SC Normalization Across 4 Benchmark Stars",
        color="white", fontsize=12.4, fontweight="bold", y=0.972,
    )
    out_prev = FIG_DIR / "uks018_100star_clean_kiosk_preview.png"
    fig.savefig(out_prev, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_prev, ARTIFACT_DIR / out_prev.name)
    print(f"[2/2] Completed shared-axis amplitude spectra, cosmic octaves, & dated light curves across all 100 stars in {time.perf_counter()-t0:.1f}s!")


if __name__ == "__main__":
    main()
