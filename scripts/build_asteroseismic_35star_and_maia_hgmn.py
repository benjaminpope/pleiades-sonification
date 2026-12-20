#!/usr/bin/env python3
"""
Build the Verified Asteroseismic-Only Pleiades Exhibit (34 Verified Pulsators + Silent HgMn Maia = 35 UKS 18 Stars):

  1. Strips ALL non-asteroseismic sound files (rotational starspot modulators & eclipsing binaries,
     including deleting `audio/maia` and `audio/active_k_dwarf`).
  2. Selects the complete set of 34 verified asteroseismic pulsators inside David Malin's `UKS 18`
     1.84 x 1.47 deg photograph — cross-matched across White, Pope et al. (2017, MNRAS 471, 2882),
     Bedding, Murphy, White et al. (2023, ApJL 946, L10), and our K2SC+CBV + 120-s TESS SPOC audit:
       - 6 pulsating SPB / Be Sisters (`Alcyone`, `Atlas`, `Electra`, `Merope`, `Taygeta`, `Pleione`)
       - 5 fainter late-B SPB / r-mode pulsators (`Celaeno` [TESS SPOC], `18 Tau`, `Sterope I` [TESS SPOC],
         `HD 23923`, `HD 23568`)
       - 18 Bedding et al. (2023) delta Scuti (& delta Sct / gamma Dor hybrid) pulsators routed to
         120-s TESS SPOC so super-Nyquist p-modes up to 62 / d are completely unaliased
       - 5 multi-mode gamma Doradus g-mode pulsators (`HD 24076`, `HD 23387` [TESS SPOC],
         `V1210 Tau`, `HD 23375`, `HD 23511`)
     PLUS **Maia (20 Tau, B7III HgMn star)** as the explicit silent exception (`is_silent=True`,
     `is_maia_hgmn=True`, 35 circled stars total).
  3. Replaces Maia's periodogram panel with the exact vector-extracted Hertzsprung SONG `Mn II 475.6 nm`
     equivalent-width time series, 1-sigma uncertainties, MCMC posterior draws, and P = 10.34 +- 0.08 d
     best-fit sinusoid from Figure 9 of White, Pope et al. (2017), accompanied by a clean placeholder
     box for Dr Tim White's explanatory paragraph on HgMn stars, and serves ZERO sound for Maia.
  4. Updates the `Seven Sisters Progression` (studio 48 kHz `.m4a` + 4-bar 4/4 Grand Staff score) to
     play ONLY the 6 pulsating SPB Sisters (`1. Pleione -> 2. Taygeta -> 3. Merope -> 4. Electra ->
     5. Atlas -> 6. Alcyone` as six 2-beat minims across Bars 1–3, landing on `7. All Six Pulsating Sisters`
     as a sustained Bar 4 Tutti semibreve chord with fermata).
"""

from __future__ import annotations

import json
import shutil
import subprocess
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
from pedalboard import HighpassFilter, Limiter, LowpassFilter, Pedalboard, Reverb
from pedalboard.io import AudioFile
from PIL import Image

PROJECT_DIR = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
ARTIFACT_DIR = Path("/Users/benpope/.gemini/antigravity/brain/428c3ea8-a1dd-4181-909a-64e1146cbb0f")
if str(PROJECT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR / "scripts"))

from build_100star_clean_kiosk import load_best_tess_for_star
from build_and_apply_ensemble_cbvs import (
    N_CBVS_PROD,
    apply_regularized_lk_cbv_corrector,
    load_archival_k2sc_exact_lc,
    load_dr25_k2sc_v2_patch_lc,
    load_halo_kepler_lc,
)
from build_cbv_examples_gallery import load_cbv_priors_lookup
from build_universal_2pow25_sonification_and_score import (
    ALPHA_UNIV_HZ_PER_CPD,
    AUDIO_DIR,
    C3_HZ,
    C6_HZ,
    CAL_79_NPZ,
    CBV_FITS,
    FIG_DIR,
    MALIN_WCS_JSON,
    MANIFEST_CSV,
    MASTER_CSV,
    PATCH_DIR,
    SHARED_F_MIN_CPD,
    SONIFY_INDEX_JSON,
    STAR_SUMMARY_CSV,
    TOUCH_JSON,
    UNIFORM_LC_DAYS,
    WHITE2017_FREQS_CPD,
    choose_nice_tick_ppm,
    cosmic_pitch_info,
    draw_hollow_notehead,
    fmt_ppm_tick,
    format_bjd_date,
)
from build_v3_compact_malin_kiosk import (
    clean_star_display_name,
    estimate_photometric_spt,
    js_tan_project,
    load_fits_lc as load_tess_fits_lc,
)

SHARED_F_MAX_65 = 65.0  # Accommodates HD 23872's 62.01 / d delta Scuti p-mode cleanly!
SR_STUDIO = 48000
BEAT_SEC = 1.0
MAIA_FIG9_SRC_JSON = Path("/tmp/white2017_paper/maia_fig9_mn_ii_extracted.json")
MAIA_FIG9_DATA_JSON = PROJECT_DIR / "data" / "white2017_maia_mn_ii_fig9.json"
SIPPY_NPZ = PROJECT_DIR / "data" / "sippy_periodograms_35stars.npz"
SIPPY_JSON = PROJECT_DIR / "data" / "sippy_basis_summary.json"
SISTER_EPIC_TO_TIC = {
    200007767: 125755072,  # Alcyone
    200007768: 346626216,  # Atlas
    200007769: 385509348,  # Electra
    200007770: 61139113,   # Merope
    200007771: 385589511,  # Maia
    200007772: 385509181,  # Taygeta
    200007773: 346626171,  # Pleione
}

# ---------------------------------------------------------------------------
# 1. Authoritative 35-Star UKS 18 Target Specification (34 Verified Pulsators + Silent Maia)
# ---------------------------------------------------------------------------

# Map TIC -> (explicit_var_class, force_tess_spoc)
VERIFIED_UKS18_TARGETS: dict[int, tuple[str, bool]] = {
    # 6 Pulsating SPB / Be Sisters (White, Pope et al. 2017 — K2 HALO + CBV)
    125755072: ("Be / SPB star", False),          # Alcyone
    346626216: ("SPB star", False),               # Atlas
    385509348: ("Be / SPB star", False),          # Electra
    61139113:  ("Be / SPB star", False),          # Merope
    385509181: ("SPB star", False),               # Taygeta
    346626171: ("Be / SPB star", False),          # Pleione
    # Maia — Silent HgMn Exception (White, Pope et al. 2017 — K2 HALO + CBV light curve + SONG Mn II 475.6 nm)
    385589511: ("HgMn star", False),              # Maia (is_silent = True!)
    # 5 Additional Pulsating Late-B SPB / r-mode Stars
    385509271: ("SPB / r-mode star", True),       # Celaeno (16 Tau) — TESS SPOC S42–44 (avoids 0.502/d K2 dump)
    385508971: ("SPB star", False),               # 18 Tau (B8V multi-mode SPB)
    385589396: ("SPB / r-mode star", True),       # Sterope I (21 Tau) — TESS SPOC S42–44 resolves 2.23+2.31/d doublet
    440695920: ("SPB star", False),               # HD 23923 (B8.5V fast-rotating SPB, 5.67 / d)
    405484416: ("SPB star", False),               # HD 23568 (B9.5V multi-mode SPB, 2.91 / d)
    # 18 Bedding, Murphy, White et al. (2023, ApJL 946, L10) Confirmed delta Scuti Stars (120-s TESS SPOC!)
    35156298:  ("δ Scuti / γ Dor star", True),    # HD 23763 (33.28 / d p-mode + 3.25 / d g-modes)
    125736946: ("δ Scuti star", True),            # HD 23489 (22.64 / d)
    346626001: ("δ Scuti / γ Dor star", True),    # HD 23872 (62.01 / d p-mode + 3.77 / d g-mode)
    125754823: ("δ Scuti star", True),            # V1228 Tau (HD 23628, 32.54 / d)
    440681425: ("δ Scuti star", True),            # V650 Tau (HD 23643, 32.64 / d)
    385589694: ("δ Scuti star", True),            # HD 23409 (32.31 / d)
    67768222:  ("δ Scuti star", True),            # HD 23157 (32.46 / d)
    346626099: ("δ Scuti star", True),            # HD 23886 (56.62 / d)
    385552144: ("δ Scuti star", True),            # HD 23361 (32.66 / d)
    61139371:  ("δ Scuti / γ Dor star", True),    # HD 23512 (53.64 / d p-mode + g-modes)
    405483707: ("δ Scuti star", True),            # V1187 Tau (HD 23194, 53.18 / d)
    346626294: ("δ Scuti star", True),            # HD 23863 (41.47 / d)
    348639016: ("δ Scuti star", True),            # HD 23246 (23.31 / d)
    405483817: ("δ Scuti star", True),            # V624 Tau (HD 23156, 39.03 / d)
    35155873:  ("δ Scuti / γ Dor star", True),    # HD 23733 (18.26 / d p-mode + 0.58 / d g-modes)
    405484188: ("δ Scuti star", True),            # V647 Tau (HD 23607, 38.38 / d)
    405484574: ("δ Scuti star", True),            # V534 Tau (HD 23567, 38.71 / d)
    385509282: ("δ Scuti star", True),            # HD 23325 (23.23 / d)
    # 5 Confirmed Multi-Mode gamma Doradus Pulsators
    35205647:  ("γ Doradus star", False),         # HD 24076 (A2V, 3.26, 2.95, 1.04, 2.45 / d)
    385552299: ("γ Doradus star", True),          # HD 23387 (A1V, 2.515 + 2.163 / d in TESS SPOC S42–44)
    405484093: ("γ Doradus star", True),          # V1210 Tau (HD 23585, F0V, 2.95, 3.07, 3.21 / d)
    385552372: ("γ Doradus star", False),         # HD 23375 (F0V, 3.05, 3.18, 3.33, 3.25 / d)
    125736995: ("γ Doradus star", False),         # HD 23511 (F5V, 1.15, 1.10, 1.18 / d)
}

# Exact Bedding et al. (2023) Table 1 dominant delta Scuti p-mode frequency (ensures hybrid stars highlight p-modes or true top mode!)
BEDDING23_F1_HINT: dict[int, float] = {
    346626001: 62.01,  # HD 23872
    35156298:  33.28,  # HD 23763
    61139371:  53.64,  # HD 23512
}

SIX_PULSATING_SISTERS = [
    ("Pleione", 200007773, 5.09, "B8Vne", 2, "minim", [1.7324, 1.7605]),
    ("Taygeta", 200007772, 4.30, "B6IV",  2, "minim", [0.4184, 0.4449, 0.6384, 1.3557]),
    ("Merope",  200007770, 4.18, "B6IVe", 2, "minim", [0.9082, 2.0487, 4.0834]),
    ("Electra", 200007769, 3.70, "B6IIIe", 2, "minim", [0.8584, 0.9031, 1.9377]),
    ("Atlas",   200007768, 3.63, "B8III", 2, "minim", [0.4119, 0.8237, 1.3406]),
    ("Alcyone", 200007767, 2.87, "B7IIIe", 2, "minim", [0.4360, 0.7922, 1.6871]),
]


def load_clean_stitched_spoc_tess(tic_id: int, row: pd.Series, manifest: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Load stitched Sectors 42–44 120-s TESS SPOC light curve with gentle per-orbit quadratic detrending."""
    rows_m = manifest[(manifest["tic_id"] == tic_id) & (manifest["mission_group"] == "TESS")]
    spoc = rows_m[(rows_m["author"] == "SPOC") & (rows_m["sequence_number"].isin([42, 43, 44]))].sort_values("sequence_number")
    if spoc.empty:
        spoc = rows_m[rows_m["author"] == "SPOC"].sort_values("sequence_number").head(3)
    if spoc.empty:
        td, yd, _ = load_best_tess_for_star(tic_id, row, manifest)
        return td, yd

    tl_l, yl_l = [], []
    for _, sr in spoc.iterrows():
        ti, yi = load_tess_fits_lc(sr["local_path"], "SPOC")
        if len(ti) < 100:
            continue
        yi = yi - np.median(yi)
        gaps = np.where(np.diff(ti) > 0.45)[0]
        starts = np.r_[0, gaps + 1]
        ends = np.r_[gaps, len(ti) - 1]
        yc = np.empty_like(yi)
        for s0, e0 in zip(starts, ends):
            st, sy = ti[s0:e0+1], yi[s0:e0+1]
            med_s = np.median(sy)
            mad_s = 1.4826 * np.median(np.abs(sy - med_s))
            good = np.abs(sy - med_s) < max(4.5 * mad_s, 150.0)
            if np.sum(good) > 30:
                c = np.polyfit(st[good] - np.mean(st[good]), sy[good], 2)
                yc[s0:e0+1] = sy - np.polyval(c, st - np.mean(st[good]))
            else:
                yc[s0:e0+1] = sy - med_s
        mad_ptp = 1.4826 * np.median(np.abs(np.diff(yc))) / np.sqrt(2.0)
        keep = np.abs(yc) < max(6.5 * max(float(np.std(yc)), mad_ptp), 250.0)
        tl_l.append(ti[keep])
        yl_l.append(yc[keep])
    return np.concatenate(tl_l), np.concatenate(yl_l)


def extract_lc_and_amp_spectrum_clean(
    tl_in: np.ndarray,
    yl_in: np.ndarray,
    is_tess: bool,
    var_class: str,
    is_maia: bool,
    is_merope: bool,
    is_showcase: bool,
) -> tuple[list[float], list[float], str, list[float], list[float], list[dict]]:
    """Extract uniform 10.0 d light curve + shared `[0.05, 65] / d` sinusoidal Amplitude Spectrum `A(f)` [ppm]."""
    tl = np.asarray(tl_in, dtype=np.float64)
    yl = np.asarray(yl_in, dtype=np.float64) - float(np.median(yl_in))

    w_days = UNIFORM_LC_DAYS
    is_high_f_dsct = ("Scuti" in var_class)
    bin_k = (3 if is_high_f_dsct else 12) if is_tess else 1

    gaps = np.where(np.diff(tl) > 0.30)[0]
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

    dt_med = float(np.median(np.diff(tl)))
    f_nyq = min(0.492 / max(dt_med, 1e-4), SHARED_F_MAX_65)
    T_tot = max(float(tl[-1] - tl[0]), 1.0)
    df_over = 1.0 / (8.0 * min(T_tot, 75.0))
    fg_full = np.arange(SHARED_F_MIN_CPD, f_nyq, df_over)
    ls_p = LombScargle(tl - np.median(tl), yl).power(fg_full, normalization="psd", method="fast")
    amp_full = 2.0 * np.sqrt(np.maximum(ls_p, 0.0) / len(tl))

    modes_out = []
    if not is_maia:
        amp_w = amp_full.copy()
        amp_w[fg_full < 0.20] = 0.0
        if not is_tess:
            # Mask K2 2.00 d reaction-wheel dump (0.502 / d) and 6-hr roll thruster harmonics!
            amp_w[(fg_full >= 0.485) & (fg_full <= 0.518)] = 0.0
            if not is_merope:
                for kh in (1, 2, 3, 4, 5):
                    amp_w[np.abs(fg_full - kh * 4.076) <= 0.048] = 0.0
        if var_class == "δ Scuti star":
            amp_w[fg_full < 4.5] = 0.0

        excl_bins = max(int(round(2.5 * 8.0)), 8)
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

    n_log_bins = 420 if (is_showcase or is_high_f_dsct) else 280
    log_edges = np.geomspace(SHARED_F_MIN_CPD, f_nyq, n_log_bins + 1)
    edge_idx = np.searchsorted(fg_full, log_edges)
    keep_mask = np.zeros(len(fg_full), dtype=bool)
    for b_i in range(n_log_bins):
        i0, i1 = int(edge_idx[b_i]), int(edge_idx[b_i + 1])
        if i1 > i0:
            keep_mask[i0 + int(np.argmax(amp_full[i0:i1]))] = True

    a_tmp = amp_full.copy()
    for _ in range(12 if is_showcase else 8):
        pk = int(np.argmax(a_tmp))
        if a_tmp[pk] <= 0:
            break
        keep_mask[max(0, pk - 16) : min(len(fg_full), pk + 17)] = True
        a_tmp[max(0, pk - 22) : min(len(fg_full), pk + 23)] = 0.0
    keep_mask[0] = True
    keep_mask[-1] = True

    ik = np.where(keep_mask)[0]
    spec_f = [round(float(x), 4) for x in fg_full[ik]]
    spec_a = [round(float(x), 2) for x in amp_full[ik]]
    return lc_t, lc_y, lc_start_date, spec_f, spec_a, modes_out


def extract_lc_and_amp_spectrum_from_sippy(
    tl_in: np.ndarray,
    yl_in: np.ndarray,
    fg_in: np.ndarray,
    amp_in: np.ndarray,
    eta_in: np.ndarray,
    phi_in: np.ndarray,
    is_tess: bool,
    var_class: str,
    is_maia: bool,
    is_merope: bool,
    is_showcase: bool,
) -> tuple[list[float], list[float], str, list[float], list[float], list[dict]]:
    """Extract uniform 10.0 d `sippy.systematics_curve`-detrended light curve + marginalized `sippy` Amplitude Spectrum `A(f)` [ppm]."""
    tl = np.asarray(tl_in, dtype=np.float64)
    yl = np.asarray(yl_in, dtype=np.float64) - float(np.median(yl_in))
    fg_full = np.asarray(fg_in, dtype=np.float64)
    amp_full = np.asarray(amp_in, dtype=np.float64)
    eta_full = np.asarray(eta_in, dtype=np.float64)
    phi_full = np.asarray(phi_in, dtype=np.float64)

    w_days = UNIFORM_LC_DAYS
    is_high_f_dsct = ("Scuti" in var_class)
    bin_k = (3 if is_high_f_dsct else 12) if is_tess else 1

    gaps = np.where(np.diff(tl) > 0.30)[0]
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
    f_nyq = float(fg_full[-1])

    modes_out = []
    if not is_maia:
        amp_w = amp_full.copy()
        amp_w[fg_full < 0.20] = 0.0
        amp_w[eta_full < 0.50] = 0.0
        if not is_tess:
            amp_w[(fg_full >= 0.485) & (fg_full <= 0.518)] = 0.0
            if not is_merope:
                for kh in (1, 2, 3, 4, 5):
                    amp_w[np.abs(fg_full - kh * 4.076) <= 0.048] = 0.0
        if var_class == "SPB / r-mode star":
            amp_w[fg_full < 0.60] = 0.0
        elif var_class == "γ Doradus star" and is_tess:
            amp_w[fg_full < 0.40] = 0.0
        elif var_class == "δ Scuti star":
            amp_w[fg_full < 4.5] = 0.0

        df_grid = float(np.median(np.diff(fg_full)))
        T_eff = max(float(tl[-1] - tl[0]), 1.0)
        excl_bins = max(int(round(2.5 / (max(T_eff, 1.0) * max(df_grid, 1e-6)))), 8)
        for _ in range(8):
            pi = int(np.argmax(amp_w))
            if amp_w[pi] <= 0:
                break
            modes_out.append({
                "freq_cpd": round(float(fg_full[pi]), 5),
                "amp_ppm": round(float(amp_w[pi]), 2),
                "phase_rad": round(float(phi_full[pi]), 4),
                "leverage": round(float(eta_full[pi]), 3),
            })
            amp_w[max(0, pi - excl_bins) : min(len(amp_w), pi + excl_bins + 1)] = 0.0

    n_log_bins = 420 if (is_showcase or is_high_f_dsct) else 280
    log_edges = np.geomspace(SHARED_F_MIN_CPD, f_nyq, n_log_bins + 1)
    edge_idx = np.searchsorted(fg_full, log_edges)
    keep_mask = np.zeros(len(fg_full), dtype=bool)
    for b_i in range(n_log_bins):
        i0, i1 = int(edge_idx[b_i]), int(edge_idx[b_i + 1])
        if i1 > i0:
            keep_mask[i0 + int(np.argmax(amp_full[i0:i1]))] = True

    a_tmp = amp_full.copy()
    for _ in range(12 if is_showcase else 8):
        pk = int(np.argmax(a_tmp))
        if a_tmp[pk] <= 0:
            break
        keep_mask[max(0, pk - 16) : min(len(fg_full), pk + 17)] = True
        a_tmp[max(0, pk - 22) : min(len(fg_full), pk + 23)] = 0.0
    keep_mask[0] = True
    keep_mask[-1] = True

    ik = np.where(keep_mask)[0]
    spec_f = [round(float(x), 4) for x in fg_full[ik]]
    spec_a = [round(float(x), 2) for x in amp_full[ik]]
    return lc_t, lc_y, lc_start_date, spec_f, spec_a, modes_out


# ---------------------------------------------------------------------------
# 2. Six Pulsating SPB Sisters 4-Bar 4/4 Progression (Audio + Engraved Grand Staff Score)
# ---------------------------------------------------------------------------

def build_six_sisters_progression_chords(sippy_npz: np.lib.npyio.NpzFile, malin_wcs: dict, df_fov: pd.DataFrame) -> list[dict]:
    """Build 6 individual 2-beat minim chords across Bars 1–3 of 4/4 time from `sippy` marginalized amplitudes & phases (Maia excluded!)."""
    chords = []
    beat_acc = 0
    for idx, (sname, ep, vmag, spt, beats, nval, freqs_w17) in enumerate(SIX_PULSATING_SISTERS):
        tic = SISTER_EPIC_TO_TIC[ep]
        fg = np.asarray(sippy_npz[f"t{tic}_freqs"], dtype=np.float64)
        amp_arr = np.asarray(sippy_npz[f"t{tic}_amp_ppm"], dtype=np.float64)
        phi_arr = np.asarray(sippy_npz[f"t{tic}_phase_audio"], dtype=np.float64)
        eta_arr = np.asarray(sippy_npz[f"t{tic}_leverage"], dtype=np.float64)
        r_m = df_fov[df_fov["epic_id"] == ep]
        x_m = float(r_m.iloc[0]["x_malin"]) if not r_m.empty else 500.0
        pan = float(np.clip((x_m / malin_wcs["width"] - 0.5) * 1.6, -0.72, 0.72))

        notes = []
        for fm in freqs_w17:
            m_loc = np.abs(fg - fm) <= 0.015
            ip = int(np.flatnonzero(m_loc)[np.argmax(amp_arr[m_loc])])
            f_use = float(fg[ip])
            amp = float(amp_arr[ip])
            phi = float(phi_arr[ip])
            pinf = cosmic_pitch_info(fm)
            notes.append({
                "freq_cpd": round(f_use, 4),
                "amp_ppm": round(amp, 2),
                "phase_rad": round(phi, 4),
                "leverage": round(float(eta_arr[ip]), 3),
                "freq_hz": pinf["f_aud_hz"],
                "midi": pinf["midi_aud"],
                "note_symbol": pinf["audio_note"],
                "pitch_class": pinf["pitch_class"],
                "octaves_below_c4": pinf["octaves_below_c4"],
                "cosmic_desc": pinf["cosmic_desc"],
                "step_c4": pinf["step_c4"],
                "is_sharp": pinf["is_sharp"],
            })

        bar_num = (beat_acc // 4) + 1
        beat_in_bar = (beat_acc % 4) + 1
        chords.append({
            "order": idx + 1,
            "name": sname,
            "is_tutti": False,
            "epic_id": ep,
            "v_mag": vmag,
            "sp_type": spt,
            "bar": bar_num,
            "beat_start": beat_in_bar,
            "beats": beats,
            "note_value": nval,
            "pan": round(pan, 3),
            "notes": notes,
        })
        beat_acc += beats
    return chords


def synthesize_six_sisters_progression(indiv_chords: list[dict]) -> tuple[Path, Path, dict]:
    """
    Render studio 48 kHz stereo progression across ONLY the 6 pulsating SPB Sisters:
      - Bars 1–3 (`t = 0..12 s`): 6 two-beat minim chords (`Pleione -> Taygeta -> Merope -> Electra -> Atlas -> Alcyone`)
      - Bar 4    (`t = 12..18.4 s`): `7. All Six Pulsating Sisters` final sustained Tutti semibreve chord (+ fermata)!
    """
    total_dur_s = 18.6
    n_tot = int(round(total_dur_s * SR_STUDIO))
    left_bus = np.zeros(n_tot, dtype=np.float64)
    right_bus = np.zeros(n_tot, dtype=np.float64)
    t_arr = np.arange(n_tot, dtype=np.float64) / SR_STUDIO

    beat_cursor = 0.0
    for ch in indiv_chords:
        t_on = beat_cursor * BEAT_SEC
        beats = float(ch["beats"])
        hold_s = beats * BEAT_SEC
        rel_s = 0.24
        i0 = int(round(t_on * SR_STUDIO))
        i1 = min(n_tot, int(round((t_on + hold_s + rel_s) * SR_STUDIO)))
        seg_t = t_arr[i0:i1] - t_on

        att_s = 0.065
        env = np.ones_like(seg_t)
        m_att = seg_t < att_s
        env[m_att] = 0.5 * (1.0 - np.cos(np.pi * seg_t[m_att] / att_s))
        m_rel = seg_t > hold_s
        env[m_rel] = 0.5 * (1.0 + np.cos(np.pi * np.clip((seg_t[m_rel] - hold_s) / rel_s, 0.0, 1.0)))
        env *= np.exp(-0.10 * seg_t / max(hold_s, 1.0))

        notes = ch["notes"]
        max_a = max(float(n["amp_ppm"]) for n in notes)
        sig = np.zeros_like(seg_t)
        for n in notes:
            fh = float(n["freq_hz"])
            phi = float(n.get("phase_rad", 0.0))
            w = (float(n["amp_ppm"]) / max_a) ** 0.55
            if fh > 1200.0:
                w *= 0.62
            sig += w * np.cos(2.0 * np.pi * fh * seg_t + phi)

        rms = np.sqrt(np.mean(sig ** 2)) + 1e-9
        sig = (sig / rms) * 0.21 * env
        pan = float(np.clip(ch.get("pan", 0.0), -0.75, 0.75))
        theta_pan = 0.25 * np.pi * (pan + 1.0)
        left_bus[i0:i1] += sig * np.cos(theta_pan)
        right_bus[i0:i1] += sig * np.sin(theta_pan)
        beat_cursor += beats

    # Bar 4 (`t = 12.0 s`): Sustained Tutti Semibreve Chord of ALL SIX PULSATING SPB SISTERS!
    t_tutti_on = beat_cursor * BEAT_SEC  # 12.0 s
    tutti_hold_s = 4.6
    tutti_rel_s = 1.6
    j0 = int(round(t_tutti_on * SR_STUDIO))
    j1 = min(n_tot, int(round((t_tutti_on + tutti_hold_s + tutti_rel_s) * SR_STUDIO)))
    seg_tutti = t_arr[j0:j1] - t_tutti_on

    att_tutti = 0.24
    env_t = np.ones_like(seg_tutti)
    m_at = seg_tutti < att_tutti
    env_t[m_at] = 0.5 * (1.0 - np.cos(np.pi * seg_tutti[m_at] / att_tutti))
    m_rl = seg_tutti > tutti_hold_s
    env_t[m_rl] = 0.5 * (1.0 + np.cos(np.pi * np.clip((seg_tutti[m_rl] - tutti_hold_s) / tutti_rel_s, 0.0, 1.0)))
    env_t *= np.exp(-0.06 * seg_tutti / tutti_hold_s)

    tutti_L = np.zeros_like(seg_tutti)
    tutti_R = np.zeros_like(seg_tutti)
    tutti_notes_dedup = {}

    for ch in indiv_chords:
        notes = ch["notes"]
        max_a = max(float(n["amp_ppm"]) for n in notes)
        s_voice = np.zeros_like(seg_tutti)
        for n in notes:
            fh = float(n["freq_hz"])
            phi = float(n.get("phase_rad", 0.0))
            w = (float(n["amp_ppm"]) / max_a) ** 0.55
            if fh > 1200.0:
                w *= 0.48
            s_voice += w * np.cos(2.0 * np.pi * fh * seg_tutti + phi)
            midi_k = int(n["midi"])
            if midi_k not in tutti_notes_dedup or float(n["amp_ppm"]) > float(tutti_notes_dedup[midi_k]["amp_ppm"]):
                nc = dict(n)
                nc["sister"] = ch["name"]
                nc["pan"] = ch["pan"]
                tutti_notes_dedup[midi_k] = nc

        s_voice /= (np.sqrt(np.mean(s_voice ** 2)) + 1e-9)
        pan = float(np.clip(ch.get("pan", 0.0), -0.75, 0.75))
        theta_pan = 0.25 * np.pi * (pan + 1.0)
        tutti_L += s_voice * np.cos(theta_pan)
        tutti_R += s_voice * np.sin(theta_pan)

    rms_tutti = np.sqrt(0.5 * np.mean(tutti_L ** 2 + tutti_R ** 2)) + 1e-9
    gain_tutti = (0.265 / rms_tutti) * env_t
    left_bus[j0:j1] += tutti_L * gain_tutti
    right_bus[j0:j1] += tutti_R * gain_tutti

    stereo = np.vstack([left_bus, right_bus]).astype(np.float32)
    board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=35.0),
        LowpassFilter(cutoff_frequency_hz=16500.0),
        Reverb(room_size=0.62, damping=0.46, wet_level=0.22, dry_level=0.84, width=0.92),
        Limiter(threshold_db=-1.0, release_ms=80.0),
    ])
    mastered = board(stereo, SR_STUDIO)
    pk = float(np.max(np.abs(mastered)))
    if pk > 0:
        mastered = mastered * (0.89 / pk)

    wav_main = AUDIO_DIR / "seven_sisters_progression.wav"
    m4a_main = AUDIO_DIR / "seven_sisters_progression.m4a"
    with AudioFile(str(wav_main), "w", SR_STUDIO, num_channels=2) as af:
        af.write(mastered)

    subprocess.run(
        ["afconvert", "-f", "m4af", "-d", "aac", "-b", "256000", str(wav_main), str(m4a_main)],
        check=True,
    )
    shutil.copy2(wav_main, AUDIO_DIR / "seven_sisters_4_4_chord_progression.wav")
    shutil.copy2(m4a_main, AUDIO_DIR / "seven_sisters_4_4_chord_progression.m4a")

    tutti_notes_sorted = [tutti_notes_dedup[k] for k in sorted(tutti_notes_dedup.keys())]
    tutti_entry = {
        "order": 7,
        "name": "Six Pulsating Sisters",
        "is_tutti": True,
        "epic_id": None,
        "v_mag": 1.72,
        "sp_type": "B6–B8 SPB",
        "bar": 4,
        "beat_start": 1,
        "beats": 6,
        "note_value": "semibreve",
        "pan": 0.0,
        "notes": tutti_notes_sorted,
    }
    return wav_main, m4a_main, tutti_entry


def engrave_4bar_6sister_grand_staff_and_maia_panel(
    chord_specs_7: list[dict],
    sippy_npz: np.lib.npyio.NpzFile,
    maia_fig9: dict,
) -> Path:
    """Engrave 4-bar 4/4 Grand Staff (6 SPB minims in Bars 1–3 + Bar 4 Tutti semibreve) + 6 `sippy` SPB spectra + Maia SONG Mn II panel + 2^N optimization."""
    fig = plt.figure(figsize=(17.6, 14.5), facecolor="#f8fafc")
    gs = fig.add_gridspec(3, 4, height_ratios=[1.26, 1.0, 1.0], hspace=0.40, wspace=0.26, left=0.048, right=0.982, top=0.925, bottom=0.055)

    ax_sc = fig.add_subplot(gs[0, :])
    ax_sc.set_facecolor("#fffdf9")
    for sp in ax_sc.spines.values():
        sp.set_color("#cbd5e1"); sp.set_linewidth(1.1)

    TREB_OFFSET, BASS_OFFSET = 3.5, -2.5
    y_treb = lambda s: TREB_OFFSET + 0.5 * s
    y_bass = lambda s: BASS_OFFSET + 0.5 * s

    x_left, x_right = 0.55, 18.65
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
        "Andante sostenuto (♩ = 60 BPM)  ·  6 Pulsating SPB Sisters Only (Maia muted: non-asteroseismic HgMn chemical spot)  ·  "
        + r"$f_{\mathrm{audio}} = 2^{25}\,f$",
        fontsize=10.0, fontweight="bold", fontfamily="DejaVu Sans", color="#0f172a",
    )

    bar_x = [1.95, 6.15, 10.35, 14.55, x_right]
    for bx in bar_x[1:-1]:
        ax_sc.plot([bx, bx], [y_bot_sys, y_top_sys], color="#1e293b", lw=1.25, zorder=5)
    ax_sc.plot([x_right - 0.15, x_right - 0.15], [y_bot_sys, y_top_sys], color="#0f172a", lw=1.2, zorder=6)
    ax_sc.plot([x_right, x_right], [y_bot_sys, y_top_sys], color="#0f172a", lw=3.4, zorder=6)
    for b_idx in range(4):
        ax_sc.text(bar_x[b_idx] + 0.08, y_top_sys + 0.55, f"Bar {b_idx + 1}", fontsize=8.2, color="#64748b", style="italic")

    chord_x_positions = [
        bar_x[0] + 1.08, bar_x[0] + 3.12,
        bar_x[1] + 1.08, bar_x[1] + 3.12,
        bar_x[2] + 1.08, bar_x[2] + 3.12,
        bar_x[3] + 2.05,
    ]

    for ch, cx in zip(chord_specs_7, chord_x_positions):
        is_semi = ch["note_value"] == "semibreve"
        is_tutti = bool(ch.get("is_tutti", False))
        sname = ch["name"]

        treb_notes, bass_notes = [], []
        seen_staff_steps = set()
        for n_it in ch["notes"]:
            st = int(n_it["step_c4"])
            if is_tutti and st > 12:
                continue
            key_st = ("T" if st >= 0 else "B", st)
            if is_tutti and key_st in seen_staff_steps:
                continue
            seen_staff_steps.add(key_st)
            if st >= 0:
                treb_notes.append((st, bool(n_it["is_sharp"]), n_it["note_symbol"]))
            else:
                bass_notes.append((st, bool(n_it["is_sharp"]), n_it["note_symbol"]))

        note_col = "#991b1b" if is_tutti else "#0f172a"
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
                    x_offsets[idx_n] = 0.27 if (stem_up or is_semi) else -0.27

            ys_drawn = []
            for (st_d, is_sh, _), x_off in zip(staff_notes, x_offsets):
                yn = y_fn(st_d)
                xn = cx + x_off
                ys_drawn.append(yn)
                draw_hollow_notehead(ax_sc, xn, yn, is_semibreve=is_semi, color=note_col)
                if st_d > line_steps[-1] + 1:
                    for ls in range(line_steps[-1] + 2, st_d + 1, 2):
                        ax_sc.plot([xn - 0.24, xn + 0.24], [y_fn(ls), y_fn(ls)], color="#334155", lw=1.05, zorder=9)
                elif st_d < line_steps[0] - 1:
                    for ls in range(line_steps[0] - 2, st_d - 1, -2):
                        ax_sc.plot([xn - 0.24, xn + 0.24], [y_fn(ls), y_fn(ls)], color="#334155", lw=1.05, zorder=9)
                if is_sh:
                    sh_x = (cx - 0.34) if x_off >= 0 else (xn - 0.30)
                    ax_sc.text(sh_x, yn - 0.03, "♯", fontfamily="DejaVu Sans", fontsize=11.8, fontweight="bold", color="#b91c1c", ha="center", va="center", zorder=14)

            if not is_semi:
                x_stem = (cx + 0.125) if stem_up else (cx - 0.125)
                y0_s = min(ys_drawn) if stem_up else (min(ys_drawn) - 2.85)
                y1_s = (max(ys_drawn) + 2.85) if stem_up else max(ys_drawn)
                ax_sc.plot([x_stem, x_stem], [y0_s, y1_s], color="#0f172a", lw=1.35, zorder=11)

        if is_tutti:
            th_f = np.linspace(0.12 * np.pi, 0.88 * np.pi, 60)
            ax_sc.plot(cx + 0.42 * np.cos(th_f), y_top_sys + 2.35 + 0.65 * np.sin(th_f), color="#991b1b", lw=1.6, zorder=14)
            ax_sc.plot([cx], [y_top_sys + 2.50], "o", color="#991b1b", ms=3.5, zorder=14)
            ax_sc.text(cx, y_top_sys + 5.15, "7. All 6 Pulsating Sisters (Tutti)", fontsize=8.8, fontweight="bold", color="#991b1b", ha="center")
            ax_sc.text(cx, y_bot_sys - 2.05, "[D♯3–G6 6-star SPB cluster]\nTutti · semibreve (fermata)", fontsize=7.6, fontweight="bold", color="#991b1b", ha="center", va="top")
        else:
            note_list_str = " · ".join(n["note_symbol"] for n in ch["notes"])
            ax_sc.text(cx, y_top_sys + 5.15, f"{ch['order']}. {sname} (V={ch['v_mag']:.2f})", fontsize=8.8, fontweight="bold", color="#0f172a", ha="center")
            ax_sc.text(cx, y_bot_sys - 1.95, f"[{note_list_str}]\n{ch['sp_type']} · {ch['note_value']}", fontsize=7.6, fontweight="bold", color="#1e3a8a", ha="center", va="top")

    ax_sc.set_xlim(0.0, 19.05)
    ax_sc.set_ylim(y_bot_sys - 4.8, y_top_sys + 8.3)
    ax_sc.set_xticks([]); ax_sc.set_yticks([])

    # Panels (a)–(f): 6 Pulsating SPB Sisters Amplitude Spectra
    f_c3, f_c6 = C3_HZ / ALPHA_UNIV_HZ_PER_CPD, C6_HZ / ALPHA_UNIV_HZ_PER_CPD
    for idx_p, ch in enumerate(chord_specs_7[:6]):
        r_ax, c_ax = 1 + (idx_p // 4), idx_p % 4
        ax_p = fig.add_subplot(gs[r_ax, c_ax])
        ax_p.set_facecolor("#ffffff")

        ep = ch["epic_id"]
        tic = SISTER_EPIC_TO_TIC[ep]
        sname = ch["name"]
        fg_loc = np.asarray(sippy_npz[f"t{tic}_freqs"], dtype=np.float64)
        amp_ppm = np.asarray(sippy_npz[f"t{tic}_amp_ppm"], dtype=np.float64)
        ymax_v = max(float(np.max(amp_ppm[fg_loc >= 0.20])) * 1.32, 60.0)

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

        ax_p.set_xlim(SHARED_F_MIN_CPD, SHARED_F_MAX_65)
        ax_p.set_xticks([0.1, 1.0, 10.0, 50.0])
        ax_p.set_xticklabels(["0.1", "1", "10", "50"])
        ax_p.set_ylim(0.0, ymax_v)
        ax_p.set_xlabel(r"Frequency $f$ [$/\,\mathrm{d}$]", fontsize=8.5)
        ax_p.set_ylabel("Amplitude [ppm]", fontsize=8.5)
        ax_p.set_title(f"({chr(97 + idx_p)}) {ch['order']}. {sname} (V={ch['v_mag']:.2f}) — SPB Minim", fontsize=9.4, fontweight="bold", loc="left")
        ax_p.grid(True, which="both", ls=":", alpha=0.32)

    # Panel (g): Maia (20 Tau) — Silent HgMn Exception (White, Pope et al. 2017 Fig. 9 SONG Mn II 475.6 nm EWs)
    ax_maia = fig.add_subplot(gs[2, 2])
    ax_maia.set_facecolor("#ffffff")
    t0_song = 2863.0  # JD 2457696.0 = 3 Nov 2016
    for dr in maia_fig9["mcmc_draws"]:
        ax_maia.plot([t - t0_song for t in dr["t"]], dr["ew_pm"], color="#5eead4", alpha=0.50, lw=0.75)
    bf = maia_fig9["best_fit_curve"]
    ax_maia.plot([t - t0_song for t in bf["bkjd_d"]], bf["ew_pm"], color="#0d9488", lw=2.3, label="MCMC sinusoid (P = 10.34 ± 0.08 d)")
    obs = maia_fig9["observations"]
    ot = [d["bkjd_d"] - t0_song for d in obs]
    oy = [d["ew_pm"] for d in obs]
    oe = [d["ew_err_pm"] for d in obs]
    ax_maia.errorbar(ot, oy, yerr=oe, fmt="none", ecolor="#0f172a", elinewidth=1.0, capsize=3, zorder=5)
    ax_maia.scatter(ot, oy, marker="*", s=105, facecolor="#0d9488", edgecolor="#0f172a", linewidth=0.65, zorder=6, label="SONG Mn II 475.6 nm (White+2017)")
    ax_maia.set_xlim(0.0, 14.0)
    ax_maia.set_ylim(1.0, 2.7)
    ax_maia.set_xlabel("Time [d from 3 Nov 2016] (SONG)", fontsize=8.5)
    ax_maia.set_ylabel("Mn II 475.6 nm EW [pm]", fontsize=8.5)
    ax_maia.set_title("(g) Maia (V=3.87) — Silent HgMn Spot", fontsize=9.4, fontweight="bold", color="#0f766e", loc="left")
    ax_maia.legend(loc="lower right", fontsize=7.0, framealpha=0.92)
    ax_maia.grid(True, ls=":", alpha=0.35)

    # Panel (h): 2^N Power Optimization across the 6 Pulsating SPB Sisters (from sippy spectra)
    ax_opt = fig.add_subplot(gs[2, 3])
    ax_opt.set_facecolor("#ffffff")
    ns_grid = np.arange(22, 28)
    fg_opt = np.linspace(0.20, 8.0, 15000)
    psd_by_s = {}
    for sname, ep, *_ in SIX_PULSATING_SISTERS:
        tic = SISTER_EPIC_TO_TIC[ep]
        fg_s = np.asarray(sippy_npz[f"t{tic}_freqs"], dtype=np.float64)
        amp_s = np.asarray(sippy_npz[f"t{tic}_amp_ppm"], dtype=np.float64)
        psd_by_s[sname] = np.interp(fg_opt, fg_s, amp_s ** 2)
    tot_denom = sum(np.sum(v) for v in psd_by_s.values())
    frac_tot, frac_mean = [], []
    for n_exp in ns_grid:
        al_n = (2 ** int(n_exp)) / 86400.0
        m_in = (fg_opt >= C3_HZ / al_n) & (fg_opt <= C6_HZ / al_n)
        frac_tot.append(100.0 * sum(np.sum(v[m_in]) for v in psd_by_s.values()) / tot_denom)
        frac_mean.append(100.0 * np.mean([np.sum(psd_by_s[sn][m_in]) / np.sum(psd_by_s[sn]) for sn, *_ in SIX_PULSATING_SISTERS]))

    ax_opt.plot(ns_grid, frac_tot, "o-", color="#1d4ed8", lw=2.0, ms=7, label="Total 6 SPB Sisters power in [C3, C6]")
    ax_opt.plot(ns_grid, frac_mean, "s--", color="#0d9488", lw=1.7, ms=6, label="Mean per-Sister SPB fraction in [C3, C6]")
    ax_opt.axvline(25, color="#dc2626", ls=":", lw=1.4)
    idx_25 = int(np.where(ns_grid == 25)[0][0])
    ax_opt.annotate(
        f"Optimal N = 25 (2²⁵·f)\n{frac_tot[idx_25]:.1f}% SPB power in [C3, C6]",
        xy=(25, frac_tot[idx_25]), xytext=(22.25, 86.0),
        fontsize=8.0, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fef2f2", ec="#dc2626", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0),
    )
    ax_opt.set_xticks(ns_grid)
    ax_opt.set_xticklabels([f"$2^{{{n}}}$" for n in ns_grid])
    ax_opt.set_ylim(0.0, 102.0)
    ax_opt.set_xlabel(r"Cosmic octave multiplier $2^N$ ($\times\,f$)", fontsize=8.5)
    ax_opt.set_ylabel("SPB power in [C3, C6] [%]", fontsize=8.5)
    ax_opt.set_title("(h) Power-of-Two Scale Optimization", fontsize=9.4, fontweight="bold", loc="left")
    ax_opt.legend(loc="lower left", fontsize=7.2, framealpha=0.92)
    ax_opt.grid(True, ls=":", alpha=0.35)

    fig.suptitle(
        "Seven Sisters Progression (6 Pulsating SPB Sisters → Tutti Chord; Maia Silent HgMn) & sippy Spectra ($f_{\\mathrm{audio}} = 2^{25}\\,f$)",
        fontsize=12.6, fontweight="bold", color="#0f172a", y=0.972,
    )
    out_score = FIG_DIR / "seven_sisters_4_4_score_and_periodograms.png"
    fig.savefig(out_score, dpi=185)
    plt.close(fig)
    shutil.copy2(out_score, ARTIFACT_DIR / out_score.name)
    return out_score


def build_six_sister_tutti_pseudo_star(stars: list[dict], sippy_npz: np.lib.npyio.NpzFile) -> dict:
    """Combined pseudo-star record across ONLY the 6 pulsating SPB Sisters (from `sippy` spectra) for the Bar 4 Tutti finale."""
    puls_names = {s[0] for s in SIX_PULSATING_SISTERS}
    sisters = [s for s in stars if s["name"] in puls_names]

    t_grid_10 = np.linspace(0.0, UNIFORM_LC_DAYS, 480)
    y_sum = np.zeros_like(t_grid_10)
    for s in sisters:
        y_sum += np.interp(t_grid_10, np.asarray(s["lc_t"], dtype=float), np.asarray(s["lc_y"], dtype=float)) / len(sisters)

    fg_u = np.linspace(SHARED_F_MIN_CPD, 24.4, 17500)
    a2_u = np.zeros_like(fg_u)
    for _, ep, *_ in SIX_PULSATING_SISTERS:
        tic = SISTER_EPIC_TO_TIC[ep]
        fg_s = np.asarray(sippy_npz[f"t{tic}_freqs"], dtype=np.float64)
        amp_s = np.asarray(sippy_npz[f"t{tic}_amp_ppm"], dtype=np.float64)
        amp_i = np.interp(fg_u, fg_s, amp_s)
        a2_u += (amp_i ** 2) / 6.0
    a_u = np.sqrt(a2_u)

    log_edges = np.geomspace(SHARED_F_MIN_CPD, 24.4, 421)
    edge_idx = np.searchsorted(fg_u, log_edges)
    f_out, a_out = [], []
    for b_i in range(420):
        i0, i1 = int(edge_idx[b_i]), int(edge_idx[b_i + 1])
        if i1 > i0:
            ipk = i0 + int(np.argmax(a_u[i0:i1]))
            f_out.append(round(float(fg_u[ipk]), 4))
            a_out.append(round(float(a_u[ipk]), 2))

    alcyone = next(s for s in sisters if s["name"] == "Alcyone")
    return {
        "tic_id": -6,
        "name": "Six Pulsating Sisters",
        "full_name": "Six Pulsating Sisters",
        "sp_type": "B6–B8",
        "var_class": "Combined SPB Chord",
        "is_silent": False,
        "is_maia_hgmn": False,
        "x_malin": alcyone["x_malin"],
        "y_malin": alcyone["y_malin"],
        "g_mag": 1.72,
        "dom_freq_cpd": 0.4360,
        "pitch_class": "D♯–G",
        "cosmic_desc": "D♯ · E · F · F♯ · G · B (24–26 oct < C4)",
        "lc_start_date": alcyone["lc_start_date"],
        "lc_t": [round(float(x), 4) for x in t_grid_10],
        "lc_y": [round(float(y), 1) for y in y_sum],
        "spec_f": f_out,
        "spec_a": a_out,
    }


def render_4panel_asteroseismic_and_maia_preview(selected_stars: list[dict], maia_fig9: dict) -> Path:
    """Render 4-panel preview featuring Maia's silent HgMn SONG Mn II placeholder alongside Merope, HD 23409, and V1210 Tau!"""
    malin_img = np.asarray(Image.open(PROJECT_DIR / "images" / "malin_uks018_srgb_conditioned.jpg"))
    H_m, W_m = malin_img.shape[:2]
    maia_s = next(s for s in selected_stars if s["name"] == "Maia")
    merope_s = next(s for s in selected_stars if s["name"] == "Merope")
    hd23409_s = next(s for s in selected_stars if "23409" in s["full_name"])
    v1210_s = next(s for s in selected_stars if "V1210" in s["full_name"])

    fig, axes_grid = plt.subplots(2, 2, figsize=(18.0, 14.8))
    fig.subplots_adjust(wspace=0.04, hspace=0.10, top=0.935, bottom=0.03)
    fig.patch.set_facecolor("#070b14")

    f_c3, f_c6 = C3_HZ / ALPHA_UNIV_HZ_PER_CPD, C6_HZ / ALPHA_UNIV_HZ_PER_CPD
    panels = [
        (axes_grid[0, 0], maia_s,    "(a) Maia (20 Tau · Silent HgMn Exception) — K2 Light Curve + White+2017 Mn II 475.6 nm Placeholder"),
        (axes_grid[0, 1], merope_s,  f"(b) Merope (23 Tau · Be / SPB) · f = {merope_s['dom_freq_cpd']:.3f} / d → {merope_s['cosmic_desc']}"),
        (axes_grid[1, 0], hd23409_s, f"(c) HD 23409 (δ Scuti · 120s TESS) · f = {hd23409_s['dom_freq_cpd']:.2f} / d → {hd23409_s['cosmic_desc']}"),
        (axes_grid[1, 1], v1210_s,   f"(d) V1210 Tau (γ Doradus) · f = {v1210_s['dom_freq_cpd']:.3f} / d → {v1210_s['cosmic_desc']}"),
    ]

    for ax, st_sel, panel_ttl in panels:
        ax.imshow(malin_img, origin="upper", extent=[0, W_m, H_m, 0])
        is_maia_sel = bool(st_sel.get("is_maia_hgmn"))
        for s in reversed(selected_stars):
            x, y = s["x_malin"], s["y_malin"]
            is_sh = s["is_showcase"] or s.get("is_maia_hgmn", False)
            s_area = 135.0 if is_sh else max(28.0, (15.2 - 0.80 * s["g_mag"]) ** 2)
            lw = 1.85 if is_sh else 1.30
            ring_col = "#2dd4bf" if s.get("is_maia_hgmn") else "#60A5FA"
            ax.scatter([x], [y], s=s_area * 1.15, facecolors="none", edgecolors="#04070f", linewidths=lw + 1.1, alpha=0.72, zorder=7)
            ax.scatter([x], [y], s=s_area, facecolors="none", edgecolors=ring_col, linewidths=lw, alpha=0.96 if is_sh else 0.90, zorder=8)
            if s["tic_id"] == st_sel["tic_id"]:
                ax.scatter([x], [y], s=s_area * 2.15, facecolors="none", edgecolors="#fbbf24", linewidths=2.3, zorder=15)

        bx, bw = 0.018, 0.352
        bh = 0.375 if is_maia_sel else 0.298
        by = 0.980 - bh
        sx_f = st_sel["x_malin"] / W_m
        sy_f = 1.0 - (st_sel["y_malin"] / H_m)
        anchor_x = bx + bw
        anchor_y = np.clip(sy_f, by + 0.12 * bh, by + 0.88 * bh) if (by <= sy_f <= by + bh) else (by if sy_f < by else by + bh)
        if sy_f < by and sx_f < bx + bw:
            anchor_x = np.clip(sx_f, bx + 0.15 * bw, bx + 0.85 * bw)
        edge_col = "#2dd4bf" if is_maia_sel else "#60A5FA"
        ax.plot([anchor_x, sx_f], [anchor_y, sy_f], transform=ax.transAxes, color=edge_col, lw=1.35, ls="--", alpha=0.90, zorder=18)

        card_bg = patches.FancyBboxPatch(
            (bx, by), bw, bh, boxstyle="round,pad=0.005,rounding_size=0.014",
            transform=ax.transAxes, facecolor="#090f1d", edgecolor=edge_col, linewidth=1.6, alpha=0.94, zorder=20,
        )
        ax.add_patch(card_bg)
        spt_clean = st_sel["sp_type"].replace(" (phot)", "")
        ax.text(
            bx + 0.030 * bw, by + bh - 0.028,
            f"{st_sel['full_name']} · {spt_clean} · {st_sel['var_class']}",
            transform=ax.transAxes, color="#ffffff", fontsize=6.4, fontweight="bold", zorder=22,
        )
        if is_maia_sel:
            sub_txt = "Silent (no audio) · P_rot = 10.29 d chemical spot"
            sub_col = "#5eead4"
        else:
            f_lbl = f"{st_sel['dom_freq_cpd']:.2f}" if st_sel["dom_freq_cpd"] >= 10 else f"{st_sel['dom_freq_cpd']:.3f}"
            sub_txt = f"f = {f_lbl} / d → {st_sel['cosmic_desc']}"
            sub_col = "#93c5fd"
        ax.text(bx + 0.030 * bw, by + bh - 0.052, sub_txt, transform=ax.transAxes, color=sub_col, fontsize=5.5, fontweight="bold", zorder=22)

        pad_l, pad_r = 0.128 * bw, 0.038 * bw
        ix, iw = bx + pad_l, bw - pad_l - pad_r
        ih = 0.069
        y_lc_bot = (by + bh - 0.148)
        y_sp_bot = (by + bh - 0.256)
        ax_lc = ax.inset_axes([ix, y_lc_bot, iw, ih], zorder=23)
        ax_sp = ax.inset_axes([ix, y_sp_bot, iw, ih], zorder=23)
        for iax in (ax_lc, ax_sp):
            iax.set_facecolor("#050912")
            for spn in iax.spines.values():
                spn.set_color("#334155"); spn.set_linewidth(0.7)
            iax.tick_params(colors="#cbd5e1", labelsize=5.3, length=2.0, pad=1.2)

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
        ax_lc.set_title(f"ΔF/F [ppm] vs Time [d from {st_sel['lc_start_date']}]", color="#e2e8f0", fontsize=5.2, fontweight="bold", pad=1.8, loc="left")

        if is_maia_sel:
            t0_s = 2863.0
            for dr in maia_fig9["mcmc_draws"]:
                ax_sp.plot([t - t0_s for t in dr["t"]], dr["ew_pm"], color="#5eead4", alpha=0.22, lw=0.55)
            bf = maia_fig9["best_fit_curve"]
            ax_sp.plot([t - t0_s for t in bf["bkjd_d"]], bf["ew_pm"], color="#14b8a6", lw=1.35)
            obs = maia_fig9["observations"]
            ot = [d["bkjd_d"] - t0_s for d in obs]
            oy = [d["ew_pm"] for d in obs]
            oe = [d["ew_err_pm"] for d in obs]
            ax_sp.errorbar(ot, oy, yerr=oe, fmt="none", ecolor="#e2e8f0", elinewidth=0.65, capsize=1.6, zorder=5)
            ax_sp.scatter(ot, oy, marker="*", s=32, facecolor="#2dd4bf", edgecolor="#042f2e", linewidth=0.4, zorder=6)
            ax_sp.set_xlim(0.0, 14.0)
            ax_sp.set_ylim(1.05, 2.65)
            ax_sp.set_xticks([2, 4, 6, 8, 10, 12, 14])
            ax_sp.set_xticklabels(["2", "4", "6", "8", "10", "12", "14"])
            ax_sp.set_yticks([1.5, 2.0, 2.5])
            ax_sp.set_yticklabels(["1.5", "2.0", "2.5"])
            ax_sp.set_title("Mn II 475.6 nm EW [pm] vs Time [d from 3 Nov 2016]", color="#5eead4", fontsize=5.1, fontweight="bold", pad=1.8, loc="left")

            # Placeholder box for Tim White's HgMn text!
            note_box = patches.FancyBboxPatch(
                (bx + 0.030 * bw, by + 0.016), 0.940 * bw, 0.068,
                boxstyle="round,pad=0.004,rounding_size=0.008",
                transform=ax.transAxes, facecolor="#042f2e", edgecolor="#14b8a6", linewidth=0.85, alpha=0.82, zorder=23,
            )
            ax.add_patch(note_box)
            ax.text(
                bx + 0.052 * bw, by + 0.070,
                "HgMn Chemical Spot (White et al. 2017 · SONG Spectroscopy)",
                transform=ax.transAxes, color="#5eead4", fontsize=5.1, fontweight="bold", zorder=24,
            )
            ax.text(
                bx + 0.052 * bw, by + 0.028,
                "[Placeholder for Dr Tim White's accompanying explanation\n of chemical spot modulation in HgMn stars — no sound served.]",
                transform=ax.transAxes, color="#ccfbf1", fontsize=4.8, style="italic", zorder=24,
            )
        else:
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
            ax_sp.set_xlim(SHARED_F_MIN_CPD, SHARED_F_MAX_65)
            ax_sp.set_xticks([0.1, 1.0, 10.0, 50.0])
            ax_sp.set_xticklabels(["0.1", "1", "10", "50"])
            ax_sp.tick_params(axis="x", which="minor", bottom=False)
            ax_sp.set_ylim(0, ymax_in)
            ax_sp.set_yticks([0.0, a_tk])
            ax_sp.set_yticklabels(["0", fmt_ppm_tick(a_tk)])
            ax_sp.set_title("Amplitude [ppm] vs Frequency f [/ d]", color="#e2e8f0", fontsize=5.2, fontweight="bold", pad=1.8, loc="left")

        ax.text(
            0.02, 0.022,
            "East ← · North ↑ · 34 Verified UKS 18 Asteroseismic Pulsators + Silent HgMn Maia (35 Circled Targets; All Spot Rotators & EBs Stripped)",
            transform=ax.transAxes, color="#e2e8f0", fontsize=6.6,
            bbox=dict(boxstyle="round,pad=0.22", fc="#090d16", ec="#334155", alpha=0.88), zorder=25,
        )
        ax.set_xlim(0, W_m); ax.set_ylim(H_m, 0); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(panel_ttl, color="white", fontsize=9.3, fontweight="bold", pad=7)

    fig.suptitle(
        "Asteroseismic-Only Pleiades Touchscreen (34 Verified Pulsators + Silent Maia with White et al. 2017 Mn II 475.6 nm Data)",
        color="white", fontsize=12.2, fontweight="bold", y=0.972,
    )
    out_prev = FIG_DIR / "uks018_100star_clean_kiosk_preview.png"
    fig.savefig(out_prev, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_prev, ARTIFACT_DIR / out_prev.name)
    return out_prev


def main() -> None:
    t0 = time.perf_counter()
    if MAIA_FIG9_SRC_JSON.exists():
        shutil.copy2(MAIA_FIG9_SRC_JSON, MAIA_FIG9_DATA_JSON)
    assert MAIA_FIG9_DATA_JSON.exists(), f"Missing White+2017 Fig 9 JSON at {MAIA_FIG9_DATA_JSON}"
    maia_fig9 = json.loads(MAIA_FIG9_DATA_JSON.read_text())

    master = pd.read_csv(MASTER_CSV)
    star_sum = pd.read_csv(STAR_SUMMARY_CSV)
    manifest = pd.read_csv(MANIFEST_CSV)
    malin_wcs = json.loads(MALIN_WCS_JSON.read_text())["malin_uks018_north_up_east_left"]
    sonify_data = json.loads(SONIFY_INDEX_JSON.read_text())

    # 1. Strip rotational-modulation showcase audio directories (`maia` and `active_k_dwarf`) completely!
    for rot_slug in ("maia", "active_k_dwarf", "hd_23642"):
        shutil.rmtree(AUDIO_DIR / rot_slug, ignore_errors=True)
    sonify_data["showcase_stars"] = [
        r for r in sonify_data["showcase_stars"]
        if r["slug"] not in ("maia", "active_k_dwarf", "hd_23642")
        and int(r["tic_id"]) in VERIFIED_UKS18_TARGETS
        and int(r["tic_id"]) != 385589511
    ]
    print(f"[1/4] Stripped rotational audio directories; kept {len(sonify_data['showcase_stars'])} verified asteroseismic showcase studio renders: {[r['name'] for r in sonify_data['showcase_stars']]}")

    cols_m = [c for c in master.columns if c not in star_sum.columns or c == "gaia_dr3_source_id"]
    df = star_sum.merge(master[cols_m], on="gaia_dr3_source_id", how="left")
    xm, ym = js_tan_project(df["ra_deg"].values, df["dec_deg"].values, malin_wcs)
    df["x_malin"], df["y_malin"] = xm, ym
    fov = df[df["tic_id"].isin(VERIFIED_UKS18_TARGETS.keys())].sort_values("g_mag").reset_index(drop=True)
    assert len(fov) == 35, f"Expected all 35 verified UKS 18 targets, got {len(fov)}"

    # 2. Synthesize 6-Sister SPB Progression Audio + 4-Bar Grand Staff Score from `sippy`
    assert SIPPY_NPZ.exists() and SIPPY_JSON.exists(), "Run scripts/run_sippy_periodograms.py first!"
    sippy_summary = json.loads(SIPPY_JSON.read_text())
    with np.load(SIPPY_NPZ) as sippy_npz:
        indiv_6 = build_six_sisters_progression_chords(sippy_npz, malin_wcs, fov)
        _, m4a_prog, tutti_entry = synthesize_six_sisters_progression(indiv_6)
        prog_7 = indiv_6 + [tutti_entry]
        score_path = engrave_4bar_6sister_grand_staff_and_maia_panel(prog_7, sippy_npz, maia_fig9)
        print(f"[2/4] Rendered 6-Sister SPB progression `{m4a_prog.name}` ({m4a_prog.stat().st_size/1024:.1f} KiB) & engraved `{score_path.name}` from sippy.")

        # 3. Build all 35 UKS 18 Star Records (34 verified pulsators + silent Maia with White+2017 Fig 9 data)
        showcase_by_tic = {int(r["tic_id"]): r for r in sonify_data["showcase_stars"]}
        selected_stars = []
        for _, row in fov.iterrows():
            tic_i = int(row["tic_id"])
            var_class, _force_tess = VERIFIED_UKS18_TARGETS[tic_i]
            is_maia = (tic_i == 385589511)
            is_show = tic_i in showcase_by_tic
            srec = showcase_by_tic.get(tic_i)
            ep_i = int(row["epic_id"]) if (pd.notna(row["epic_id"]) and row["n_k2_files"] > 0) else None

            raw_spt = str(row["sp_type"]).strip() if pd.notna(row["sp_type"]) and str(row["sp_type"]).strip() else ""
            if is_show and srec and srec.get("sp_type"):
                raw_spt = srec["sp_type"]
            sp_type = raw_spt if raw_spt else estimate_photometric_spt(
                float(row["bp_rp"]) if pd.notna(row["bp_rp"]) else None,
                float(row["g_mag"]) if pd.notna(row["g_mag"]) else None,
            )

            disp_name = clean_star_display_name(row["main_id"], srec["name"] if (is_show and srec) else row["common_name"], row["hd_id"], ep_i, tic_i)
            if is_show and srec:
                if srec["name"] == "V650 Tau":
                    disp_name = "V650 Tau (HD 23643)"
                elif srec["name"] == "V624 Tau":
                    disp_name = "V624 Tau (HD 23156)"
                elif srec["name"] == "V1210 Tau":
                    disp_name = "V1210 Tau (HD 23585)"
                short_name = srec["name"]
            elif tic_i == 125754823:
                disp_name = "V1228 Tau (HD 23628)"
                short_name = "V1228 Tau"
            elif tic_i == 385509271:
                disp_name = "Celaeno (16 Tau)"
                short_name = "Celaeno"
            elif tic_i == 385589396:
                disp_name = "Sterope I (21 Tau)"
                short_name = "Sterope I"
            else:
                short_name = disp_name.split("(")[0].strip()

            smeta = sippy_summary["stars"][short_name]
            use_tess = (smeta["mission"] == "TESS")
            tl = sippy_npz[f"t{tic_i}_t_clean"]
            yl_cal = sippy_npz[f"t{tic_i}_y_clean_ppm"]
            fg_s = sippy_npz[f"t{tic_i}_freqs"]
            amp_s = sippy_npz[f"t{tic_i}_amp_ppm"]
            eta_s = sippy_npz[f"t{tic_i}_leverage"]
            phi_s = sippy_npz[f"t{tic_i}_phase_audio"]

            lc_t, lc_y, lc_start_date, spec_f, spec_a, modes_auto = extract_lc_and_amp_spectrum_from_sippy(
                tl, yl_cal, fg_s, amp_s, eta_s, phi_s,
                is_tess=use_tess, var_class=var_class,
                is_maia=is_maia, is_merope=(short_name == "Merope"),
                is_showcase=(is_show or is_maia),
            )

            if is_maia:
                modes_compact = []
                dom_cpd = 0.0972
                dom_eta = float(sippy_summary["white2017_validation"]["Maia"][0]["eta"])
                p_inf = {
                    "f_aud_hz": 0.0, "pitch_class": "Silent", "octaves_below_c4": 0,
                    "cosmic_desc": "Silent · HgMn chemical spot (White et al. 2017)",
                    "audio_note": "Silent", "audio_note_cents": "Silent",
                }
            else:
                modes_compact = modes_auto
                dom_cpd = float(modes_compact[0]["freq_cpd"]) if modes_compact else float(smeta["dom_freq_cpd"])
                dom_eta = float(modes_compact[0]["leverage"]) if modes_compact else float(smeta["dom_leverage"])
                p_inf = cosmic_pitch_info(dom_cpd)
                if is_show and srec:
                    srec["dom_freq_cpd"] = round(dom_cpd, 5)
                    srec["top_modes"] = modes_compact
                    srec["dom_audio_hz"] = p_inf["f_aud_hz"]
                    srec["pitch_class"] = p_inf["pitch_class"]
                    srec["octaves_below_c4"] = p_inf["octaves_below_c4"]
                    srec["cosmic_desc"] = p_inf["cosmic_desc"]
                    srec["musical_note"] = p_inf["audio_note_cents"]
                    srec["periodogram_method"] = "sippy"
                    srec["basis_source"] = smeta["basis_source"]

            rec = {
                "tic_id": tic_i,
                "epic_id": ep_i,
                "name": short_name,
                "full_name": disp_name,
                "sp_type": sp_type,
                "var_class": var_class,
                "is_silent": bool(is_maia),
                "is_maia_hgmn": bool(is_maia),
                "periodogram_method": "sippy",
                "basis_source": smeta["basis_source"],
                "dom_leverage": round(dom_eta, 3),
                "ra_deg": round(float(row["ra_deg"]), 5),
                "dec_deg": round(float(row["dec_deg"]), 5),
                "x_malin": round(float(row["x_malin"]), 2),
                "y_malin": round(float(row["y_malin"]), 2),
                "in_malin": True,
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
                "is_showcase": bool(is_show),
                "showcase_slug": srec["slug"] if (is_show and srec and not is_maia) else None,
                "modes": modes_compact,
                "lc_start_date": lc_start_date,
                "lc_t": lc_t,
                "lc_y": lc_y,
                "spec_f": [] if is_maia else spec_f,
                "spec_a": [] if is_maia else spec_a,
            }
            if is_maia:
                rec["hgmn_fig9"] = {
                    "start_date": "3 Nov 2016",
                    "t0_bkjd": 2863.0,
                    "period_d": 10.34,
                    "period_err_d": 0.08,
                    "obs_t": [round(d["bkjd_d"] - 2863.0, 3) for d in maia_fig9["observations"]],
                    "obs_ew_pm": [round(d["ew_pm"], 4) for d in maia_fig9["observations"]],
                    "obs_err_pm": [round(d["ew_err_pm"], 4) for d in maia_fig9["observations"]],
                    "fit_t": [round(t - 2863.0, 3) for t in maia_fig9["best_fit_curve"]["bkjd_d"]],
                    "fit_ew_pm": [round(v, 4) for v in maia_fig9["best_fit_curve"]["ew_pm"]],
                    "mcmc_draws": [
                        {"t": [round(t - 2863.0, 2) for t in dr["t"]], "ew_pm": [round(v, 3) for v in dr["ew_pm"]]}
                        for dr in maia_fig9["mcmc_draws"]
                    ],
                    "placeholder_title": "HgMn Chemical Spot Modulation (White et al. 2017 · SONG)",
                    "placeholder_text": "[Placeholder — accompanying explanatory paragraph on the HgMn star phenomenon to be contributed by Dr Tim White.]",
                }
            selected_stars.append(rec)

        selected_stars.sort(key=lambda s: s["g_mag"])
        assert len(selected_stars) == 35
        assert sum(1 for s in selected_stars if not s["is_silent"]) == 34
        assert sum(1 for s in selected_stars if s["is_silent"]) == 1

        tutti_star = build_six_sister_tutti_pseudo_star(selected_stars, sippy_npz)

    # Re-render ALL 9 asteroseismic showcase studio 48 kHz .m4a clips from updated `sippy` modes!
    for sr in sonify_data["showcase_stars"]:
        st_m = next(s for s in selected_stars if s["tic_id"] == int(sr["tic_id"]))
        pan_s = float(np.clip((st_m["x_malin"] / malin_wcs["width"] - 0.5) * 1.6, -0.75, 0.75))
        dur_c = 6.0
        n_c = int(round(dur_c * SR_STUDIO))
        tc_a = np.arange(n_c, dtype=np.float64) / SR_STUDIO
        sig = np.zeros(n_c, dtype=np.float64)
        mds = st_m["modes"][:8]
        max_a = max(float(m["amp_ppm"]) for m in mds)
        for m in mds:
            fh = float(m["freq_cpd"]) * ALPHA_UNIV_HZ_PER_CPD
            if 28.0 <= fh <= 18500.0:
                w = (float(m["amp_ppm"]) / max_a) ** 0.60
                if fh > 1200.0:
                    w *= 0.62
                sig += w * np.cos(2.0 * np.pi * fh * tc_a + float(m.get("phase_rad", 0.0)))
        sig /= (np.sqrt(np.mean(sig ** 2)) + 1e-9)
        env = np.ones(n_c)
        fn = int(0.08 * SR_STUDIO)
        env[:fn] = 0.5 * (1.0 - np.cos(np.pi * np.arange(fn) / fn))
        env[-fn:] = 0.5 * (1.0 - np.cos(np.pi * np.arange(fn)[::-1] / fn))
        sig = sig * 0.24 * env
        th_p = 0.25 * np.pi * (pan_s + 1.0)
        st_wav = np.vstack([sig * np.cos(th_p), sig * np.sin(th_p)]).astype(np.float32)
        bd = Pedalboard([Reverb(room_size=0.48, damping=0.52, wet_level=0.16, dry_level=0.88), Limiter(threshold_db=-1.0)])
        mast = bd(st_wav, SR_STUDIO)
        pk = float(np.max(np.abs(mast)))
        if pk > 0:
            mast *= (0.88 / pk)
        wav_p = Path(sr["renders"]["faithful_modal_perceptual"]["wav"])
        m4a_p = Path(sr["renders"]["faithful_modal_perceptual"]["m4a"])
        wav_p.parent.mkdir(parents=True, exist_ok=True)
        with AudioFile(str(wav_p), "w", SR_STUDIO, num_channels=2) as af:
            af.write(mast)
        subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", "-b", "192000", str(wav_p), str(m4a_p)], check=True)
    print(f"[3/4] Re-rendered {len(sonify_data['showcase_stars'])} showcase studio 48 kHz .m4a clips from sippy modes.")

    sonify_data["periodogram_method"] = "sippy"
    sonify_data["progression_4_4"] = prog_7
    sonify_data["progression_audio_m4a"] = str(m4a_prog)
    sonify_data["tutti_display_star"] = tutti_star
    SONIFY_INDEX_JSON.write_text(json.dumps(sonify_data, indent=2))

    touch_bundle = {
        "periodogram_method": "sippy",
        "calibration": sonify_data["calibration"],
        "progression_4_4": prog_7,
        "tutti_display_star": tutti_star,
        "shared_freq_axis_cpd": [SHARED_F_MIN_CPD, SHARED_F_MAX_65],
        "malin_wcs": malin_wcs,
        "star_count_total": 35,
        "star_count_pulsators": 34,
        "star_count_silent_exceptions": 1,
        "stars": selected_stars,
    }
    TOUCH_JSON.write_text(json.dumps(touch_bundle, separators=(",", ":")))

    prev_path = render_4panel_asteroseismic_and_maia_preview(selected_stars, maia_fig9)
    print(f"[4/4] Saved 35-star sippy `touchscreen_stars.json` & preview `{prev_path.name}` in {time.perf_counter()-t0:.1f}s.")


if __name__ == "__main__":
    main()
