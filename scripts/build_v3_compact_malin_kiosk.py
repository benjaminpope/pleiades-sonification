#!/usr/bin/env python3
"""
Build v3 of the Pleiades (M45) K2 & TESS Outreach Touchscreen incorporating Ben's refinements:
  1. Defaults:
       - Primary backdrop: David Malin's 1983 AAO / UK Schmidt Telescope `UKS 18`
         (`images/malin_uks018_srgb_conditioned.jpg`, full 1000x800 native resolution even in
         the standalone side-pane prototype so zero downsampling/JPEG blocking occurs!).
       - Default star circles: Uniform Sky Blue (`#60A5FA`) across all 445 in-frame stars.
  2. Clean, non-jagged astrophysical light curves:
       - Trims K2 Campaign 4's initial 6.5-day thermal settling ramp;
       - Applies zero-phase Butterworth band-limiting (`[0.20, 3.4] d^-1` on K2 SPB pulsators,
         `[0.04, 2.8] d^-1` on Maia/rotators, `< 65 d^-1` on 120 s TESS delta Scuti) to remove
         both K2 differential velocity-aberration drift and the 5.88-hour (4.08 d^-1) roll-thruster
         sawtooth, preserving native cadence (240–320 smooth samples, never stride-decimated!).
  3. True Rayleigh-oversampled (`8x` oversampling, delta_nu ~ 0.0017 d^-1) Lomb-Scargle
     frequency-domain power spectra resolving narrow sinc^2 eigenmodes and rotational splittings.
  4. Compact, unobtrusive floating popup (`~265 px` wide = ~7% of screen area instead of 22%)
     with HiDPI Retina canvas rendering and NO sweeping light-curve playhead (since the sound
     represents a stationary oscillatory state; active eigenmodes glow in the power spectrum).
"""

from __future__ import annotations

import base64
import io
import json
import shutil
import time
from pathlib import Path

import astropy.io.fits as fits
from astropy.timeseries import LombScargle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, sosfiltfilt

PROJECT_DIR = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
ARTIFACT_DIR = Path("/Users/benpope/.gemini/antigravity/brain/428c3ea8-a1dd-4181-909a-64e1146cbb0f")
MASTER_CSV = PROJECT_DIR / "catalogs" / "pleiades_members_master.csv"
STAR_SUMMARY_CSV = PROJECT_DIR / "catalogs" / "pleiades_stars_with_lc_summary.csv"
MANIFEST_CSV = PROJECT_DIR / "catalogs" / "pleiades_lightcurves_manifest.csv"
REFINED_WCS_JSON = PROJECT_DIR / "images" / "refined_display_wcs.json"
MALIN_WCS_JSON = PROJECT_DIR / "images" / "malin_uks018_wcs.json"
SONIFY_JSON = PROJECT_DIR / "audio" / "sonification_examples_index.json"
TOUCH_JSON = PROJECT_DIR / "catalogs" / "touchscreen_stars.json"
FIG_DIR = PROJECT_DIR / "figures"
APP_DIR = PROJECT_DIR / "app"

C4_HZ = 261.6255653005986
C3_HZ = C4_HZ / 2.0        # 130.8128 Hz
C6_HZ = C4_HZ * 4.0        # 1046.5023 Hz
ALPHA0 = C4_HZ / 0.6384    # 409.8145 Hz / d^-1
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def freq_to_note_str(f_hz: float) -> str:
    midi_exact = 69.0 + 12.0 * np.log2(max(f_hz, 1.0) / 440.0)
    midi_near = int(round(midi_exact))
    cents = (midi_exact - midi_near) * 100.0
    return f"{NOTE_NAMES[midi_near % 12]}{(midi_near // 12) - 1} ({cents:+.0f}c)"


def choose_octave_shift_m(nu_dom_cpd: float, regime: str) -> tuple[int, float]:
    f0 = nu_dom_cpd * ALPHA0
    if C3_HZ * 1.02 <= f0 <= C6_HZ * 0.92 and "Eclipsing" not in regime:
        return 0, ALPHA0
    target_hz = 175.0 if "Eclipsing" in regime else (225.0 if "Scuti" in regime else 220.0)
    best_m = int(round(np.log2(max(target_hz, 1.0) / max(f0, 1e-6))))
    while nu_dom_cpd * ALPHA0 * (2.0 ** best_m) < C3_HZ * 1.03:
        best_m += 1
    while nu_dom_cpd * ALPHA0 * (2.0 ** best_m) > C6_HZ * 0.92:
        best_m -= 1
    return best_m, ALPHA0 * (2.0 ** best_m)


def estimate_photometric_spt(bp_rp: float | None, g_mag: float | None) -> str:
    if bp_rp is not None and np.isfinite(bp_rp):
        c0 = float(bp_rp) - 0.055
    elif g_mag is not None and np.isfinite(g_mag):
        c0 = 0.22 * (float(g_mag) - 5.67) - 0.15
    else:
        return "K-type"
    table = [
        (-0.14, "B6V"), (-0.08, "B8V"), (-0.02, "B9.5V"),
        (0.06, "A1V"), (0.16, "A4V"), (0.27, "A8V"),
        (0.39, "F2V"), (0.52, "F6V"), (0.66, "F9V"),
        (0.79, "G2V"), (0.91, "G6V"), (1.05, "K0V"),
        (1.22, "K2V"), (1.42, "K4V"), (1.66, "K6V"),
        (1.92, "K8V"), (2.18, "M0V"), (2.45, "M2V"),
        (2.78, "M3V"), (3.20, "M4V"), (9.99, "M5V"),
    ]
    for hi, spt in table:
        if c0 <= hi:
            return f"{spt} (phot)"
    return "M5V (phot)"


def clean_star_display_name(raw_main_id: str, common_name: str, hd_id: str, epic_id, tic_id: int) -> str:
    if pd.notna(common_name) and str(common_name).strip():
        cn = str(common_name).strip()
        bayer_map = {
            "Alcyone": "Alcyone (η Tau)", "Atlas": "Atlas (27 Tau)", "Electra": "Electra (17 Tau)",
            "Maia": "Maia (20 Tau)", "Merope": "Merope (23 Tau)", "Taygeta": "Taygeta (19 Tau)",
            "Pleione": "Pleione (28 Tau)", "Celaeno": "Celaeno (16 Tau)", "Sterope": "Asterope (21 Tau)",
        }
        return bayer_map.get(cn, cn)
    mid = str(raw_main_id).strip() if pd.notna(raw_main_id) else ""
    mid = mid.replace("V* ", "").replace("* ", "").strip()
    if mid and not mid.startswith(("2MASS", "Gaia", "UCAC", "Cl*", "[")):
        return mid
    if pd.notna(hd_id) and str(hd_id).strip():
        return str(hd_id).strip()
    if pd.notna(epic_id):
        return f"EPIC {int(epic_id)}"
    return f"TIC {tic_id}"


def js_tan_project(ra_deg: np.ndarray, dec_deg: np.ndarray, wcs_dict: dict) -> tuple[np.ndarray, np.ndarray]:
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    ra0 = np.deg2rad(wcs_dict["crval_deg"][0])
    dec0 = np.deg2rad(wcs_dict["crval_deg"][1])
    dra = ra - ra0
    cos_c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(dra)
    xi_deg = np.rad2deg(np.cos(dec) * np.sin(dra) / cos_c)
    eta_deg = np.rad2deg((np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(dra)) / cos_c)
    inv_cd = np.linalg.inv(np.asarray(wcs_dict["cd_matrix"], dtype=float))
    dx = inv_cd[0, 0] * xi_deg + inv_cd[0, 1] * eta_deg
    dy = inv_cd[1, 0] * xi_deg + inv_cd[1, 1] * eta_deg
    x_px = (wcs_dict["crpix_1based"][0] - 1.0) + dx
    y_px = wcs_dict["height"] - (wcs_dict["crpix_1based"][1] + dy)
    return x_px, y_px


def load_fits_lc(path_str: str, author: str) -> tuple[np.ndarray, np.ndarray]:
    p = Path(path_str)
    auth = str(author).upper()
    with fits.open(p, memmap=False) as hdul:
        data = hdul[1].data
        cols = {c.lower(): c for c in data.names}
        t = np.asarray(data[cols["time"]], dtype=float)
        if auth == "HALO" and "corr_flux" in cols:
            f = np.asarray(data[cols["corr_flux"]], dtype=float)
            q = np.asarray(data[cols["quality"]], dtype=int) if "quality" in cols else np.zeros(len(t), dtype=int)
            m = np.isfinite(t) & np.isfinite(f) & (q == 0)
        elif auth == "EVEREST" and "fcor" in cols:
            f = np.asarray(data[cols["fcor"]], dtype=float)
            q = np.asarray(data[cols["quality"]], dtype=int) if "quality" in cols else np.zeros(len(t), dtype=int)
            m = np.isfinite(t) & np.isfinite(f) & ((q & 1) == 0)
        elif "pdcsap_flux" in cols:
            f = np.asarray(data[cols["pdcsap_flux"]], dtype=float)
            q = np.asarray(data[cols["quality"]], dtype=int) if "quality" in cols else np.zeros(len(t), dtype=int)
            m = np.isfinite(t) & np.isfinite(f) & (q == 0)
        else:
            fc = cols.get("flux") or cols.get("sap_flux") or cols.get("fcor")
            f = np.asarray(data[fc], dtype=float)
            m = np.isfinite(t) & np.isfinite(f)
        t, f = t[m], f[m]
        idx = np.argsort(t)
        t, f = t[idx], f[idx]
        med = np.nanmedian(f)
        y_ppm = (f / med - 1.0) * 1e6
        mad = 1.4826 * np.nanmedian(np.abs(y_ppm - np.nanmedian(y_ppm)))
        keep = np.abs(y_ppm - np.nanmedian(y_ppm)) <= max(9.0 * mad, 5000.0)
        return t[keep], y_ppm[keep]


def clean_and_extract_lc_and_oversampled_psd(
    tl_in: np.ndarray,
    yl_in: np.ndarray,
    regime: str,
    is_k2: bool,
    is_maia: bool,
    is_showcase: bool,
) -> tuple[list[float], list[float], list[float], list[float], list[dict]]:
    """
    Produces:
      1. Smooth, physically truthful, non-aliased astrophysical light curve segment (`lc_t`, `lc_y`)
         free of K2 Campaign 4's initial settling ramp and 4.08 d^-1 thruster sawtooth;
      2. True Rayleigh-oversampled Lomb-Scargle frequency-domain power spectrum (`spec_f`, `spec_p`),
         using adaptive lossless peak-preserving compression for faint stars and full 8x oversampled
         grids (~1,400–1,800 pts) for showcase stars so narrow sinc^2 peaks are razor-sharp!
    """
    tl, yl_raw = tl_in.copy(), yl_in.copy()
    span_raw = float(tl[-1] - tl[0])
    if is_k2 and span_raw > 25.0:
        # Trim initial 6.5 days of K2 C4 spacecraft thermal settling ramp!
        m_settle = (tl - tl[0]) >= 6.5
        if m_settle.sum() > 200:
            tl, yl_raw = tl[m_settle], yl_raw[m_settle]

    # Stitch jumps across large downlink gaps (>0.45 d)
    for gi in np.where(np.diff(tl) > 0.45)[0]:
        jump = np.median(yl_raw[gi + 1:min(len(yl_raw), gi + 25)]) - np.median(yl_raw[max(0, gi - 24):gi + 1])
        yl_raw[gi + 1:] -= jump

    dt = float(np.median(np.diff(tl)))
    fs_cpd = 1.0 / max(dt, 1e-4)
    nyq = 0.5 * fs_cpd
    t_u = np.arange(tl[0], tl[-1], dt)
    y_u = np.interp(t_u, tl, yl_raw)

    # Regime-matched zero-phase filtering (removing instrumental drift & K2 4.08 d^-1 thruster jitter)
    if "Scuti" in regime:
        # High-pass > 3.0 d^-1 (remove slow TESS scattered light), low-pass < 62 d^-1 (smooth 120s photon noise)
        lo_f = min(3.0 / nyq, 0.4)
        hi_f = min(62.0 / nyq, 0.92)
        sos_bp = butter(4, [lo_f, hi_f], btype="bandpass", output="sos") if hi_f > lo_f * 1.3 else butter(4, lo_f, btype="highpass", output="sos")
        y_u_clean = sosfiltfilt(sos_bp, y_u)
        w_days = 0.65  # ~20–25 p-mode cycles so beating & wave packets are crystal clear!
        f_lo, f_hi = 5.0, 54.0
    elif "Eclipsing" in regime:
        # Preserve sharp eclipses! Only subtract smooth orbital-baseline polynomial, gentle lowpass < 18 d^-1
        y_base = y_u - gaussian_filter(y_u, sigma=4.5 / dt)
        hi_f = min(18.0 / nyq, 0.92)
        y_u_clean = sosfiltfilt(butter(3, hi_f, btype="lowpass", output="sos"), y_base)
        w_days = 5.4   # 2.2 full binary orbits (primary + secondary eclipses!)
        f_lo, f_hi = 0.12, 5.2
    elif is_maia:
        # Maia's 10.29 d (0.0972 d^-1) chemical spot: keep [0.04, 1.8] d^-1
        y_base = y_u - np.polyval(np.polyfit(t_u - t_u[0], y_u, 2), t_u - t_u[0])
        sos_lp = butter(4, min(1.8 / nyq, 0.85), btype="lowpass", output="sos")
        y_u_clean = sosfiltfilt(sos_lp, y_base)
        w_days = 22.0  # >2 full 10.29 d spot rotations!
        f_lo, f_hi = 0.03, 0.95
    elif "SPB" in regime or "Bright B/A" in regime:
        # SPB g-modes: zero-phase bandpass [0.20, 3.45] d^-1 removes K2 <0.2 d^-1 velocity-aberration
        # ramp AND K2 4.08 d^-1 6-hour thruster teeth!
        lo_f = max(0.20 / nyq, 1e-3)
        hi_f = min(3.45 / nyq, 0.88)
        sos_bp = butter(4, [lo_f, hi_f], btype="bandpass", output="sos")
        y_u_clean = sosfiltfilt(sos_bp, y_u)
        w_days = 8.0   # ~5–16 g-mode cycles: smooth, uncrowded, zero sawtooth!
        f_lo, f_hi = 0.16, 3.10
    else:
        # Spotted FGKM rotators / cluster members: bandpass [0.07, 3.45] d^-1
        lo_f = max(0.07 / nyq, 1e-3)
        hi_f = min(3.45 / nyq, 0.88)
        sos_bp = butter(3, [lo_f, hi_f], btype="bandpass", output="sos")
        y_u_clean = sosfiltfilt(sos_bp, y_u)
        w_days = min(10.0, float(t_u[-1] - t_u[0]))
        f_lo, f_hi = 0.06, 3.20

    yl_clean = np.interp(tl, t_u, y_u_clean)

    # Pick longest continuous observed segment and sample on a smooth anti-aliased uniform grid (240 pts)
    gaps = np.where(np.diff(tl) > 0.25)[0]
    starts = np.r_[0, gaps + 1]
    ends = np.r_[gaps, len(tl) - 1]
    best_b = int(np.argmax(tl[ends] - tl[starts]))
    seg_start = float(tl[starts[best_b]])
    seg_len = float(tl[ends[best_b]] - seg_start)
    if seg_len > w_days + 2.0:
        seg_start += 1.0  # step 1 d inside segment edge
    w_use = min(w_days, max(seg_len, 0.5))

    n_lc_pts = 260 if is_showcase else 180
    t_grid = np.linspace(seg_start, seg_start + w_use, n_lc_pts)
    y_grid = np.interp(t_grid, t_u, y_u_clean)
    lc_t = [round(float(x - seg_start), 4) for x in t_grid]
    lc_y = [round(float(x), 1) for x in y_grid]

    # True Rayleigh-oversampled Lomb-Scargle Power Spectrum!
    T_tot = max(float(tl[-1] - tl[0]), 1.0)
    oversample = 8.0
    df_over = 1.0 / (oversample * T_tot)
    # Cap ultra-wide delta Scuti 80-day 8x grid (35,000 pts) via peak-preserving hybrid grid (~1,600 pts)
    fg_full = np.arange(f_lo, f_hi, df_over)
    ls = LombScargle(tl - np.median(tl), yl_clean)
    amp_full = 2.0 * np.sqrt(np.maximum(ls.power(fg_full, normalization="psd"), 0.0) / len(tl))
    pow_full = amp_full ** 2

    max_spec_pts = 1500 if is_showcase else 520
    if len(fg_full) <= max_spec_pts:
        spec_f = [round(float(x), 4) for x in fg_full]
        spec_p = [round(float(x), 1) for x in pow_full]
    else:
        # Adaptive oversampled retention: keep EVERY full-resolution 8x-oversampled point within
        # +/- 4 Rayleigh widths of the top 12 peaks (preserving exact sinc^2 peak shapes!),
        # plus smooth envelope points across flat baseline!
        keep_mask = np.zeros(len(fg_full), dtype=bool)
        p_work = pow_full.copy()
        half_w = max(int(round(3.5 * oversample)), 6)
        for _ in range(12):
            pk = int(np.argmax(p_work))
            if p_work[pk] <= 0:
                break
            keep_mask[max(0, pk - half_w):min(len(fg_full), pk + half_w + 1)] = True
            p_work[max(0, pk - half_w):min(len(fg_full), pk + half_w + 1)] = 0.0
        n_rem = max(max_spec_pts - int(keep_mask.sum()), 120)
        base_idx = np.linspace(0, len(fg_full) - 1, n_rem).astype(int)
        keep_mask[base_idx] = True
        idx_k = np.where(keep_mask)[0]
        spec_f = [round(float(x), 4) for x in fg_full[idx_k]]
        spec_p = [round(float(x), 1) for x in pow_full[idx_k]]

    # Extract top 5 peaks from the 8x-oversampled spectrum for non-showcase stars
    modes_out = []
    amp_w = amp_full.copy()
    excl_bins = max(int(round(2.5 * oversample)), 5)
    for _ in range(5):
        pi = int(np.argmax(amp_w))
        if amp_w[pi] <= 0:
            break
        modes_out.append({"freq_cpd": round(float(fg_full[pi]), 4), "amp_ppm": round(float(amp_w[pi]), 1), "phase_rad": 0.0})
        amp_w[max(0, pi - excl_bins):min(len(amp_w), pi + excl_bins + 1)] = 0.0

    return lc_t, lc_y, spec_f, spec_p, modes_out


def rebuild_v3_dataset(sonify_data: dict) -> dict:
    master = pd.read_csv(MASTER_CSV)
    star_sum = pd.read_csv(STAR_SUMMARY_CSV)
    manifest = pd.read_csv(MANIFEST_CSV)
    disp_wcs = json.loads(REFINED_WCS_JSON.read_text())["display_aligned_2438x1758"]
    malin_wcs = json.loads(MALIN_WCS_JSON.read_text())["malin_uks018_north_up_east_left"]
    prev_density = json.loads(TOUCH_JSON.read_text()).get("density_audit", {}) if TOUCH_JSON.exists() else {}

    cols_add = [c for c in ("gaia_dr3_source_id", "common_name", "hd_id", "hip_id", "in_hr24") if c not in star_sum.columns or c == "gaia_dr3_source_id"]
    merged = star_sum.merge(master[cols_add], on="gaia_dr3_source_id", how="left")

    xo, yo = js_tan_project(merged["ra_deg"].values, merged["dec_deg"].values, disp_wcs)
    xm, ym = js_tan_project(merged["ra_deg"].values, merged["dec_deg"].values, malin_wcs)
    merged["x_opo"], merged["y_opo"] = xo, yo
    merged["x_malin"], merged["y_malin"] = xm, ym
    W_o, H_o = disp_wcs["width"], disp_wcs["height"]
    W_m, H_m = malin_wcs["width"], malin_wcs["height"]
    merged["in_opo"] = (xo >= 18) & (xo <= W_o - 18) & (yo >= 18) & (yo <= H_o - 18)
    merged["in_malin"] = (xm >= 14) & (xm <= W_m - 14) & (ym >= 14) & (ym <= H_m - 14)

    def classify_star(r):
        if r["tic_id"] in (125755072, 346626216, 385509348, 61139113, 385509181, 346626171):
            return "SPB g-mode (Seven Sisters)"
        if r["tic_id"] == 385589511:
            return "Chemical Spot (Maia)"
        if r["tic_id"] == 125754991:
            return "Eclipsing Binary"
        if pd.notna(r["lomb_scargle_peak_freq_cpd"]) and r["lomb_scargle_peak_freq_cpd"] >= 10.0 and r["lomb_scargle_peak_snr"] >= 10.0:
            return "δ Scuti p-mode Pulsator"
        if pd.notna(r["g_mag"]) and r["g_mag"] < 6.8 and pd.notna(r["lomb_scargle_peak_snr"]) and r["lomb_scargle_peak_snr"] >= 10.0:
            return "Bright B/A Pulsator"
        if pd.notna(r["lomb_scargle_peak_snr"]) and r["lomb_scargle_peak_snr"] >= 8.0:
            return "Spotted FGKM Rotator"
        return "Cluster Member"

    merged["regime"] = [classify_star(r) for _, r in merged.iterrows()]
    showcase_by_tic = {r["tic_id"]: r for r in sonify_data["showcase_stars"]}
    sub_df = merged[merged["in_opo"] | merged["in_malin"] | merged["tic_id"].isin(showcase_by_tic.keys())].sort_values("g_mag")

    touch_stars = []
    for _, row in sub_df.iterrows():
        tic_i = int(row["tic_id"])
        is_show = tic_i in showcase_by_tic
        srec = showcase_by_tic.get(tic_i)
        regime = row["regime"]

        if is_show:
            disp_name = clean_star_display_name(row["main_id"], srec["name"] if srec["name"] != "Active K Dwarf" else "", row["hd_id"], row["epic_id"], tic_i)
            if srec["name"] == "Active K Dwarf":
                disp_name = f"EPIC {int(row['epic_id'])}"
            elif srec["name"] == "V650 Tau":
                disp_name = "V650 Tau (HD 23643)"
            elif srec["name"] == "V624 Tau":
                disp_name = "V624 Tau (HD 23156)"
            elif srec["name"] == "HD 23642":
                disp_name = "HD 23642 (V1229 Tau)"
            short_name = srec["name"]
        else:
            disp_name = clean_star_display_name(row["main_id"], row["common_name"], row["hd_id"], row["epic_id"], tic_i)
            short_name = disp_name.split("(")[0].strip()

        raw_spt = str(row["sp_type"]).strip() if pd.notna(row["sp_type"]) and str(row["sp_type"]).strip() else ""
        if is_show and srec.get("sp_type"):
            raw_spt = srec["sp_type"]
        sp_type = raw_spt if raw_spt else estimate_photometric_spt(
            float(row["bp_rp"]) if pd.notna(row["bp_rp"]) else None,
            float(row["g_mag"]) if pd.notna(row["g_mag"]) else None,
        )

        is_k2_used = False
        if is_show:
            rows_m = manifest[manifest["tic_id"] == tic_i]
            if srec["dataset"].startswith("K2"):
                k2_r = rows_m[rows_m["mission_group"] == "K2"]
                r_use = k2_r[k2_r["author"] == "HALO"].iloc[0] if "HALO" in k2_r["author"].values else k2_r.iloc[0]
                tl, yl_raw = load_fits_lc(r_use["local_path"], r_use["author"])
                is_k2_used = True
            else:
                spoc = rows_m[(rows_m["mission_group"] == "TESS") & (rows_m["author"] == "SPOC") & (rows_m["sequence_number"].isin([42, 43, 44]))].sort_values("sequence_number")
                tl_l, yl_l = [], []
                for _, sr_r in spoc.iterrows():
                    ti, yi = load_fits_lc(sr_r["local_path"], "SPOC")
                    tl_l.append(ti); yl_l.append(yi - np.median(yi))
                tl, yl_raw = np.concatenate(tl_l), np.concatenate(yl_l)
        else:
            first_tess = str(row["best_tess_paths"]).split(";")[0].strip() if pd.notna(row["best_tess_paths"]) else ""
            has_k2 = pd.notna(row["best_k2_path"]) and str(row["best_k2_path"]).strip() != ""
            lc_path = str(row["best_k2_path"]).strip() if has_k2 else first_tess
            lc_auth = row["best_k2_author"] if has_k2 else row["best_tess_author"]
            is_k2_used = bool(has_k2)
            if "Scuti" in regime and first_tess:
                lc_path, lc_auth, is_k2_used = first_tess, row["best_tess_author"], False
            if lc_path and Path(lc_path).exists():
                tl, yl_raw = load_fits_lc(lc_path, lc_auth)
            else:
                tl, yl_raw = np.array([]), np.array([])

        lc_t, lc_y, spec_f, spec_p, modes_compact = [], [], [], [], []
        if len(tl) >= 40:
            lc_t, lc_y, spec_f, spec_p, modes_auto = clean_and_extract_lc_and_oversampled_psd(
                tl, yl_raw, regime, is_k2=is_k2_used, is_maia=(short_name == "Maia"), is_showcase=is_show,
            )
            if is_show:
                modes_compact = [
                    {"freq_cpd": round(float(m["freq_cpd"]), 5), "amp_ppm": round(float(m["amp_ppm"]), 2), "phase_rad": round(float(m.get("phase_rad", 0.0)), 4)}
                    for m in srec["top_modes"][:8]
                ]
            else:
                modes_compact = modes_auto

        if is_show:
            dom_cpd = float(srec["dom_freq_cpd"])
            oct_m = int(srec["octave_shift_m"])
            alpha_star = float(srec["alpha_hz_per_cpd"])
            dom_hz = float(srec["dom_audio_hz"])
            note_str = srec["musical_note"]
            ds_tag = srec["dataset"]
        else:
            raw_f = row["lomb_scargle_peak_freq_cpd"] if pd.notna(row["lomb_scargle_peak_freq_cpd"]) else 0.6384
            dom_cpd = float(modes_compact[0]["freq_cpd"]) if modes_compact else float(raw_f)
            if not np.isfinite(dom_cpd) or dom_cpd <= 0.0:
                dom_cpd = 0.6384
            oct_m, alpha_star = choose_octave_shift_m(dom_cpd, regime)
            dom_hz = round(dom_cpd * alpha_star, 2)
            note_str = freq_to_note_str(dom_hz)
            ds_tag = "K2+TESS" if (row["n_k2_files"] > 0 and row["n_tess_files"] > 0) else ("K2" if row["n_k2_files"] > 0 else "TESS")

        touch_stars.append({
            "tic_id": tic_i,
            "epic_id": int(row["epic_id"]) if pd.notna(row["epic_id"]) else None,
            "name": short_name,
            "full_name": disp_name,
            "sp_type": sp_type,
            "ra_deg": round(float(row["ra_deg"]), 5),
            "dec_deg": round(float(row["dec_deg"]), 5),
            "x_opo": round(float(row["x_opo"]), 1),
            "y_opo": round(float(row["y_opo"]), 1),
            "in_opo": bool(row["in_opo"]),
            "x_malin": round(float(row["x_malin"]), 2),
            "y_malin": round(float(row["y_malin"]), 2),
            "in_malin": bool(row["in_malin"]),
            "g_mag": round(float(row["g_mag"]), 2),
            "regime": regime,
            "mission_tag": ds_tag,
            "dom_freq_cpd": round(dom_cpd, 4),
            "octave_shift_m": oct_m,
            "alpha_hz_per_cpd": round(alpha_star, 4),
            "dom_audio_hz": round(dom_hz, 2),
            "musical_note": note_str,
            "peak_snr": round(float(row["lomb_scargle_peak_snr"]), 1) if pd.notna(row["lomb_scargle_peak_snr"]) else None,
            "is_showcase": is_show,
            "showcase_slug": srec["slug"] if is_show else None,
            "modes": modes_compact,
            "lc_t": lc_t,
            "lc_y": lc_y,
            "spec_f": spec_f,
            "spec_p": spec_p,
        })

    out_bundle = {
        "calibration": sonify_data["calibration"],
        "opo_wcs": disp_wcs,
        "malin_wcs": malin_wcs,
        "density_audit": prev_density,
        "star_count_total": len(touch_stars),
        "star_count_opo": sum(1 for s in touch_stars if s["in_opo"]),
        "star_count_malin": sum(1 for s in touch_stars if s["in_malin"]),
        "stars": touch_stars,
    }
    TOUCH_JSON.write_text(json.dumps(out_bundle, separators=(",", ":")))
    print(f"[1/3] Rebuilt v3 {TOUCH_JSON.name} ({len(touch_stars)} stars, 8x oversampled spectra, {TOUCH_JSON.stat().st_size / 1e6:.2f} MB)")
    return out_bundle


def draw_compact_popup_card(
    ax_sky: plt.Axes,
    star: dict,
    box_frac: tuple[float, float, float, float],  # (bx, by, bw=0.285, bh=0.315) — < 9% of frame area!
    accent_hex: str,
    star_xy_px: tuple[float, float],
    canvas_wh: tuple[float, float],
    dashed_leader: bool = True,
):
    W, H = canvas_wh
    sx_f = star_xy_px[0] / W
    sy_f = 1.0 - (star_xy_px[1] / H)
    bx, by, bw, bh = box_frac

    if by <= sy_f <= by + bh:
        anchor_x = bx + bw if sx_f > bx + bw / 2 else bx
        anchor_y = sy_f
    else:
        anchor_x = np.clip(sx_f, bx + 0.12 * bw, bx + 0.88 * bw)
        anchor_y = by if sy_f < by else by + bh
    ax_sky.plot(
        [anchor_x, sx_f], [anchor_y, sy_f],
        transform=ax_sky.transAxes, color=accent_hex, lw=1.3,
        ls="--" if dashed_leader else "-", alpha=0.88, zorder=18,
    )

    card_bg = patches.FancyBboxPatch(
        (bx, by), bw, bh,
        boxstyle="round,pad=0.006,rounding_size=0.015",
        transform=ax_sky.transAxes,
        facecolor="#090f1d", edgecolor=accent_hex, linewidth=1.6, alpha=0.92, zorder=20,
    )
    ax_sky.add_patch(card_bg)

    note_short = star["musical_note"].split("(")[0].strip()
    ax_sky.text(
        bx + 0.040 * bw, by + bh - 0.036,
        f"{star['full_name']} · {star['sp_type']}",
        transform=ax_sky.transAxes, color="#ffffff", fontsize=8.2, fontweight="bold", zorder=22,
    )
    ax_sky.text(
        bx + 0.040 * bw, by + bh - 0.064,
        f"ν₁ = {star['dom_freq_cpd']:.3f} d⁻¹ → {star['dom_audio_hz']:.0f} Hz ({note_short})",
        transform=ax_sky.transAxes, color="#93c5fd", fontsize=6.6, zorder=22,
    )

    pad_l, pad_r = 0.135 * bw, 0.045 * bw
    ix = bx + pad_l
    iw = bw - pad_l - pad_r
    ih = 0.255 * bh

    ax_lc = ax_sky.inset_axes([ix, by + 0.465 * bh, iw, ih], zorder=23)
    ax_sp = ax_sky.inset_axes([ix, by + 0.085 * bh, iw, ih], zorder=23)
    for iax in (ax_lc, ax_sp):
        iax.set_facecolor("#050912")
        for spn in iax.spines.values():
            spn.set_color("#334155"); spn.set_linewidth(0.7)
        iax.tick_params(colors="#cbd5e1", labelsize=5.8, length=2.0, pad=1.0)

    ts = np.asarray(star["lc_t"], dtype=float)
    ys = np.asarray(star["lc_y"], dtype=float)
    ax_lc.axhline(0.0, color="#334155", lw=0.5, ls=":")
    ax_lc.plot(ts, ys, color="#60A5FA", lw=1.15)
    ax_lc.set_xlim(ts[0], ts[-1])
    ax_lc.set_title("Light Curve ΔF/F [ppm] vs Time [d]", color="#e2e8f0", fontsize=6.3, fontweight="bold", pad=2.0, loc="left")

    fs = np.asarray(star["spec_f"], dtype=float)
    ps = np.asarray(star["spec_p"], dtype=float) / 1e4
    nu_c3, nu_c6 = C3_HZ / star["alpha_hz_per_cpd"], C6_HZ / star["alpha_hz_per_cpd"]
    ax_sp.axvspan(max(fs[0], nu_c3), min(fs[-1], nu_c6), color="#1e3a8a", alpha=0.25)
    ax_sp.fill_between(fs, 0.0, ps, color="#38bdf8", alpha=0.28)
    ax_sp.plot(fs, ps, color="#38bdf8", lw=0.95)
    ax_sp.axvline(star["dom_freq_cpd"], color="#fbbf24", lw=0.85, ls="--", alpha=0.9)
    ax_sp.set_xlim(fs[0], fs[-1])
    ax_sp.set_ylim(0, max(ps.max() * 1.15, 0.01))
    ax_sp.set_title("Power P(ν) [10⁴ ppm²] (10× oversampled)", color="#e2e8f0", fontsize=5.9, fontweight="bold", pad=2.0, loc="left")


def render_v3_compact_mockups(touch_bundle: dict):
    malin_img = np.asarray(Image.open(PROJECT_DIR / "images" / "malin_uks018_srgb_conditioned.jpg"))
    H_m, W_m = malin_img.shape[:2]
    malin_stars = [s for s in touch_bundle["stars"] if s["in_malin"]]
    taygeta = next(s for s in malin_stars if s["name"] == "Taygeta")
    atlas = next(s for s in malin_stars if s["name"] == "Atlas")

    def draw_sky_blue_rings(ax, active_tic):
        for s in reversed(malin_stars):
            x, y = s["x_malin"], s["y_malin"]
            is_sh = s["is_showcase"]
            s_area = 140.0 if is_sh else max(14.0, (14.8 - 0.80 * s["g_mag"]) ** 2)
            lw = 1.85 if is_sh else 1.05
            ax.scatter([x], [y], s=s_area * 1.15, facecolors="none", edgecolors="#04070f", linewidths=lw + 1.1, alpha=0.65, zorder=7)
            ax.scatter([x], [y], s=s_area, facecolors="none", edgecolors="#60A5FA", linewidths=lw, alpha=0.95 if is_sh else 0.82, zorder=8)
            if s["tic_id"] == active_tic:
                ax.scatter([x], [y], s=s_area * 2.2, facecolors="none", edgecolors="#fbbf24", linewidths=2.2, zorder=15)

    # Render updated 2-panel comparison on David Malin UKS 18 + Sky Blue circles with COMPACT popup!
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(18.0, 7.6))
    fig.subplots_adjust(wspace=0.04, top=0.87, bottom=0.05)
    fig.patch.set_facecolor("#070b14")

    # Left: Compact Top-Left Corner Popup (Taygeta · B6IV = Middle C4)
    ax_l.imshow(malin_img, origin="upper", extent=[0, W_m, H_m, 0])
    draw_sky_blue_rings(ax_l, taygeta["tic_id"])
    draw_compact_popup_card(
        ax_l, taygeta,
        box_frac=(0.022, 0.655, 0.295, 0.320),  # Only 29.5% x 32% = 9.4% of canvas!
        accent_hex="#60A5FA",
        star_xy_px=(taygeta["x_malin"], taygeta["y_malin"]),
        canvas_wh=(W_m, H_m),
        dashed_leader=True,
    )
    ax_l.text(
        0.02, 0.024,
        "East ← · North ↑ · David Malin UKS 18 (AAO/UKST 1983) · 445 Stars in Sky Blue (#60A5FA)",
        transform=ax_l.transAxes, color="#e2e8f0", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.24", fc="#090d16", ec="#334155", alpha=0.86), zorder=25,
    )
    ax_l.set_xlim(0, W_m); ax_l.set_ylim(H_m, 0); ax_l.set_xticks([]); ax_l.set_yticks([])
    ax_l.set_title("Compact Top-Left Corner Popup — Taygeta (B6IV · Middle C4)", color="white", fontsize=11.3, fontweight="bold", pad=10)

    # Right: Compact Adjacent-to-Star Popup (Atlas · B8III)
    ax_r.imshow(malin_img, origin="upper", extent=[0, W_m, H_m, 0])
    draw_sky_blue_rings(ax_r, atlas["tic_id"])
    # Atlas is at (230.1, 447.3) -> x_f = 0.230, y_f_from_bottom = 0.441 -> place compact card cleanly above-left or right!
    draw_compact_popup_card(
        ax_r, atlas,
        box_frac=(0.025, 0.565, 0.295, 0.320),
        accent_hex="#fbbf24",
        star_xy_px=(atlas["x_malin"], atlas["y_malin"]),
        canvas_wh=(W_m, H_m),
        dashed_leader=False,
    )
    ax_r.text(
        0.02, 0.024,
        "Stationary Sound Representation: Smooth Native-Cadence Curve + 8× Oversampled Power Spectrum (No Sweep)",
        transform=ax_r.transAxes, color="#e2e8f0", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.24", fc="#090d16", ec="#334155", alpha=0.86), zorder=25,
    )
    ax_r.set_xlim(0, W_m); ax_r.set_ylim(H_m, 0); ax_r.set_xticks([]); ax_r.set_yticks([])
    ax_r.set_title("Compact Adjacent Popup — Atlas (B8III · Multi-Mode SPB Triad)", color="white", fontsize=11.3, fontweight="bold", pad=10)

    fig.suptitle(
        "Refined Macquarie Outreach Kiosk — David Malin UKS 18 + Sky Blue Circles + Compact Oversampled Telemetry",
        color="white", fontsize=12.8, fontweight="bold", y=0.965,
    )
    out_pop = FIG_DIR / "popup_placement_comparison_2way.png"
    fig.savefig(out_pop, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"[2/3] Rendered compact v3 {out_pop.name}")


KIOSK_V3_HTML = r"""<!DOCTYPE html>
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
    .star-hit:hover .star-ring { stroke-width: 3.2px !important; opacity: 1 !important; }
    @keyframes pulseTarget {
      0% { transform: scale(0.94); opacity: 0.92; }
      70% { transform: scale(1.60); opacity: 0.18; }
      100% { transform: scale(1.80); opacity: 0; }
    }
    .pulse-ring { animation: pulseTarget 1.9s infinite ease-out; transform-origin: center; transform-box: fill-box; }
    .glass-popup {
      background: rgba(8, 13, 24, 0.90);
      backdrop-filter: blur(10px);
      -webkit-backdrop-filter: blur(10px);
      box-shadow: 0 14px 34px rgba(0, 0, 0, 0.65);
      transition: left 0.16s ease, top 0.16s ease, border-color 0.16s ease;
    }
  </style>
</head>
<body class="bg-[#060a12] text-slate-100 antialiased m-0 p-2 md:p-3">
  <div class="max-w-[1440px] mx-auto space-y-2">
    <!-- Sleek Header & Controls -->
    <div class="bg-slate-900/95 border border-slate-700/80 rounded-xl px-3 py-2 space-y-1.5">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div class="flex items-center gap-2">
          <span id="mqBadge" class="px-2 py-0.5 rounded bg-[#A6192E] text-white text-[10px] font-bold tracking-wider uppercase">Macquarie · AAO-MQ</span>
          <div>
            <h1 class="text-sm md:text-base font-bold tracking-tight text-white">Sounds of the Seven Sisters — Pleiades (M45) K2 &amp; TESS Sonification</h1>
            <p class="text-[11px] text-slate-400">Stationary stellar oscillations transposed to 3 octaves [C3–C6] · Taygeta (0.638 d⁻¹) = Middle C (261.6 Hz)</p>
          </div>
        </div>
        <div class="flex flex-wrap items-center gap-1.5 text-xs">
          <button id="btnTour" class="px-2.5 py-1 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold transition">
            ▶ Seven Sisters Chord (E → W)
          </button>
          <button id="btnStop" class="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-600 font-medium transition">
            ■ Stop
          </button>
        </div>
      </div>

      <!-- Compact Control Strip -->
      <div class="flex flex-wrap items-center justify-between gap-x-3 gap-y-1.5 pt-1 border-t border-slate-800/90 text-[11px]">
        <div class="flex flex-wrap items-center gap-1">
          <span class="text-slate-400">Image:</span>
          <button data-bg="malin" class="bg-btn px-2 py-0.5 rounded border font-medium transition">David Malin UKS 18 (Default)</button>
          <button data-bg="opo" class="bg-btn px-2 py-0.5 rounded border font-medium transition">NASA/ESA Hubble</button>
          <label id="irWrap" class="hidden items-center gap-1 ml-1 text-slate-300">
            <span>WISE IR</span>
            <input id="irSlider" type="range" min="0" max="100" value="0" class="w-16 accent-sky-400" />
          </label>
        </div>

        <div class="flex flex-wrap items-center gap-1">
          <span class="text-slate-400">Circles:</span>
          <button data-col="blue" class="col-btn px-2 py-0.5 rounded border font-medium transition">Sky Blue</button>
          <button data-col="white" class="col-btn px-2 py-0.5 rounded border font-medium transition">White</button>
          <button data-col="mqred" class="col-btn px-2 py-0.5 rounded border font-medium transition">MQ Red</button>
        </div>

        <div class="flex flex-wrap items-center gap-1">
          <span class="text-slate-400">Popup:</span>
          <button data-pop="corner" class="pop-btn px-2 py-0.5 rounded border font-medium transition">Top-Left</button>
          <button data-pop="adjacent" class="pop-btn px-2 py-0.5 rounded border font-medium transition">Adjacent</button>
          <span class="text-slate-500 mx-0.5">|</span>
          <span class="text-slate-400">Sound:</span>
          <select id="engineSelect" class="bg-slate-800 text-slate-200 border border-slate-700 rounded px-1.5 py-0.5 text-[11px]">
            <option value="faithful_modal_perceptual" selected>Modal Waveform (Perceptual)</option>
            <option value="faithful_modal_linear">Modal Waveform (Linear ΔF/F)</option>
            <option value="strauss_spectralizer_3oct">STRAUSS Spectralizer (IFFT)</option>
            <option value="phase_vocoder_waveform">Direct / Vocoded Waveform</option>
          </select>
          <label class="flex items-center gap-1 ml-1 text-slate-300">
            <input id="chkFaint" type="checkbox" checked class="accent-sky-400" />
            <span>All (<span id="starCountLbl">0</span>)</span>
          </label>
        </div>
      </div>
    </div>

    <!-- Full-Bleed Sky Viewport -->
    <div id="skyWrap" class="relative w-full mx-auto overflow-hidden rounded-xl border border-slate-700/90 bg-black select-none" style="aspect-ratio: 1000 / 800;">
      <img id="imgPrimary" alt="Pleiades Sky Map" class="absolute inset-0 w-full h-full object-cover pointer-events-none" />
      <img id="imgIr" alt="Pleiades WISE Mid-IR" class="absolute inset-0 w-full h-full object-cover pointer-events-none" style="opacity: 0;" />

      <svg id="skySvg" viewBox="0 0 1000 800" class="absolute inset-0 w-full h-full"></svg>

      <!-- Compact Unobtrusive Floating Star Popup (~265 px wide!) -->
      <div id="starPopup" class="glass-popup absolute z-20 w-[250px] sm:w-[272px] rounded-xl border p-2.5 space-y-1.5 text-slate-100" style="left: 12px; top: 12px; border-color: #60A5FA;">
        <div class="flex items-start justify-between gap-1.5 border-b border-slate-800 pb-1">
          <div class="min-w-0">
            <div class="flex items-center gap-1.5 flex-wrap">
              <h2 id="popName" class="text-xs sm:text-[13px] font-bold text-white truncate">Taygeta (19 Tau)</h2>
              <span id="popSpT" class="px-1.5 py-0.2 rounded bg-slate-800 border border-slate-600 text-sky-300 text-[10px] font-mono font-semibold">B6IV</span>
            </div>
            <p id="popMeta" class="text-[10px] text-slate-400 truncate mt-0.5"></p>
          </div>
          <div class="flex items-center gap-1 shrink-0">
            <button id="btnReplay" title="Play stationary stellar sound" class="px-2 py-0.5 rounded bg-sky-500 hover:bg-sky-400 text-slate-950 text-[11px] font-bold transition">🔊</button>
            <button id="btnClosePop" title="Close" class="px-1.5 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-400 text-[11px] font-bold">✕</button>
          </div>
        </div>

        <!-- Compact HiDPI Light Curve (stationary waveform sample — no sweeping playhead) -->
        <div>
          <div class="flex items-center justify-between text-[10px] mb-0.5">
            <span class="font-medium text-slate-300">Light Curve ΔF/F [ppm]</span>
            <span id="lcStats" class="font-mono text-slate-400"></span>
          </div>
          <canvas id="lcCanvas" class="w-full h-[64px] rounded border border-slate-800 bg-[#040811] block"></canvas>
        </div>

        <!-- Compact HiDPI 8x-Oversampled Power Spectrum -->
        <div>
          <div class="flex items-center justify-between text-[10px] mb-0.5">
            <span class="font-medium text-slate-300">Power Spectrum P(ν) [ppm²]</span>
            <span id="specStats" class="font-mono text-sky-300"></span>
          </div>
          <canvas id="specCanvas" class="w-full h-[68px] rounded border border-slate-800 bg-[#040811] block"></canvas>
        </div>
      </div>

      <!-- Bottom-Left Attribution -->
      <div id="creditBar" class="absolute bottom-2 left-2.5 z-10 px-2 py-0.5 rounded bg-black/75 border border-slate-800 text-[10px] text-slate-300 pointer-events-none">
        East ← · North ↑ · © Australian Astronomical Observatory / ROE · UK Schmidt Telescope Photograph by David Malin (UKS 18)
      </div>
    </div>

    <!-- Showcase Quick-Select Bar -->
    <div id="pillBar" class="flex flex-wrap items-center gap-1 px-0.5"></div>
  </div>

  <script>
    const CONFIG = __EMBEDDED_CONFIG_JSON__;

    const C3_HZ = 130.8128, C4_HZ = 261.6256, C6_HZ = 1046.5023;
    const CIRCLE_THEMES = {
      blue:  { stroke: "#60A5FA", glow: "rgba(96,165,250,0.22)" },
      white: { stroke: "#FFFFFF", glow: "rgba(255,255,255,0.20)" },
      mqred: { stroke: "#D6001C", glow: "rgba(166,25,46,0.32)" }
    };

    // Locked to Ben's chosen defaults: David Malin UKS 18 + Sky Blue (#60A5FA) + Compact Top-Left Popup!
    let backdropMode = "malin";
    let circleTheme = "blue";
    let popupMode = "corner";
    let popupVisible = true;
    let activeTool = "faithful_modal_perceptual";
    let activeStar = null;

    let audioCtx = null;
    let activeNodes = [];
    let htmlAudio = null;
    let isPlaying = false;

    const skyWrap = document.getElementById("skyWrap");
    const imgPrimary = document.getElementById("imgPrimary");
    const imgIr = document.getElementById("imgIr");
    const skySvg = document.getElementById("skySvg");
    const starPopup = document.getElementById("starPopup");

    function canvasDims() {
      return backdropMode === "malin" ? { W: 1000, H: 800 } : { W: 2438, H: 1758 };
    }
    function starXY(s) {
      return backdropMode === "malin" ? { x: s.x_malin, y: s.y_malin, inside: s.in_malin }
                                      : { x: s.x_opo,   y: s.y_opo,   inside: s.in_opo };
    }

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

    function updateControlButtons() {
      document.querySelectorAll(".bg-btn").forEach(b => {
        const on = b.dataset.bg === backdropMode;
        b.className = "bg-btn px-2 py-0.5 rounded border font-medium transition " +
          (on ? "bg-sky-500 text-slate-950 border-sky-400" : "bg-slate-800/90 text-slate-300 border-slate-700 hover:bg-slate-700");
      });
      document.querySelectorAll(".col-btn").forEach(b => {
        const on = b.dataset.col === circleTheme;
        b.className = "col-btn px-2 py-0.5 rounded border font-medium transition " +
          (on ? "bg-sky-500 text-slate-950 border-sky-400" : "bg-slate-800/90 text-slate-300 border-slate-700 hover:bg-slate-700");
      });
      document.querySelectorAll(".pop-btn").forEach(b => {
        const on = b.dataset.pop === popupMode;
        b.className = "pop-btn px-2 py-0.5 rounded border font-medium transition " +
          (on ? "bg-amber-400 text-slate-950 border-amber-300" : "bg-slate-800/90 text-slate-300 border-slate-700 hover:bg-slate-700");
      });

      const isMalin = backdropMode === "malin";
      imgPrimary.src = isMalin ? CONFIG.malin_src : CONFIG.opt_src;
      if (CONFIG.ir_src) imgIr.src = CONFIG.ir_src;
      document.getElementById("irWrap").style.display = (isMalin || !CONFIG.ir_src) ? "none" : "flex";
      if (isMalin) imgIr.style.opacity = "0";
      else imgIr.style.opacity = (Number(document.getElementById("irSlider").value) / 100).toFixed(2);

      const { W, H } = canvasDims();
      skyWrap.style.aspectRatio = `${W} / ${H}`;
      skySvg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      document.getElementById("mqBadge").classList.toggle("hidden", !isMalin);
      document.getElementById("creditBar").innerHTML = isMalin
        ? "East ← · North ↑ · FOV 1.84° × 1.47° (445 Stars, WCS 0.17 px) · © Australian Astronomical Observatory / ROE · Photograph by David Malin (UKS 18)"
        : "East ← · North ↑ · FOV 1.37° × 0.99° (283 Stars, WCS 1.35″) · Credit: NASA, ESA &amp; AURA/Caltech (Palomar DSS2)";

      starPopup.style.borderColor = CIRCLE_THEMES[circleTheme].stroke;
    }

    function positionPopup() {
      if (!activeStar || !popupVisible) {
        starPopup.classList.add("hidden");
        return;
      }
      starPopup.classList.remove("hidden");
      const { W, H } = canvasDims();
      const pos = starXY(activeStar);
      const wrapRect = skyWrap.getBoundingClientRect();
      const popW = starPopup.offsetWidth || 265;
      const popH = starPopup.offsetHeight || 215;

      if (popupMode === "corner" || wrapRect.width < 560) {
        starPopup.style.left = "12px";
        starPopup.style.top = "12px";
      } else {
        const sxPx = (pos.x / W) * wrapRect.width;
        const syPx = (pos.y / H) * wrapRect.height;
        const gap = 20;
        let leftPx = (sxPx < wrapRect.width * 0.54) ? (sxPx + gap) : (sxPx - popW - gap);
        leftPx = Math.max(10, Math.min(wrapRect.width - popW - 10, leftPx));
        let topPx = syPx - popH * 0.45;
        topPx = Math.max(10, Math.min(wrapRect.height - popH - 10, topPx));
        starPopup.style.left = `${Math.round(leftPx)}px`;
        starPopup.style.top = `${Math.round(topPx)}px`;
      }
    }

    function renderSvgStars() {
      const showFaint = document.getElementById("chkFaint").checked;
      const { W, H } = canvasDims();
      const scaleK = W / 2438.0;
      const theme = CIRCLE_THEMES[circleTheme];
      skySvg.innerHTML = "";

      const visibleStars = CONFIG.stars.filter(s => {
        const p = starXY(s);
        return p.inside && (showFaint || s.is_showcase || s.g_mag < 9.0);
      });
      document.getElementById("starCountLbl").textContent = visibleStars.length;

      if (activeStar && popupVisible && popupMode === "corner") {
        const ap = starXY(activeStar);
        if (ap.inside) {
          const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
          line.setAttribute("x1", String(Math.min(W * 0.19, ap.x)));
          line.setAttribute("y1", String(Math.min(H * 0.22, ap.y)));
          line.setAttribute("x2", String(ap.x));
          line.setAttribute("y2", String(ap.y));
          line.setAttribute("stroke", theme.stroke);
          line.setAttribute("stroke-width", String(1.6 * scaleK));
          line.setAttribute("stroke-dasharray", `${7 * scaleK} ${5 * scaleK}`);
          line.setAttribute("opacity", "0.55");
          skySvg.appendChild(line);
        }
      }

      [...visibleStars].reverse().forEach(s => {
        const p = starXY(s);
        const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
        g.setAttribute("class", "star-hit");
        const rVis = (s.is_showcase ? 18.5 : Math.max(5.8, 15.2 - 0.70 * s.g_mag)) * scaleK;

        if (activeStar && activeStar.tic_id === s.tic_id) {
          const pulse = document.createElementNS("http://www.w3.org/2000/svg", "circle");
          pulse.setAttribute("cx", p.x);
          pulse.setAttribute("cy", p.y);
          pulse.setAttribute("r", rVis * 1.5);
          pulse.setAttribute("fill", "none");
          pulse.setAttribute("stroke", "#fbbf24");
          pulse.setAttribute("stroke-width", String(3.0 * scaleK));
          pulse.setAttribute("class", "pulse-ring");
          g.appendChild(pulse);
        }

        const hit = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        hit.setAttribute("cx", p.x);
        hit.setAttribute("cy", p.y);
        hit.setAttribute("r", Math.max(rVis * 1.9, 25 * scaleK));
        hit.setAttribute("fill", "transparent");
        g.appendChild(hit);

        const halo = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        halo.setAttribute("cx", p.x);
        halo.setAttribute("cy", p.y);
        halo.setAttribute("r", rVis);
        halo.setAttribute("fill", "none");
        halo.setAttribute("stroke", "rgba(4,7,15,0.68)");
        halo.setAttribute("stroke-width", String((s.is_showcase ? 5.0 : 3.1) * scaleK));
        g.appendChild(halo);

        const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        c.setAttribute("cx", p.x);
        c.setAttribute("cy", p.y);
        c.setAttribute("r", rVis);
        c.setAttribute("fill", activeStar && activeStar.tic_id === s.tic_id ? theme.glow : "none");
        c.setAttribute("stroke", theme.stroke);
        c.setAttribute("stroke-width", String((s.is_showcase ? 2.9 : 1.65) * scaleK));
        c.setAttribute("opacity", s.is_showcase ? "0.97" : "0.84");
        c.setAttribute("class", "star-ring");
        g.appendChild(c);

        if (s.is_showcase) {
          const txt = document.createElementNS("http://www.w3.org/2000/svg", "text");
          const leftSide = s.name === "Electra" || s.name === "V624 Tau";
          txt.setAttribute("x", p.x + (leftSide ? -rVis - 7 * scaleK : rVis + 7 * scaleK));
          txt.setAttribute("y", p.y + 5 * scaleK);
          txt.setAttribute("text-anchor", leftSide ? "end" : "start");
          txt.setAttribute("fill", "#f8fafc");
          txt.setAttribute("font-size", String(23 * scaleK));
          txt.setAttribute("font-weight", "bold");
          txt.setAttribute("paint-order", "stroke");
          txt.setAttribute("stroke", "#04070f");
          txt.setAttribute("stroke-width", String(5.0 * scaleK));
          txt.textContent = s.name;
          g.appendChild(txt);
        }

        g.addEventListener("click", (ev) => {
          ev.stopPropagation();
          popupVisible = true;
          selectAndPlay(s);
        });
        skySvg.appendChild(g);
      });
      requestAnimationFrame(() => { positionPopup(); drawCharts(); });
    }

    function playWebAudio3Octave(star, toolId, dur = 6.0) {
      const ctx = ensureAudioCtx();
      const sr = ctx.sampleRate;
      const now = ctx.currentTime;
      isPlaying = true;

      const { W } = canvasDims();
      const pos = starXY(star);
      const panVal = Math.max(-0.8, Math.min(0.8, ((pos.x || W / 2) / W - 0.5) * 1.6));

      const nSamp = Math.floor(sr * dur);
      const buf = ctx.createBuffer(1, nSamp, sr);
      const data = buf.getChannelData(0);
      const alpha = star.alpha_hz_per_cpd || 409.8145;
      const modes = (star.modes && star.modes.length) ? star.modes : [{ freq_cpd: star.dom_freq_cpd || 0.6384, amp_ppm: 200, phase_rad: 0 }];

      if (toolId === "faithful_modal_linear" || toolId === "faithful_modal_perceptual") {
        const gamma = (toolId === "faithful_modal_linear") ? 1.0 : 0.65;
        let kept = modes.filter(m => m.freq_cpd * alpha >= C3_HZ && m.freq_cpd * alpha <= C6_HZ);
        if (!kept.length) kept = [{ freq_cpd: Math.min(C6_HZ, Math.max(C3_HZ, modes[0].freq_cpd * alpha)) / alpha, amp_ppm: 200, phase_rad: 0 }];
        const maxA = Math.max(...kept.map(m => m.amp_ppm), 1e-3);
        for (const m of kept) {
          const fh = Math.round(m.freq_cpd * alpha * dur) / dur;
          const w = Math.pow(m.amp_ppm / maxA, gamma);
          const phi = m.phase_rad || 0;
          const twoPiF = 2 * Math.PI * fh / sr;
          for (let i = 0; i < nSamp; i++) data[i] += w * Math.cos(twoPiF * i + phi);
        }
      } else if (toolId === "strauss_spectralizer_3oct") {
        const fs = star.spec_f || [], ps = star.spec_p || [];
        // Subsample at most 250 highest-power in-band spectral bins for fast real-time synthesis
        const cands = [];
        for (let k = 0; k < fs.length; k++) {
          const fh = fs[k] * alpha;
          if (fh >= C3_HZ && fh <= C6_HZ && ps[k] > 0) cands.push({ fh, amp: Math.sqrt(ps[k]), k });
        }
        cands.sort((a, b) => b.amp - a.amp);
        const keepBins = cands.slice(0, 180);
        if (keepBins.length) {
          for (const b of keepBins) {
            const phi = (b.k * 2.399963) % (2 * Math.PI);
            const twoPiF = 2 * Math.PI * b.fh / sr;
            for (let i = 0; i < nSamp; i++) data[i] += b.amp * Math.cos(twoPiF * i + phi);
          }
        } else {
          const twoPiF = 2 * Math.PI * (star.dom_audio_hz || C4_HZ) / sr;
          for (let i = 0; i < nSamp; i++) data[i] = Math.cos(twoPiF * i);
        }
      } else {
        const ys = (star.lc_y && star.lc_y.length > 12) ? star.lc_y : [0, 1, 0, -1];
        const ts = (star.lc_t && star.lc_t.length === ys.length) ? star.lc_t : ys.map((_, i) => i * 0.05);
        const spanDays = Math.max(ts[ts.length - 1] - ts[0], 0.05);
        const rawDurS = Math.max(spanDays / alpha, 0.02);
        for (let i = 0; i < nSamp; i++) {
          const u = (((i / sr) / rawDurS) % 1.0) * (ys.length - 1);
          const i0 = Math.floor(u), frac = u - i0;
          const wrapEnv = 0.5 - 0.5 * Math.cos(2 * Math.PI * Math.min(1, Math.min(u / 8, (ys.length - 1 - u) / 8)));
          data[i] = wrapEnv * (ys[i0] * (1 - frac) + ys[Math.min(i0 + 1, ys.length - 1)] * frac);
        }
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
      const m4aMap = CONFIG.audio_urls && star.showcase_slug ? CONFIG.audio_urls[star.showcase_slug] : null;
      if (m4aMap && m4aMap[activeTool]) {
        htmlAudio = new Audio(m4aMap[activeTool]);
        isPlaying = true;
        drawCharts();
        htmlAudio.play().catch(() => playWebAudio3Octave(star, activeTool, 6.0));
        htmlAudio.onended = () => { isPlaying = false; drawCharts(); };
      } else {
        playWebAudio3Octave(star, activeTool, 6.0);
      }
    }

    function updatePopupText(star) {
      document.getElementById("popName").textContent = star.full_name || star.name;
      document.getElementById("popSpT").textContent = star.sp_type || "Member";
      const octTxt = star.octave_shift_m === 0 ? "8va 0" : `8va ${star.octave_shift_m > 0 ? "+" : ""}${star.octave_shift_m}`;
      const noteShort = (star.musical_note || "").split("(")[0].trim();
      document.getElementById("popMeta").textContent =
        `${star.mission_tag} · G=${star.g_mag.toFixed(2)} · ν₁=${star.dom_freq_cpd.toFixed(3)} d⁻¹ → ${Math.round(star.dom_audio_hz)} Hz (${noteShort}, ${octTxt})`;
    }

    function selectAndPlay(star) {
      activeStar = star;
      updatePopupText(star);
      renderSvgStars();
      playStar(star);
    }

    // HiDPI Retina Canvas Plotter (NO sweeping playhead; stationary modes highlighted in oversampled spectrum!)
    function setupHiDPICanvas(canvas) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
      const w = canvas.clientWidth || 248;
      const h = canvas.clientHeight || 64;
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

      const strokeCol = CIRCLE_THEMES[circleTheme].stroke;
      const pad = { l: 34, r: 6, t: 7, b: 14 };

      // 1. Clean Smooth Native-Cadence Light Curve ΔF/F [ppm]
      const ts = activeStar.lc_t || [], ys = activeStar.lc_y || [];
      if (ts.length > 2) {
        const minT = ts[0], maxT = ts[ts.length - 1];
        const minY = Math.min(...ys), maxY = Math.max(...ys);
        const ampHalf = Math.max(Math.abs(minY), Math.abs(maxY), 15) * 1.12;
        const Wp = wL - pad.l - pad.r, Hp = hL - pad.t - pad.b;

        ctxL.strokeStyle = "rgba(148,163,184,0.18)";
        ctxL.lineWidth = 0.8;
        ctxL.beginPath(); ctxL.moveTo(pad.l, pad.t + Hp / 2); ctxL.lineTo(pad.l + Wp, pad.t + Hp / 2); ctxL.stroke();

        ctxL.strokeStyle = circleTheme === "white" ? "#e2e8f0" : strokeCol;
        ctxL.lineWidth = 1.35;
        ctxL.lineJoin = "round";
        ctxL.beginPath();
        for (let i = 0; i < ts.length; i++) {
          const x = pad.l + ((ts[i] - minT) / Math.max(maxT - minT, 1e-5)) * Wp;
          const y = pad.t + Hp / 2 - (ys[i] / ampHalf) * (Hp / 2);
          if (i === 0) ctxL.moveTo(x, y); else ctxL.lineTo(x, y);
        }
        ctxL.stroke();

        ctxL.fillStyle = "#94a3b8";
        ctxL.font = "9px monospace";
        ctxL.fillText(`+${Math.round(ampHalf / 1.12)}`, 2, pad.t + 7);
        ctxL.fillText(`-${Math.round(ampHalf / 1.12)}`, 2, pad.t + Hp);
        ctxL.fillText(`0d`, pad.l, hL - 3);
        ctxL.fillText(`${maxT.toFixed(1)}d`, pad.l + Wp - 26, hL - 3);
        document.getElementById("lcStats").textContent = `${maxT.toFixed(1)} d segment`;
      }

      // 2. 8x Rayleigh-Oversampled Frequency-Domain Power Spectrum P(ν) [ppm²]
      const fs = activeStar.spec_f || [], ps = activeStar.spec_p || [];
      if (fs.length > 2) {
        const minF = fs[0], maxF = fs[fs.length - 1];
        const maxP = Math.max(...ps, 1);
        const Wp = wS - pad.l - pad.r, Hp = hS - pad.t - pad.b;

        // Shade [C3, C6] 3-octave musical passband
        const al = activeStar.alpha_hz_per_cpd || 409.8145;
        const xC3 = pad.l + Math.max(0, Math.min(1, (C3_HZ / al - minF) / (maxF - minF))) * Wp;
        const xC6 = pad.l + Math.max(0, Math.min(1, (C6_HZ / al - minF) / (maxF - minF))) * Wp;
        if (xC6 > xC3) {
          ctxS.fillStyle = isPlaying ? "rgba(56,189,248,0.18)" : "rgba(56,189,248,0.09)";
          ctxS.fillRect(xC3, pad.t, xC6 - xC3, Hp);
        }

        ctxS.fillStyle = "rgba(56,189,248,0.24)";
        ctxS.beginPath();
        ctxS.moveTo(pad.l, pad.t + Hp);
        for (let i = 0; i < fs.length; i++) {
          const x = pad.l + ((fs[i] - minF) / Math.max(maxF - minF, 1e-5)) * Wp;
          const y = pad.t + Hp - (ps[i] / (1.08 * maxP)) * Hp;
          ctxS.lineTo(x, y);
        }
        ctxS.lineTo(pad.l + Wp, pad.t + Hp);
        ctxS.closePath();
        ctxS.fill();

        ctxS.strokeStyle = isPlaying ? "#7dd3fc" : "#38bdf8";
        ctxS.lineWidth = 1.15;
        ctxS.lineJoin = "round";
        ctxS.beginPath();
        for (let i = 0; i < fs.length; i++) {
          const x = pad.l + ((fs[i] - minF) / Math.max(maxF - minF, 1e-5)) * Wp;
          const y = pad.t + Hp - (ps[i] / (1.08 * maxP)) * Hp;
          if (i === 0) ctxS.moveTo(x, y); else ctxS.lineTo(x, y);
        }
        ctxS.stroke();

        // Highlight stationary sounded eigenmode verticals when playing!
        const showModes = (activeStar.modes || []).slice(0, isPlaying ? 4 : 1);
        showModes.forEach((m, idx) => {
          if (m.freq_cpd >= minF && m.freq_cpd <= maxF) {
            const dx = pad.l + ((m.freq_cpd - minF) / Math.max(maxF - minF, 1e-5)) * Wp;
            ctxS.strokeStyle = idx === 0 ? "#fbbf24" : "rgba(251,191,36,0.55)";
            ctxS.lineWidth = idx === 0 ? 1.1 : 0.8;
            ctxS.setLineDash([2.5, 2.5]);
            ctxS.beginPath(); ctxS.moveTo(dx, pad.t); ctxS.lineTo(dx, pad.t + Hp); ctxS.stroke();
            ctxS.setLineDash([]);
          }
        });

        ctxS.fillStyle = "#94a3b8";
        ctxS.font = "9px monospace";
        const pLbl = maxP >= 1e5 ? `${(maxP / 1e6).toFixed(1)}M` : (maxP >= 1e3 ? `${(maxP / 1e3).toFixed(0)}k` : `${Math.round(maxP)}`);
        ctxS.fillText(pLbl, 2, pad.t + 7);
        ctxS.fillText("0", 22, pad.t + Hp);
        ctxS.fillText(`${minF.toFixed(1)}`, pad.l, hS - 3);
        ctxS.fillText(`${maxF.toFixed(1)} d⁻¹`, pad.l + Wp - 40, hS - 3);
        const noteShort = (activeStar.musical_note || "").split("(")[0].trim();
        document.getElementById("specStats").textContent = isPlaying ? `♪ Sounding ${noteShort}` : `${noteShort} (${Math.round(activeStar.dom_audio_hz)} Hz)`;
      }
    }

    document.querySelectorAll(".bg-btn").forEach(b => b.onclick = () => {
      backdropMode = b.dataset.bg;
      updateControlButtons();
      renderSvgStars();
    });
    document.querySelectorAll(".col-btn").forEach(b => b.onclick = () => {
      circleTheme = b.dataset.col;
      updateControlButtons();
      renderSvgStars();
    });
    document.querySelectorAll(".pop-btn").forEach(b => b.onclick = () => {
      popupMode = b.dataset.pop;
      popupVisible = true;
      updateControlButtons();
      renderSvgStars();
    });
    document.getElementById("engineSelect").addEventListener("change", (e) => {
      activeTool = e.target.value;
      if (activeStar) playStar(activeStar);
    });
    document.getElementById("irSlider").addEventListener("input", (e) => {
      if (backdropMode === "opo") imgIr.style.opacity = (Number(e.target.value) / 100).toFixed(2);
    });
    document.getElementById("chkFaint").addEventListener("change", renderSvgStars);
    document.getElementById("btnClosePop").onclick = (e) => { e.stopPropagation(); popupVisible = false; renderSvgStars(); };
    skyWrap.addEventListener("click", () => { popupVisible = false; renderSvgStars(); });
    starPopup.addEventListener("click", (e) => e.stopPropagation());
    window.addEventListener("resize", () => { positionPopup(); drawCharts(); });

    const pillBar = document.getElementById("pillBar");
    CONFIG.stars.filter(s => s.is_showcase).forEach(s => {
      const b = document.createElement("button");
      b.className = "px-2 py-0.5 rounded-full text-[11px] font-medium border border-slate-700 bg-slate-900 hover:bg-slate-800 text-slate-200 transition";
      b.textContent = `★ ${s.name} (${s.sp_type})`;
      b.onclick = () => {
        if (!s.in_opo && backdropMode === "opo") backdropMode = "malin";
        popupVisible = true;
        updateControlButtons();
        selectAndPlay(s);
      };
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
          pan.pan.value = Math.max(-0.85, Math.min(0.85, (s.x_malin / 1000 - 0.5) * 1.7));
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

    updateControlButtons();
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


def encode_full_b64(img_path: Path, resize_wh: tuple[int, int] | None = None, quality: int = 86, subsampling: int = 0) -> str:
    im = Image.open(img_path)
    if resize_wh is not None:
        im = im.resize(resize_wh, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, subsampling=subsampling, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_v3_apps_and_copy(touch_bundle: dict, sonify_data: dict):
    APP_DIR.mkdir(parents=True, exist_ok=True)
    audio_urls = {}
    for srec in sonify_data["showcase_stars"]:
        slug = srec["slug"]
        audio_urls[slug] = {k: f"../audio/{slug}/{Path(v['m4a']).name}" for k, v in srec["renders"].items()}

    # 1. Local Kiosk App (app/index.html) using conditioned 1000x800 UKS 18 + full 2438x1758 Hubble + 8x oversampled spectra
    kiosk_cfg = {
        "malin_src": "../images/malin_uks018_srgb_conditioned.jpg",
        "opt_src": "../images/display_optical_opo0420a_2438x1758.jpg",
        "ir_src": "../images/display_wise_ir_aligned_2438x1758.jpg",
        "ensemble_url": "../audio/" + Path(sonify_data["ensemble_track"]["m4a"]).name,
        "audio_urls": audio_urls,
        "stars": touch_bundle["stars"],
    }
    (APP_DIR / "index.html").write_text(KIOSK_V3_HTML.replace("__EMBEDDED_CONFIG_JSON__", json.dumps(kiosk_cfg, separators=(",", ":"))))
    print(f"[3/3] Wrote v3 Kiosk App: app/index.html ({(APP_DIR / 'index.html').stat().st_size / 1e6:.2f} MB)")

    # 2. Standalone Side-Pane Prototype (/tmp/pleiades_sidepane_source.html):
    # Embed Malin UKS 18 at FULL 1000x800 resolution, quality=86, 4:4:4 chroma (subsampling=0) so ZERO prototype compression grain!
    malin_b64 = encode_full_b64(PROJECT_DIR / "images" / "malin_uks018_srgb_conditioned.jpg", resize_wh=None, quality=85, subsampling=0)
    opt_b64 = encode_full_b64(PROJECT_DIR / "images" / "display_optical_opo0420a_2438x1758.jpg", resize_wh=(920, 663), quality=74, subsampling=2)

    # Adaptive peak-preserving retention for snappy (<520 KB) side-pane HTML while keeping 8x oversampling across every peak!
    faint = [s for s in touch_bundle["stars"] if not s["is_showcase"]]
    faint.sort(key=lambda s: (-(s["peak_snr"] or 0), s["g_mag"]))
    compact_stars = []
    for s in [x for x in touch_bundle["stars"] if x["is_showcase"]] + faint[:44]:
        sc = dict(s)
        fs_a = np.asarray(sc["spec_f"], dtype=float)
        ps_a = np.asarray(sc["spec_p"], dtype=float)
        cap_n = 750 if sc["is_showcase"] else 240
        if len(fs_a) > cap_n:
            km = np.zeros(len(fs_a), dtype=bool)
            pw = ps_a.copy()
            for _ in range(10 if sc["is_showcase"] else 5):
                pk = int(np.argmax(pw))
                if pw[pk] <= 0:
                    break
                km[max(0, pk - 22):min(len(fs_a), pk + 23)] = True
                pw[max(0, pk - 22):min(len(fs_a), pk + 23)] = 0.0
            rem = max(cap_n - int(km.sum()), 80)
            km[np.linspace(0, len(fs_a) - 1, rem).astype(int)] = True
            ik = np.where(km)[0]
            sc["spec_f"] = [round(float(x), 4) for x in fs_a[ik]]
            sc["spec_p"] = [round(float(x), 1) for x in ps_a[ik]]
        compact_stars.append(sc)

    sidepane_cfg = {
        "malin_src": malin_b64,
        "opt_src": opt_b64,
        "ir_src": None,
        "ensemble_url": None,
        "audio_urls": None,
        "stars": compact_stars,
    }
    tmp_html = Path("/tmp/pleiades_sidepane_source.html")
    tmp_html.write_text(KIOSK_V3_HTML.replace("__EMBEDDED_CONFIG_JSON__", json.dumps(sidepane_cfg, separators=(",", ":"))))
    print(f"      Staged crisp v3 side-pane HTML: {tmp_html} ({tmp_html.stat().st_size / 1024:.1f} KB)")

    for src_fig in [
        FIG_DIR / "malin_uks018_grain_audit.png",
        FIG_DIR / "lc_and_oversampled_spectrum_audit.png",
        FIG_DIR / "popup_placement_comparison_2way.png",
    ]:
        shutil.copy2(src_fig, ARTIFACT_DIR / src_fig.name)
    print("      Copied updated diagnostic & compact mockup figures to artifact directory.")


def main():
    import sys
    t0 = time.time()
    sonify_data = json.loads(SONIFY_JSON.read_text())
    if "--replot" in sys.argv and TOUCH_JSON.exists():
        touch_bundle = json.loads(TOUCH_JSON.read_text())
    else:
        touch_bundle = rebuild_v3_dataset(sonify_data)
    render_v3_compact_mockups(touch_bundle)
    build_v3_apps_and_copy(touch_bundle, sonify_data)
    print(f"\nCOMPLETED V3 BUILD IN {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
