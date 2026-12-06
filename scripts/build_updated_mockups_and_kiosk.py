#!/usr/bin/env python3
"""
Build Wave 2 deliverables for Ben Pope's Pleiades K2 & TESS Outreach Touchscreen:
  1. Fix label spacing on `figures/tool_comparison_spectrograms.png`.
  2. Quantify star density across all 4 quadrants & corner popup zones of `opo0420a`
     and David Malin's `UKS 18`, plus luminance/chromatic contrast of White (#FFFFFF),
     Active K-Dwarf Sky Blue (#60A5FA), and Macquarie Red (#A6192E / #D6001C) circles
     against the blue reflection nebula and dark sky background.
  3. Rebuild `catalogs/touchscreen_stars.json` covering all K2/TESS Pleiades members
     inside either `opo0420a` or `UKS 18`, with:
       - Exact sub-pixel TAN coordinates `(x_opo, y_opo)` and `(x_malin, y_malin)`
       - Complete spectral types (`sp_type`: SIMBAD spectroscopic + Gaia DR3 Pecaut &
         Mamajek 2013 photometric backfill so 100% of stars show Name + Spectral Type)
       - Properly detrended, oscillation-resolving light curves (`lc_t`, `lc_y`) and
         max-pooled Lomb-Scargle frequency-domain power spectra (`spec_f`, `spec_p`)
       - Exact Taygeta = Middle C (`alpha_0 = 409.8145 Hz/d^-1`, `[C3, C6]`) parameters.
  4. Render 3 new high-resolution static mockup figures:
       - `figures/circle_colour_comparison_3way.png`
       - `figures/popup_placement_comparison_2way.png`
       - `figures/david_malin_mq_heritage_mockup.png`
     and update `figures/pleiades_touchscreen_wcs_overlay.png`, copying all embedded
     figures into the conversation artifact directory.
  5. Rebuild `app/index.html` (full local kiosk with 45 studio M4A clips) and stage
     `/tmp/pleiades_sidepane_source.html` (compact self-contained side-pane prototype)
     with full-bleed sky view, interactive switches for Backdrop (Hubble DSS2 vs David
     Malin UKS 18 vs WISE IR), Circle Colour (White, Sky Blue, Macquarie Red), Popup
     Placement (Top-Left Low-Density Corner vs Adjacent to Star), and 4 faithful
     3-octave Middle-C waveform engines (zero `astronify` / pitch-glide).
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
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import uniform_filter1d
from scipy.signal import spectrogram
import soundfile as sf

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
NU_TAYGETA = 0.6384        # d^-1 (White, Pope et al. 2017 median Sister)
ALPHA0 = C4_HZ / NU_TAYGETA  # 409.8145 Hz / d^-1

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def freq_to_note_str(f_hz: float) -> str:
    midi_exact = 69.0 + 12.0 * np.log2(max(f_hz, 1.0) / 440.0)
    midi_near = int(round(midi_exact))
    cents = (midi_exact - midi_near) * 100.0
    name = NOTE_NAMES[midi_near % 12]
    octave = (midi_near // 12) - 1
    return f"{name}{octave} ({cents:+.0f}c)"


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
    """Pecaut & Mamajek (2013) Gaia (BP - RP)_0 main-sequence spectral type for Pleiades (E(BP-RP) ~ 0.055)."""
    if bp_rp is not None and np.isfinite(bp_rp):
        c0 = float(bp_rp) - 0.055
    elif g_mag is not None and np.isfinite(g_mag):
        # Rough cluster main-sequence fallback at d = 136.2 pc (DM = 5.67)
        mg = float(g_mag) - 5.67
        c0 = 0.22 * mg - 0.15
    else:
        return "K-type Member"

    # (max_c0, spectral_type)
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
            "Alcyone": "Alcyone (η Tau)",
            "Atlas": "Atlas (27 Tau)",
            "Electra": "Electra (17 Tau)",
            "Maia": "Maia (20 Tau)",
            "Merope": "Merope (23 Tau)",
            "Taygeta": "Taygeta (19 Tau)",
            "Pleione": "Pleione (28 Tau)",
            "Celaeno": "Celaeno (16 Tau)",
            "Sterope": "Asterope (21 Tau)",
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
        elif auth == "K2SC" and "flux" in cols:
            f = np.asarray(data[cols["flux"]], dtype=float)
            m = np.isfinite(t) & np.isfinite(f)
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


def detrend_lc(t: np.ndarray, y: np.ndarray, regime: str, is_maia: bool = False) -> np.ndarray:
    if "SPB" in regime or "Bright B/A" in regime or "Scuti" in regime:
        win_d = 2.0 if "Scuti" in regime else 9.0
        dt = float(np.median(np.diff(t)))
        n_win = max(int(round(win_d / max(dt, 1e-4))), 15)
        t_u = np.arange(t[0], t[-1], dt)
        y_u = np.interp(t_u, t, y)
        trend_u = uniform_filter1d(y_u, size=n_win, mode="nearest")
        return y - np.interp(t, t_u, trend_u)
    yc = y.copy()
    for gi in np.where(np.diff(t) > 0.45)[0]:
        yc[gi + 1:] -= (np.median(yc[gi + 1:min(len(yc), gi + 26)]) - np.median(yc[max(0, gi - 25):gi + 1]))
    deg = 2 if is_maia else 1
    return yc - np.polyval(np.polyfit(t - t[0], yc, deg), t - t[0])


# =========================================================================
# 1. Re-plot figures/tool_comparison_spectrograms.png with crisp non-overlapping labels
# =========================================================================
def fix_spectrogram_figure(sonify_data: dict):
    by_name = {r["name"]: r["renders"] for r in sonify_data["showcase_stars"]}
    fig, axes = plt.subplots(4, 4, figsize=(16.8, 11.4), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.18, wspace=0.07)
    fig.patch.set_facecolor("white")

    eng_cols = [
        ("faithful_modal_linear", "1. Coherent Modal (Linear)"),
        ("faithful_modal_perceptual", "2. Coherent Modal (Perceptual)"),
        ("strauss_spectralizer_3oct", "3. STRAUSS Spectralizer (IFFT)"),
        ("phase_vocoder_waveform", "4. Phase-Vocoded Waveform"),
    ]
    star_rows = [
        ("Atlas", "Atlas (B8III)\n0.412 d⁻¹ → E3 (8va 0)\nAudio Freq [Hz]"),
        ("Taygeta", "Taygeta (B6IV)\n0.638 d⁻¹ → Middle C4\nAudio Freq [Hz]"),
        ("Merope", "Merope (B6IVe)\n2.049 d⁻¹ → G#5 (8va 0)\nAudio Freq [Hz]"),
        ("V650 Tau", "V650 Tau (A3Van)\n32.64 d⁻¹ → G#3 (8va −6)\nAudio Freq [Hz]"),
    ]
    im_last = None
    for ri, (sk, slbl) in enumerate(star_rows):
        for ci, (ek, elbl) in enumerate(eng_cols):
            ax = axes[ri, ci]
            dw, srw = sf.read(by_name[sk][ek]["wav"], always_2d=True)
            f_sp, t_sp, Sxx = spectrogram(dw.mean(axis=1), fs=srw, nperseg=4096, noverlap=3072)
            fm = (f_sp >= 80.0) & (f_sp <= 1280.0)
            S_db = 10.0 * np.log10(np.maximum(Sxx[fm, :], 1e-14))
            vmax = float(np.percentile(S_db, 99.7))
            im_last = ax.pcolormesh(t_sp, f_sp[fm], S_db - vmax, vmin=-65.0, vmax=0.0, cmap="magma", shading="auto")
            for fh_line, ls_st in [(C3_HZ, "--"), (C4_HZ, ":"), (C6_HZ, "--")]:
                ax.axhline(fh_line, color="#38bdf8", lw=0.95, ls=ls_st, alpha=0.82)
            if ri == 0:
                ax.set_title(elbl, fontsize=10.2, fontweight="bold", pad=8)
            if ci == 0:
                ax.set_ylabel(slbl, fontsize=8.6, fontweight="bold", labelpad=6)
            if ri == 3:
                ax.set_xlabel("Playback Time [s]", fontsize=9.6)

    cbar = fig.colorbar(im_last, ax=axes.ravel().tolist(), pad=0.016, aspect=36)
    cbar.set_label("Normalized Power [dB re peak]  (Cyan guides: C3 = 131 Hz, Middle C4 = 262 Hz, C6 = 1047 Hz)", fontsize=9.8)
    fig.suptitle(
        "Faithful Waveform Transposition Across 4 Non-Pitch-Glide Engines — Strictly Confined to 3 Musical Octaves [C3, C6]",
        fontsize=12.4, fontweight="bold", y=0.965,
    )
    out_p = FIG_DIR / "tool_comparison_spectrograms.png"
    fig.savefig(out_p, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[1/5] Regenerated {out_p.name} with non-overlapping labels.")


# =========================================================================
# 2. Quantify Quadrant Star Density & Rebuild Touchscreen Dataset
# =========================================================================
def build_updated_touchscreen_dataset(sonify_data: dict) -> tuple[dict, dict]:
    master = pd.read_csv(MASTER_CSV)
    star_sum = pd.read_csv(STAR_SUMMARY_CSV)
    manifest = pd.read_csv(MANIFEST_CSV)
    disp_wcs = json.loads(REFINED_WCS_JSON.read_text())["display_aligned_2438x1758"]
    malin_wcs = json.loads(MALIN_WCS_JSON.read_text())["malin_uks018_north_up_east_left"]

    cols_add = [c for c in ("gaia_dr3_source_id", "common_name", "hd_id", "hip_id", "in_hr24") if c not in star_sum.columns or c == "gaia_dr3_source_id"]
    merged = star_sum.merge(
        master[cols_add],
        on="gaia_dr3_source_id",
        how="left",
    )
    xo, yo = js_tan_project(merged["ra_deg"].values, merged["dec_deg"].values, disp_wcs)
    xm, ym = js_tan_project(merged["ra_deg"].values, merged["dec_deg"].values, malin_wcs)
    merged["x_opo"], merged["y_opo"] = xo, yo
    merged["x_malin"], merged["y_malin"] = xm, ym
    W_o, H_o = disp_wcs["width"], disp_wcs["height"]
    W_m, H_m = malin_wcs["width"], malin_wcs["height"]
    merged["in_opo"] = (xo >= 18) & (xo <= W_o - 18) & (yo >= 18) & (yo <= H_o - 18)
    merged["in_malin"] = (xm >= 14) & (xm <= W_m - 14) & (ym >= 14) & (ym <= H_m - 14)

    # Quadrant & Corner (36% W x 42% H) Star-Density Audit on opo0420a and UKS 18
    in_o = merged[merged["in_opo"]]
    quads_opo = {
        "Top-Left (NE)": in_o[(in_o["x_opo"] < W_o / 2) & (in_o["y_opo"] < H_o / 2)],
        "Top-Right (NW)": in_o[(in_o["x_opo"] >= W_o / 2) & (in_o["y_opo"] < H_o / 2)],
        "Bottom-Left (SE)": in_o[(in_o["x_opo"] < W_o / 2) & (in_o["y_opo"] >= H_o / 2)],
        "Bottom-Right (SW)": in_o[(in_o["x_opo"] >= W_o / 2) & (in_o["y_opo"] >= H_o / 2)],
    }
    corners_opo = {
        "Top-Left Corner (36%×42%)": in_o[(in_o["x_opo"] < 0.36 * W_o) & (in_o["y_opo"] < 0.42 * H_o)],
        "Top-Right Corner (36%×42%)": in_o[(in_o["x_opo"] > 0.64 * W_o) & (in_o["y_opo"] < 0.42 * H_o)],
        "Bottom-Left Corner (36%×42%)": in_o[(in_o["x_opo"] < 0.36 * W_o) & (in_o["y_opo"] > 0.58 * H_o)],
        "Bottom-Right Corner (36%×42%)": in_o[(in_o["x_opo"] > 0.64 * W_o) & (in_o["y_opo"] > 0.58 * H_o)],
    }
    in_m = merged[merged["in_malin"]]
    quads_malin = {
        "Top-Left (NE)": in_m[(in_m["x_malin"] < W_m / 2) & (in_m["y_malin"] < H_m / 2)],
        "Top-Right (NW)": in_m[(in_m["x_malin"] >= W_m / 2) & (in_m["y_malin"] < H_m / 2)],
        "Bottom-Left (SE)": in_m[(in_m["x_malin"] < W_m / 2) & (in_m["y_malin"] >= H_m / 2)],
        "Bottom-Right (SW)": in_m[(in_m["x_malin"] >= W_m / 2) & (in_m["y_malin"] >= H_m / 2)],
    }

    density_stats = {"opo0420a_quadrants": {}, "opo0420a_corners": {}, "malin_quadrants": {}}
    print("\n=== Star Density Audit Across Quadrants & Popup Corners (opo0420a, N=283) ===")
    for qk, df_q in quads_opo.items():
        n_tot = len(df_q)
        n_bright = int((df_q["g_mag"] < 8.0).sum())
        n_sis = int((df_q["g_mag"] < 5.3).sum())
        density_stats["opo0420a_quadrants"][qk] = {"total": n_tot, "bright_G_lt_8": n_bright, "seven_sisters": n_sis}
        print(f"  Quadrant {qk:18s}: {n_tot:3d} K2/TESS stars | {n_bright:2d} bright (G<8) | {n_sis} Seven Sisters")
    for ck, df_c in corners_opo.items():
        n_tot = len(df_c)
        n_bright = int((df_c["g_mag"] < 8.0).sum())
        n_sis = int((df_c["g_mag"] < 5.3).sum())
        density_stats["opo0420a_corners"][ck] = {"total": n_tot, "bright_G_lt_8": n_bright, "seven_sisters": n_sis}
        print(f"  Popup {ck:28s}: {n_tot:3d} K2/TESS stars | {n_bright:2d} bright (G<8) | {n_sis} Seven Sisters")
    for qk, df_q in quads_malin.items():
        density_stats["malin_quadrants"][qk] = {
            "total": int(len(df_q)),
            "bright_G_lt_8": int((df_q["g_mag"] < 8.0).sum()),
            "seven_sisters": int((df_q["g_mag"] < 5.3).sum()),
        }

    # Classify regimes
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

    # Keep every star inside opo0420a OR inside Malin UKS 18 OR showcase
    sub_df = merged[merged["in_opo"] | merged["in_malin"] | merged["tic_id"].isin(showcase_by_tic.keys())].sort_values("g_mag")

    touch_stars = []
    for _, row in sub_df.iterrows():
        tic_i = int(row["tic_id"])
        is_show = tic_i in showcase_by_tic
        srec = showcase_by_tic.get(tic_i)
        regime = row["regime"]

        # Clean name & guaranteed spectral type
        if is_show:
            disp_name = clean_star_display_name(row["main_id"], srec["name"] if srec["name"] != "Active K Dwarf" else "", row["hd_id"], row["epic_id"], tic_i)
            if srec["name"] == "Active K Dwarf":
                disp_name = f"EPIC {int(row['epic_id'])} (Active K Dwarf)"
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

        # Load best light curve for crisp un-aliased time series & max-pooled power spectrum
        lc_path, lc_auth = "", ""
        if is_show:
            rows_m = manifest[manifest["tic_id"] == tic_i]
            if srec["dataset"].startswith("K2"):
                k2_r = rows_m[rows_m["mission_group"] == "K2"]
                r_use = k2_r[k2_r["author"] == "HALO"].iloc[0] if "HALO" in k2_r["author"].values else k2_r.iloc[0]
                tl, yl_raw = load_fits_lc(r_use["local_path"], r_use["author"])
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
            if "Scuti" in regime and first_tess:
                lc_path, lc_auth = first_tess, row["best_tess_author"]
            if lc_path and Path(lc_path).exists():
                tl, yl_raw = load_fits_lc(lc_path, lc_auth)
            else:
                tl, yl_raw = np.array([]), np.array([])

        lc_t, lc_y, spec_f, spec_p, modes_compact = [], [], [], [], []
        if len(tl) >= 40:
            yl = detrend_lc(tl, yl_raw, regime, is_maia=(short_name == "Maia"))
            span_l = float(tl[-1] - tl[0])
            if "Scuti" in regime:
                w_len = min(1.8, span_l)
            elif "Eclipsing" in regime:
                w_len = min(7.6, span_l)
            elif short_name == "Maia":
                w_len = min(32.0, span_l)
            else:
                w_len = min(14.0, span_l)

            # Pick a contiguous continuous segment (avoiding TESS mid-sector downlink gaps)
            t0_seg = float(tl[0])
            if not is_show or not srec["dataset"].startswith("K2"):
                # Find start of longest continuous block
                gaps = np.where(np.diff(tl) > 0.5)[0]
                starts = np.r_[0, gaps + 1]
                ends = np.r_[gaps, len(tl) - 1]
                best_b = int(np.argmax(tl[ends] - tl[starts]))
                t0_seg = float(tl[starts[best_b]])

            m_w = (tl >= t0_seg) & (tl <= t0_seg + w_len)
            if m_w.sum() < 30:
                m_w = (tl - tl[0]) <= w_len
                t0_seg = float(tl[0])
            tw_s, yw_s = tl[m_w] - t0_seg, yl[m_w]
            n_keep_lc = 180 if is_show else 110
            idx_ds = np.linspace(0, len(tw_s) - 1, min(n_keep_lc, len(tw_s))).astype(int)
            lc_t = [round(float(x), 4) for x in tw_s[idx_ds]]
            lc_y = [round(float(x), 1) for x in yw_s[idx_ds]]

            # High-res Lomb-Scargle Power Spectrum (max-pooled into display bins so narrow modes never alias!)
            if "Scuti" in regime:
                f_lo, f_hi = 4.0, 58.0
            elif "Eclipsing" in regime:
                f_lo, f_hi = 0.08, 5.6
            elif short_name == "Maia":
                f_lo, f_hi = 0.03, 1.2
            else:
                f_lo, f_hi = 0.06, 3.6

            n_bins = 150 if is_show else 96
            fg_fine = np.linspace(f_lo, f_hi, n_bins * 12)
            ls_s = LombScargle(tl - np.median(tl), yl)
            amp_fine = 2.0 * np.sqrt(np.maximum(ls_s.power(fg_fine, normalization="psd"), 0.0) / len(tl))
            pow_fine = amp_fine ** 2  # Power P(nu) = A(nu)^2 in ppm^2!

            fg_bins = fg_fine.reshape(n_bins, 12).mean(axis=1)
            pow_bins = pow_fine.reshape(n_bins, 12).max(axis=1)
            spec_f = [round(float(x), 4) for x in fg_bins]
            spec_p = [round(float(x), 1) for x in pow_bins]

            if is_show:
                modes_compact = [
                    {
                        "freq_cpd": round(float(m["freq_cpd"]), 5),
                        "amp_ppm": round(float(m["amp_ppm"]), 2),
                        "phase_rad": round(float(m.get("phase_rad", 0.0)), 4),
                    }
                    for m in srec["top_modes"][:8]
                ]
            else:
                amp_work = amp_fine.copy()
                for _ in range(5):
                    pi = int(np.argmax(amp_work))
                    if amp_work[pi] <= 0:
                        break
                    modes_compact.append({
                        "freq_cpd": round(float(fg_fine[pi]), 4),
                        "amp_ppm": round(float(amp_work[pi]), 1),
                        "phase_rad": 0.0,
                    })
                    amp_work[np.abs(fg_fine - fg_fine[pi]) < (f_hi - f_lo) * 0.035] = 0.0

        # Middle-C 3-octave calibration parameters for EVERY star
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
            "bp_rp": round(float(row["bp_rp"]), 2) if pd.notna(row["bp_rp"]) else None,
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
        "density_audit": density_stats,
        "star_count_total": len(touch_stars),
        "star_count_opo": sum(1 for s in touch_stars if s["in_opo"]),
        "star_count_malin": sum(1 for s in touch_stars if s["in_malin"]),
        "stars": touch_stars,
    }
    TOUCH_JSON.write_text(json.dumps(out_bundle, separators=(",", ":")))
    print(
        f"[2/5] Rebuilt {TOUCH_JSON.name}: {len(touch_stars)} total stars "
        f"(opo0420a={out_bundle['star_count_opo']}, Malin UKS 18={out_bundle['star_count_malin']}, "
        f"100% with sp_type; {TOUCH_JSON.stat().st_size / 1e6:.2f} MB)."
    )
    return out_bundle, density_stats


# =========================================================================
# Helper: Draw crisp realistic on-image Popup Card (with inset LC + Power Spectrum)
# =========================================================================
def draw_popup_card_on_axes(
    fig: plt.Figure,
    ax_sky: plt.Axes,
    star: dict,
    box_frac: tuple[float, float, float, float],  # (x0_f, y0_f_from_bottom, w_f, h_f) in ax_sky axes coords!
    accent_hex: str,
    star_xy_px: tuple[float, float],
    canvas_wh: tuple[float, float],
    mode_label: str,
):
    W, H = canvas_wh
    sx_f = star_xy_px[0] / W
    sy_f = 1.0 - (star_xy_px[1] / H)
    bx, by, bw, bh = box_frac

    # Leader line / callout connector in axes fraction coordinates
    anchor_x = bx + bw if sx_f > bx + bw / 2 else bx
    anchor_y = np.clip(sy_f, by + 0.12 * bh, by + 0.88 * bh)
    ax_sky.plot(
        [anchor_x, sx_f], [anchor_y, sy_f],
        transform=ax_sky.transAxes,
        color=accent_hex, lw=1.6, ls="--" if "Corner" in mode_label else "-", alpha=0.92, zorder=18,
    )

    # Dark translucent card background on ax_sky
    card_bg = patches.FancyBboxPatch(
        (bx, by), bw, bh,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        transform=ax_sky.transAxes,
        facecolor="#0b1120", edgecolor=accent_hex, linewidth=2.0, alpha=0.93, zorder=20,
    )
    ax_sky.add_patch(card_bg)

    # Header text: Star Name + Spectral Type + Musical Note
    ax_sky.text(
        bx + 0.038 * bw, by + bh - 0.048,
        f"{star['full_name']}  ·  {star['sp_type']}",
        transform=ax_sky.transAxes, color="#ffffff", fontsize=9.3, fontweight="bold", zorder=22,
    )
    oct_lbl = f"8va {star['octave_shift_m']:+d}" if star["octave_shift_m"] != 0 else "8va 0"
    note_short = star["musical_note"].split("(")[0].strip()
    ax_sky.text(
        bx + 0.038 * bw, by + bh - 0.088,
        f"{star['mission_tag']} · G={star['g_mag']:.2f} · ν₁={star['dom_freq_cpd']:.3f} d⁻¹ → {star['dom_audio_hz']:.1f} Hz ({note_short}, {oct_lbl})",
        transform=ax_sky.transAxes, color="#cbd5e1", fontsize=6.9, zorder=22,
    )

    # Two inset axes inside ax_sky: Light Curve (top) & Power Spectrum (bottom) with generous vertical gap
    pad_l, pad_r = 0.115 * bw, 0.045 * bw
    ix = bx + pad_l
    iw = bw - pad_l - pad_r
    ih = 0.242 * bh

    ax_lc = ax_sky.inset_axes([ix, by + 0.475 * bh, iw, ih], zorder=23)
    ax_sp = ax_sky.inset_axes([ix, by + 0.082 * bh, iw, ih], zorder=23)

    for iax in (ax_lc, ax_sp):
        iax.set_facecolor("#060b16")
        for spn in iax.spines.values():
            spn.set_color("#334155")
            spn.set_linewidth(0.8)
        iax.tick_params(colors="#cbd5e1", labelsize=6.5, length=2.2, pad=1.2)

    # Plot Light Curve
    ts = np.asarray(star["lc_t"], dtype=float)
    ys = np.asarray(star["lc_y"], dtype=float)
    ax_lc.axhline(0.0, color="#475569", lw=0.6, ls=":")
    lc_col = "#f8fafc" if accent_hex.upper() == "#FFFFFF" else ("#fca5a5" if "D6001C" in accent_hex.upper() or "A6192E" in accent_hex.upper() else "#93c5fd")
    ax_lc.plot(ts, ys, color=lc_col, lw=1.15)
    t_ph = ts[0] + 0.38 * (ts[-1] - ts[0])
    ax_lc.axvline(t_ph, color="#fbbf24", lw=1.2, alpha=0.95)
    ax_lc.set_xlim(ts[0], ts[-1])
    ax_lc.set_title("Light Curve ΔF/F [ppm] vs Time [d]", color="#e2e8f0", fontsize=7.0, fontweight="bold", pad=2.5, loc="left")

    # Plot Frequency-Domain Power Spectrum P(nu) [ppm^2]
    fs = np.asarray(star["spec_f"], dtype=float)
    ps = np.asarray(star["spec_p"], dtype=float) / 1e4  # in 10^4 ppm^2 for compact y ticks
    nu_c3 = C3_HZ / star["alpha_hz_per_cpd"]
    nu_c6 = C6_HZ / star["alpha_hz_per_cpd"]
    nu_c4 = C4_HZ / star["alpha_hz_per_cpd"]
    ax_sp.axvspan(max(fs[0], nu_c3), min(fs[-1], nu_c6), color="#1e3a8a", alpha=0.28)
    if fs[0] <= nu_c4 <= fs[-1]:
        ax_sp.axvline(nu_c4, color="#38bdf8", lw=0.85, ls=":", alpha=0.9)
    ax_sp.fill_between(fs, 0.0, ps, color="#38bdf8", alpha=0.28)
    ax_sp.plot(fs, ps, color="#38bdf8", lw=1.15)
    ax_sp.axvline(star["dom_freq_cpd"], color="#fbbf24", lw=1.0, ls="--", alpha=0.95)
    ax_sp.set_xlim(fs[0], fs[-1])
    ax_sp.set_ylim(0, max(ps.max() * 1.15, 0.01))
    ax_sp.set_title("Power P(ν) [10⁴ ppm²] vs Freq [d⁻¹] ([C3–C6] shaded)", color="#e2e8f0", fontsize=6.8, fontweight="bold", pad=2.5, loc="left")


def draw_uniform_star_circles(ax: plt.Axes, stars: list[dict], x_key: str, y_key: str, hex_col: str, scale_r: float = 1.0, active_tic: int | None = None):
    for s in reversed(stars):
        x, y = s[x_key], s[y_key]
        is_sh = s["is_showcase"]
        s_area = (185.0 if is_sh else max(18.0, (15.5 - 0.85 * s["g_mag"]) ** 2)) * scale_r
        lw = (2.1 if is_sh else 1.15) * np.sqrt(scale_r)
        # Subtle dark contrast under-halo so White pops over saturated star cores and Red pops over dark sky
        ax.scatter([x], [y], s=s_area * 1.18, facecolors="none", edgecolors="#050811", linewidths=lw + 1.3, alpha=0.68, zorder=7)
        ax.scatter([x], [y], s=s_area, facecolors="none", edgecolors=hex_col, linewidths=lw, alpha=0.95 if is_sh else 0.84, zorder=8)
        if active_tic is not None and s["tic_id"] == active_tic:
            ax.scatter([x], [y], s=s_area * 2.35, facecolors="none", edgecolors="#fbbf24", linewidths=2.4, zorder=15)
            ax.scatter([x], [y], s=s_area * 3.55, facecolors="none", edgecolors=hex_col, linewidths=1.3, linestyles="--", alpha=0.9, zorder=14)


# =========================================================================
# 3. Render the 3 Mockup Figures + Updated WCS Overlay
# =========================================================================
def render_all_mockup_figures(touch_bundle: dict, density_stats: dict):
    opo_img = np.asarray(Image.open(PROJECT_DIR / "images" / "display_optical_opo0420a_2438x1758.jpg"))
    malin_img = np.asarray(Image.open(PROJECT_DIR / "images" / "malin_uks018_north_up_east_left.jpg"))
    H_o, W_o = opo_img.shape[:2]
    H_m, W_m = malin_img.shape[:2]

    opo_stars = [s for s in touch_bundle["stars"] if s["in_opo"]]
    malin_stars = [s for s in touch_bundle["stars"] if s["in_malin"]]

    # Quantify colour contrast of the 3 circle colours against actual annular backgrounds around the 283 stars
    rgb_targets = {
        "White (#FFFFFF)": np.array([255.0, 255.0, 255.0]),
        "Active K-Dwarf Sky Blue (#60A5FA)": np.array([96.0, 165.0, 250.0]),
        "Macquarie Bright Red (#D6001C)": np.array([214.0, 0.0, 28.0]),
        "Macquarie Primary Red (#A6192E)": np.array([166.0, 25.0, 46.0]),
    }
    print("\n=== Chromatic ΔRGB Contrast Against Merope/Alcyone Blue Reflection Nebula vs Dark Sky ===")
    neb_patches, sky_patches = [], []
    for s in opo_stars:
        ix, iy = int(round(s["x_opo"])), int(round(s["y_opo"]))
        patch = opo_img[max(0, iy - 16):min(H_o, iy + 17), max(0, ix - 16):min(W_o, ix + 17)].reshape(-1, 3).astype(float)
        med_rgb = np.median(patch, axis=0)
        if med_rgb[2] > 75.0:  # inside bright blue reflection nebulosity
            neb_patches.append(med_rgb)
        else:
            sky_patches.append(med_rgb)
    neb_arr, sky_arr = np.array(neb_patches), np.array(sky_patches)
    for cname, crgb in rgb_targets.items():
        d_neb = float(np.median(np.linalg.norm(neb_arr - crgb, axis=1)))
        d_sky = float(np.median(np.linalg.norm(sky_arr - crgb, axis=1)))
        print(f"  {cname:35s} | ΔRGB vs Blue Nebula (N={len(neb_arr)}): {d_neb:5.1f} | ΔRGB vs Dark Sky (N={len(sky_arr)}): {d_sky:5.1f}")

    # ---------------------------------------------------------------------
    # FIGURE A: 3-Way Uniform Star Circle Colour Mockup (White vs Sky Blue vs Macquarie Red)
    # ---------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.9))
    fig.subplots_adjust(wspace=0.055, top=0.82, bottom=0.04)
    fig.patch.set_facecolor("#070b14")

    palettes = [
        ("Option 1: Crisp White (#FFFFFF)", "#FFFFFF", "Highest luminance contrast on dark sky;\nslightly softer against saturated white star cores"),
        ("Option 2: Active K-Dwarf Blue (#60A5FA)", "#60A5FA", "Harmonious astrophotography tone;\nlower chromatic separation over blue nebulosity"),
        ("Option 3: Macquarie Red (#D6001C / #A6192E)", "#D6001C", "Strongest opponent-colour pop over blue nebula\n+ Macquarie University brand identity"),
    ]
    # Zoom inset box around Merope + NGC 1435 blue reflection nebula + nearby cluster dwarfs
    zx0, zx1, zy0, zy1 = 1230, 1660, 1060, 1420

    for ax, (title_str, hex_c, sub_note) in zip(axes, palettes):
        ax.imshow(opo_img, origin="upper", extent=[0, W_o, H_o, 0])
        draw_uniform_star_circles(ax, opo_stars, "x_opo", "y_opo", hex_c, scale_r=0.72)

        # Label the 7 Sisters minimally
        for s in opo_stars:
            if s["name"] in ("Alcyone", "Atlas", "Pleione", "Merope", "Maia", "Taygeta", "Electra"):
                dx = -28 if s["name"] == "Electra" else 26
                ha = "right" if s["name"] == "Electra" else "left"
                dy = 26 if s["name"] in ("Atlas", "Merope") else -20
                ax.text(
                    s["x_opo"] + dx, s["y_opo"] + dy, s["name"],
                    color="white", fontsize=8.3, fontweight="bold", ha=ha, va="center",
                    bbox=dict(boxstyle="round,pad=0.16", fc="#070b14", ec=hex_c, lw=0.9, alpha=0.82), zorder=12,
                )

        # Add zoomed inset in Top-Left corner showing Merope's bright blue nebula contrast!
        ax.add_patch(patches.Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, edgecolor=hex_c, lw=1.2, ls="--", zorder=11))
        ins = ax.inset_axes([0.03, 0.62, 0.36, 0.34], zorder=20)
        ins.imshow(opo_img, origin="upper", extent=[0, W_o, H_o, 0])
        ins_stars = [s for s in opo_stars if zx0 <= s["x_opo"] <= zx1 and zy0 <= s["y_opo"] <= zy1]
        draw_uniform_star_circles(ins, ins_stars, "x_opo", "y_opo", hex_c, scale_r=1.15)
        ins.set_xlim(zx0, zx1)
        ins.set_ylim(zy1, zy0)
        ins.set_xticks([]); ins.set_yticks([])
        for spn in ins.spines.values():
            spn.set_color(hex_c); spn.set_linewidth(1.8)
        ins.set_title("Zoom: Merope Nebula Contrast", color="white", fontsize=7.5, fontweight="bold", pad=2.5, backgroundcolor="#070b14")

        ax.set_xlim(0, W_o); ax.set_ylim(H_o, 0)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title_str, color="white", fontsize=11.2, fontweight="bold", pad=26)
        ax.text(0.5, 1.015, sub_note, transform=ax.transAxes, color="#cbd5e1", fontsize=7.6, ha="center", va="bottom")

    fig.suptitle(
        "Uniform Star Circle Colour Mockup — 283 K2 & TESS Pleiades Members on NASA/ESA Hubble DSS2 (East Left, North Up)",
        color="white", fontsize=13.0, fontweight="bold", y=0.965,
    )
    fig_col_path = FIG_DIR / "circle_colour_comparison_3way.png"
    fig.savefig(fig_col_path, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"[3/5] Rendered {fig_col_path.name}")

    # ---------------------------------------------------------------------
    # FIGURE B: 2-Way On-Image Popup Placement Mockup (Top-Left Low-Density Corner vs Adjacent to Star)
    # ---------------------------------------------------------------------
    taygeta = next(s for s in opo_stars if s["name"] == "Taygeta")
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(18.4, 7.6))
    fig.subplots_adjust(wspace=0.04, top=0.87, bottom=0.05)
    fig.patch.set_facecolor("#070b14")

    # Left: Mode 1 — Top-Left Low-Density Corner HUD
    ax_l.imshow(opo_img, origin="upper", extent=[0, W_o, H_o, 0])
    draw_uniform_star_circles(ax_l, opo_stars, "x_opo", "y_opo", "#FFFFFF", scale_r=0.82, active_tic=taygeta["tic_id"])
    draw_popup_card_on_axes(
        fig, ax_l, taygeta,
        box_frac=(0.025, 0.49, 0.44, 0.48),
        accent_hex="#38bdf8",
        star_xy_px=(taygeta["x_opo"], taygeta["y_opo"]),
        canvas_wh=(W_o, H_o),
        mode_label="Top-Left Corner",
    )
    q_ne = density_stats["opo0420a_corners"]["Top-Left Corner (36%×42%)"]
    ax_l.text(
        0.025, 0.03,
        f"NE Corner Audit: {q_ne['total']} faint stars, {q_ne['seven_sisters']} Seven Sisters (lowest bright-star density in frame)",
        transform=ax_l.transAxes, color="#e2e8f0", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.28", fc="#0b1120", ec="#475569", alpha=0.88), zorder=25,
    )
    ax_l.set_xlim(0, W_o); ax_l.set_ylim(H_o, 0); ax_l.set_xticks([]); ax_l.set_yticks([])
    ax_l.set_title(
        "Layout A: Top-Left Corner Popup (Pinned Over Sparse North-East Sky)",
        color="white", fontsize=11.5, fontweight="bold", pad=10,
    )

    # Right: Mode 2 — Overlaid Adjacent to Touched Star
    ax_r.imshow(opo_img, origin="upper", extent=[0, W_o, H_o, 0])
    draw_uniform_star_circles(ax_r, opo_stars, "x_opo", "y_opo", "#FFFFFF", scale_r=0.82, active_tic=taygeta["tic_id"])
    # Place adjacent to Taygeta (Taygeta is at x_f = 0.776, y_f_from_bottom = 0.817 -> place immediately left of Taygeta!)
    draw_popup_card_on_axes(
        fig, ax_r, taygeta,
        box_frac=(0.295, 0.46, 0.44, 0.48),
        accent_hex="#fbbf24",
        star_xy_px=(taygeta["x_opo"], taygeta["y_opo"]),
        canvas_wh=(W_o, H_o),
        mode_label="Adjacent Overlay",
    )
    ax_r.text(
        0.025, 0.03,
        "Adjacent Callout: Tracks finger touch directly; auto-flips left/right near frame edges",
        transform=ax_r.transAxes, color="#e2e8f0", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.28", fc="#0b1120", ec="#475569", alpha=0.88), zorder=25,
    )
    ax_r.set_xlim(0, W_o); ax_r.set_ylim(H_o, 0); ax_r.set_xticks([]); ax_r.set_yticks([])
    ax_r.set_title(
        "Layout B: Adjacent-to-Star Overlay Popup (Floating Beside Touched Star)",
        color="white", fontsize=11.5, fontweight="bold", pad=10,
    )

    fig.suptitle(
        "Interactive Star-Touch Popup Mockups — Showing Name, Spectral Type, Light Curve & Power Spectrum (Taygeta = Middle C4)",
        color="white", fontsize=12.8, fontweight="bold", y=0.965,
    )
    fig_pop_path = FIG_DIR / "popup_placement_comparison_2way.png"
    fig.savefig(fig_pop_path, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"[4/5] Rendered {fig_pop_path.name}")

    # ---------------------------------------------------------------------
    # FIGURE C: Institutional Backdrop Comparison — NASA/ESA Hubble Default vs David Malin UKS 18 (Macquarie / AAO-MQ)
    # ---------------------------------------------------------------------
    atlas = next(s for s in malin_stars if s["name"] == "Atlas")
    fig, (ax_h, ax_m) = plt.subplots(1, 2, figsize=(18.6, 8.0))
    fig.subplots_adjust(wspace=0.045, top=0.86, bottom=0.06)
    fig.patch.set_facecolor("#070b14")

    # Left: Default NASA/ESA Hubble (opo0420a)
    ax_h.imshow(opo_img, origin="upper", extent=[0, W_o, H_o, 0])
    draw_uniform_star_circles(ax_h, opo_stars, "x_opo", "y_opo", "#FFFFFF", scale_r=0.80, active_tic=atlas["tic_id"])
    draw_popup_card_on_axes(
        fig, ax_h, atlas,
        box_frac=(0.025, 0.50, 0.45, 0.47),
        accent_hex="#38bdf8",
        star_xy_px=(atlas["x_opo"], atlas["y_opo"]),
        canvas_wh=(W_o, H_o),
        mode_label="Top-Left Corner",
    )
    ax_h.text(
        0.02, 0.022,
        "East ← · North ↑ · FOV 1.37° × 0.99° · 283 K2/TESS Stars (WCS 1.35″) · Credit: NASA, ESA & AURA/Caltech (Palomar DSS2)",
        transform=ax_h.transAxes, color="#e2e8f0", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.24", fc="#090d16", ec="#334155", alpha=0.88), zorder=25,
    )
    ax_h.set_xlim(0, W_o); ax_h.set_ylim(H_o, 0); ax_h.set_xticks([]); ax_h.set_yticks([])
    ax_h.set_title(
        "Default Production Backdrop — NASA/ESA Hubble DSS2 Mosaic (opo0420a)",
        color="white", fontsize=11.4, fontweight="bold", pad=10,
    )

    # Right: Macquarie University / AAO-MQ Institutional Heritage Mockup (David Malin UKS 18)
    ax_m.imshow(malin_img, origin="upper", extent=[0, W_m, H_m, 0])
    draw_uniform_star_circles(ax_m, malin_stars, "x_malin", "y_malin", "#D6001C", scale_r=0.78, active_tic=atlas["tic_id"])
    draw_popup_card_on_axes(
        fig, ax_m, atlas,
        box_frac=(0.022, 0.48, 0.43, 0.49),
        accent_hex="#D6001C",
        star_xy_px=(atlas["x_malin"], atlas["y_malin"]),
        canvas_wh=(W_m, H_m),
        mode_label="Top-Left Corner",
    )
    # Macquarie / AAO-MQ Heritage Institutional Ribbon in Top-Right (well right of popup at x <= 0.452)
    ax_m.text(
        0.978, 0.972,
        "MACQUARIE UNIV. · AAO-MQ HERITAGE\n1.2m UK Schmidt (1983 RGB Plates)",
        transform=ax_m.transAxes, color="#ffffff", fontsize=7.2, fontweight="bold", ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.30", fc="#A6192E", ec="#D6D2C4", lw=1.1, alpha=0.94), zorder=25,
    )
    ax_m.text(
        0.02, 0.022,
        f"East ← · North ↑ · FOV 1.84° × 1.47° · {len(malin_stars)} K2/TESS Stars (WCS 0.17 px = 1.14″)\n© Australian Astronomical Observatory / ROE · Photograph by David Malin (UKS 18)",
        transform=ax_m.transAxes, color="#f1f5f9", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.24", fc="#090d16", ec="#A6192E", alpha=0.88), zorder=25,
    )
    ax_m.set_xlim(0, W_m); ax_m.set_ylim(H_m, 0); ax_m.set_xticks([]); ax_m.set_yticks([])
    ax_m.set_title(
        "Macquarie Institutional Heritage Mockup — David Malin AAO / UKST (UKS 18 + Macquarie Red)",
        color="white", fontsize=11.4, fontweight="bold", pad=10,
    )

    fig.suptitle(
        "Touchscreen Backdrop Mockup — NASA/ESA Hubble Default vs David Malin UKS 18 (AAO-MQ Institutional Heritage)",
        color="white", fontsize=12.8, fontweight="bold", y=0.965,
    )
    fig_malin_path = FIG_DIR / "david_malin_mq_heritage_mockup.png"
    fig.savefig(fig_malin_path, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"[5/5] Rendered {fig_malin_path.name}")

    # Also refresh pleiades_touchscreen_wcs_overlay.png with clean uniform White circles + compass + scale bar
    fig, ax = plt.subplots(figsize=(14.5, 10.6))
    fig.patch.set_facecolor("#090d16")
    ax.imshow(opo_img, origin="upper", extent=[0, W_o, H_o, 0])
    draw_uniform_star_circles(ax, opo_stars, "x_opo", "y_opo", "#FFFFFF", scale_r=0.95)
    offsets = {
        "Alcyone": (32, -22), "Atlas": (28, 26), "Pleione": (28, -22),
        "Merope": (30, 26), "Maia": (28, -20), "Taygeta": (28, -18),
        "Electra": (-120, -22), "V650 Tau": (24, -18), "HD 23642": (24, 22),
    }
    for s in opo_stars:
        if s["is_showcase"] and s["name"] in offsets:
            dx, dy = offsets[s["name"]]
            ax.annotate(
                f"{s['name']} ({s['sp_type']})",
                xy=(s["x_opo"], s["y_opo"]), xytext=(s["x_opo"] + dx, s["y_opo"] + dy),
                color="#ffffff", fontsize=9.0, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc="#090d16", ec="#94a3b8", alpha=0.86),
                arrowprops=dict(arrowstyle="-", color="#cbd5e1", lw=0.9), zorder=16,
            )
    bar_px = 600.0 / 2.018
    bx0, by0 = 110, H_o - 95
    ax.plot([bx0, bx0 + bar_px], [by0, by0], color="white", lw=3.0)
    ax.text(bx0 + bar_px / 2, by0 - 22, "10′ (0.40 pc at 136 pc)", color="white", ha="center", fontsize=10, fontweight="bold")
    cx, cy = W_o - 130, H_o - 95
    ax.annotate("", xy=(cx, cy - 85), xytext=(cx, cy), arrowprops=dict(arrowstyle="->", color="white", lw=2.0))
    ax.annotate("", xy=(cx - 85, cy), xytext=(cx, cy), arrowprops=dict(arrowstyle="->", color="white", lw=2.0))
    ax.text(cx, cy - 95, "N", color="white", ha="center", fontsize=10.5, fontweight="bold")
    ax.text(cx - 102, cy + 5, "E", color="white", va="center", fontsize=10.5, fontweight="bold")
    ax.set_xlim(0, W_o); ax.set_ylim(H_o, 0); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(
        "Pleiades (M45) Interactive Touchscreen Sky Map — 283 K2 & TESS Members with Uniform White Circles (Median WCS 1.35″)",
        color="white", fontsize=12.0, fontweight="bold", pad=12,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pleiades_touchscreen_wcs_overlay.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


# =========================================================================
# 4. Full-Bleed On-Image Popup HTML Kiosk & Self-Contained Side-Pane Prototype
# =========================================================================
KIOSK_V2_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Sounds of the Seven Sisters — Pleiades K2 & TESS Interactive Outreach Touchscreen</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    html, body { overscroll-behavior: none; user-select: none; -webkit-user-select: none; }
    .star-hit { cursor: pointer; }
    .star-ring { transition: stroke-width 0.14s ease, opacity 0.14s ease; }
    .star-hit:hover .star-ring { stroke-width: 3.6px !important; opacity: 1 !important; }
    @keyframes pulseTarget {
      0% { transform: scale(0.92); opacity: 0.95; }
      70% { transform: scale(1.65); opacity: 0.18; }
      100% { transform: scale(1.85); opacity: 0; }
    }
    .pulse-ring { animation: pulseTarget 1.75s infinite ease-out; transform-origin: center; transform-box: fill-box; }
    .glass-popup {
      background: rgba(9, 14, 26, 0.91);
      backdrop-filter: blur(12px);
      -webkit-backdrop-filter: blur(12px);
      box-shadow: 0 18px 42px rgba(0, 0, 0, 0.68);
      transition: left 0.18s ease, top 0.18s ease, border-color 0.18s ease;
    }
  </style>
</head>
<body class="bg-[#070b14] text-slate-100 antialiased m-0 p-2.5 md:p-3.5">
  <div class="max-w-[1560px] mx-auto space-y-2.5">
    <!-- Top Header & Mockup Switcher Bar -->
    <div class="bg-slate-900/95 border border-slate-700/80 rounded-xl px-3.5 py-2.5 space-y-2">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div class="flex items-center gap-2.5">
          <span id="mqBadge" class="hidden px-2 py-0.5 rounded bg-[#A6192E] text-white text-[11px] font-bold tracking-wide uppercase">MQ · AAO-MQ Heritage</span>
          <div>
            <h1 class="text-sm md:text-base font-bold tracking-tight text-white">Sounds of the Seven Sisters — Pleiades (M45) K2 &amp; TESS Sonification</h1>
            <p class="text-[11px] text-slate-400">Taygeta median mode (0.638 d⁻¹) = Middle C (261.6 Hz) · All stellar signals confined to 3 musical octaves [C3–C6]</p>
          </div>
        </div>
        <div class="flex flex-wrap items-center gap-1.5 text-xs">
          <button id="btnTour" class="px-3 py-1.5 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold transition">
            ▶ Seven Sisters Chord (E → W)
          </button>
          <button id="btnStop" class="px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-600 font-medium transition">
            ■ Stop
          </button>
        </div>
      </div>

      <!-- Interactive Mockup Controls Row -->
      <div class="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 pt-1 border-t border-slate-800 text-xs">
        <!-- 1. Backdrop Switcher -->
        <div class="flex flex-wrap items-center gap-1.5">
          <span class="text-slate-400 font-medium">Backdrop:</span>
          <button data-bg="opo" class="bg-btn px-2.5 py-1 rounded-md font-medium border transition">NASA/ESA Hubble (Default)</button>
          <button data-bg="malin" class="bg-btn px-2.5 py-1 rounded-md font-medium border transition">David Malin UKS 18 (AAO-MQ)</button>
          <label id="irWrap" class="flex items-center gap-1.5 ml-1 text-[11px] text-slate-300">
            <span>+ WISE IR</span>
            <input id="irSlider" type="range" min="0" max="100" value="0" class="w-20 accent-sky-400" />
          </label>
        </div>

        <!-- 2. Uniform Circle Colour Switcher -->
        <div class="flex flex-wrap items-center gap-1.5">
          <span class="text-slate-400 font-medium">Star Circles:</span>
          <button data-col="white" class="col-btn px-2.5 py-1 rounded-md font-medium border transition flex items-center gap-1.5">
            <span class="inline-block w-2.5 h-2.5 rounded-full border-2 border-white"></span>White
          </button>
          <button data-col="blue" class="col-btn px-2.5 py-1 rounded-md font-medium border transition flex items-center gap-1.5">
            <span class="inline-block w-2.5 h-2.5 rounded-full border-2 border-[#60A5FA]"></span>Sky Blue
          </button>
          <button data-col="mqred" class="col-btn px-2.5 py-1 rounded-md font-medium border transition flex items-center gap-1.5">
            <span class="inline-block w-2.5 h-2.5 rounded-full border-2 border-[#D6001C] bg-[#A6192E]/40"></span>Macquarie Red
          </button>
        </div>

        <!-- 3. Popup Placement Switcher -->
        <div class="flex flex-wrap items-center gap-1.5">
          <span class="text-slate-400 font-medium">Popup:</span>
          <button data-pop="corner" class="pop-btn px-2.5 py-1 rounded-md font-medium border transition">Top-Left Corner</button>
          <button data-pop="adjacent" class="pop-btn px-2.5 py-1 rounded-md font-medium border transition">Adjacent to Star</button>
          <label class="flex items-center gap-1 ml-1 text-[11px] text-slate-300">
            <input id="chkFaint" type="checkbox" checked class="accent-sky-400" />
            <span>All (<span id="starCountLbl">0</span>)</span>
          </label>
        </div>
      </div>
    </div>

    <!-- Full-Bleed Interactive Sky Canvas with Floating Star Popup -->
    <div id="skyWrap" class="relative w-full mx-auto overflow-hidden rounded-xl border border-slate-700/90 bg-black select-none" style="aspect-ratio: 2438 / 1758;">
      <img id="imgPrimary" alt="Pleiades Sky Backdrop" class="absolute inset-0 w-full h-full object-cover pointer-events-none" />
      <img id="imgIr" alt="Pleiades WISE Mid-IR" class="absolute inset-0 w-full h-full object-cover pointer-events-none" style="opacity: 0;" />

      <!-- Interactive SVG Star Layer + Connector Line -->
      <svg id="skySvg" viewBox="0 0 2438 1758" class="absolute inset-0 w-full h-full"></svg>

      <!-- Floating Star Inspection Popup (Top-Left Corner OR Adjacent to Touched Star) -->
      <div id="starPopup" class="glass-popup absolute z-20 w-[330px] sm:w-[395px] rounded-xl border-2 p-3 space-y-2 text-slate-100" style="left: 14px; top: 14px; border-color: #ffffff;">
        <div class="flex items-start justify-between gap-2 border-b border-slate-700/80 pb-1.5">
          <div class="min-w-0">
            <div class="flex items-center gap-1.5 flex-wrap">
              <h2 id="popName" class="text-sm sm:text-base font-bold text-white truncate">Taygeta (19 Tau)</h2>
              <span id="popSpT" class="px-2 py-0.5 rounded bg-slate-800 border border-slate-600 text-amber-300 text-xs font-mono font-semibold">B6IV</span>
            </div>
            <p id="popMeta" class="text-[11px] text-slate-300 mt-0.5 truncate"></p>
          </div>
          <div class="flex items-center gap-1 shrink-0">
            <button id="btnReplay" class="px-2.5 py-1 rounded-md bg-sky-500 hover:bg-sky-400 text-slate-950 text-xs font-bold transition">🔊 Play</button>
            <button id="btnClosePop" title="Hide panel" class="px-2 py-1 rounded-md bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-bold">✕</button>
          </div>
        </div>

        <!-- 4 Faithful Non-Pitch-Glide Waveform Engines -->
        <div class="space-y-1">
          <div class="flex items-center justify-between text-[11px]">
            <span class="text-slate-400 font-medium">Faithful 3-Octave Waveform Engine:</span>
            <span id="engineStatus" class="font-mono text-sky-300">Ready</span>
          </div>
          <div id="toolTabs" class="grid grid-cols-2 sm:grid-cols-4 gap-1 text-[11px]"></div>
        </div>

        <!-- Light Curve Canvas -->
        <div class="space-y-0.5">
          <div class="flex items-center justify-between text-[11px]">
            <span class="font-semibold text-slate-200">Light Curve ΔF/F [ppm]</span>
            <span id="lcStats" class="font-mono text-slate-400"></span>
          </div>
          <canvas id="lcCanvas" width="370" height="104" class="w-full rounded-lg border border-slate-700/80 bg-[#050913]"></canvas>
        </div>

        <!-- Frequency-Domain Power Spectrum Canvas -->
        <div class="space-y-0.5">
          <div class="flex items-center justify-between text-[11px]">
            <span class="font-semibold text-slate-200">Power Spectrum P(ν) [ppm²]</span>
            <span id="specStats" class="font-mono text-amber-300"></span>
          </div>
          <canvas id="specCanvas" width="370" height="104" class="w-full rounded-lg border border-slate-700/80 bg-[#050913]"></canvas>
        </div>
      </div>

      <!-- Bottom-Left Orientation & Institutional Attribution Pill -->
      <div id="creditBar" class="absolute bottom-2 left-2.5 z-10 px-2.5 py-1 rounded-md bg-black/75 border border-slate-700/70 text-[11px] text-slate-200 pointer-events-none">
        East ← · North ↑ · FOV 1.37° × 0.99° · Credit: NASA, ESA &amp; AURA/Caltech (Palomar DSS2)
      </div>
    </div>

    <!-- Quick-Select Showcase Star Bar -->
    <div id="pillBar" class="flex flex-wrap items-center gap-1.5 px-1"></div>
  </div>

  <script>
    const CONFIG = __EMBEDDED_CONFIG_JSON__;

    const C3_HZ = 130.8128, C4_HZ = 261.6256, C6_HZ = 1046.5023;
    const CIRCLE_THEMES = {
      white: { stroke: "#FFFFFF", glow: "rgba(255,255,255,0.20)", label: "White (#FFFFFF)" },
      blue:  { stroke: "#60A5FA", glow: "rgba(96,165,250,0.22)",  label: "Active K-Dwarf Blue (#60A5FA)" },
      mqred: { stroke: "#D6001C", glow: "rgba(166,25,46,0.34)",   label: "Macquarie Red (#D6001C / #A6192E)" }
    };
    const TOOL_DEFS = [
      { id: "faithful_modal_linear",     short: "1. Modal Linear" },
      { id: "faithful_modal_perceptual", short: "2. Perceptual" },
      { id: "strauss_spectralizer_3oct", short: "3. STRAUSS IFFT" },
      { id: "phase_vocoder_waveform",    short: "4. Waveform" }
    ];

    let backdropMode = "opo";      // "opo" | "malin"
    let circleTheme = "white";     // "white" | "blue" | "mqred"
    let popupMode = "corner";      // "corner" | "adjacent"
    let popupVisible = true;
    let activeTool = "faithful_modal_perceptual";
    let activeStar = null;

    let audioCtx = null;
    let activeNodes = [];
    let htmlAudio = null;
    let animId = null;
    let playStartCtxTime = 0;
    let playDurS = 6.0;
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
      if (animId) { cancelAnimationFrame(animId); animId = null; }
      if (htmlAudio) { htmlAudio.pause(); htmlAudio.currentTime = 0; htmlAudio = null; }
      activeNodes.forEach(n => {
        try { if (n.stop) n.stop(); } catch (_) {}
        try { if (n.disconnect) n.disconnect(); } catch (_) {}
      });
      activeNodes = [];
      document.getElementById("engineStatus").textContent = "Stopped";
      drawCharts(0.0, false);
    }

    function updateControlButtons() {
      document.querySelectorAll(".bg-btn").forEach(b => {
        const on = b.dataset.bg === backdropMode;
        b.className = "bg-btn px-2.5 py-1 rounded-md font-medium border transition " +
          (on ? (backdropMode === "malin" ? "bg-[#A6192E] text-white border-[#D6001C]" : "bg-sky-500 text-slate-950 border-sky-400")
              : "bg-slate-800/90 text-slate-300 border-slate-700 hover:bg-slate-700");
      });
      document.querySelectorAll(".col-btn").forEach(b => {
        const on = b.dataset.col === circleTheme;
        b.className = "col-btn px-2.5 py-1 rounded-md font-medium border transition flex items-center gap-1.5 " +
          (on ? "bg-slate-100 text-slate-950 border-white" : "bg-slate-800/90 text-slate-300 border-slate-700 hover:bg-slate-700");
      });
      document.querySelectorAll(".pop-btn").forEach(b => {
        const on = b.dataset.pop === popupMode;
        b.className = "pop-btn px-2.5 py-1 rounded-md font-medium border transition " +
          (on ? "bg-amber-400 text-slate-950 border-amber-300" : "bg-slate-800/90 text-slate-300 border-slate-700 hover:bg-slate-700");
      });

      const isMalin = backdropMode === "malin";
      imgPrimary.src = isMalin ? CONFIG.malin_src : CONFIG.opt_src;
      imgIr.src = CONFIG.ir_src;
      document.getElementById("irWrap").style.display = isMalin ? "none" : "flex";
      if (isMalin) imgIr.style.opacity = "0";
      else imgIr.style.opacity = (Number(document.getElementById("irSlider").value) / 100).toFixed(2);

      const { W, H } = canvasDims();
      skyWrap.style.aspectRatio = `${W} / ${H}`;
      skySvg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      document.getElementById("mqBadge").classList.toggle("hidden", !isMalin);
      document.getElementById("creditBar").innerHTML = isMalin
        ? "East ← · North ↑ · FOV 1.84° × 1.47° (WCS 0.17 px = 1.14″) · © Australian Astronomical Observatory / ROE · Photograph by David Malin (UKS 18)"
        : "East ← · North ↑ · FOV 1.37° × 0.99° (WCS 1.35″) · Credit: NASA, ESA &amp; AURA/Caltech (Palomar DSS2)";

      starPopup.style.borderColor = CIRCLE_THEMES[circleTheme].stroke;
    }

    function renderToolTabs() {
      const wrap = document.getElementById("toolTabs");
      wrap.innerHTML = "";
      TOOL_DEFS.forEach(td => {
        const b = document.createElement("button");
        const on = td.id === activeTool;
        b.className = "px-2 py-1 rounded border text-center font-semibold transition truncate " +
          (on ? "bg-sky-500 text-slate-950 border-sky-300" : "bg-slate-800/90 text-slate-300 border-slate-700 hover:bg-slate-700");
        b.textContent = td.short;
        b.onclick = (e) => {
          e.stopPropagation();
          activeTool = td.id;
          renderToolTabs();
          if (activeStar) playStar(activeStar);
        };
        wrap.appendChild(b);
      });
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
      const popW = starPopup.offsetWidth || 380;
      const popH = starPopup.offsetHeight || 350;

      if (popupMode === "corner" || wrapRect.width < 640) {
        starPopup.style.left = "14px";
        starPopup.style.top = "14px";
      } else {
        const sxPx = (pos.x / W) * wrapRect.width;
        const syPx = (pos.y / H) * wrapRect.height;
        const gap = 26;
        let leftPx = (sxPx < wrapRect.width * 0.53) ? (sxPx + gap) : (sxPx - popW - gap);
        leftPx = Math.max(12, Math.min(wrapRect.width - popW - 12, leftPx));
        let topPx = syPx - popH * 0.45;
        topPx = Math.max(12, Math.min(wrapRect.height - popH - 12, topPx));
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

      // Optional subtle leader line from Top-Left Corner popup to activeStar
      if (activeStar && popupVisible && popupMode === "corner") {
        const ap = starXY(activeStar);
        if (ap.inside) {
          const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
          line.setAttribute("x1", String(Math.min(W * 0.28, ap.x)));
          line.setAttribute("y1", String(Math.min(H * 0.34, ap.y)));
          line.setAttribute("x2", String(ap.x));
          line.setAttribute("y2", String(ap.y));
          line.setAttribute("stroke", theme.stroke);
          line.setAttribute("stroke-width", String(2.0 * scaleK));
          line.setAttribute("stroke-dasharray", `${8 * scaleK} ${6 * scaleK}`);
          line.setAttribute("opacity", "0.65");
          skySvg.appendChild(line);
        }
      }

      [...visibleStars].reverse().forEach(s => {
        const p = starXY(s);
        const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
        g.setAttribute("class", "star-hit");
        const rVis = (s.is_showcase ? 20 : Math.max(6.2, 16.0 - 0.72 * s.g_mag)) * scaleK;

        if (activeStar && activeStar.tic_id === s.tic_id) {
          const pulse = document.createElementNS("http://www.w3.org/2000/svg", "circle");
          pulse.setAttribute("cx", p.x);
          pulse.setAttribute("cy", p.y);
          pulse.setAttribute("r", rVis * 1.55);
          pulse.setAttribute("fill", "none");
          pulse.setAttribute("stroke", "#fbbf24");
          pulse.setAttribute("stroke-width", String(3.4 * scaleK));
          pulse.setAttribute("class", "pulse-ring");
          g.appendChild(pulse);
        }

        // Touch target
        const hit = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        hit.setAttribute("cx", p.x);
        hit.setAttribute("cy", p.y);
        hit.setAttribute("r", Math.max(rVis * 1.9, 26 * scaleK));
        hit.setAttribute("fill", "transparent");
        g.appendChild(hit);

        // Subtle dark outer contrast halo so White & Macquarie Red both read crisply over nebula + cores
        const halo = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        halo.setAttribute("cx", p.x);
        halo.setAttribute("cy", p.y);
        halo.setAttribute("r", rVis);
        halo.setAttribute("fill", "none");
        halo.setAttribute("stroke", "rgba(4,7,15,0.72)");
        halo.setAttribute("stroke-width", String((s.is_showcase ? 5.6 : 3.4) * scaleK));
        g.appendChild(halo);

        // Uniform colour circle!
        const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        c.setAttribute("cx", p.x);
        c.setAttribute("cy", p.y);
        c.setAttribute("r", rVis);
        c.setAttribute("fill", activeStar && activeStar.tic_id === s.tic_id ? theme.glow : "none");
        c.setAttribute("stroke", theme.stroke);
        c.setAttribute("stroke-width", String((s.is_showcase ? 3.2 : 1.75) * scaleK));
        c.setAttribute("opacity", s.is_showcase ? "0.98" : "0.86");
        c.setAttribute("class", "star-ring");
        g.appendChild(c);

        if (s.is_showcase) {
          const txt = document.createElementNS("http://www.w3.org/2000/svg", "text");
          const leftSide = s.name === "Electra" || s.name === "V624 Tau";
          txt.setAttribute("x", p.x + (leftSide ? -rVis - 8 * scaleK : rVis + 8 * scaleK));
          txt.setAttribute("y", p.y + 6 * scaleK);
          txt.setAttribute("text-anchor", leftSide ? "end" : "start");
          txt.setAttribute("fill", "#ffffff");
          txt.setAttribute("font-size", String(25 * scaleK));
          txt.setAttribute("font-weight", "bold");
          txt.setAttribute("paint-order", "stroke");
          txt.setAttribute("stroke", "#050811");
          txt.setAttribute("stroke-width", String(5.5 * scaleK));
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
      requestAnimationFrame(positionPopup);
    }

    // Faithful 3-Octave [C3, C6] Middle-C WebAudio Waveform Synthesizer (zero pitch-glide!)
    function playWebAudio3Octave(star, toolId, dur = 6.0) {
      const ctx = ensureAudioCtx();
      const sr = ctx.sampleRate;
      const now = ctx.currentTime;
      playStartCtxTime = now;
      playDurS = dur;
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
        // Direct spectral synthesis over the star's Lomb-Scargle spectrum inside [C3, C6]
        const fs = star.spec_f || [], ps = star.spec_p || [];
        let added = 0;
        for (let k = 0; k < fs.length; k++) {
          const fh = fs[k] * alpha;
          if (fh >= C3_HZ && fh <= C6_HZ && ps[k] > 0) {
            const amp = Math.sqrt(ps[k]);
            const phi = (k * 2.399963) % (2 * Math.PI); // golden-angle stationary random phase
            const twoPiF = 2 * Math.PI * fh / sr;
            for (let i = 0; i < nSamp; i++) data[i] += amp * Math.cos(twoPiF * i + phi);
            added++;
          }
        }
        if (added === 0) {
          const twoPiF = 2 * Math.PI * (star.dom_audio_hz || C4_HZ) / sr;
          for (let i = 0; i < nSamp; i++) data[i] = Math.cos(twoPiF * i);
        }
      } else {
        // Direct transposed waveform from real spacecraft detrended light curve cycles
        const ys = (star.lc_y && star.lc_y.length > 12) ? star.lc_y : [0, 1, 0, -1];
        const ts = (star.lc_t && star.lc_t.length === ys.length) ? star.lc_t : ys.map((_, i) => i * 0.1);
        const spanDays = Math.max(ts[ts.length - 1] - ts[0], 0.05);
        const rawDurS = Math.max(spanDays / (alpha / 1.0), 0.02); // 1 astro day -> (1/alpha) audio seconds
        for (let i = 0; i < nSamp; i++) {
          const tAudio = i / sr;
          const u = ((tAudio / rawDurS) % 1.0) * (ys.length - 1);
          const i0 = Math.floor(u), frac = u - i0;
          // Raised-cosine seam blend near cycle wrap
          const wrapEnv = 0.5 - 0.5 * Math.cos(2 * Math.PI * Math.min(1, Math.min(u / 6, (ys.length - 1 - u) / 6)));
          data[i] = wrapEnv * (ys[i0] * (1 - frac) + ys[Math.min(i0 + 1, ys.length - 1)] * frac);
        }
      }

      // Peak-normalize & fade-in/fade-out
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
      // Strict [C3 = 130.8 Hz, C6 = 1046.5 Hz] 3-octave musical bandpass!
      const hpf = ctx.createBiquadFilter(); hpf.type = "highpass"; hpf.frequency.value = C3_HZ; hpf.Q.value = 0.707;
      const lpf = ctx.createBiquadFilter(); lpf.type = "lowpass";  lpf.frequency.value = C6_HZ; lpf.Q.value = 0.707;
      const panner = ctx.createStereoPanner(); panner.pan.value = panVal;
      src.connect(hpf).connect(lpf).connect(panner).connect(ctx.destination);
      src.start(now);
      activeNodes.push(src, hpf, lpf, panner);

      document.getElementById("engineStatus").textContent = `${star.musical_note} (${Math.round(star.dom_audio_hz)} Hz)`;
      startPlayheadLoop(false);
    }

    function playStar(star) {
      stopAllAudio();
      const m4aMap = CONFIG.audio_urls && star.showcase_slug ? CONFIG.audio_urls[star.showcase_slug] : null;
      if (m4aMap && m4aMap[activeTool]) {
        htmlAudio = new Audio(m4aMap[activeTool]);
        playDurS = 6.0;
        isPlaying = true;
        document.getElementById("engineStatus").textContent = `Studio · ${star.musical_note}`;
        htmlAudio.play().then(() => startPlayheadLoop(true)).catch(() => playWebAudio3Octave(star, activeTool, 6.0));
        htmlAudio.onended = () => { isPlaying = false; document.getElementById("engineStatus").textContent = "Done"; drawCharts(1.0, false); };
      } else {
        playWebAudio3Octave(star, activeTool, 6.0);
      }
    }

    function startPlayheadLoop(useHtmlAudio) {
      function tick() {
        if (!isPlaying) return;
        let prog = useHtmlAudio && htmlAudio
          ? htmlAudio.currentTime / Math.max(htmlAudio.duration || 6.0, 0.1)
          : (audioCtx ? (audioCtx.currentTime - playStartCtxTime) / playDurS : 0);
        if (prog >= 1.0) {
          isPlaying = false;
          document.getElementById("engineStatus").textContent = "Done";
          drawCharts(1.0, false);
          return;
        }
        drawCharts(Math.max(0, Math.min(1, prog)), true);
        animId = requestAnimationFrame(tick);
      }
      animId = requestAnimationFrame(tick);
    }

    function updatePopupText(star) {
      document.getElementById("popName").textContent = star.full_name || star.name;
      document.getElementById("popSpT").textContent = star.sp_type || "Member";
      const octTxt = star.octave_shift_m === 0 ? "8va 0" : `8va ${star.octave_shift_m > 0 ? "+" : ""}${star.octave_shift_m}`;
      document.getElementById("popMeta").textContent =
        `${star.mission_tag} · G=${star.g_mag.toFixed(2)} · ν₁=${star.dom_freq_cpd.toFixed(3)} d⁻¹ → ${star.dom_audio_hz.toFixed(1)} Hz (${star.musical_note}, ${octTxt})`;
    }

    function selectAndPlay(star) {
      activeStar = star;
      updatePopupText(star);
      renderSvgStars();
      positionPopup();
      drawCharts(0, false);
      playStar(star);
    }

    function drawCharts(progress, showPlayhead) {
      const lcC = document.getElementById("lcCanvas");
      const spC = document.getElementById("specCanvas");
      const ctxL = lcC.getContext("2d");
      const ctxS = spC.getContext("2d");
      ctxL.clearRect(0, 0, lcC.width, lcC.height);
      ctxS.clearRect(0, 0, spC.width, spC.height);
      if (!activeStar) return;

      const strokeCol = CIRCLE_THEMES[circleTheme].stroke;
      const pad = { l: 46, r: 10, t: 10, b: 20 };

      // 1. Light Curve ΔF/F [ppm]
      const ts = activeStar.lc_t || [], ys = activeStar.lc_y || [];
      if (ts.length > 2) {
        const minT = ts[0], maxT = ts[ts.length - 1];
        const minY = Math.min(...ys), maxY = Math.max(...ys);
        const spanY = Math.max(maxY - minY, 20);
        const Wp = lcC.width - pad.l - pad.r, Hp = lcC.height - pad.t - pad.b;

        ctxL.strokeStyle = "rgba(148,163,184,0.20)";
        ctxL.beginPath(); ctxL.moveTo(pad.l, pad.t + Hp / 2); ctxL.lineTo(pad.l + Wp, pad.t + Hp / 2); ctxL.stroke();

        ctxL.strokeStyle = circleTheme === "white" ? "#f8fafc" : strokeCol;
        ctxL.lineWidth = 1.5;
        ctxL.beginPath();
        ts.forEach((t, i) => {
          const x = pad.l + ((t - minT) / Math.max(maxT - minT, 1e-5)) * Wp;
          const y = pad.t + Hp - ((ys[i] - (minY - 0.08 * spanY)) / (1.16 * spanY)) * Hp;
          if (i === 0) ctxL.moveTo(x, y); else ctxL.lineTo(x, y);
        });
        ctxL.stroke();

        if (showPlayhead) {
          const px = pad.l + progress * Wp;
          ctxL.strokeStyle = "#fbbf24";
          ctxL.lineWidth = 2.0;
          ctxL.beginPath(); ctxL.moveTo(px, pad.t); ctxL.lineTo(px, pad.t + Hp); ctxL.stroke();
        }
        ctxL.fillStyle = "#94a3b8";
        ctxL.font = "10px monospace";
        ctxL.fillText(`+${Math.round(maxY)}`, 3, pad.t + 8);
        ctxL.fillText(`${Math.round(minY)}`, 3, pad.t + Hp);
        ctxL.fillText(`0 d`, pad.l, lcC.height - 4);
        ctxL.fillText(`${maxT.toFixed(1)} d`, pad.l + Wp - 38, lcC.height - 4);
        document.getElementById("lcStats").textContent = `ΔT=${maxT.toFixed(1)}d · p2p=${Math.round(spanY)} ppm`;
      }

      // 2. Frequency-Domain Power Spectrum P(ν) [ppm²]
      const fs = activeStar.spec_f || [], ps = activeStar.spec_p || [];
      if (fs.length > 2) {
        const minF = fs[0], maxF = fs[fs.length - 1];
        const maxP = Math.max(...ps, 1);
        const Wp = spC.width - pad.l - pad.r, Hp = spC.height - pad.t - pad.b;

        // Shade [C3, C6] 3-octave musical passband
        const al = activeStar.alpha_hz_per_cpd || 409.8145;
        const xC3 = pad.l + Math.max(0, Math.min(1, (C3_HZ / al - minF) / (maxF - minF))) * Wp;
        const xC6 = pad.l + Math.max(0, Math.min(1, (C6_HZ / al - minF) / (maxF - minF))) * Wp;
        if (xC6 > xC3) {
          ctxS.fillStyle = "rgba(56,189,248,0.12)";
          ctxS.fillRect(xC3, pad.t, xC6 - xC3, Hp);
        }

        // Filled power curve
        ctxS.fillStyle = "rgba(56,189,248,0.25)";
        ctxS.beginPath();
        ctxS.moveTo(pad.l, pad.t + Hp);
        fs.forEach((f, i) => {
          const x = pad.l + ((f - minF) / Math.max(maxF - minF, 1e-5)) * Wp;
          const y = pad.t + Hp - (ps[i] / (1.10 * maxP)) * Hp;
          ctxS.lineTo(x, y);
        });
        ctxS.lineTo(pad.l + Wp, pad.t + Hp);
        ctxS.closePath();
        ctxS.fill();

        ctxS.strokeStyle = "#38bdf8";
        ctxS.lineWidth = 1.5;
        ctxS.beginPath();
        fs.forEach((f, i) => {
          const x = pad.l + ((f - minF) / Math.max(maxF - minF, 1e-5)) * Wp;
          const y = pad.t + Hp - (ps[i] / (1.10 * maxP)) * Hp;
          if (i === 0) ctxS.moveTo(x, y); else ctxS.lineTo(x, y);
        });
        ctxS.stroke();

        // Mark dominant peak
        if (activeStar.dom_freq_cpd >= minF && activeStar.dom_freq_cpd <= maxF) {
          const dx = pad.l + ((activeStar.dom_freq_cpd - minF) / Math.max(maxF - minF, 1e-5)) * Wp;
          ctxS.strokeStyle = "#fbbf24";
          ctxS.setLineDash([3, 3]);
          ctxS.beginPath(); ctxS.moveTo(dx, pad.t); ctxS.lineTo(dx, pad.t + Hp); ctxS.stroke();
          ctxS.setLineDash([]);
        }

        ctxS.fillStyle = "#94a3b8";
        ctxS.font = "10px monospace";
        const pLbl = maxP >= 1e5 ? `${(maxP / 1e6).toFixed(1)}e6` : `${Math.round(maxP)}`;
        ctxS.fillText(pLbl, 2, pad.t + 8);
        ctxS.fillText("0", 28, pad.t + Hp);
        ctxS.fillText(`${minF.toFixed(1)} d⁻¹`, pad.l, spC.height - 4);
        ctxS.fillText(`${maxF.toFixed(1)} d⁻¹`, pad.l + Wp - 46, spC.height - 4);
        document.getElementById("specStats").textContent = `${activeStar.musical_note} · [C3–C6]`;
      }
    }

    // Wire up switches
    document.querySelectorAll(".bg-btn").forEach(b => b.onclick = () => {
      backdropMode = b.dataset.bg;
      if (backdropMode === "malin" && circleTheme === "blue") circleTheme = "mqred";
      updateControlButtons();
      renderSvgStars();
    });
    document.querySelectorAll(".col-btn").forEach(b => b.onclick = () => {
      circleTheme = b.dataset.col;
      updateControlButtons();
      renderSvgStars();
      drawCharts(0, false);
    });
    document.querySelectorAll(".pop-btn").forEach(b => b.onclick = () => {
      popupMode = b.dataset.pop;
      popupVisible = true;
      updateControlButtons();
      renderSvgStars();
    });
    document.getElementById("irSlider").addEventListener("input", (e) => {
      if (backdropMode === "opo") imgIr.style.opacity = (Number(e.target.value) / 100).toFixed(2);
    });
    document.getElementById("chkFaint").addEventListener("change", renderSvgStars);
    document.getElementById("btnClosePop").onclick = (e) => { e.stopPropagation(); popupVisible = false; renderSvgStars(); };
    skyWrap.addEventListener("click", () => { popupVisible = false; renderSvgStars(); });
    starPopup.addEventListener("click", (e) => e.stopPropagation());
    window.addEventListener("resize", positionPopup);

    // Quick-select showcase star pills
    const pillBar = document.getElementById("pillBar");
    CONFIG.stars.filter(s => s.is_showcase).forEach(s => {
      const b = document.createElement("button");
      b.className = "px-2.5 py-1 rounded-full text-xs font-medium border border-slate-700 bg-slate-900 hover:bg-slate-800 text-slate-200 transition";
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
        document.getElementById("engineStatus").textContent = "7 Sisters E→W [C3–C6]";
        htmlAudio.play().catch(() => {});
      } else {
        const ctx = ensureAudioCtx();
        const now = ctx.currentTime;
        isPlaying = true;
        const sisters = CONFIG.stars
          .filter(s => ["Pleione","Atlas","Alcyone","Merope","Maia","Taygeta","Electra"].includes(s.name))
          .sort((a, b) => a.x_opo - b.x_opo);
        sisters.forEach((s, idx) => {
          const tOn = now + idx * 0.85;
          const pan = ctx.createStereoPanner();
          pan.pan.value = Math.max(-0.85, Math.min(0.85, (s.x_opo / 2438 - 0.5) * 1.7));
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
        document.getElementById("engineStatus").textContent = "7 Sisters E→W [C3–C6]";
      }
    };

    // Initialize default state: NASA/ESA Hubble, White circles, Top-Left Corner popup, Taygeta (Middle C4) pre-selected
    renderToolTabs();
    updateControlButtons();
    const defStar = CONFIG.stars.find(s => s.name === "Taygeta") || CONFIG.stars[0];
    if (defStar) {
      activeStar = defStar;
      updatePopupText(defStar);
      renderSvgStars();
      drawCharts(0, false);
    }
  </script>
</body>
</html>
"""


def encode_resized_b64(img_path: Path, w: int, h: int, quality: int = 68) -> str:
    im = Image.open(img_path).resize((w, h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_apps_and_copy_artifacts(touch_bundle: dict, sonify_data: dict):
    APP_DIR.mkdir(parents=True, exist_ok=True)
    audio_urls = {}
    for srec in sonify_data["showcase_stars"]:
        slug = srec["slug"]
        audio_urls[slug] = {k: f"../audio/{slug}/{Path(v['m4a']).name}" for k, v in srec["renders"].items()}

    # Full local Kiosk Web App (app/index.html)
    kiosk_cfg = {
        "opt_src": "../images/display_optical_opo0420a_2438x1758.jpg",
        "malin_src": "../images/malin_uks018_north_up_east_left.jpg",
        "ir_src": "../images/display_wise_ir_aligned_2438x1758.jpg",
        "ensemble_url": "../audio/" + Path(sonify_data["ensemble_track"]["m4a"]).name,
        "audio_urls": audio_urls,
        "stars": touch_bundle["stars"],
    }
    kiosk_html = KIOSK_V2_HTML.replace("__EMBEDDED_CONFIG_JSON__", json.dumps(kiosk_cfg, separators=(",", ":")))
    (APP_DIR / "index.html").write_text(kiosk_html)
    print(f"Wrote upgraded Kiosk App: app/index.html ({(APP_DIR / 'index.html').stat().st_size / 1e6:.2f} MB)")

    # Compact (<250 KB) self-contained side-pane HTML source for Antigravity generative_ui
    opt_b64 = encode_resized_b64(PROJECT_DIR / "images" / "display_optical_opo0420a_2438x1758.jpg", 720, 520, quality=60)
    malin_b64 = encode_resized_b64(PROJECT_DIR / "images" / "malin_uks018_north_up_east_left.jpg", 680, 544, quality=62)
    ir_b64 = encode_resized_b64(PROJECT_DIR / "images" / "display_wise_ir_aligned_2438x1758.jpg", 600, 433, quality=52)

    faint = [s for s in touch_bundle["stars"] if not s["is_showcase"]]
    faint.sort(key=lambda s: (-(s["peak_snr"] or 0), s["g_mag"]))
    compact_stars = []
    for s in [x for x in touch_bundle["stars"] if x["is_showcase"]] + faint[:44]:
        sc = dict(s)
        sc["lc_t"] = sc["lc_t"][::2]
        sc["lc_y"] = sc["lc_y"][::2]
        sc["spec_f"] = sc["spec_f"][::2]
        sc["spec_p"] = sc["spec_p"][::2]
        compact_stars.append(sc)

    sidepane_cfg = {
        "opt_src": opt_b64,
        "malin_src": malin_b64,
        "ir_src": ir_b64,
        "ensemble_url": None,
        "audio_urls": None,
        "stars": compact_stars,
    }
    sidepane_html = KIOSK_V2_HTML.replace("__EMBEDDED_CONFIG_JSON__", json.dumps(sidepane_cfg, separators=(",", ":")))
    tmp_html = Path("/tmp/pleiades_sidepane_source.html")
    tmp_html.write_text(sidepane_html)
    print(f"Staged self-contained side-pane HTML: {tmp_html} ({tmp_html.stat().st_size / 1024:.1f} KB)")

    # Copy all embedded figures to ARTIFACT_DIR per <artifacts> spec
    for src_fig in [
        PROJECT_DIR / "images" / "wcs_coverage_verification.png",
        PROJECT_DIR / "images" / "malin_uks018_wcs_verification.png",
        FIG_DIR / "seven_sisters_k2_tess_seismology.png",
        FIG_DIR / "tool_comparison_spectrograms.png",
        FIG_DIR / "pleiades_hr_and_sky_sonification_map.png",
        FIG_DIR / "pleiades_touchscreen_wcs_overlay.png",
        FIG_DIR / "circle_colour_comparison_3way.png",
        FIG_DIR / "popup_placement_comparison_2way.png",
        FIG_DIR / "david_malin_mq_heritage_mockup.png",
    ]:
        shutil.copy2(src_fig, ARTIFACT_DIR / src_fig.name)
    print("Copied all 9 figures into conversation artifact directory.")


def main():
    import sys
    t0 = time.time()
    sonify_data = json.loads(SONIFY_JSON.read_text())
    if "--fast-polish" in sys.argv and TOUCH_JSON.exists():
        touch_bundle = json.loads(TOUCH_JSON.read_text())
        density_stats = touch_bundle["density_audit"]
    else:
        fix_spectrogram_figure(sonify_data)
        touch_bundle, density_stats = build_updated_touchscreen_dataset(sonify_data)
    render_all_mockup_figures(touch_bundle, density_stats)
    build_apps_and_copy_artifacts(touch_bundle, sonify_data)
    print(f"\nALL MOCKUPS, DATA & APPS BUILT CLEANLY IN {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
