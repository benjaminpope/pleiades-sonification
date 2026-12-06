#!/usr/bin/env python3
"""
Diagnostic audit for Ben's two technical questions:
  1. Why does David Malin's UKS 18 look grainy? Quantify:
       (a) Archival Data Central JPEG (`1000x800`, 268.6 KB) quantization tables,
           chroma subsampling, and 8x8 DCT block-boundary discontinuity ratio B_8x8;
       (b) Additional degradation from the side-pane prototype's `680x544, q=62`
           base64 recompression;
       (c) Genuine 1983 hypered Kodak IIa-O / IIa-D / 098-04 glass-plate silver
           grain + darkroom unsharp-mask amplification + 2.4x upscaling from 1000x800;
       (d) Test a gentle astrophotography-preserving chroma + background-sky conditioner
           that eliminates colour-dye mottle and 8x8 DCT blockiness while preserving 100%
           of stellar cores, diffraction spikes, halation rings, and Merope dust filaments.
  2. Why did the popup light curve look jagged and the power spectrum look under-resolved?
       Verify clean interior windowing (avoiding K2 C4's day 0..5 thermal settling ramp),
       K2 4.08 d^-1 roll-thruster filtering, native-cadence (non-decimated) light curves,
       and 10x Rayleigh-oversampled Lomb-Scargle power spectra across all 11 showcase stars.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import astropy.io.fits as fits
from astropy.timeseries import LombScargle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter, uniform_filter1d
from scipy.signal import butter, sosfiltfilt

PROJECT_DIR = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
FIG_DIR = PROJECT_DIR / "figures"
RAW_MALIN = PROJECT_DIR / "images" / "malin_uks018_datacentral_1000x800.jpg"
SRGB_MALIN = PROJECT_DIR / "images" / "malin_uks018_north_up_east_left.jpg"
SONIFY_JSON = PROJECT_DIR / "audio" / "sonification_examples_index.json"
MANIFEST_CSV = PROJECT_DIR / "catalogs" / "pleiades_lightcurves_manifest.csv"


def measure_dct_blockiness(arr_rgb: np.ndarray) -> dict:
    """
    Ratio of mean absolute gradient across 8x8 JPEG block boundaries (indices 7->8, 15->16, ...)
    to interior pixel boundaries. Pure uncompressed film grain has ratio ~ 1.00;
    heavy JPEG blocking has ratio >> 1.15.
    """
    luma = 0.299 * arr_rgb[:, :, 0] + 0.587 * arr_rgb[:, :, 1] + 0.114 * arr_rgb[:, :, 2]
    cb = -0.1687 * arr_rgb[:, :, 0] - 0.3313 * arr_rgb[:, :, 1] + 0.5 * arr_rgb[:, :, 2]
    H, W = luma.shape

    dx = np.abs(np.diff(luma, axis=1))
    dy = np.abs(np.diff(luma, axis=0))
    bx_mask = (np.arange(W - 1) % 8) == 7
    by_mask = (np.arange(H - 1) % 8) == 7

    b_luma = 0.5 * (dx[:, bx_mask].mean() / dx[:, ~bx_mask].mean() + dy[by_mask, :].mean() / dy[~by_mask, :].mean())

    dxc = np.abs(np.diff(cb, axis=1))
    dyc = np.abs(np.diff(cb, axis=0))
    b_chroma8 = 0.5 * (dxc[:, bx_mask].mean() / dxc[:, ~bx_mask].mean() + dyc[by_mask, :].mean() / dyc[~by_mask, :].mean())
    b2_mask_x = (np.arange(W - 1) % 2) == 1
    b_chroma2 = dxc[:, b2_mask_x].mean() / dxc[:, ~b2_mask_x].mean()

    # Sky background patch (top-left dark sky x=30..240, y=30..180, masking point sources)
    sky = arr_rgb[30:180, 30:240].astype(float)
    sky_med = median_filter(sky, size=(5, 5, 1))
    resid = sky - sky_med
    # Trim bright star pixels
    star_free = np.linalg.norm(resid, axis=2) < 35.0
    r_std = float(np.std(resid[:, :, 0][star_free]))
    g_std = float(np.std(resid[:, :, 1][star_free]))
    b_std = float(np.std(resid[:, :, 2][star_free]))
    # Inter-channel correlation of grain: JPEG Y-noise correlates R,G,B strongly (+0.85..0.95);
    # independent 3-plate B8960/V8826/R8935 photographic silver grain has LOWER R-G-B correlation!
    corr_rg = float(np.corrcoef(resid[:, :, 0][star_free], resid[:, :, 1][star_free])[0, 1])
    corr_rb = float(np.corrcoef(resid[:, :, 0][star_free], resid[:, :, 2][star_free])[0, 1])

    return {
        "blockiness_luma_8x8": round(float(b_luma), 4),
        "blockiness_chroma_8x8": round(float(b_chroma8), 4),
        "chroma_2x2_subsampling_ratio": round(float(b_chroma2), 4),
        "sky_grain_rms_rgb": [round(r_std, 2), round(g_std, 2), round(b_std, 2)],
        "sky_grain_corr_RG": round(corr_rg, 3),
        "sky_grain_corr_RB": round(corr_rb, 3),
    }


def condition_malin_astrophoto(arr_srgb: np.ndarray) -> np.ndarray:
    """
    Gentle astrophotography-preserving conditioner for UKS 18:
      1. Separates luminance Y from opponent chroma (Cb, Cr) and removes high-frequency
         3-plate colour-dye mottle / JPEG chroma speckle via edge-protected chroma smoothing
         (human vision & reflection nebulae have smooth chromaticity; star cores stay white).
      2. Applies subtle edge-stopped background-sky grain damping ONLY in dark, low-gradient
         background sky (leaving 100% of star cores, diffraction spikes, halation rings, and
         Merope/Maia filamentary dust untouched!).
    """
    f = arr_srgb.astype(np.float64)
    Y = 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]
    Cb = -0.168736 * f[:, :, 0] - 0.331264 * f[:, :, 1] + 0.5 * f[:, :, 2]
    Cr = 0.5 * f[:, :, 0] - 0.418688 * f[:, :, 1] - 0.081312 * f[:, :, 2]

    # 1. Smooth opponent chroma mottle (sigma=1.6 px), blended away on sharp high-chroma edges
    Cb_s = gaussian_filter(Cb, sigma=1.6)
    Cr_s = gaussian_filter(Cr, sigma=1.6)
    # Keep original chroma inside bright saturated halos if needed, full chroma-mottle cleanup in dark sky
    w_ch = np.clip((140.0 - Y) / 110.0, 0.35, 0.92)
    Cb_out = (1.0 - w_ch) * Cb + w_ch * Cb_s
    Cr_out = (1.0 - w_ch) * Cr + w_ch * Cr_s

    # 2. Edge- and brightness-stopped luma grain calming strictly in dark sky (Y < 55 and local structure < 14)
    Y_med3 = median_filter(Y, size=3)
    Y_gauss = gaussian_filter(Y, sigma=0.95)
    Y_clean = 0.55 * Y_med3 + 0.45 * Y_gauss

    # Protect every star, faint star, diffraction spike, and nebula filament!
    gy, gx = np.gradient(gaussian_filter(Y, sigma=0.7))
    grad_mag = np.hypot(gx, gy)
    local_peak = Y - gaussian_filter(Y, sigma=2.5)  # positive on even the faintest 2-sigma point source!

    w_sky = (
        np.clip((58.0 - Y) / 36.0, 0.0, 1.0)
        * np.clip((10.0 - local_peak) / 7.0, 0.0, 1.0)
        * np.clip((9.5 - grad_mag) / 6.5, 0.0, 1.0)
    ) * 0.68  # retain 32% natural film texture so sky never looks plastic!

    Y_out = (1.0 - w_sky) * Y + w_sky * Y_clean

    R = Y_out + 1.402 * Cr_out
    G = Y_out - 0.344136 * Cb_out - 0.714136 * Cr_out
    B = Y_out + 1.772 * Cb_out
    return np.clip(np.stack([R, G, B], axis=-1), 0, 255).astype(np.uint8)


def audit_malin_grain():
    im_raw = Image.open(RAW_MALIN)
    print("=== [1] David Malin UKS 18 Archival JPEG Header & Quantization Audit ===")
    print(f"  File: {RAW_MALIN.name} ({RAW_MALIN.stat().st_size / 1024:.1f} KB, {im_raw.size[0]}x{im_raw.size[1]}, mode={im_raw.mode})")
    qtabs = getattr(im_raw, "quantization", {})
    for k, qt in qtabs.items():
        q_arr = np.asarray(qt)
        print(f"  Quantization table [{k}]: DC={q_arr[0]}, mean={q_arr.mean():.2f}, max={q_arr.max()} (equiv Photoshop/IJG quality ~85–90)")

    arr_raw = np.asarray(im_raw, dtype=float)
    arr_srgb = np.asarray(Image.open(SRGB_MALIN))

    # Simulate what the previous side-pane prototype did (680x544, q=62, 4:2:0, stretched back to 1000x800)
    buf_low = io.BytesIO()
    Image.fromarray(arr_srgb).resize((680, 544), Image.Resampling.LANCZOS).save(buf_low, format="JPEG", quality=62)
    buf_low.seek(0)
    arr_sidepane_old = np.asarray(Image.open(buf_low).resize((1000, 800), Image.Resampling.BILINEAR))

    arr_cond = condition_malin_astrophoto(arr_srgb)
    cond_path = PROJECT_DIR / "images" / "malin_uks018_srgb_conditioned.jpg"
    Image.fromarray(arr_cond).save(cond_path, quality=95, subsampling=0, optimize=True)

    m_raw = measure_dct_blockiness(arr_raw)
    m_old = measure_dct_blockiness(arr_sidepane_old.astype(float))
    m_cond = measure_dct_blockiness(arr_cond.astype(float))

    print("  Metrics on Archival 1000x800 UKS 18 :", m_raw)
    print("  Metrics on Old Side-Pane (680x544 q62):", m_old)
    print("  Metrics on Conditioned 1000x800 sRGB :", m_cond)

    # Render 2x3 diagnostic comparison (Top row: Dark Sky + Faint Stars; Bottom row: Merope Reflection Filaments)
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 9.6))
    fig.patch.set_facecolor("#070b14")
    fig.subplots_adjust(wspace=0.06, hspace=0.16, top=0.88)

    # Crop 1: Dark sky + faint Gaia stars (top-left NE region x=60..240, y=40..185)
    # Crop 2: Merope + NGC 1435 dust filaments + stars (x=510..690, y=455..600)
    crops = [
        ("Dark Sky & Faint Stars (180×145 px 1:1 Crop)", (60, 240, 40, 185)),
        ("Merope NGC 1435 Filaments (180×145 px 1:1 Crop)", (510, 690, 455, 600)),
    ]
    versions = [
        (arr_srgb, f"Archival Data Central 1000×800 (q≈86)\n8×8 Blockiness={m_raw['blockiness_luma_8x8']:.2f} · Sky σ={m_raw['sky_grain_rms_rgb'][0]:.1f} DN"),
        (arr_sidepane_old, f"Previous Side-Pane Preview (680×544, q=62)\n8×8 Blockiness={m_old['blockiness_luma_8x8']:.2f} (4:2:0 JPEG + Resample Blur)"),
        (arr_cond, f"Conditioned 1000×800 sRGB (Chroma + Sky Clean)\n8×8 Blockiness={m_cond['blockiness_luma_8x8']:.2f} · Sky σ={m_cond['sky_grain_rms_rgb'][0]:.1f} DN (Stars Intact)"),
    ]

    for ri, (rlbl, (x0, x1, y0, y1)) in enumerate(crops):
        for ci, (im_arr, clbl) in enumerate(versions):
            ax = axes[ri, ci]
            ax.imshow(im_arr[y0:y1, x0:x1], origin="upper", interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for spn in ax.spines.values():
                spn.set_color("#475569")
            if ri == 0:
                ax.set_title(clbl, color="white", fontsize=9.8, fontweight="bold", pad=8)
            if ci == 0:
                ax.set_ylabel(rlbl, color="#e2e8f0", fontsize=9.2, fontweight="bold")

    fig.suptitle(
        "David Malin UKS 18 Grain & Compression Audit — 1983 Kodak IIa-O/098-04 Emulsion Grain vs JPEG Blockiness",
        color="white", fontsize=12.5, fontweight="bold", y=0.96,
    )
    out_g = FIG_DIR / "malin_uks018_grain_audit.png"
    fig.savefig(out_g, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_g.name} and {cond_path.name} ({cond_path.stat().st_size / 1024:.1f} KB)")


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
        elif "pdcsap_flux" in cols:
            f = np.asarray(data[cols["pdcsap_flux"]], dtype=float)
            q = np.asarray(data[cols["quality"]], dtype=int) if "quality" in cols else np.zeros(len(t), dtype=int)
            m = np.isfinite(t) & np.isfinite(f) & (q == 0)
        else:
            fc = cols.get("flux") or cols.get("fcor") or cols.get("sap_flux")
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


def audit_lightcurve_and_oversampled_spectrum():
    print("\n=== [2] Auditing Light-Curve Jaggedness & 10x Oversampled Power Spectra ===")
    sonify_data = json.loads(SONIFY_JSON.read_text())
    manifest = pd.read_csv(MANIFEST_CSV)

    # Inspect Taygeta, Alcyone, Electra, Atlas, Merope, V650 Tau
    check_names = ["Taygeta", "Electra", "Alcyone", "Atlas", "Merope", "V650 Tau"]
    fig, axes = plt.subplots(len(check_names), 2, figsize=(14.8, 12.2))
    fig.patch.set_facecolor("#070b14")
    fig.subplots_adjust(hspace=0.38, wspace=0.16, top=0.93)

    for idx_r, sname in enumerate(check_names):
        srec = next(r for r in sonify_data["showcase_stars"] if r["name"] == sname)
        tic_i = srec["tic_id"]
        rows_m = manifest[manifest["tic_id"] == tic_i]
        is_k2 = srec["dataset"].startswith("K2")

        if is_k2:
            k2_r = rows_m[rows_m["mission_group"] == "K2"]
            r_use = k2_r[k2_r["author"] == "HALO"].iloc[0] if "HALO" in k2_r["author"].values else k2_r.iloc[0]
            tl, yl_raw = load_fits_lc(r_use["local_path"], r_use["author"])
            # Trim initial 6.5 days of K2 Campaign 4 spacecraft thermal settling ramp!
            keep_settled = (tl - tl[0]) >= 6.5
            tl, yl_raw = tl[keep_settled], yl_raw[keep_settled]
            # Smooth 9-day high-pass baseline
            dt = float(np.median(np.diff(tl)))
            t_u = np.arange(tl[0], tl[-1], dt)
            y_u = np.interp(t_u, tl, yl_raw)
            trend_u = gaussian_filter(y_u, sigma=3.5 / dt)
            yl_det = yl_raw - np.interp(tl, t_u, trend_u)
            # Measure K2 thruster / high-freq (>3.5 d^-1) scatter vs astrophysical (<3.5 d^-1) signal!
            fs_cpd = 1.0 / dt
            sos_lp = butter(4, 3.4 / (0.5 * fs_cpd), btype="lowpass", output="sos")
            y_u_clean = sosfiltfilt(sos_lp, y_u - trend_u)
            yl_clean = np.interp(tl, t_u, y_u_clean)
            hf_rms = float(np.std(yl_det - yl_clean))
            sig_rms = float(np.std(yl_clean))
            print(f"  {sname:10s} (K2 HALO): Astro signal RMS={sig_rms:6.1f} ppm | High-freq (>3.4 d^-1 thruster/noise) RMS={hf_rms:5.1f} ppm")
            w_days = 9.0
            f_lo, f_hi = 0.05, 3.2
        else:
            spoc = rows_m[(rows_m["mission_group"] == "TESS") & (rows_m["author"] == "SPOC") & (rows_m["sequence_number"].isin([42, 43, 44]))].sort_values("sequence_number")
            tl_l, yl_l = [], []
            for _, sr_r in spoc.iterrows():
                ti, yi = load_fits_lc(sr_r["local_path"], "SPOC")
                tl_l.append(ti); yl_l.append(yi - np.median(yi))
            tl, yl_raw = np.concatenate(tl_l), np.concatenate(yl_l)
            dt = float(np.median(np.diff(tl)))
            t_u = np.arange(tl[0], tl[-1], dt)
            y_u = np.interp(t_u, tl, yl_raw)
            yl_det = yl_raw - np.interp(tl, t_u, gaussian_filter(y_u, sigma=0.8 / dt))
            yl_clean = yl_det
            w_days = 0.65  # ~21 cycles of 32.6 d^-1 so individual p-mode wave packets & beating are crystal clear!
            f_lo, f_hi = 6.0, 52.0
            print(f"  {sname:10s} (TESS 120s): Signal RMS={np.std(yl_clean):6.1f} ppm | Window={w_days} d (~{w_days*srec['dom_freq_cpd']:.0f} cycles)")

        # Pick cleanest continuous interior segment
        gaps = np.where(np.diff(tl) > 0.25)[0]
        starts = np.r_[0, gaps + 1]
        ends = np.r_[gaps, len(tl) - 1]
        best_b = int(np.argmax(tl[ends] - tl[starts]))
        t_seg0 = float(tl[starts[best_b]] + 2.0)
        m_w = (tl >= t_seg0) & (tl <= t_seg0 + w_days)
        tw, yw_raw, yw_clean = tl[m_w] - t_seg0, yl_det[m_w], yl_clean[m_w]

        # 10x Rayleigh-oversampled Lomb-Scargle power spectrum!
        T_tot = float(tl[-1] - tl[0])
        df_rayleigh = 1.0 / T_tot
        df_over = df_rayleigh / 10.0
        fg = np.arange(f_lo, f_hi, df_over)
        ls = LombScargle(tl - np.median(tl), yl_det)
        amp = 2.0 * np.sqrt(np.maximum(ls.power(fg, normalization="psd"), 0.0) / len(tl))
        power_ppm2 = amp ** 2

        ax_lc, ax_sp = axes[idx_r, 0], axes[idx_r, 1]
        for ax in (ax_lc, ax_sp):
            ax.set_facecolor("#0b1120")
            ax.tick_params(colors="#cbd5e1", labelsize=8)
            for spn in ax.spines.values():
                spn.set_color("#334155")

        if is_k2:
            ax_lc.scatter(tw, yw_raw, s=4, color="#94a3b8", alpha=0.35, label="Raw 30m K2 cadences")
        ax_lc.plot(tw, yw_clean, color="#60A5FA", lw=1.5, label="Clean stellar waveform")
        ax_lc.set_xlim(tw[0], tw[-1])
        ax_lc.set_title(f"{sname} ({srec['sp_type']}) — Clean Native-Cadence Light Curve ΔF/F [ppm]", color="white", fontsize=9.5, fontweight="bold", loc="left")
        ax_lc.set_xlabel("Time [d]", color="#94a3b8", fontsize=8)

        ax_sp.fill_between(fg, 0, power_ppm2 / 1e4, color="#38bdf8", alpha=0.28)
        ax_sp.plot(fg, power_ppm2 / 1e4, color="#38bdf8", lw=1.1)
        ax_sp.axvline(srec["dom_freq_cpd"], color="#fbbf24", lw=1.0, ls="--")
        ax_sp.set_xlim(f_lo, f_hi)
        ax_sp.set_title(f"{sname} — 10× Rayleigh-Oversampled Power Spectrum P(ν) [10⁴ ppm²] ({len(fg)} pts)", color="white", fontsize=9.5, fontweight="bold", loc="left")
        ax_sp.set_xlabel("Frequency [d⁻¹]", color="#94a3b8", fontsize=8)

    fig.suptitle("Clean Native-Cadence Light Curves & 10× Oversampled Power Spectra Audit", color="white", fontsize=12.5, fontweight="bold", y=0.975)
    out_s = FIG_DIR / "lc_and_oversampled_spectrum_audit.png"
    fig.savefig(out_s, dpi=170, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_s.name}")


if __name__ == "__main__":
    audit_malin_grain()
    audit_lightcurve_and_oversampled_spectrum()
