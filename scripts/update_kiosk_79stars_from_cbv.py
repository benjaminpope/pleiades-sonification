#!/usr/bin/env python3
"""
Stage 5 (Production): Refresh 3-Octave Studio Sonifications, 79-Star Uncrowded `UKS 18`
Touchscreen Kiosk (`app/index.html`), Standalone Side-Pane Prototype, and Overview Figures
Directly from the Hardened 913-Star `K2SC` + `lightkurve` Ensemble CBV Calibrated Light Curves.

Key Guarantees:
  1. Zero ad-hoc frequency-domain Butterworth/spline detrending on K2 light curves: both the
     studio 3-octave [C3, C6] audio renders and the touchscreen popup light curves & 10x
     Rayleigh-oversampled power spectra come directly from the full 70.82-day (Day 0.00..70.82)
     `K2SC` + 913-star Ensemble CBV calibrated K2 Campaign 4 time series (`k2sc_cbv_calibrated_79.npz`).
  2. Exact N = 79 uncrowded Pleiades member stars with K2 light curves inside David Malin's
     1983 AAO/UKST `UKS 18` FOV (median nearest-neighbour spacing 44.3 px, min 13.1 px on 1000x800),
     rendered in both `app/index.html` and the standalone side-pane HTML prototype!
  3. Locked defaults: David Malin `UKS 18` (4:4:4 sRGB conditioned) + Sky Blue (`#60A5FA`) circles +
     compact (~265 px) non-sweeping HiDPI popup with 10x Rayleigh-oversampled power spectra.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

from astropy.timeseries import LombScargle
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from pedalboard import HighpassFilter, Limiter, LowpassFilter, Pedalboard, Reverb
from pedalboard.io import AudioFile
import soundfile as sf
from scipy.signal import spectrogram

PROJECT_DIR = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
ARTIFACT_DIR = Path("/Users/benpope/.gemini/antigravity/brain/428c3ea8-a1dd-4181-909a-64e1146cbb0f")
if str(PROJECT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR / "scripts"))

from build_v3_compact_malin_kiosk import (
    KIOSK_V3_HTML,
    clean_star_display_name,
    draw_compact_popup_card,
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
    NU_MED_TAYGETA_CPD,
    SONIFY_INDEX_JSON,
    SR,
    WHITE2017_FREQS_CPD,
    apply_fade,
    bandpass_3octaves,
    choose_octave_shift_m,
    fit_fourier_modes_for_star,
    freq_to_note_str,
    render_engine1_modal_linear,
    render_engine2_modal_perceptual,
    render_engine3_strauss_spectralizer_3oct,
    render_engine4_phase_vocoder_waveform,
    wav_to_m4a,
)

MASTER_CSV = PROJECT_DIR / "catalogs" / "pleiades_members_master.csv"
STAR_SUMMARY_CSV = PROJECT_DIR / "catalogs" / "pleiades_stars_with_lc_summary.csv"
MANIFEST_CSV = PROJECT_DIR / "catalogs" / "pleiades_lightcurves_manifest.csv"
PLAN_JSON = PROJECT_DIR / "data" / "k2sc_v2_target_plan.json"
CAL_NPZ = PROJECT_DIR / "data" / "k2sc_cbv_calibrated_79.npz"
REFINED_WCS_JSON = PROJECT_DIR / "images" / "refined_display_wcs.json"
MALIN_WCS_JSON = PROJECT_DIR / "images" / "malin_uks018_wcs.json"
TOUCH_JSON = PROJECT_DIR / "catalogs" / "touchscreen_stars.json"
FIG_DIR = PROJECT_DIR / "figures"
APP_DIR = PROJECT_DIR / "app"


def slugify_name(s: str) -> str:
    return s.lower().replace(" ", "_").replace("-", "_")


def extract_native_cbv_lc_and_10x_psd(
    tl_in: np.ndarray,
    yl_in: np.ndarray,
    regime: str,
    is_maia: bool,
    is_merope: bool,
    is_showcase: bool,
) -> tuple[list[float], list[float], list[float], list[float], list[dict]]:
    """
    Extract native-cadence (unfiltered!) `K2SC` + Ensemble CBV light-curve window (`lc_t`, `lc_y`)
    and 10x Rayleigh-oversampled Lomb-Scargle power spectrum (`spec_f`, `spec_p`) across the
    complete 70.82-day Campaign 4 baseline (or 75-day TESS SPOC baseline for super-Nyquist dSct).
    """
    tl = np.asarray(tl_in, dtype=np.float64)
    yl = np.asarray(yl_in, dtype=np.float64)
    yl = yl - float(np.median(yl))

    # Choose astrophysical window duration & spectral passband (ZERO frequency filtering on K2!)
    if "Scuti" in regime:
        w_days = 0.65
        f_lo, f_hi = 4.5, 56.0
        bin_k = 1
    elif "Eclipsing" in regime:
        w_days = 5.6  # >2.2 full 2.4611 d binary orbits (primary + secondary eclipses!)
        f_lo, f_hi = 0.10, 5.20
        bin_k = 1
    elif is_maia:
        w_days = 22.5  # >2.1 full 10.29 d chemical-spot rotations!
        f_lo, f_hi = 0.03, 0.95
        bin_k = 2      # Clean 2-cadence (58.8 min) co-add across 22.5 d (~520 pts -> ~260 pts)
    elif is_merope:
        w_days = 7.5
        f_lo, f_hi = 0.14, 6.40  # Preserves Merope's 2*f1 = 4.095 d^-1 & 3*f1 = 6.13 d^-1 harmonics!
        bin_k = 1
    elif "SPB" in regime or "Bright B/A" in regime:
        w_days = 8.5   # ~5-15 SPB g-mode cycles at native 29.4-min K2 cadence (~415 pts)
        f_lo, f_hi = 0.12, 3.20
        bin_k = 1
    else:
        # Estimate dominant period first so slow rotators show >=2 cycles and fast rotators aren't cramped
        fg_est = np.linspace(0.05, 4.5, 2500)
        p_est = LombScargle(tl - np.mean(tl), yl).power(fg_est, normalization="psd")
        f_dom_est = float(fg_est[int(np.argmax(p_est))])
        p_dom_est = 1.0 / max(f_dom_est, 0.05)
        w_days = float(np.clip(3.2 * p_dom_est, 4.5, 18.0))
        f_lo, f_hi = 0.04, max(3.40, min(6.0, 2.4 * f_dom_est))
        bin_k = 2 if w_days > 12.5 else 1

    # Select longest contiguous uninterrupted observing block (`gap < 0.25 d`) and centre the
    # representative display window at the block midpoint (Day ~30-42) while computing the 10x
    # oversampled power spectrum across the ENTIRE 70.82-day campaign!
    gaps = np.where(np.diff(tl) > 0.25)[0]
    starts = np.r_[0, gaps + 1]
    ends = np.r_[gaps, len(tl) - 1]
    best_b = int(np.argmax(tl[ends] - tl[starts]))
    seg_s0 = float(tl[starts[best_b]])
    seg_len = float(tl[ends[best_b]] - seg_s0)
    w_use = min(w_days, max(seg_len, 0.5))
    seg_s = seg_s0 + max(0.0, 0.5 * (seg_len - w_use))

    m_seg = (tl >= seg_s) & (tl <= seg_s + w_use)
    ts_seg = tl[m_seg] - seg_s
    ys_seg = yl[m_seg] - float(np.median(yl[m_seg]))
    if bin_k > 1 and len(ts_seg) >= 2 * bin_k:
        n_trim = (len(ts_seg) // bin_k) * bin_k
        ts_seg = np.mean(ts_seg[:n_trim].reshape(-1, bin_k), axis=1)
        ys_seg = np.mean(ys_seg[:n_trim].reshape(-1, bin_k), axis=1)

    lc_t = [round(float(x), 4) for x in ts_seg]
    lc_y = [round(float(x), 1) for x in ys_seg]

    # True 10x Rayleigh-oversampled Lomb-Scargle power spectrum on FULL unfiltered baseline!
    T_tot = max(float(tl[-1] - tl[0]), 1.0)
    oversample = 10.0
    df_over = 1.0 / (oversample * T_tot)
    fg_full = np.arange(f_lo, f_hi, df_over)
    ls = LombScargle(tl - np.median(tl), yl)
    amp_full = 2.0 * np.sqrt(np.maximum(ls.power(fg_full, normalization="psd"), 0.0) / len(tl))
    pow_full = amp_full ** 2

    max_spec_pts = 1600 if is_showcase else 680
    if len(fg_full) <= max_spec_pts:
        spec_f = [round(float(x), 4) for x in fg_full]
        spec_p = [round(float(x), 1) for x in pow_full]
    else:
        keep_mask = np.zeros(len(fg_full), dtype=bool)
        p_work = pow_full.copy()
        half_w = max(int(round(4.0 * oversample)), 8)
        for _ in range(14 if is_showcase else 8):
            pk = int(np.argmax(p_work))
            if p_work[pk] <= 0:
                break
            keep_mask[max(0, pk - half_w) : min(len(fg_full), pk + half_w + 1)] = True
            p_work[max(0, pk - half_w) : min(len(fg_full), pk + half_w + 1)] = 0.0
        n_rem = max(max_spec_pts - int(keep_mask.sum()), 140)
        keep_mask[np.linspace(0, len(fg_full) - 1, n_rem).astype(int)] = True
        idx_k = np.where(keep_mask)[0]
        spec_f = [round(float(x), 4) for x in fg_full[idx_k]]
        spec_p = [round(float(x), 1) for x in pow_full[idx_k]]

    # Top 6 modes from 10x-oversampled amplitude spectrum (excluding any residual 4.085 d^-1 bin on non-Merope K2)
    modes_out = []
    amp_w = amp_full.copy()
    if not is_merope and "Scuti" not in regime:
        amp_w[(fg_full >= 4.04) & (fg_full <= 4.13)] = 0.0
    excl_bins = max(int(round(2.5 * oversample)), 6)
    t_ref = float(np.median(tl))
    for _ in range(6):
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

    return lc_t, lc_y, spec_f, spec_p, modes_out


def refresh_studio_audio_from_cbv(cal_npz: np.lib.npyio.NpzFile) -> dict:
    """Re-render all 11 showcase stars + 12s Seven Sisters chord from `K2SC` + CBV calibrated curves!"""
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    master = pd.read_csv(MASTER_CSV)
    manifest = pd.read_csv(MANIFEST_CSV)
    star_sum = pd.read_csv(STAR_SUMMARY_CSV)
    disp_wcs = json.loads(REFINED_WCS_JSON.read_text())["display_aligned_2438x1758"]
    malin_wcs = json.loads(MALIN_WCS_JSON.read_text())["malin_uks018_north_up_east_left"]

    merged = star_sum.merge(master[["gaia_dr3_source_id", "hd_id", "hip_id"]], on="gaia_dr3_source_id", how="left")
    xd, yd = js_tan_project(merged["ra_deg"].values, merged["dec_deg"].values, disp_wcs)
    xm, ym = js_tan_project(merged["ra_deg"].values, merged["dec_deg"].values, malin_wcs)
    merged["x_disp"], merged["y_disp"] = xd, yd
    merged["x_malin"], merged["y_malin"] = xm, ym

    showcase_targets = [
        ("Alcyone", 200007767, "spb", "K2", "B7IIIe (V=2.87) — SPB g-modes"),
        ("Atlas",   200007768, "spb", "K2", "B8III (V=3.63) — SPB g-mode binary"),
        ("Electra", 200007769, "spb", "K2", "B6IIIe (V=3.70) — SPB g-mode groups"),
        ("Maia",    200007771, "rot", "K2", "B7III HgMn (V=3.87) — 10.29 d chemical spot"),
        ("Merope",  200007770, "spb", "K2", "B6IVe (V=4.18) — fast-rotating SPB"),
        ("Taygeta", 200007772, "spb", "K2", "B6IV (V=4.30) — median Sister (= Middle C!)"),
        ("Pleione", 200007773, "spb", "K2", "B8Vne (V=5.09) — shell Be + SPB g-modes"),
        ("V650_Tau", 211044267, "dsct", "TESS", "A3Van (V=7.77) — delta Scuti p-modes"),
        ("V624_Tau", 211088007, "dsct", "TESS", "A7III (V=8.22) — delta Scuti p-mode ridges"),
        ("HD_23642", 211082420, "eb",   "K2",   "A0Vp+Am (V=6.81) — 2.46 d eclipsing binary"),
        ("Active_K_Dwarf", 211063000, "rot", "K2", "EPIC 211063000 (G=12.30) — spotted K rotator"),
    ]

    records = []
    spectro_cache = {}
    for sname, ep_id, vtype, pref_m, desc in showcase_targets:
        clean_name = sname.replace("_", " ")
        slug = slugify_name(sname)
        sdir = AUDIO_DIR / slug
        sdir.mkdir(parents=True, exist_ok=True)
        srow = merged[merged["epic_id"].fillna(-1).astype(int) == ep_id].iloc[0]
        tic_id = int(srow["tic_id"])

        if pref_m == "K2":
            # Use pure, unfiltered 70.82-day `K2SC` + 913-star Ensemble CBV calibrated K2 curve!
            t_c = np.asarray(cal_npz[f"t_{ep_id}"], dtype=np.float64)
            y_c = np.asarray(cal_npz[f"ycor_{ep_id}"], dtype=np.float64)
            sig_eff = float(cal_npz[f"sigeff_{ep_id}"][0])
            e_c = np.full_like(y_c, max(sig_eff, 5.0))
            ds_label = "K2 HALO+CBV C4" if ep_id < 201000000 else "K2 DR25-K2SCv2+CBV C4"
            nu_lo, nu_hi = (0.12, 6.5) if vtype == "spb" else (0.04, 6.0)
            is_k2 = (clean_name != "Merope")  # Don't notch 4.08 d^-1 on Merope (2*f1 = 4.095 d^-1)!
        else:
            # 120s TESS SPOC S42-44 for super-Nyquist delta Scuti p-modes (> 24.5 d^-1)
            rows_m = manifest[manifest["tic_id"] == tic_id]
            spoc = rows_m[(rows_m["mission_group"] == "TESS") & (rows_m["author"] == "SPOC") & (rows_m["sequence_number"].isin([42, 43, 44]))].sort_values("sequence_number")
            tl, yl = [], []
            for _, sr_r in spoc.iterrows():
                ti, yi = load_tess_fits_lc(sr_r["local_path"], "SPOC")
                tl.append(ti)
                yl.append(yi - np.median(yi))
            t_raw_t, y_raw_t = np.concatenate(tl), np.concatenate(yl)
            t_c, y_c = detrend_highpass_spline(t_raw_t, y_raw_t, window_days=2.0)
            e_c = np.full_like(y_c, max(1.4826 * float(np.median(np.abs(np.diff(y_c)))) / np.sqrt(2.0), 8.0))
            ds_label = "TESS SPOC S42–44 (+K2 C4)"
            nu_lo, nu_hi = 4.0, 75.0
            is_k2 = False

        modes, _, _, _, stats = fit_fourier_modes_for_star(
            clean_name, t_c, y_c, e_c, nu_lo, nu_hi, max_modes=24, is_k2=is_k2
        )
        dom_cpd = WHITE2017_FREQS_CPD[clean_name][0] if clean_name in WHITE2017_FREQS_CPD else modes[0]["freq_cpd"]
        oct_m, alpha_star = choose_octave_shift_m(dom_cpd, vtype)
        dom_hz = dom_cpd * alpha_star
        note_str = freq_to_note_str(dom_hz)
        sky_pan = float(np.clip((srow["x_malin"] / malin_wcs["width"] - 0.5) * 1.6, -0.75, 0.75))

        e1 = render_engine1_modal_linear(modes, alpha_star, sdir / f"{slug}_1_modal_linear.wav", pan=sky_pan)
        e2 = render_engine2_modal_perceptual(modes, alpha_star, sdir / f"{slug}_2_modal_perceptual.wav", pan=sky_pan)
        e3 = render_engine3_strauss_spectralizer_3oct(t_c, y_c, alpha_star, sdir / f"{slug}_3_strauss_spectralizer.wav", pan=sky_pan)
        e4 = render_engine4_phase_vocoder_waveform(t_c, y_c, modes, alpha_star, sdir / f"{slug}_4_phase_vocoder_waveform.wav", pan=sky_pan)

        min_inband = min(e1["inband_3oct_frac"], e2["inband_3oct_frac"], e3["inband_3oct_frac"], e4["inband_3oct_frac"])
        assert min_inband >= 0.985, f"Out-of-band leakage on {clean_name}: {min_inband}"
        print(f"  [Audio OK] {clean_name:15s} ({ds_label:22s}) | f1={dom_cpd:7.4f} d^-1 -> {dom_hz:6.2f} Hz ({note_str})")

        rec = {
            "name": clean_name, "slug": slug, "tic_id": int(tic_id), "epic_id": int(ep_id),
            "sp_type": str(srow["sp_type"]) if pd.notna(srow["sp_type"]) and str(srow["sp_type"]).strip() else ("K3V" if "K Dwarf" in clean_name else ""),
            "g_mag": round(float(srow["g_mag"]), 2),
            "ra_deg": round(float(srow["ra_deg"]), 6), "dec_deg": round(float(srow["dec_deg"]), 6),
            "x_disp": round(float(srow["x_disp"]), 2), "y_disp": round(float(srow["y_disp"]), 2),
            "var_type": vtype, "dataset": ds_label, "description": desc,
            "dom_freq_cpd": round(dom_cpd, 5), "octave_shift_m": int(oct_m),
            "alpha_hz_per_cpd": round(alpha_star, 4), "dom_audio_hz": round(dom_hz, 2),
            "musical_note": note_str, "fit_stats": stats, "top_modes": modes[:10],
            "renders": {
                "faithful_modal_linear": e1,
                "faithful_modal_perceptual": e2,
                "strauss_spectralizer_3oct": e3,
                "phase_vocoder_waveform": e4,
            },
        }
        records.append(rec)
        if clean_name in ("Atlas", "Taygeta", "Merope", "V650 Tau"):
            spectro_cache[clean_name] = rec["renders"]

    # Re-render 12s East-to-West Seven Sisters 3-Octave Polyphonic Cluster Chord
    ens_dur = 12.0
    t_ens = np.arange(int(SR * ens_dur)) / SR
    mix_l, mix_r = np.zeros_like(t_ens), np.zeros_like(t_ens)
    sisters_e2w = sorted(
        [r for r in records if r["name"] in ("Alcyone", "Atlas", "Electra", "Maia", "Merope", "Taygeta", "Pleione")],
        key=lambda r: r["x_disp"],
    )
    for idx_s, srec in enumerate(sisters_e2w):
        onset = 0.85 * idx_s
        pan = np.clip((srec["x_disp"] / disp_wcs["width"] - 0.5) * 1.7, -0.85, 0.85)
        gl, gr = np.cos(0.25 * np.pi * (pan + 1.0)), np.sin(0.25 * np.pi * (pan + 1.0))
        al = srec["alpha_hz_per_cpd"]
        kept_m = [m for m in srec["top_modes"][:6] if C3_HZ <= m["freq_cpd"] * al <= C6_HZ]
        max_a = max(m["amp_ppm"] for m in kept_m)
        voice = np.zeros_like(t_ens)
        for m in kept_m:
            fh = m["freq_cpd"] * al
            voice += ((m["amp_ppm"] / max_a) ** 0.65) * np.cos(2.0 * np.pi * fh * t_ens + m["phase_rad"])
        voice = bandpass_3octaves(voice, SR)
        voice /= (np.max(np.abs(voice)) + 1e-9)
        env = np.zeros_like(t_ens)
        i0 = int(onset * SR)
        env[i0:] = apply_fade(np.ones(len(t_ens) - i0), SR, 0.45, 1.2)
        mix_l += gl * 0.28 * voice * env
        mix_r += gr * 0.28 * voice * env

    ens_st = np.vstack([mix_l, mix_r]).astype(np.float32)
    ens_board = Pedalboard([
        HighpassFilter(float(C3_HZ)), LowpassFilter(float(C6_HZ)),
        Reverb(room_size=0.52, damping=0.48, wet_level=0.24, dry_level=0.82),
        Limiter(threshold_db=-1.0),
    ])
    ens_out = bandpass_3octaves(ens_board(ens_st, SR), SR).astype(np.float32)
    ens_out = ens_out / (np.max(np.abs(ens_out)) + 1e-12) * 0.80
    ens_wav = AUDIO_DIR / "seven_sisters_middle_c_ensemble_12s.wav"
    with AudioFile(str(ens_wav), "w", SR, 2) as f:
        f.write(ens_out)
    ens_m4a = wav_to_m4a(ens_wav)

    sonify_data = {
        "calibration": {
            "anchor_star": "Taygeta (median of Seven Sisters, White, Pope et al. 2017)",
            "anchor_freq_cpd": NU_MED_TAYGETA_CPD,
            "anchor_audio_hz": round(C4_HZ, 4),
            "anchor_note": "C4 (Middle C)",
            "alpha0_hz_per_cpd": round(ALPHA0_HZ_PER_CPD, 4),
            "passband_3_octaves_hz": [round(C3_HZ, 2), round(C6_HZ, 2)],
            "passband_notes": ["C3", "C6"],
            "photometry_pipeline": "K2SC v2.0 + 913-star Campaign 4 Ensemble CBVs (lightkurve.CBVCorrector)",
        },
        "ensemble_track": {"wav": str(ens_wav), "m4a": str(ens_m4a), "order_east_to_west": [s["name"] for s in sisters_e2w]},
        "showcase_stars": records,
    }
    SONIFY_INDEX_JSON.write_text(json.dumps(sonify_data, indent=2))

    # Update `figures/tool_comparison_spectrograms.png`
    fig, axes = plt.subplots(4, 4, figsize=(16.5, 11.2), sharex=True, sharey=True)
    fig.patch.set_facecolor("white")
    eng_cols = [
        ("faithful_modal_linear", "1. Coherent Modal (Linear A_k)"),
        ("faithful_modal_perceptual", "2. Coherent Modal (Perceptual + Room)"),
        ("strauss_spectralizer_3oct", "3. STRAUSS Spectralizer (IFFT)"),
        ("phase_vocoder_waveform", "4. Direct / Phase-Vocoded Waveform"),
    ]
    star_rows = [
        ("Atlas", "Atlas (SPB, 8va 0)"),
        ("Taygeta", "Taygeta (Middle C4)"),
        ("Merope", "Merope (SPB, 8va 0)"),
        ("V650 Tau", "V650 Tau (δ Sct, 8va -6)"),
    ]
    im_last = None
    for ri, (sk, slbl) in enumerate(star_rows):
        for ci, (ek, elbl) in enumerate(eng_cols):
            ax = axes[ri, ci]
            dw, srw = sf.read(spectro_cache[sk][ek]["wav"], always_2d=True)
            f_sp, t_sp, Sxx = spectrogram(dw.mean(axis=1), fs=srw, nperseg=4096, noverlap=3072)
            fm = (f_sp >= 80.0) & (f_sp <= 1300.0)
            S_db = 10.0 * np.log10(np.maximum(Sxx[fm, :], 1e-14))
            vmax = float(np.percentile(S_db, 99.7))
            im_last = ax.pcolormesh(t_sp, f_sp[fm], S_db - vmax, vmin=-65.0, vmax=0.0, cmap="magma", shading="auto")
            for fh_line, ls_st in [(C3_HZ, "--"), (C4_HZ, ":"), (C6_HZ, "--")]:
                ax.axhline(fh_line, color="#38bdf8", lw=0.9, ls=ls_st, alpha=0.8)
            if ri == 0:
                ax.set_title(elbl, fontsize=10.2, fontweight="bold")
            if ci == 0:
                ax.set_ylabel(f"{slbl}\nAudio Freq [Hz]", fontsize=8.8, fontweight="bold")
            if ri == 3:
                ax.set_xlabel("Playback Time [s]", fontsize=9.5)
    cbar = fig.colorbar(im_last, ax=axes.ravel().tolist(), pad=0.015, aspect=35)
    cbar.set_label("Normalized Power [dB re peak] (Cyan lines: C3=131 Hz, C4=262 Hz, C6=1047 Hz)", fontsize=9.8)
    fig.suptitle(
        "K2SC + 913-Star Ensemble CBV Calibrated Audio — 4 Faithful Waveform Engines Confined to [C3, C6]",
        fontsize=12.2, fontweight="bold", y=0.985,
    )
    fig_spec = FIG_DIR / "tool_comparison_spectrograms.png"
    fig.savefig(fig_spec, dpi=180, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(fig_spec, ARTIFACT_DIR / fig_spec.name)
    return sonify_data


def build_79star_touchscreen_bundle(cal_npz: np.lib.npyio.NpzFile, sonify_data: dict) -> dict:
    """Build exact 79-star `UKS 18` K2 Pleiades touchscreen dataset (`catalogs/touchscreen_stars.json`)."""
    master = pd.read_csv(MASTER_CSV)
    star_sum = pd.read_csv(STAR_SUMMARY_CSV)
    manifest = pd.read_csv(MANIFEST_CSV)
    plan = json.loads(PLAN_JSON.read_text())
    disp_wcs = json.loads(REFINED_WCS_JSON.read_text())["display_aligned_2438x1758"]
    malin_wcs = json.loads(MALIN_WCS_JSON.read_text())["malin_uks018_north_up_east_left"]
    prev_density = json.loads(TOUCH_JSON.read_text()).get("density_audit", {}) if TOUCH_JSON.exists() else {}

    display_79_epics = [int(x) for x in plan["uks018_display_79_epics"]]
    cols_add = [c for c in ("gaia_dr3_source_id", "common_name", "hd_id", "hip_id", "in_hr24") if c not in star_sum.columns or c == "gaia_dr3_source_id"]
    merged = star_sum[star_sum["epic_id"].notna()].copy()
    merged["epic_int"] = merged["epic_id"].astype(int)
    merged = merged[merged["epic_int"].isin(display_79_epics)].merge(master[cols_add], on="gaia_dr3_source_id", how="left")
    merged = merged.sort_values("g_mag").drop_duplicates("epic_int").reset_index(drop=True)
    assert len(merged) == 79, f"Expected 79 stars in merged display table, got {len(merged)}"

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
        if pd.notna(r["lomb_scargle_peak_freq_cpd"]) and r["lomb_scargle_peak_freq_cpd"] >= 18.0 and r["lomb_scargle_peak_snr"] >= 10.0 and r["n_tess_files"] > 0:
            return "δ Scuti p-mode Pulsator"
        if pd.notna(r["g_mag"]) and r["g_mag"] < 6.8 and pd.notna(r["lomb_scargle_peak_snr"]) and r["lomb_scargle_peak_snr"] >= 10.0:
            return "Bright B/A Pulsator"
        if pd.notna(r["lomb_scargle_peak_snr"]) and r["lomb_scargle_peak_snr"] >= 8.0:
            return "Spotted FGKM Rotator"
        return "Cluster Member"

    merged["regime"] = [classify_star(r) for _, r in merged.iterrows()]
    showcase_by_tic = {r["tic_id"]: r for r in sonify_data["showcase_stars"]}

    touch_stars = []
    for _, row in merged.iterrows():
        tic_i = int(row["tic_id"])
        ep_i = int(row["epic_int"])
        is_show = tic_i in showcase_by_tic
        srec = showcase_by_tic.get(tic_i)
        regime = row["regime"]

        if is_show:
            disp_name = clean_star_display_name(row["main_id"], srec["name"] if srec["name"] != "Active K Dwarf" else "", row["hd_id"], ep_i, tic_i)
            if srec["name"] == "Active K Dwarf":
                disp_name = f"EPIC {ep_i}"
            elif srec["name"] == "V650 Tau":
                disp_name = "V650 Tau (HD 23643)"
            elif srec["name"] == "V624 Tau":
                disp_name = "V624 Tau (HD 23156)"
            elif srec["name"] == "HD 23642":
                disp_name = "HD 23642 (V1229 Tau)"
            short_name = srec["name"]
        else:
            disp_name = clean_star_display_name(row["main_id"], row["common_name"], row["hd_id"], ep_i, tic_i)
            short_name = disp_name.split("(")[0].strip()

        raw_spt = str(row["sp_type"]).strip() if pd.notna(row["sp_type"]) and str(row["sp_type"]).strip() else ""
        if is_show and srec.get("sp_type"):
            raw_spt = srec["sp_type"]
        sp_type = raw_spt if raw_spt else estimate_photometric_spt(
            float(row["bp_rp"]) if pd.notna(row["bp_rp"]) else None,
            float(row["g_mag"]) if pd.notna(row["g_mag"]) else None,
        )

        # Use 120s TESS SPOC ONLY for super-Nyquist delta Scuti (>20 d^-1); otherwise 100% pure K2SC+CBV K2!
        if "Scuti" in regime and row["n_tess_files"] > 0:
            rows_m = manifest[manifest["tic_id"] == tic_i]
            spoc = rows_m[(rows_m["mission_group"] == "TESS") & (rows_m["author"] == "SPOC") & (rows_m["sequence_number"].isin([42, 43, 44]))].sort_values("sequence_number")
            if not spoc.empty:
                tl_l, yl_l = [], []
                for _, sr_r in spoc.iterrows():
                    ti, yi = load_tess_fits_lc(sr_r["local_path"], "SPOC")
                    tl_l.append(ti); yl_l.append(yi - np.median(yi))
                tl, yl_cal = detrend_highpass_spline(np.concatenate(tl_l), np.concatenate(yl_l), window_days=2.0)
                ds_tag = "K2+TESS SPOC"
            else:
                first_tess = str(row["best_tess_paths"]).split(";")[0].strip()
                ti0, yi0 = load_tess_fits_lc(first_tess, row["best_tess_author"])
                tl, yl_cal = detrend_highpass_spline(ti0, yi0, window_days=2.0)
                ds_tag = "K2+TESS"
        else:
            tl = np.asarray(cal_npz[f"t_{ep_i}"], dtype=np.float64)
            yl_cal = np.asarray(cal_npz[f"ycor_{ep_i}"], dtype=np.float64)
            ds_tag = "K2 HALO+CBV" if ep_i < 201000000 else "K2 K2SC+CBV"

        lc_t, lc_y, spec_f, spec_p, modes_auto = extract_native_cbv_lc_and_10x_psd(
            tl, yl_cal, regime,
            is_maia=(short_name == "Maia"),
            is_merope=(short_name == "Merope"),
            is_showcase=is_show,
        )

        if is_show:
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
            vtype_short = "eb" if "Eclipsing" in regime else ("dsct" if "Scuti" in regime else ("rot" if "Rotator" in regime else "spb"))
            oct_m, alpha_star = choose_octave_shift_m(dom_cpd, vtype_short)
            dom_hz = round(dom_cpd * alpha_star, 2)
            note_str = freq_to_note_str(dom_hz)

        touch_stars.append({
            "tic_id": tic_i,
            "epic_id": ep_i,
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
    print(f"  Wrote 79-star `{TOUCH_JSON.name}` ({TOUCH_JSON.stat().st_size / 1024:.1f} KB; in_malin={out_bundle['star_count_malin']}, in_opo={out_bundle['star_count_opo']}).")
    return out_bundle


def render_79star_mockups_and_apps(touch_bundle: dict, sonify_data: dict) -> None:
    malin_img = np.asarray(Image.open(PROJECT_DIR / "images" / "malin_uks018_srgb_conditioned.jpg"))
    H_m, W_m = malin_img.shape[:2]
    malin_stars = [s for s in touch_bundle["stars"] if s["in_malin"]]
    taygeta = next(s for s in malin_stars if s["name"] == "Taygeta")
    maia = next(s for s in malin_stars if s["name"] == "Maia")

    def draw_sky_blue_rings_79(ax, active_tic: int):
        for s in reversed(malin_stars):
            x, y = s["x_malin"], s["y_malin"]
            is_sh = s["is_showcase"]
            s_area = 145.0 if is_sh else max(22.0, (15.4 - 0.78 * s["g_mag"]) ** 2)
            lw = 1.9 if is_sh else 1.25
            ax.scatter([x], [y], s=s_area * 1.15, facecolors="none", edgecolors="#04070f", linewidths=lw + 1.1, alpha=0.68, zorder=7)
            ax.scatter([x], [y], s=s_area, facecolors="none", edgecolors="#60A5FA", linewidths=lw, alpha=0.96 if is_sh else 0.88, zorder=8)
            if s["tic_id"] == active_tic:
                ax.scatter([x], [y], s=s_area * 2.2, facecolors="none", edgecolors="#fbbf24", linewidths=2.3, zorder=15)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(18.0, 7.6))
    fig.subplots_adjust(wspace=0.04, top=0.87, bottom=0.05)
    fig.patch.set_facecolor("#070b14")

    ax_l.imshow(malin_img, origin="upper", extent=[0, W_m, H_m, 0])
    draw_sky_blue_rings_79(ax_l, taygeta["tic_id"])
    draw_compact_popup_card(
        ax_l, taygeta,
        box_frac=(0.022, 0.655, 0.295, 0.320),
        accent_hex="#60A5FA",
        star_xy_px=(taygeta["x_malin"], taygeta["y_malin"]),
        canvas_wh=(W_m, H_m),
        dashed_leader=True,
    )
    ax_l.text(
        0.02, 0.024,
        "East ← · North ↑ · David Malin UKS 18 · Uncrowded 79 K2 Pleiades Stars in Sky Blue (#60A5FA)",
        transform=ax_l.transAxes, color="#e2e8f0", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.24", fc="#090d16", ec="#334155", alpha=0.88), zorder=25,
    )
    ax_l.set_xlim(0, W_m); ax_l.set_ylim(H_m, 0); ax_l.set_xticks([]); ax_l.set_yticks([])
    ax_l.set_title("Compact Top-Left Popup — Taygeta (B6IV · Middle C4 · K2SC+CBV)", color="white", fontsize=11.1, fontweight="bold", pad=10)

    ax_r.imshow(malin_img, origin="upper", extent=[0, W_m, H_m, 0])
    draw_sky_blue_rings_79(ax_r, maia["tic_id"])
    draw_compact_popup_card(
        ax_r, maia,
        box_frac=(0.025, 0.625, 0.295, 0.320),
        accent_hex="#fbbf24",
        star_xy_px=(maia["x_malin"], maia["y_malin"]),
        canvas_wh=(W_m, H_m),
        dashed_leader=False,
    )
    ax_r.text(
        0.02, 0.024,
        "913-Star Ensemble CBVs via lightkurve.CBVCorrector: 10.29 d Spot Intact + 10× Oversampled P(ν)",
        transform=ax_r.transAxes, color="#e2e8f0", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.24", fc="#090d16", ec="#334155", alpha=0.88), zorder=25,
    )
    ax_r.set_xlim(0, W_m); ax_r.set_ylim(H_m, 0); ax_r.set_xticks([]); ax_r.set_yticks([])
    ax_r.set_title("Compact Adjacent Popup — Maia (B7III HgMn · 10.29 d Chemical Spot)", color="white", fontsize=11.1, fontweight="bold", pad=10)

    fig.suptitle(
        "Macquarie / AAO-MQ Pleiades Touchscreen — 79 K2 Member Stars on David Malin UKS 18 (K2SC v2.0 + 913-Star Ensemble CBVs)",
        color="white", fontsize=12.4, fontweight="bold", y=0.965,
    )
    out_pop = FIG_DIR / "popup_placement_comparison_2way.png"
    fig.savefig(out_pop, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_pop, ARTIFACT_DIR / out_pop.name)

    # Update HTML template text accurately for 79 K2 stars & 10x oversampled K2SC+CBV calibration
    n_malin = touch_bundle["star_count_malin"]
    n_opo = touch_bundle["star_count_opo"]
    html_tpl = (
        KIOSK_V3_HTML
        .replace("(445 Stars, WCS 0.17 px)", f"({n_malin} K2 Stars, K2SC+CBV, WCS 0.17 px)")
        .replace("(283 Stars, WCS 1.35″)", f"({n_opo} K2 Stars, K2SC+CBV, WCS 1.35″)")
        .replace("8x Rayleigh-Oversampled", "10x Rayleigh-Oversampled")
    )

    APP_DIR.mkdir(parents=True, exist_ok=True)
    audio_urls = {
        srec["slug"]: {k: f"../audio/{srec['slug']}/{Path(v['m4a']).name}" for k, v in srec["renders"].items()}
        for srec in sonify_data["showcase_stars"]
    }
    kiosk_cfg = {
        "malin_src": "../images/malin_uks018_srgb_conditioned.jpg",
        "opt_src": "../images/display_optical_opo0420a_2438x1758.jpg",
        "ir_src": "../images/display_wise_ir_aligned_2438x1758.jpg",
        "ensemble_url": "../audio/" + Path(sonify_data["ensemble_track"]["m4a"]).name,
        "audio_urls": audio_urls,
        "stars": touch_bundle["stars"],
    }
    (APP_DIR / "index.html").write_text(html_tpl.replace("__EMBEDDED_CONFIG_JSON__", json.dumps(kiosk_cfg, separators=(",", ":"))))
    print(f"  Updated `app/index.html` ({(APP_DIR / 'index.html').stat().st_size / 1024:.1f} KB, all {n_malin} K2 stars).")

    # Build Standalone Side-Pane Prototype containing ALL 79 K2 stars!
    malin_b64 = encode_full_b64(PROJECT_DIR / "images" / "malin_uks018_srgb_conditioned.jpg", resize_wh=None, quality=85, subsampling=0)
    opt_b64 = encode_full_b64(PROJECT_DIR / "images" / "display_optical_opo0420a_2438x1758.jpg", resize_wh=(920, 663), quality=74, subsampling=2)

    compact_79_stars = []
    for s in touch_bundle["stars"]:
        sc = dict(s)
        fs_a = np.asarray(sc["spec_f"], dtype=float)
        ps_a = np.asarray(sc["spec_p"], dtype=float)
        cap_n = 720 if sc["is_showcase"] else 280
        if len(fs_a) > cap_n:
            km = np.zeros(len(fs_a), dtype=bool)
            pw = ps_a.copy()
            for _ in range(10 if sc["is_showcase"] else 6):
                pk = int(np.argmax(pw))
                if pw[pk] <= 0:
                    break
                km[max(0, pk - 24) : min(len(fs_a), pk + 25)] = True
                pw[max(0, pk - 24) : min(len(fs_a), pk + 25)] = 0.0
            rem = max(cap_n - int(km.sum()), 90)
            km[np.linspace(0, len(fs_a) - 1, rem).astype(int)] = True
            ik = np.where(km)[0]
            sc["spec_f"] = [round(float(x), 4) for x in fs_a[ik]]
            sc["spec_p"] = [round(float(x), 1) for x in ps_a[ik]]
        compact_79_stars.append(sc)

    sidepane_cfg = {
        "malin_src": malin_b64,
        "opt_src": opt_b64,
        "ir_src": None,
        "ensemble_url": None,
        "audio_urls": None,
        "stars": compact_79_stars,
    }
    tmp_html = Path("/tmp/pleiades_sidepane_source.html")
    tmp_html.write_text(html_tpl.replace("__EMBEDDED_CONFIG_JSON__", json.dumps(sidepane_cfg, separators=(",", ":"))))
    print(f"  Staged 79-star standalone side-pane HTML at `{tmp_html}` ({tmp_html.stat().st_size / 1024:.1f} KB).")


def main() -> None:
    t0 = time.perf_counter()
    with np.load(CAL_NPZ) as cal_npz:
        sonify_data = refresh_studio_audio_from_cbv(cal_npz)
        touch_bundle = build_79star_touchscreen_bundle(cal_npz, sonify_data)
    render_79star_mockups_and_apps(touch_bundle, sonify_data)
    print(f"\nCompleted Stage 5 audio + 79-star kiosk + prototype refresh in {time.perf_counter() - t0:.1f}s!")


if __name__ == "__main__":
    main()
