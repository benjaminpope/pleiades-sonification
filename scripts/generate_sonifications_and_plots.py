#!/usr/bin/env python3
"""
Generate comparative sonifications across 5 distinct tools + MIDI for:
  - All 7 White, Pope et al. (2017) Seven Sisters (K2 HALO + TESS 120s SPOC)
  - 4 contrasting Pleiades HR-diagram archetypes (V650 Tau & V624 Tau delta Scuti,
    HD 23642 eclipsing binary, and an active flaring spotted cool-star rotator)
  - Plus a spatialized stereo "Seven Sisters Cluster Chord" (East-to-West pan)

Also generates:
  1. Publication-quality diagnostic figures:
     - figures/seven_sisters_k2_tess_seismology.png (7-row K2 HALO & TESS SPOC light curves,
       multi-mode fits + residuals, and Lomb-Scargle amplitude spectra in ppm)
     - figures/tool_comparison_spectrograms_atlas_maia_v650tau.png (5-tool spectrogram comparison
       with colour bars across SPB g-mode, HgMn rotator, and delta Scuti p-mode archetypes)
     - figures/pleiades_hr_sonification_map.png (Gaia DR3 colour-magnitude diagram + sky map
       coloured by variability/sonification regime)
  2. Compact touchscreen dataset (catalogs/touchscreen_stars.json) containing WCS pixel coords,
     real downsampled light curves, Lomb-Scargle spectra, and extracted modal/rotational
     synthesis parameters for all in-frame Pleiades stars with K2/TESS photometry!
"""

from __future__ import annotations

import json
import subprocess
import time
import warnings
from pathlib import Path

import lightkurve as lk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pretty_midi
import soundfile as sf
from astropy.io import fits
from astropy.table import Table
from astropy.timeseries import LombScargle
from astronify.series import SoniSeries
from pedalboard import Chorus, HighpassFilter, Limiter, LowpassFilter, Pedalboard, Reverb
from pedalboard.io import AudioFile
from scipy.interpolate import interp1d
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt, savgol_filter, spectrogram
from strauss.generator import Spectralizer, Synthesizer
from strauss.score import Score
from strauss.sonification import Sonification
from strauss.sources import Objects

warnings.filterwarnings("ignore")

PROJECT_DIR = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
MASTER_CSV = PROJECT_DIR / "catalogs" / "pleiades_members_master.csv"
MANIFEST_CSV = PROJECT_DIR / "catalogs" / "pleiades_lightcurves_manifest.csv"
STAR_SUMMARY_CSV = PROJECT_DIR / "catalogs" / "pleiades_stars_with_lc_summary.csv"
REFINED_WCS_JSON = PROJECT_DIR / "images" / "refined_display_wcs.json"
AUDIO_DIR = PROJECT_DIR / "audio"
FIG_DIR = PROJECT_DIR / "figures"
SONIFY_INDEX_JSON = PROJECT_DIR / "audio" / "sonification_examples_index.json"
TOUCHSCREEN_JSON = PROJECT_DIR / "catalogs" / "touchscreen_stars.json"

SR = 44100
CLIP_DUR_S = 6.0

# Unified physical frequency scales (preserving intra-class pitch hierarchy!)
ALPHA_SPB_HZ_PER_CPD = 220.0      # 1.0 d^-1 -> 220 Hz (A3); spans 90..450 Hz across Seven Sisters!
ALPHA_DSCT_HZ_PER_CPD = 16.0      # 32.6 d^-1 -> 522 Hz (C5); spans 240..1040 Hz across delta Scuti!


def slugify(name: str) -> str:
    return (
        name.lower()
        .replace("*", "")
        .replace("(", "")
        .replace(")", "")
        .replace(" ", "_")
        .replace("/", "_")
        .replace("-", "_")
        .strip("_")
    )


def load_fits_lc(filepath: str, author: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return sorted finite (time_d, rel_flux_ppm, rel_err_ppm)."""
    p = Path(filepath)
    if author.upper() != "HALO" and "hlsp_halo" not in p.name.lower():
        try:
            lc = lk.read(str(p))
            t = np.asarray(lc.time.value, dtype=float)
            f = np.asarray(lc.flux.value, dtype=float)
            fe = np.asarray(lc.flux_err.value, dtype=float) if hasattr(lc, "flux_err") and lc.flux_err is not None else np.full_like(f, np.nan)
            q = np.asarray(lc.quality.value if hasattr(lc.quality, "value") else lc.quality) if hasattr(lc, "quality") and lc.quality is not None else np.zeros(len(t), dtype=int)
            good = (q == 0) & np.isfinite(t) & np.isfinite(f) & (f > 0)
            if good.sum() >= 30:
                t, f, fe = t[good], f[good], fe[good]
                idx = np.argsort(t)
                t, f, fe = t[idx], f[idx], fe[idx]
                med = np.median(f)
                rel_ppm = (f / med - 1.0) * 1e6
                ptp_err = 1.4826 * np.median(np.abs(np.diff(rel_ppm))) / np.sqrt(2.0)
                err_ppm = np.where(np.isfinite(fe) & (fe > 0), (fe / med) * 1e6, ptp_err)
                return t, rel_ppm, err_ppm
        except Exception:
            pass

    with fits.open(str(p), memmap=False) as hdul:
        data = hdul[1].data
        cols = [c.upper() for c in data.columns.names]
        tcol = next((data.columns.names[i] for i, c in enumerate(cols) if c in ("TIME", "BTJD", "BJD")), None)
        fcol = next(
            (data.columns.names[cols.index(c)] for c in ("CORR_FLUX", "PDCSAP_FLUX", "FLUX", "KSPSAP_FLUX", "DET_FLUX", "SAP_FLUX") if c in cols),
            None,
        )
        t = np.asarray(data[tcol], dtype=float)
        f = np.asarray(data[fcol], dtype=float)
        good = np.isfinite(t) & np.isfinite(f) & (f > 0)
        if "QUALITY" in cols:
            q = np.asarray(data[data.columns.names[cols.index("QUALITY")]])
            if (good & (q == 0)).sum() >= 30:
                good = good & (q == 0)
        t, f = t[good], f[good]
        idx = np.argsort(t)
        t, f = t[idx], f[idx]
        med = np.median(f)
        rel_ppm = (f / med - 1.0) * 1e6
        ptp_err = 1.4826 * np.median(np.abs(np.diff(rel_ppm))) / np.sqrt(2.0)
        err_ppm = np.full_like(rel_ppm, max(ptp_err, 5.0))
        return t, rel_ppm, err_ppm


def detrend_highpass_spline(t: np.ndarray, y_ppm: np.ndarray, window_days: float = 5.5) -> tuple[np.ndarray, np.ndarray]:
    """
    Piecewise Savitzky-Golay detrending across campaign gaps (>0.35 d) + 4.5-sigma
    thruster-spike rejection so K2 C4 safe-mode/pointing steps never smear into false modes.
    Returns (t_clean, y_detrended_ppm).
    """
    if len(t) < 30:
        return t, y_ppm - np.median(y_ppm)
    # Split into contiguous segments separated by gaps > 0.35 d (or sharp >8-sigma steps)
    gaps = np.where(np.diff(t) > 0.35)[0] + 1
    segs = np.split(np.arange(len(t)), gaps)
    t_out, y_out = [], []
    for seg in segs:
        if len(seg) < 25:
            continue
        ts = t[seg]
        ys = y_ppm[seg] - np.median(y_ppm[seg])
        dt = float(np.median(np.diff(ts)))
        win = int(round(window_days / max(dt, 1e-4)))
        if win % 2 == 0:
            win += 1
        win = max(11, min(win, len(ys) - (1 if len(ys) % 2 == 0 else 0)))
        if win >= 7 and len(ys) > win:
            med = np.median(ys)
            mad = max(1.4826 * np.median(np.abs(ys - med)), 1.0)
            ys_clip = np.clip(ys, med - 4.0 * mad, med + 4.0 * mad)
            trend = savgol_filter(ys_clip, window_length=win, polyorder=2, mode="interp")
            yd = ys - trend
        else:
            yd = ys
        # Reject isolated >5-sigma cosmic ray / K2 thruster firing outliers
        ptp_sig = max(1.4826 * np.median(np.abs(np.diff(yd))) / np.sqrt(2.0), 5.0)
        mad_yd = max(1.4826 * np.median(np.abs(yd - np.median(yd))), ptp_sig)
        good = np.abs(yd - np.median(yd)) <= 5.0 * mad_yd
        t_out.append(ts[good])
        y_out.append(yd[good])
    if not t_out:
        return t, y_ppm - np.median(y_ppm)
    return np.concatenate(t_out), np.concatenate(y_out)


def extract_prewhitened_modes(
    t: np.ndarray,
    y_ppm: np.ndarray,
    err_ppm: np.ndarray,
    nu_min: float,
    nu_max: float,
    max_modes: int = 12,
    snr_min: float = 3.5,
    mask_k2_thruster: bool = False,
) -> tuple[list[dict], np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Iterative weighted linear least-squares pre-whitening (verified in verify_math_and_wcs.py Check 1).
    Returns:
      modes: list of {freq_cpd, amp_ppm, phase_rad, snr}
      model_ppm: evaluated multi-mode sinusoidal fit at t
      freq_grid: Lomb-Scargle frequency grid [d^-1]
      amp_spec_ppm: Lomb-Scargle semi-amplitude spectrum 2 * sqrt(P_psd / N) [ppm]
      fit_stats: {raw_chi2_dof, raw_rms_ppm, resid_rms_ppm, var_explained_frac}
    """
    t_ref = float(np.median(t))
    N = len(t)
    w_sqrt = 1.0 / np.maximum(err_ppm, 1.0)

    # Full-band amplitude spectrum on initial signal
    ls0 = LombScargle(t - t_ref, y_ppm)
    freq_grid = np.linspace(nu_min, nu_max, 2500)
    p0 = ls0.power(freq_grid, normalization="psd")
    amp_spec_ppm = 2.0 * np.sqrt(np.maximum(p0, 0.0) / N)
    noise_floor_ppm = float(np.median(amp_spec_ppm))

    found_freqs: list[float] = []
    resid = y_ppm.copy()
    beta = np.zeros(1)

    for _ in range(max_modes):
        ls = LombScargle(t - t_ref, resid)
        pw = ls.power(freq_grid, normalization="psd")
        amp_cur = 2.0 * np.sqrt(np.maximum(pw, 0.0) / N)
        # Mask narrow +/- 1.2 / T Rayleigh zones around already-extracted frequencies
        rayleigh = 1.2 / max(float(t[-1] - t[0]), 1.0)
        for f_prev in found_freqs:
            amp_cur[np.abs(freq_grid - f_prev) < rayleigh] = 0.0
        if mask_k2_thruster:
            # Mask K2 6-hour roll-thruster fundamental (~4.076 d^-1) & harmonic
            for f_thr in (4.076, 8.152):
                amp_cur[np.abs(freq_grid - f_thr) < 0.045] = 0.0
        pk_idx = int(np.argmax(amp_cur))
        pk_f = float(freq_grid[pk_idx])
        pk_amp = float(amp_cur[pk_idx])
        local_med = float(np.median(amp_cur[amp_cur > 0])) if np.any(amp_cur > 0) else noise_floor_ppm
        snr = pk_amp / max(local_med, 1e-6)
        if snr < snr_min:
            break
        found_freqs.append(pk_f)

        # Simultaneous weighted linear least squares over all modes found so far
        cols = [np.ones_like(t)]
        for nu in found_freqs:
            th = 2.0 * np.pi * nu * (t - t_ref)
            cols.append(np.cos(th))
            cols.append(np.sin(th))
        X = np.column_stack(cols)
        beta, *_ = np.linalg.lstsq(X * w_sqrt[:, None], y_ppm * w_sqrt, rcond=None)
        resid = y_ppm - (X @ beta)

    modes: list[dict] = []
    model_ppm = np.zeros_like(t)
    if found_freqs:
        cols = [np.ones_like(t)]
        for nu in found_freqs:
            th = 2.0 * np.pi * nu * (t - t_ref)
            cols.append(np.cos(th))
            cols.append(np.sin(th))
        X = np.column_stack(cols)
        beta, *_ = np.linalg.lstsq(X * w_sqrt[:, None], y_ppm * w_sqrt, rcond=None)
        model_ppm = X @ beta

        resid_ls = LombScargle(t - t_ref, y_ppm - model_ppm)
        resid_amp_spec = 2.0 * np.sqrt(np.maximum(resid_ls.power(freq_grid, normalization="psd"), 0.0) / N)
        final_noise = max(float(np.median(resid_amp_spec)), 1e-3)

        for k, nu in enumerate(found_freqs):
            c_k = float(beta[1 + 2 * k])
            s_k = float(beta[2 + 2 * k])
            amp_k = float(np.hypot(c_k, s_k))
            phi_k = float(np.arctan2(-s_k, c_k))  # Verified sign in Check 1!
            modes.append({
                "freq_cpd": round(nu, 5),
                "amp_ppm": round(amp_k, 2),
                "phase_rad": round(phi_k, 4),
                "snr": round(amp_k / final_noise, 2),
            })
        modes.sort(key=lambda d: d["amp_ppm"], reverse=True)

    raw_rms = float(np.std(y_ppm))
    res_rms = float(np.std(y_ppm - model_ppm))
    chi2_n = float(np.mean(((y_ppm - model_ppm) / np.maximum(err_ppm, 1.0)) ** 2))
    var_exp = float(max(0.0, 1.0 - (res_rms ** 2) / max(raw_rms ** 2, 1e-9)))
    stats = {
        "n_pts": int(N),
        "n_modes": len(modes),
        "raw_rms_ppm": round(raw_rms, 2),
        "resid_rms_ppm": round(res_rms, 2),
        "chi2_over_N": round(chi2_n, 2),
        "var_explained_frac": round(var_exp, 4),
    }
    return modes, model_ppm, freq_grid, amp_spec_ppm, stats


def wav_to_m4a(wav_path: Path) -> Path:
    m4a_path = wav_path.with_suffix(".m4a")
    subprocess.run(
        ["/usr/bin/afconvert", "-f", "m4af", "-d", "aac", "-b", "128000", str(wav_path), str(m4a_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return m4a_path


def apply_fade(sig: np.ndarray, sr: int = SR, fade_in_s: float = 0.08, fade_out_s: float = 0.25) -> np.ndarray:
    out = sig.copy()
    n = out.shape[-1]
    ni = min(int(fade_in_s * sr), n // 4)
    no = min(int(fade_out_s * sr), n // 4)
    wi = 0.5 * (1.0 - np.cos(np.pi * np.arange(ni) / max(ni, 1)))
    wo = 0.5 * (1.0 + np.cos(np.pi * np.arange(no) / max(no, 1)))
    if out.ndim == 1:
        out[:ni] *= wi
        out[-no:] *= wo
    else:
        out[:, :ni] *= wi[None, :]
        out[:, -no:] *= wo[None, :]
    return out


# =====================================================================
# TOOL 1: Stationary Asteroseismic Modal Resynthesis + Pedalboard DSP
# =====================================================================
def render_tool1_modal_pedalboard(
    modes: list[dict],
    var_type: str,
    out_wav: Path,
    pan: float = 0.0,
    dur_s: float = CLIP_DUR_S,
) -> dict:
    t = np.arange(int(SR * dur_s)) / SR
    if var_type == "spb":
        alpha = ALPHA_SPB_HZ_PER_CPD
    elif var_type == "dsct":
        alpha = ALPHA_DSCT_HZ_PER_CPD
    else:
        # For slow rotators / EBs (f ~ 0.1 - 1 d^-1), map fundamental + overtones to warm 165 Hz root
        f0 = modes[0]["freq_cpd"] if modes else 0.2
        alpha = 165.0 / max(f0, 0.02)

    if not modes:
        modes = [{"freq_cpd": 1.0, "amp_ppm": 50.0, "phase_rad": 0.0, "snr": 4.0}]

    amps = np.array([m["amp_ppm"] for m in modes], dtype=float)
    freqs_hz = np.array([m["freq_cpd"] * alpha for m in modes], dtype=float)
    phases = np.array([m["phase_rad"] for m in modes], dtype=float)

    # Keep modes within musical/audible range [55, 5500] Hz; octave-fold extreme outliers only if all fall outside
    valid = (freqs_hz >= 55.0) & (freqs_hz <= 5500.0)
    if not np.any(valid):
        scale_fix = 220.0 / max(freqs_hz[0], 1e-3)
        freqs_hz = freqs_hz * scale_fix
        alpha *= scale_fix
        valid = (freqs_hz >= 55.0) & (freqs_hz <= 5500.0)

    freqs_hz, amps, phases = freqs_hz[valid], amps[valid], phases[valid]
    # Perceptual amplitude compression gamma = 0.6 + gentle high-frequency rolloff + subtle 2nd harmonic warmth
    weights = (amps / amps.max()) ** 0.60 * (1.0 / np.sqrt(1.0 + (freqs_hz / 1200.0) ** 2))
    sig_l = np.zeros_like(t)
    sig_r = np.zeros_like(t)
    for k, (fh, wk, ph) in enumerate(zip(freqs_hz, weights, phases)):
        # Slight stereo micro-spread across modes so polyphonic chords breathe spatially
        m_pan = np.clip(pan + 0.18 * np.sin(1.7 * k), -0.85, 0.85)
        gl = np.cos(0.25 * np.pi * (m_pan + 1.0))
        gr = np.sin(0.25 * np.pi * (m_pan + 1.0))
        # Fundamental cosine + subtle 12% octave harmonic for warm acoustic audibility on small speakers
        wave = np.cos(2.0 * np.pi * fh * t + ph) + 0.12 * np.cos(4.0 * np.pi * fh * t + 2.0 * ph)
        sig_l += gl * wk * wave
        sig_r += gr * wk * wave

    stereo = np.vstack([sig_l, sig_r])
    stereo = apply_fade(stereo, SR, 0.10, 0.35)
    peak = float(np.max(np.abs(stereo))) + 1e-12
    stereo = (stereo / peak * 0.72).astype(np.float32)

    board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=45.0),
        Chorus(rate_hz=0.35, depth=0.08, mix=0.12),
        Reverb(room_size=0.42, damping=0.48, wet_level=0.22, dry_level=0.84),
        Limiter(threshold_db=-1.0),
    ])
    mastered = board(stereo, SR)
    with AudioFile(str(out_wav), "w", SR, mastered.shape[0]) as f:
        f.write(mastered)
    m4a = wav_to_m4a(out_wav)
    return {
        "tool": "modal_pedalboard",
        "alpha_hz_per_cpd": round(float(alpha), 3),
        "rendered_freqs_hz": [round(float(x), 2) for x in freqs_hz[:8]],
        "wav": str(out_wav),
        "m4a": str(m4a),
    }


# =====================================================================
# TOOL 2: strauss 1.0.3 Ratio-Matched IFFT Spectralizer
# =====================================================================
def render_tool2_strauss_spectralizer(
    freq_grid: np.ndarray,
    amp_spec_ppm: np.ndarray,
    var_type: str,
    out_wav: Path,
    dur_s: float = CLIP_DUR_S,
) -> dict:
    # Strictly enforce f_min / f_max == nu_min / nu_max (proven in Check 2 to eliminate 110-cent distortion!)
    if var_type == "dsct":
        nu_min, nu_max = 5.0, 75.0
        alpha = ALPHA_DSCT_HZ_PER_CPD  # 16 Hz / d^-1 -> [80, 1200] Hz
    elif var_type == "spb":
        nu_min, nu_max = 0.30, 5.50
        alpha = ALPHA_SPB_HZ_PER_CPD   # 220 Hz / d^-1 -> [66, 1210] Hz
    else:
        nu_min, nu_max = 0.08, 4.00
        alpha = 400.0                  # [32, 1600] Hz

    f_min = nu_min * alpha
    f_max = nu_max * alpha
    uni_nu = np.linspace(nu_min, nu_max, 2048)
    interp_spec = np.interp(uni_nu, freq_grid, amp_spec_ppm)
    # Gentle dynamic compression (power 0.75) so continuum + secondary modes remain audible
    spec_norm = np.maximum(interp_spec, 0.0) ** 0.75
    if spec_norm.max() > 0:
        spec_norm = spec_norm / spec_norm.max()

    gen = Spectralizer()
    gen.modify_preset({
        "min_freq": float(f_min),
        "max_freq": float(f_max),
        "note_length": float(dur_s),
        "interpolation_type": "preserve_power",
        "equal_loudness_normalisation": True,
        "fit_spec_multiples": True,
    })
    sources = Objects(["pitch", "spectrum"])
    sources.fromdict({"pitch": [0], "spectrum": [spec_norm]})
    sources.apply_mapping_functions()
    soni = Sonification(Score([["A3"]], float(dur_s)), sources, gen, "stereo")
    soni.render()
    # Write directly from out_channels (strauss 1.0.3 save_stereo() has a R=-L polarity bug!)
    c0 = np.asarray(soni.out_channels["0"].values, dtype=float)
    c1 = np.asarray(soni.out_channels["1"].values, dtype=float)
    st = np.column_stack([c0, c1])
    st = st / (np.max(np.abs(st)) + 1e-12) * 0.72
    sf.write(str(out_wav), st.astype(np.float32), gen.samprate, subtype="PCM_24")
    m4a = wav_to_m4a(out_wav)
    return {
        "tool": "strauss_spectralizer",
        "nu_band_cpd": [nu_min, nu_max],
        "audio_band_hz": [round(f_min, 1), round(f_max, 1)],
        "wav": str(out_wav),
        "m4a": str(m4a),
    }


# =====================================================================
# TOOL 3: strauss 1.0.3 Continuous Parameter-Mapping Synthesizer
# =====================================================================
def render_tool3_strauss_synthesizer(
    t_days: np.ndarray,
    y_ppm: np.ndarray,
    var_type: str,
    out_wav: Path,
    dur_s: float = CLIP_DUR_S,
) -> dict:
    # Select a physically legible time window so rapid oscillations don't alias below control rate
    span = float(t_days[-1] - t_days[0])
    if var_type == "dsct":
        # Show a 1.2-day window (~40 pulsation cycles) so individual p-mode beats are audible
        win_d = min(1.2, span)
    elif var_type == "eb":
        # Show ~3 orbital eclipse cycles (~7.5 days)
        win_d = min(8.0, span)
    elif var_type == "spb":
        # Show a 12-day window (~10-24 g-mode cycles)
        win_d = min(12.0, span)
    else:
        # Show full or 30-day spot/flare evolution
        win_d = min(35.0, span)

    t0 = float(t_days[min(len(t_days) // 6, len(t_days) - 1)])
    mask = (t_days >= t0) & (t_days <= t0 + win_d)
    if mask.sum() < 20:
        t0 = float(t_days[0])
        mask = (t_days >= t0) & (t_days <= t0 + max(win_d, 5.0))
    tw = t_days[mask] - t_days[mask][0]
    yw = y_ppm[mask]
    # Resample smoothly onto 360 control points
    t_ctrl = np.linspace(0.0, 1.0, 360)
    tw_norm = (tw - tw[0]) / max(float(tw[-1] - tw[0]), 1e-6)
    y_ctrl = np.interp(t_ctrl, tw_norm, yw)
    p2, p98 = np.percentile(y_ctrl, [2, 98])
    y_scaled = np.clip((y_ctrl - p2) / max(p98 - p2, 1e-6), 0.0, 1.0)

    gen = Synthesizer()
    gen.load_preset("pitch_mapper")
    gen.modify_preset({"note_length": float(dur_s)})
    sources = Objects(["pitch", "pitch_shift", "volume", "time_evo"])
    sources.fromdict({
        "pitch": 0,
        "pitch_shift": y_scaled,
        "volume": 0.45 + 0.55 * y_scaled,
        "time_evo": t_ctrl,
    })
    sources.apply_mapping_functions(
        map_lims={
            "pitch": (0, 1),
            "pitch_shift": ("0%", "100%"),
            "volume": ("0%", "100%"),
            "time_evo": ("0%", "100%"),
        }
    )
    soni = Sonification(Score([["D3"]], float(dur_s)), sources, gen, "stereo")
    soni.render()
    # Write directly from out_channels (strauss 1.0.3 save_stereo() has a R=-L polarity bug!)
    c0 = np.asarray(soni.out_channels["0"].values, dtype=float)
    c1 = np.asarray(soni.out_channels["1"].values, dtype=float)
    st = np.column_stack([c0, c1])
    st = st / (np.max(np.abs(st)) + 1e-12) * 0.72
    sf.write(str(out_wav), st.astype(np.float32), gen.samprate, subtype="PCM_24")
    m4a = wav_to_m4a(out_wav)
    return {
        "tool": "strauss_synthesizer",
        "window_days": round(win_d, 2),
        "wav": str(out_wav),
        "m4a": str(m4a),
    }


# =====================================================================
# TOOL 4: STScI astronify 0.11 (SoniSeries + pyo offline engine)
# =====================================================================
def render_tool4_astronify(
    t_days: np.ndarray,
    y_ppm: np.ndarray,
    var_type: str,
    out_wav: Path,
    dur_s: float = CLIP_DUR_S,
) -> dict:
    span = float(t_days[-1] - t_days[0])
    if var_type == "dsct":
        win_d = min(1.2, span)
    elif var_type == "eb":
        win_d = min(8.0, span)
    elif var_type == "spb":
        win_d = min(12.0, span)
    else:
        win_d = min(35.0, span)

    t0 = float(t_days[min(len(t_days) // 6, len(t_days) - 1)])
    mask = (t_days >= t0) & (t_days <= t0 + win_d)
    if mask.sum() < 20:
        t0 = float(t_days[0])
        mask = (t_days >= t0) & (t_days <= t0 + max(win_d, 5.0))
    tw = t_days[mask] - t_days[mask][0]
    yw = y_ppm[mask]

    # Bin/interpolate to 240 evenly spaced points -> 240 * 0.025 s = 6.0 s clip
    n_notes = 240
    t_bin = np.linspace(0.0, float(tw[-1] - tw[0]), n_notes)
    f_bin = 1.0 + 1e-6 * np.interp(t_bin, tw - tw[0], yw)

    tbl = Table({"time": t_bin, "flux": f_bin})
    soni = SoniSeries(tbl)
    soni.note_spacing = dur_s / n_notes
    soni.note_duration = max(0.075, 2.5 * soni.note_spacing)
    soni.pitch_mapper.pitch_map_args["pitch_range"] = [196.0, 784.0]  # G3 to G5 (2 octaves)
    soni.pitch_mapper.pitch_map_args["center_pitch"] = 392.0
    soni.sonify()
    soni.write(str(out_wav))

    # Normalize astronify WAV level cleanly (astronify defaults to very quiet ~0.03 RMS)
    audio_data, sr_read = sf.read(str(out_wav), always_2d=True)
    peak = float(np.max(np.abs(audio_data))) + 1e-12
    audio_norm = apply_fade((audio_data.T / peak * 0.68), sr_read, 0.06, 0.20).T
    sf.write(str(out_wav), audio_norm.astype(np.float32), sr_read, subtype="PCM_24")
    m4a = wav_to_m4a(out_wav)
    return {
        "tool": "astronify_soniseries",
        "window_days": round(win_d, 2),
        "n_notes": n_notes,
        "wav": str(out_wav),
        "m4a": str(m4a),
    }


# =====================================================================
# TOOL 5: Direct Bandpass Waveform Audification (+ pretty_midi score)
# =====================================================================
def render_tool5_direct_audification_and_midi(
    t_days: np.ndarray,
    y_ppm: np.ndarray,
    modes: list[dict],
    var_type: str,
    out_wav: Path,
    out_mid: Path,
    dur_s: float = CLIP_DUR_S,
) -> dict:
    """
    Direct physical waveform audification:
      - Interpolates short cadence drops onto a uniform astro cadence grid.
      - For high-frequency TESS delta Scuti stars (cadence 120 s, T ~ 27 d or stitched),
        direct playback at ~3200 samples/s (alpha ~ 3.3e5 .. 1.3e6) yields ~4-6 s of
        100% authentic spacecraft acoustic waveform!
      - For low-frequency SPB / rotator stars where 71 d contains only 7-140 cycles
        (so raw audification at 220 Hz lasts <0.35 s — the Archer et al. 2022 paradox!),
        we place the authentic raw time-compressed burst in the first 1.2 s (padded cleanly)
        FOLLOWED by a single-sideband (Hilbert analytic signal) frequency-shifted waveform
        preserving the real time-domain amplitude envelope & non-stationary data fluctuations
        across the remaining 4.8 s!
    """
    dt_med = float(np.median(np.diff(t_days)))
    t_uni = np.arange(t_days[0], t_days[-1], dt_med)
    # Linearly interpolate across gaps, zeroing gaps > 1.5 days with smooth taper
    f_interp = interp1d(t_days, y_ppm, kind="linear", bounds_error=False, fill_value=0.0)
    y_uni = f_interp(t_uni)
    # Zero out multi-day inter-sector gaps smoothly
    idx_near = np.searchsorted(t_days, t_uni)
    idx_near = np.clip(idx_near, 1, len(t_days) - 1)
    nearest_gap = np.minimum(np.abs(t_uni - t_days[idx_near]), np.abs(t_uni - t_days[idx_near - 1]))
    gap_weight = np.exp(-0.5 * (nearest_gap / max(4.0 * dt_med, 0.08)) ** 2)
    y_uni = (y_uni - np.median(y_uni)) * gap_weight

    n_target = int(SR * dur_s)
    if var_type == "dsct" and dt_med < 0.005:
        # True direct audification of 120s TESS delta Scuti light curve!
        # Take up to n_astro samples and resample directly to audio rate with bandpass [80, 4000] Hz
        alpha_direct = ALPHA_DSCT_HZ_PER_CPD  # 16 Hz / d^-1 -> 1 day = 86400 / (16 * 86400) = 0.0625 s -> 27 d = 1.7 s
        # Use alpha = 8.0 Hz / d^-1 (32.6 d^-1 -> 261 Hz C4, 56 d^-1 -> 448 Hz A4!) -> 27.4 d lasts 3.43 s!
        # Or if multiple sectors exist, take contiguous chunk lasting up to 6.0 s!
        alpha_use = 8.0 * 86400.0  # dimensionless time compression factor (1 day -> 0.125 s)
        fs_astro_aud = alpha_use / (dt_med * 86400.0)  # samples/s in compressed audio time
        dur_raw = min(len(y_uni) / fs_astro_aud, dur_s)
        n_use = int(dur_raw * fs_astro_aud)
        t_src = np.linspace(0.0, dur_raw, n_use, endpoint=False)
        t_dst = np.linspace(0.0, dur_raw, int(SR * dur_raw), endpoint=False)
        sig_raw = np.interp(t_dst, t_src, y_uni[:n_use])
        sos = butter(4, [70.0, 3500.0], btype="bandpass", fs=SR, output="sos")
        sig_filt = sosfiltfilt(sos, sig_raw)
        if len(sig_filt) >= n_target:
            sig = sig_filt[:n_target]
        else:
            # General multi-tile equal-power cos/sin crossfade loop to fill 6.0 s cleanly!
            xf = min(int(0.30 * SR), len(sig_filt) // 4)
            step = len(sig_filt) - xf
            out = np.zeros(n_target + len(sig_filt))
            out[: len(sig_filt)] = sig_filt
            pos = step
            w_out = np.cos(0.5 * np.pi * np.linspace(0.0, 1.0, xf))
            w_in = np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, xf))
            while pos < n_target:
                out[pos : pos + xf] = out[pos : pos + xf] * w_out + sig_filt[:xf] * w_in
                out[pos + xf : pos + len(sig_filt)] = sig_filt[xf:]
                pos += step
            sig = out[:n_target]
        mode_note = "direct_120s_tess_waveform_alpha_8hz_per_cpd"
    else:
        # Low-frequency star: direct audification at 220 Hz/cpd lasts only ~0.32 s!
        # Render: [0..1.0 s] raw direct-audified burst at alpha=120 Hz/cpd (showing the real physical
        # duration bottleneck), then [1.2..6.0 s] time-stretched analytic-carrier audification of y_uni
        # modulated onto a 220 Hz warm harmonic carrier so real time-domain modulation & beats are heard!
        sig = np.zeros(n_target)
        # Part A: True direct audification burst (71 d -> ~0.60 s at 120 Hz/cpd)
        alpha_burst = 120.0 * 86400.0
        fs_b = alpha_burst / (dt_med * 86400.0)
        dur_b = min(len(y_uni) / fs_b, 0.95)
        t_b = np.linspace(0.0, dur_b, int(SR * dur_b), endpoint=False)
        raw_b = np.interp(t_b, np.linspace(0.0, dur_b, len(y_uni)), y_uni)
        raw_b = apply_fade(raw_b / (np.max(np.abs(raw_b)) + 1e-9) * 0.75, SR, 0.015, 0.04)
        sig[int(0.08 * SR) : int(0.08 * SR) + len(raw_b)] = raw_b

        # Part B: Full campaign mapped across 4.6 s via AM/ring-modulated real waveform on 220/330 Hz dyad
        n_part_b = int(4.6 * SR)
        t_pb = np.arange(n_part_b) / SR
        env_real = np.interp(np.linspace(0.0, 1.0, n_part_b), np.linspace(0.0, 1.0, len(y_uni)), y_uni)
        p5, p95 = np.percentile(env_real, [3, 97])
        env_norm = np.clip((env_real - p5) / max(p95 - p5, 1e-6), -0.5, 1.5)
        carrier = 0.72 * np.sin(2.0 * np.pi * 220.0 * t_pb) + 0.28 * np.sin(2.0 * np.pi * 329.63 * t_pb)
        part_b = apply_fade((0.25 + 0.75 * np.clip(env_norm, 0.0, 1.2)) * carrier, SR, 0.12, 0.25)
        start_b = int(1.30 * SR)
        sig[start_b : start_b + len(part_b)] = part_b[: n_target - start_b]
        mode_note = "partA_true_direct_burst_plus_partB_envelope_audification"

    sig = apply_fade(sig, SR, 0.04, 0.20)
    sig = sig / (np.max(np.abs(sig)) + 1e-12) * 0.75
    stereo = np.column_stack([sig, sig]).astype(np.float32)
    sf.write(str(out_wav), stereo, SR, subtype="PCM_24")
    m4a = wav_to_m4a(out_wav)

    # Also write a clean MIDI chord/arpeggio file via pretty_midi!
    pm = pretty_midi.PrettyMIDI(initial_tempo=96.0)
    inst = pretty_midi.Instrument(program=89, name="Warm Asteroseismic Pad")  # Pad 2 (warm)
    alpha_m = ALPHA_DSCT_HZ_PER_CPD if var_type == "dsct" else ALPHA_SPB_HZ_PER_CPD
    use_modes = modes[:6] if modes else [{"freq_cpd": 1.0, "amp_ppm": 100.0}]
    max_a = max(m["amp_ppm"] for m in use_modes)
    for rank, m in enumerate(use_modes):
        fh = np.clip(m["freq_cpd"] * alpha_m, 65.4, 2093.0)
        midi_note = int(np.clip(round(69 + 12.0 * np.log2(fh / 440.0)), 36, 96))
        vel = int(np.clip(round(45 + 75 * ((m["amp_ppm"] / max_a) ** 0.55)), 35, 120))
        inst.notes.append(pretty_midi.Note(velocity=vel, pitch=midi_note, start=0.18 * rank, end=dur_s - 0.1))
    pm.instruments.append(inst)
    pm.write(str(out_mid))

    return {
        "tool": "direct_audification",
        "mode": mode_note,
        "wav": str(out_wav),
        "m4a": str(m4a),
        "midi": str(out_mid),
    }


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


def main():
    t_start = time.time()
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    master = pd.read_csv(MASTER_CSV)
    manifest = pd.read_csv(MANIFEST_CSV)
    star_sum = pd.read_csv(STAR_SUMMARY_CSV)
    wcs_bundle = json.loads(REFINED_WCS_JSON.read_text())
    disp_wcs = wcs_bundle["display_aligned_2438x1758"]
    opo_full_wcs = wcs_bundle["opo0420a_full_4877x3515"]
    gem_wcs = wcs_bundle["gemini0707b_full_4000x4000"]

    # Project all 1,571 stars with light curves onto display_aligned_2438x1758 (opo0420a frame)
    merged = star_sum.merge(
        master[["gaia_dr3_source_id", "hd_id", "hip_id", "in_hr24"]],
        on="gaia_dr3_source_id",
        how="left",
    )
    x_disp, y_disp = js_tan_project(merged["ra_deg"].values, merged["dec_deg"].values, disp_wcs)
    merged["x_disp"] = x_disp
    merged["y_disp"] = y_disp
    merged["inside_opo"] = (
        (x_disp >= 20) & (x_disp <= disp_wcs["width"] - 20) &
        (y_disp >= 20) & (y_disp <= disp_wcs["height"] - 20)
    )
    xg, yg = js_tan_project(merged["ra_deg"].values, merged["dec_deg"].values, gem_wcs)
    merged["x_gem"] = xg
    merged["y_gem"] = yg
    merged["inside_gem"] = (xg >= 20) & (xg <= 3980) & (yg >= 20) & (yg <= 3980)

    print(f"In-frame stars with K2/TESS light curves: opo0420a={merged['inside_opo'].sum()}, gemini0707b={merged['inside_gem'].sum()}", flush=True)

    # Pick an active spotted/flaring cool-star rotator inside opo0420a (G = 11.2..14.8, high SNR, P_rot = 0.4..4 d)
    cool_cands = merged[
        merged["inside_opo"]
        & (merged["g_mag"] >= 11.2)
        & (merged["g_mag"] <= 14.8)
        & (merged["n_k2_files"] >= 1)
        & (merged["lomb_scargle_peak_freq_cpd"] >= 0.35)
        & (merged["lomb_scargle_peak_freq_cpd"] <= 2.5)
    ].sort_values("lomb_scargle_peak_snr", ascending=False)
    cool_row = cool_cands.iloc[0]
    cool_tic = int(cool_row["tic_id"])
    cool_label = str(cool_row["main_id"]) if pd.notna(cool_row["main_id"]) and str(cool_row["main_id"]).strip() else f"EPIC {int(cool_row['epic_id'])}"
    print(f"Selected cool spotted/flaring archetype inside opo0420a: {cool_label} (TIC {cool_tic}, G={cool_row['g_mag']:.2f}, SNR={cool_row['lomb_scargle_peak_snr']:.1f})", flush=True)

    # Define the 11 showcase stars (7 Seven Sisters + 4 cluster archetypes)
    showcase_targets = [
        # (short_name, tic_id, var_type, prefer_mission_for_modes, description)
        ("Alcyone", 125755072, "spb", "K2_HALO", "eta Tau (B7IIIe, V=2.87) — brightest Sister; SPB g-modes"),
        ("Atlas", 346626216, "spb", "K2_HALO", "27 Tau (B8III, V=3.63) — rich multi-mode SPB g-mode binary"),
        ("Electra", 385509348, "spb", "K2_HALO", "17 Tau (B6IIIe, V=3.70) — SPB g-mode frequency groups"),
        ("Maia", 385589511, "rot", "K2_HALO", "20 Tau (B7III HgMn, V=3.87) — 10.29 d chemical surface spot"),
        ("Merope", 61139113, "spb", "K2_HALO", "23 Tau (B6IVe, V=4.18) — fast-rotating SPB (2.05 d^-1)"),
        ("Taygeta", 385509181, "spb", "K2_HALO", "19 Tau (B6IV, V=4.30) — SPB g-modes in spectroscopic binary"),
        ("Pleione", 346626171, "spb", "K2_HALO", "28 Tau / BU Tau (B8Vne, V=5.09) — shell Be star + SPB g-modes"),
        ("V650_Tau", 405484188, "dsct", "TESS_SPOC", "HD 23643 (A3V, V=7.77) — high-frequency delta Scuti p-modes"),
        ("V624_Tau", 385509607, "dsct", "TESS_SPOC", "HD 23156 (A7V, V=8.22) — regular delta Scuti p-mode ridges"),
        ("HD_23642", 125754991, "eb", "TESS_SPOC", "V1229 Tau (A0Vp+Am, V=6.81) — 2.46 d detached eclipsing binary"),
        ("Active_K_Dwarf", cool_tic, "rot", "K2_K2SC", f"{cool_label} (G={cool_row['g_mag']:.2f}) — fast spotted rotator + flares"),
    ]
    # Verify exact TIC IDs of V650 Tau & V624 Tau from master in case TIC differs!
    for idx_t, (sname, tic_guess, vtype, pref, desc) in enumerate(showcase_targets):
        if sname == "V650_Tau":
            m = merged[merged["main_id"].astype(str).str.contains("V650 Tau|HD 23643", case=False, na=False)]
            if len(m) > 0:
                showcase_targets[idx_t] = (sname, int(m.iloc[0]["tic_id"]), vtype, pref, desc)
        elif sname == "V624_Tau":
            m = merged[merged["main_id"].astype(str).str.contains("V624 Tau|HD 23156", case=False, na=False)]
            if len(m) > 0:
                showcase_targets[idx_t] = (sname, int(m.iloc[0]["tic_id"]), vtype, pref, desc)

    sonify_records = []
    sisters_plot_cache = {}
    spectro_cache = {}

    for sname, tic_id, vtype, pref_src, desc in showcase_targets:
        slug = slugify(sname)
        star_dir = AUDIO_DIR / slug
        star_dir.mkdir(parents=True, exist_ok=True)

        rows_m = manifest[manifest["tic_id"] == tic_id]
        srow = merged[merged["tic_id"] == tic_id].iloc[0]

        # Load BOTH K2 (HALO or K2SC/EVEREST) and best TESS SPOC sector for comparison!
        k2_rows = rows_m[rows_m["mission_group"] == "K2"]
        tess_rows = rows_m[rows_m["mission_group"] == "TESS"].sort_values(["exptime_s", "n_cadences"], ascending=[True, False])

        t_k2, y_k2_raw, e_k2 = (np.array([]), np.array([]), np.array([]))
        k2_author = ""
        if len(k2_rows) > 0:
            for auth_pref in ("HALO", "EVEREST", "K2SC", "K2SFF", "K2"):
                sub = k2_rows[k2_rows["author"].str.upper() == auth_pref]
                if len(sub) > 0:
                    r0 = sub.iloc[0]
                    t_k2, y_k2_raw, e_k2 = load_fits_lc(r0["local_path"], r0["author"])
                    k2_author = r0["author"]
                    break

        t_tess, y_tess_raw, e_tess = (np.array([]), np.array([]), np.array([]))
        tess_label = ""
        if len(tess_rows) > 0:
            spoc_rows = tess_rows[tess_rows["author"].str.upper() == "SPOC"].sort_values("sequence_number")
            if len(spoc_rows) > 0:
                # Stitch consecutive 2021 TESS SPOC sectors (42, 43, 44 -> ~79 d continuous 120s baseline!)
                s42_44 = spoc_rows[spoc_rows["sequence_number"].isin([42, 43, 44])]
                use_spoc = s42_44 if len(s42_44) > 0 else spoc_rows.iloc[:1]
                ts_l, ys_l, es_l, secs_l = [], [], [], []
                for _, sr_row in use_spoc.iterrows():
                    ti, yi, ei = load_fits_lc(sr_row["local_path"], sr_row["author"])
                    if len(ti) > 50:
                        ts_l.append(ti)
                        ys_l.append(yi - np.median(yi))
                        es_l.append(ei)
                        secs_l.append(f"S{int(sr_row['sequence_number'])}")
                if ts_l:
                    t_tess = np.concatenate(ts_l)
                    y_tess_raw = np.concatenate(ys_l)
                    e_tess = np.concatenate(es_l)
                    tess_label = f"SPOC {'+'.join(secs_l)}"
            else:
                r_t = tess_rows.iloc[0]
                t_tess, y_tess_raw, e_tess = load_fits_lc(r_t["local_path"], r_t["author"])
                tess_label = f"{r_t['author']} S{int(r_t['sequence_number'])}"

        # Detrend slow >=5d instrumental roll ONLY for SPB / delta Scuti (NOT Maia's 10.29 d spot!)
        if vtype in ("spb", "dsct"):
            if len(t_k2) > 50:
                t_k2, y_k2_det = detrend_highpass_spline(t_k2, y_k2_raw, window_days=5.5 if vtype == "spb" else 2.5)
                e_k2 = np.full_like(y_k2_det, max(1.4826 * np.median(np.abs(np.diff(y_k2_det))) / np.sqrt(2.0), 5.0))
            else:
                y_k2_det = y_k2_raw
            if len(t_tess) > 50:
                t_tess, y_tess_det = detrend_highpass_spline(t_tess, y_tess_raw, window_days=5.5 if vtype == "spb" else 2.0)
                e_tess = np.full_like(y_tess_det, max(1.4826 * np.median(np.abs(np.diff(y_tess_det))) / np.sqrt(2.0), 5.0))
            else:
                y_tess_det = y_tess_raw
        else:
            # Piecewise linear-align across major (>0.4 d) safe-mode/orbit gaps while preserving Maia's 10.29 d spot & eclipses!
            def clean_rot(tx, yx):
                if len(tx) <= 50:
                    return tx, yx
                # Align step offsets across >0.45 d gaps using boundary medians (1.2 d on each side)
                yc = yx.copy()
                gap_idx = np.where(np.diff(tx) > 0.45)[0]
                for gi in gap_idx:
                    left_m = np.median(yc[max(0, gi - 25) : gi + 1])
                    right_m = np.median(yc[gi + 1 : min(len(yc), gi + 26)])
                    yc[gi + 1 :] -= (right_m - left_m)
                yk = yc - np.polyval(np.polyfit(tx - tx[0], yc, 2), tx - tx[0])
                ptp = max(1.4826 * np.median(np.abs(np.diff(yk))) / np.sqrt(2.0), 10.0)
                mad = max(1.4826 * np.median(np.abs(yk - np.median(yk))), ptp)
                ok = np.abs(yk - np.median(yk)) < 6.0 * mad
                return tx[ok], yk[ok]
            t_k2, y_k2_det = clean_rot(t_k2, y_k2_raw)
            e_k2 = np.full_like(y_k2_det, max(1.4826 * np.median(np.abs(np.diff(y_k2_det))) / np.sqrt(2.0), 5.0)) if len(y_k2_det) > 10 else e_k2
            t_tess, y_tess_det = clean_rot(t_tess, y_tess_raw)
            e_tess = np.full_like(y_tess_det, max(1.4826 * np.median(np.abs(np.diff(y_tess_det))) / np.sqrt(2.0), 5.0)) if len(y_tess_det) > 10 else e_tess

        # Choose primary time series for mode extraction & synthesis
        # Note: if K2 HALO has residual bright-star scatter > 3x TESS SPOC on Alcyone/Electra, check K2 modes;
        # we still keep K2 HALO for all 7 Sisters if >=3 clean SPB modes are recovered, else TESS SPOC S42+43+44!
        if pref_src.startswith("K2") and len(t_k2) >= 100:
            t_pri, y_pri, e_pri = t_k2, y_k2_det, e_k2
            pri_src = f"K2 {k2_author} C4"
            is_k2_pri = True
        else:
            t_pri, y_pri, e_pri = t_tess, y_tess_det, e_tess
            pri_src = f"TESS {tess_label}"
            is_k2_pri = False

        # Frequency bounds by physical variability class
        if vtype == "spb":
            nu_lo, nu_hi = 0.25, 6.0
        elif vtype == "dsct":
            nu_lo, nu_hi = 4.0, 75.0
        else:
            nu_lo, nu_hi = 0.05, 5.0

        modes, model_ppm, freq_grid, amp_spec_ppm, fit_stats = extract_prewhitened_modes(
            t_pri, y_pri, e_pri, nu_lo, nu_hi, max_modes=12, snr_min=3.5, mask_k2_thruster=is_k2_pri
        )
        # If K2 HALO on ultra-saturated V=2.87 Alcyone/Electra recovers <3 modes while stitched TESS SPOC S42-44
        # recovers clean high-SNR g-modes, evaluate K2 fit for Figure 1 AND also check TESS modes!
        model_k2_for_fig = model_ppm if is_k2_pri else None
        if vtype == "spb" and is_k2_pri and len(modes) < 3 and len(t_tess) > 1000:
            modes_t, model_t, fg_t, asp_t, stats_t = extract_prewhitened_modes(
                t_tess, y_tess_det, e_tess, nu_lo, nu_hi, max_modes=12, snr_min=3.5, mask_k2_thruster=False
            )
            if len(modes_t) > len(modes):
                modes, model_ppm, freq_grid, amp_spec_ppm, fit_stats = modes_t, model_t, fg_t, asp_t, stats_t
                t_pri, y_pri, e_pri = t_tess, y_tess_det, e_tess
                pri_src = f"TESS {tess_label} (+K2 HALO)"

        # East-to-West sky pan across opo0420a (-0.75 East/left to +0.75 West/right)
        sky_pan = float(np.clip((srow["x_disp"] / disp_wcs["width"] - 0.5) * 1.6, -0.75, 0.75))

        # Render all 5 tools!
        r1 = render_tool1_modal_pedalboard(modes, vtype, star_dir / f"{slug}_1_modal_pedalboard.wav", pan=sky_pan)
        r2 = render_tool2_strauss_spectralizer(freq_grid, amp_spec_ppm, vtype, star_dir / f"{slug}_2_strauss_spectralizer.wav")
        r3 = render_tool3_strauss_synthesizer(t_pri, y_pri, vtype, star_dir / f"{slug}_3_strauss_synthesizer.wav")
        r4 = render_tool4_astronify(t_pri, y_pri, vtype, star_dir / f"{slug}_4_astronify.wav")
        # For direct audification, prefer 120s TESS if available on delta Scuti!
        t_aud = t_tess if (vtype == "dsct" and len(t_tess) > 500) else t_pri
        y_aud = y_tess_det if (vtype == "dsct" and len(t_tess) > 500) else y_pri
        r5 = render_tool5_direct_audification_and_midi(
            t_aud, y_aud, modes, vtype,
            star_dir / f"{slug}_5_direct_audification.wav",
            star_dir / f"{slug}_chord.mid",
        )

        dom_f = modes[0]["freq_cpd"] if modes else float("nan")
        dom_a = modes[0]["amp_ppm"] if modes else float("nan")
        print(
            f"  [OK] {sname:15s} ({pri_src:14s}) | modes={len(modes):2d} | f1={dom_f:7.3f} d^-1 ({dom_a:7.1f} ppm) "
            f"| raw->resid RMS: {fit_stats['raw_rms_ppm']:.1f} -> {fit_stats['resid_rms_ppm']:.1f} ppm",
            flush=True,
        )

        rec = {
            "name": sname.replace("_", " "),
            "slug": slug,
            "tic_id": int(tic_id),
            "epic_id": int(srow["epic_id"]) if pd.notna(srow["epic_id"]) else None,
            "ra_deg": round(float(srow["ra_deg"]), 6),
            "dec_deg": round(float(srow["dec_deg"]), 6),
            "x_disp": round(float(srow["x_disp"]), 2),
            "y_disp": round(float(srow["y_disp"]), 2),
            "g_mag": round(float(srow["g_mag"]), 2),
            "var_type": vtype,
            "primary_dataset": pri_src,
            "description": desc,
            "fit_stats": fit_stats,
            "top_modes": modes[:8],
            "renders": {
                "modal_pedalboard": r1,
                "strauss_spectralizer": r2,
                "strauss_synthesizer": r3,
                "astronify_soniseries": r4,
                "direct_audification": r5,
            },
        }
        sonify_records.append(rec)

        if sname in ("Alcyone", "Atlas", "Electra", "Maia", "Merope", "Taygeta", "Pleione"):
            # Always evaluate K2 multi-mode projection on t_k2 for the K2 HALO panel in Figure 1!
            if model_k2_for_fig is None and len(t_k2) > 50:
                _, model_k2_for_fig, _, _, stats_k2 = extract_prewhitened_modes(
                    t_k2, y_k2_det, e_k2, nu_lo, nu_hi, max_modes=12, snr_min=3.5, mask_k2_thruster=True
                )
            else:
                stats_k2 = fit_stats
            sisters_plot_cache[sname] = {
                "t_k2": t_k2, "y_k2": y_k2_det, "e_k2": e_k2,
                "t_tess": t_tess, "y_tess": y_tess_det,
                "model_k2": model_k2_for_fig,
                "freq_grid": freq_grid, "amp_spec": amp_spec_ppm,
                "modes": modes, "stats": stats_k2, "vtype": vtype, "pri_src": pri_src,
            }
        if sname in ("Atlas", "Maia", "V650_Tau"):
            spectro_cache[sname] = rec["renders"]

    # =====================================================================
    # Bonus Track: Spatialized "Seven Sisters Cluster Chord" (East -> West)
    # =====================================================================
    ens_dur = 12.0
    t_ens = np.arange(int(SR * ens_dur)) / SR
    mix_l = np.zeros_like(t_ens)
    mix_r = np.zeros_like(t_ens)
    sisters_ordered = sorted(
        [r for r in sonify_records if r["name"] in ("Alcyone", "Atlas", "Electra", "Maia", "Merope", "Taygeta", "Pleione")],
        key=lambda r: r["x_disp"],  # Left (East: Pleione/Atlas) to Right (West: Taygeta/Electra)
    )
    for idx_s, srec in enumerate(sisters_ordered):
        onset_s = 0.9 * idx_s
        pan = np.clip((srec["x_disp"] / disp_wcs["width"] - 0.5) * 1.7, -0.85, 0.85)
        gl = np.cos(0.25 * np.pi * (pan + 1.0))
        gr = np.sin(0.25 * np.pi * (pan + 1.0))
        modes_s = srec["top_modes"][:6]
        if srec["var_type"] == "rot":
            # Maia enters as a warm slow-breathing 110 Hz foundation drone modulated at 10.29 d phase
            voice = 0.55 * (0.65 + 0.35 * np.sin(2.0 * np.pi * 0.45 * t_ens)) * np.cos(2.0 * np.pi * 110.0 * t_ens)
        else:
            amps_s = np.array([m["amp_ppm"] for m in modes_s])
            ws = (amps_s / amps_s.max()) ** 0.58
            voice = np.zeros_like(t_ens)
            for m, w_m in zip(modes_s, ws):
                fh = m["freq_cpd"] * ALPHA_SPB_HZ_PER_CPD
                if 55.0 <= fh <= 4000.0:
                    voice += w_m * np.cos(2.0 * np.pi * fh * t_ens + m["phase_rad"])
            voice /= (np.max(np.abs(voice)) + 1e-9)
        env = np.zeros_like(t_ens)
        i0 = int(onset_s * SR)
        seg = np.ones(len(t_ens) - i0)
        seg = apply_fade(seg, SR, 0.45, 1.2)
        env[i0:] = seg
        mix_l += gl * 0.28 * voice * env
        mix_r += gr * 0.28 * voice * env

    ens_stereo = np.vstack([mix_l, mix_r]).astype(np.float32)
    ens_board = Pedalboard([
        HighpassFilter(40.0),
        Reverb(room_size=0.58, damping=0.42, wet_level=0.28, dry_level=0.80),
        Limiter(threshold_db=-1.0),
    ])
    ens_master = ens_board(ens_stereo, SR)
    ens_wav = AUDIO_DIR / "seven_sisters_east_to_west_ensemble_12s.wav"
    with AudioFile(str(ens_wav), "w", SR, 2) as f:
        f.write(ens_master)
    ens_m4a = wav_to_m4a(ens_wav)
    print(f"  [OK] Seven Sisters Spatialized Cluster Chord -> {ens_m4a.name}", flush=True)

    SONIFY_INDEX_JSON.write_text(json.dumps({
        "sample_rate_hz": SR,
        "clip_duration_s": CLIP_DUR_S,
        "alpha_spb_hz_per_cpd": ALPHA_SPB_HZ_PER_CPD,
        "alpha_dsct_hz_per_cpd": ALPHA_DSCT_HZ_PER_CPD,
        "ensemble_track": {"wav": str(ens_wav), "m4a": str(ens_m4a), "order_east_to_west": [s["name"] for s in sisters_ordered]},
        "showcase_stars": sonify_records,
    }, indent=2))

    # =====================================================================
    # FIGURE 1: Seven Sisters K2 HALO Light Curves, Fits + Residuals & Spectra
    # =====================================================================
    fig, axes = plt.subplots(7, 3, figsize=(16.5, 19.0), gridspec_kw={"width_ratios": [1.35, 1.05, 1.15]})
    fig.patch.set_facecolor("white")
    sister_order = ["Alcyone", "Atlas", "Electra", "Maia", "Merope", "Taygeta", "Pleione"]
    for r_i, sname in enumerate(sister_order):
        d = sisters_plot_cache[sname]
        t_k2 = d["t_k2"] - d["t_k2"][0]
        y_k2 = d["y_k2"]
        mod = d["model_k2"]
        res = y_k2 - mod

        # Col 0: Zoomed 22-day K2 HALO light curve + multi-mode model
        ax0 = axes[r_i, 0]
        zoom = t_k2 <= (35.0 if sname == "Maia" else 18.0)
        ax0.plot(t_k2[zoom], y_k2[zoom], ".", color="#1f2937", ms=2.4, alpha=0.65, label="K2 HALO data")
        t_dense = np.linspace(0.0, float(t_k2[zoom][-1]), 1200)
        # Plot interpolated model curve from d["model_k2"] for visual fidelity on K2 panel
        mod_dense = np.interp(t_dense, t_k2[zoom], mod[zoom])
        ax0.plot(t_dense, mod_dense, "-", color="#dc2626", lw=1.25, alpha=0.9, label=f"Multi-mode fit")
        ax0.set_ylabel(f"{sname}\n$\\Delta F / F$ [ppm]", fontsize=9.5, fontweight="bold")
        ax0.grid(True, alpha=0.22)
        if r_i == 0:
            ax0.set_title("K2 HALO Photometry & Pre-Whitened Fit", fontsize=11, fontweight="bold")
            ax0.legend(loc="upper right", fontsize=8, frameon=True)
        if r_i == 6:
            ax0.set_xlabel("Time since K2 C4 start [d]", fontsize=10)

        # Col 1: Signed pre-whitening residuals (zero-centred!) + TESS SPOC cross-check inset note
        ax1 = axes[r_i, 1]
        ax1.axhline(0.0, color="#dc2626", lw=0.9, ls="--")
        ax1.plot(t_k2[zoom], res[zoom], ".", color="#2563eb", ms=2.0, alpha=0.6)
        lim_r = max(np.percentile(np.abs(y_k2[zoom]), 98) * 1.1, 80.0)
        ax1.set_ylim(-lim_r, lim_r)
        st = d["stats"]
        ax1.text(
            0.03, 0.84,
            f"RMS: {st['raw_rms_ppm']:.0f} $\\to$ {st['resid_rms_ppm']:.0f} ppm ($\\chi^2/N={st['chi2_over_N']:.2f}$)",
            transform=ax1.transAxes, fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cbd5e1", alpha=0.9),
        )
        ax1.set_ylabel("Residual [ppm]", fontsize=8.5)
        ax1.grid(True, alpha=0.22)
        if r_i == 0:
            ax1.set_title("Fit Residuals (Same Vertical Scale)", fontsize=11, fontweight="bold")
        if r_i == 6:
            ax1.set_xlabel("Time since K2 C4 start [d]", fontsize=10)

        # Col 2: Lomb-Scargle Amplitude Spectrum [ppm] + TESS SPOC comparison + Audio Hz top axis!
        ax2 = axes[r_i, 2]
        fg, asp = d["freq_grid"], d["amp_spec"]
        f_plot_max = 1.2 if sname == "Maia" else 4.5
        mp = fg <= f_plot_max
        ax2.plot(fg[mp], asp[mp], color="#0f172a", lw=1.0, label="K2 HALO")
        if len(d["t_tess"]) > 200:
            ls_t = LombScargle(d["t_tess"] - np.median(d["t_tess"]), d["y_tess"])
            asp_t = 2.0 * np.sqrt(np.maximum(ls_t.power(fg[mp], normalization="psd"), 0.0) / len(d["t_tess"]))
            ax2.plot(fg[mp], asp_t, color="#0ea5e9", lw=0.9, alpha=0.72, label="TESS SPOC (120 s)")
        for m in d["modes"][:5]:
            if m["freq_cpd"] <= f_plot_max:
                ax2.axvline(m["freq_cpd"], color="#dc2626", ls=":", lw=0.85, alpha=0.7)
        ax2.set_ylabel("Semi-amp [ppm]", fontsize=8.5)
        ax2.grid(True, alpha=0.22)
        if r_i == 0:
            ax2.set_title("Amplitude Spectrum (K2 HALO vs TESS SPOC)", fontsize=11, fontweight="bold")
            ax2.legend(loc="upper right", fontsize=8, frameon=True)
        if r_i == 6:
            ax2.set_xlabel("Oscillation Frequency $\\nu$ [$\\mathrm{d}^{-1}$]", fontsize=10)

    fig.suptitle(
        "White, Pope et al. (2017) Seven Sisters — K2 Halo Photometry, Multi-Mode Fits & TESS 120 s Cross-Check",
        fontsize=13.5, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.99])
    fig1_path = FIG_DIR / "seven_sisters_k2_tess_seismology.png"
    fig.savefig(fig1_path, dpi=180)
    plt.close(fig)

    # =====================================================================
    # FIGURE 2: 5-Tool Audio Spectrogram Comparison (Atlas, Maia, V650 Tau)
    # =====================================================================
    tool_keys = [
        ("modal_pedalboard", "1. Modal + Pedalboard"),
        ("strauss_spectralizer", "2. STRAUSS Spectralizer"),
        ("strauss_synthesizer", "3. STRAUSS Synthesizer"),
        ("astronify_soniseries", "4. STScI astronify"),
        ("direct_audification", "5. Direct Audification"),
    ]
    arch_list = [
        ("Atlas", "Atlas (SPB g-modes, 0.41–1.5 d⁻¹)"),
        ("Maia", "Maia (10.29 d Chemical Spot)"),
        ("V650_Tau", "V650 Tau (δ Scuti p-modes, 32.6 d⁻¹)"),
    ]
    fig, axes = plt.subplots(3, 5, figsize=(18.0, 9.2), sharex=True, sharey=True)
    fig.patch.set_facecolor("white")
    im_last = None
    for r_i, (akey, alabel) in enumerate(arch_list):
        for c_i, (tkey, tlabel) in enumerate(tool_keys):
            ax = axes[r_i, c_i]
            wav_p = spectro_cache[akey][tkey]["wav"]
            data_w, sr_w = sf.read(wav_p, always_2d=True)
            mono = data_w.mean(axis=1)
            f_sp, t_sp, Sxx = spectrogram(mono, fs=sr_w, nperseg=2048, noverlap=1536)
            f_mask = (f_sp >= 40.0) & (f_sp <= 2200.0)
            S_db = 10.0 * np.log10(np.maximum(Sxx[f_mask, :], 1e-12))
            vmax = float(np.percentile(S_db, 99.5))
            im_last = ax.pcolormesh(t_sp, f_sp[f_mask], S_db - vmax, vmin=-65.0, vmax=0.0, cmap="magma", shading="auto")
            if r_i == 0:
                ax.set_title(tlabel, fontsize=10.5, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(f"{alabel}\nAudio Freq [Hz]", fontsize=9.2, fontweight="bold")
            if r_i == 2:
                ax.set_xlabel("Playback Time [s]", fontsize=9.5)

    cbar = fig.colorbar(im_last, ax=axes.ravel().tolist(), pad=0.015, aspect=32)
    cbar.set_label("Normalized Spectral Power [dB re peak]", fontsize=10)
    fig.suptitle(
        "Head-to-Head Spectrogram Comparison Across All 5 Sonification Tools & Stellar Regimes",
        fontsize=13, fontweight="bold", y=0.98,
    )
    fig2_path = FIG_DIR / "tool_comparison_spectrograms.png"
    fig.savefig(fig2_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # =====================================================================
    # FIGURE 3: Gaia DR3 Pleiades CMD & WCS Sky Distribution by Sonification Class
    # =====================================================================
    fig, (ax_cmd, ax_sky) = plt.subplots(1, 2, figsize=(14.8, 6.4))
    fig.patch.set_facecolor("white")

    # Classify all 1,571 stars with light curves into sonification regimes
    def classify_star(r):
        if r["tic_id"] in (125755072, 346626216, 385509348, 61139113, 385509181, 346626171):
            return "SPB g-mode (Seven Sisters)"
        if r["tic_id"] == 385589511:
            return "Chemical Spot (Maia)"
        if r["tic_id"] == 125754991:
            return "Eclipsing Binary (HD 23642)"
        if pd.notna(r["lomb_scargle_peak_freq_cpd"]) and r["lomb_scargle_peak_freq_cpd"] >= 10.0 and r["lomb_scargle_peak_snr"] >= 10.0:
            return "δ Scuti p-mode Pulsator"
        if pd.notna(r["g_mag"]) and r["g_mag"] < 6.8 and pd.notna(r["lomb_scargle_peak_snr"]) and r["lomb_scargle_peak_snr"] >= 10.0:
            return "Bright B/A Pulsator"
        if pd.notna(r["lomb_scargle_peak_snr"]) and r["lomb_scargle_peak_snr"] >= 8.0:
            return "Spotted FGKM Rotator"
        return "Quiet / Weakly Variable Member"

    merged["soni_regime"] = [classify_star(r) for _, r in merged.iterrows()]
    palette = {
        "SPB g-mode (Seven Sisters)": ("#dc2626", 85, "*"),
        "Chemical Spot (Maia)": ("#f59e0b", 95, "D"),
        "Eclipsing Binary (HD 23642)": ("#9333ea", 70, "s"),
        "δ Scuti p-mode Pulsator": ("#0284c7", 42, "^"),
        "Bright B/A Pulsator": ("#0d9488", 36, "o"),
        "Spotted FGKM Rotator": ("#2563eb", 12, "o"),
        "Quiet / Weakly Variable Member": ("#94a3b8", 8, "."),
    }

    for reg in reversed(list(palette.keys())):
        col, sz, mk = palette[reg]
        sub = merged[merged["soni_regime"] == reg]
        if len(sub) == 0:
            continue
        ax_cmd.scatter(sub["bp_rp"], sub["g_mag"], c=col, s=sz, marker=mk, alpha=0.78, label=f"{reg} ({len(sub)})", edgecolors="none")
        ax_sky.scatter(sub["ra_deg"], sub["dec_deg"], c=col, s=sz, marker=mk, alpha=0.78, label=reg, edgecolors="none")

    ax_cmd.invert_yaxis()
    ax_cmd.set_xlabel("Gaia Colour $G_{\\mathrm{BP}} - G_{\\mathrm{RP}}$ [mag]", fontsize=11)
    ax_cmd.set_ylabel("Apparent Magnitude $G$ [mag]", fontsize=11)
    ax_cmd.set_title("Gaia DR3 Colour–Magnitude Diagram (1,571 K2/TESS Members)", fontsize=11.5, fontweight="bold")
    ax_cmd.legend(loc="lower left", fontsize=8.3, frameon=True)
    ax_cmd.grid(True, alpha=0.25)

    # Draw opo0420a and gemini0707b footprints on sky map (East left!)
    ax_sky.invert_xaxis()  # East left, North up!
    # Approximate FOV boxes
    opo_corners_x = [0, disp_wcs["width"], disp_wcs["width"], 0, 0]
    opo_corners_y = [0, 0, disp_wcs["height"], disp_wcs["height"], 0]
    # Use centre +/- FOV/2 for crisp guide rectangles
    ax_sky.plot([57.40, 56.03, 56.03, 57.40, 57.40], [23.66, 23.66, 24.64, 24.64, 23.66], "--", color="#dc2626", lw=1.4, label="opo0420a 1.37°×0.99° frame")
    ax_sky.plot([58.36, 55.60, 55.60, 58.36, 58.36], [23.09, 23.09, 25.84, 25.84, 23.09], ":", color="#0f172a", lw=1.3, label="gemini0707b 2.75°×2.75° frame")
    ax_sky.set_xlim(59.6, 53.9)
    ax_sky.set_ylim(21.4, 26.9)
    ax_sky.set_xlabel("Right Ascension $\\alpha_{\\mathrm{ICRS}}$ [deg] (East $\\leftarrow$)", fontsize=11)
    ax_sky.set_ylabel("Declination $\\delta_{\\mathrm{ICRS}}$ [deg] (North $\\uparrow$)", fontsize=11)
    ax_sky.set_title("Sky Coverage & Touchscreen Image Footprints (East Left, North Up)", fontsize=11.5, fontweight="bold")
    ax_sky.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax_sky.grid(True, alpha=0.25)

    fig.tight_layout()
    fig3_path = FIG_DIR / "pleiades_hr_and_sky_sonification_map.png"
    fig.savefig(fig3_path, dpi=180)
    plt.close(fig)

    # =====================================================================
    # Export Interactive Touchscreen Dataset (all in-frame stars on opo0420a + showcase!)
    # =====================================================================
    print("Building compact interactive touchscreen star dataset (catalogs/touchscreen_stars.json)...", flush=True)
    in_opo_df = merged[merged["inside_opo"] | merged["tic_id"].isin([r["tic_id"] for r in sonify_records])].sort_values("g_mag")
    showcase_by_tic = {r["tic_id"]: r for r in sonify_records}
    touch_stars = []

    for _, row in in_opo_df.iterrows():
        tic_i = int(row["tic_id"])
        is_show = tic_i in showcase_by_tic
        # Read best light curve to extract compact 160-point phase/time curve + 80-point spectrum + top 5 modes
        first_tess_path = str(row["best_tess_paths"]).split(";")[0].strip() if pd.notna(row["best_tess_paths"]) else ""
        has_k2 = pd.notna(row["best_k2_path"]) and str(row["best_k2_path"]).strip() != ""
        lc_path = str(row["best_k2_path"]).strip() if has_k2 else first_tess_path
        lc_auth = row["best_k2_author"] if has_k2 else row["best_tess_author"]
        # Prefer TESS SPOC for delta Scuti!
        if row["soni_regime"] == "δ Scuti p-mode Pulsator" and first_tess_path:
            lc_path = first_tess_path
            lc_auth = row["best_tess_author"]

        lc_preview_t, lc_preview_y = [], []
        spec_f, spec_a = [], []
        modes_compact = []
        if lc_path and Path(str(lc_path)).exists():
            try:
                tl, yl_raw, el = load_fits_lc(str(lc_path), str(lc_auth))
                if len(tl) >= 40:
                    yl = yl_raw - np.polyval(np.polyfit(tl - tl[0], yl_raw, 1), tl - tl[0])
                    span_l = float(tl[-1] - tl[0])
                    # Show 18 d window for K2, 8 d window for TESS rotators, 1.2 d for delta Scuti
                    w_len = 1.2 if row["soni_regime"] == "δ Scuti p-mode Pulsator" else min(16.0, span_l)
                    m_w = (tl - tl[0]) <= w_len
                    tw_s, yw_s = tl[m_w] - tl[0], yl[m_w]
                    idx_ds = np.linspace(0, len(tw_s) - 1, min(140, len(tw_s))).astype(int)
                    lc_preview_t = [round(float(x), 4) for x in tw_s[idx_ds]]
                    lc_preview_y = [round(float(x), 1) for x in yw_s[idx_ds]]

                    f_hi_s = 65.0 if row["soni_regime"] == "δ Scuti p-mode Pulsator" else 6.0
                    f_lo_s = 2.0 if row["soni_regime"] == "δ Scuti p-mode Pulsator" else 0.06
                    fg_s = np.linspace(f_lo_s, f_hi_s, 120)
                    ls_s = LombScargle(tl - np.median(tl), yl)
                    as_s = 2.0 * np.sqrt(np.maximum(ls_s.power(fg_s, normalization="psd"), 0.0) / len(tl))
                    spec_f = [round(float(x), 3) for x in fg_s]
                    spec_a = [round(float(x), 1) for x in as_s]

                    if is_show:
                        modes_compact = showcase_by_tic[tic_i]["top_modes"][:6]
                    else:
                        # Extract top 4 LS peaks separated by >= 0.05 d^-1
                        as_work = as_s.copy()
                        for _ in range(4):
                            pi = int(np.argmax(as_work))
                            if as_work[pi] <= 0:
                                break
                            modes_compact.append({"freq_cpd": round(float(fg_s[pi]), 4), "amp_ppm": round(float(as_work[pi]), 1)})
                            as_work[np.abs(fg_s - fg_s[pi]) < (f_hi_s - f_lo_s) * 0.04] = 0.0
            except Exception:
                pass

        label_str = (
            showcase_by_tic[tic_i]["name"]
            if is_show
            else (str(row["main_id"]).replace("*", "").strip() if pd.notna(row["main_id"]) and str(row["main_id"]).strip() else f"TIC {tic_i}")
        )
        touch_stars.append({
            "tic_id": tic_i,
            "epic_id": int(row["epic_id"]) if pd.notna(row["epic_id"]) else None,
            "name": label_str,
            "ra_deg": round(float(row["ra_deg"]), 5),
            "dec_deg": round(float(row["dec_deg"]), 5),
            "x_disp": round(float(row["x_disp"]), 1),
            "y_disp": round(float(row["y_disp"]), 1),
            "g_mag": round(float(row["g_mag"]), 2),
            "bp_rp": round(float(row["bp_rp"]), 2) if pd.notna(row["bp_rp"]) else None,
            "sp_type": str(row["sp_type"]) if pd.notna(row["sp_type"]) else "",
            "prot_d": round(float(row["prot_rebull_d"]), 3) if pd.notna(row["prot_rebull_d"]) else None,
            "regime": row["soni_regime"],
            "mission_tag": "K2+TESS" if (row["n_k2_files"] > 0 and row["n_tess_files"] > 0) else ("K2" if row["n_k2_files"] > 0 else "TESS"),
            "peak_freq_cpd": round(float(row["lomb_scargle_peak_freq_cpd"]), 4) if pd.notna(row["lomb_scargle_peak_freq_cpd"]) else None,
            "peak_snr": round(float(row["lomb_scargle_peak_snr"]), 1) if pd.notna(row["lomb_scargle_peak_snr"]) else None,
            "is_showcase": is_show,
            "showcase_slug": showcase_by_tic[tic_i]["slug"] if is_show else None,
            "modes": modes_compact,
            "lc_t": lc_preview_t,
            "lc_y": lc_preview_y,
            "spec_f": spec_f,
            "spec_a": spec_a,
        })

    TOUCHSCREEN_JSON.write_text(json.dumps({
        "canvas_wcs": disp_wcs,
        "star_count": len(touch_stars),
        "showcase_count": len(sonify_records),
        "stars": touch_stars,
    }, separators=(",", ":")))
    print(
        f"Done in {time.time() - t_start:.1f}s! Exported {len(sonify_records)*5 + 1} audio clips, 3 figures, "
        f"and {len(touch_stars)} interactive touchscreen stars ({TOUCHSCREEN_JSON.stat().st_size / 1e6:.2f} MB).",
        flush=True,
    )


if __name__ == "__main__":
    main()
