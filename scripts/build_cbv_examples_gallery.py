#!/usr/bin/env python3
"""
Build Comprehensive Multi-Star & Multi-Module K2 Campaign 4 Ensemble CBV Verification Gallery:
  1. `figures/cbv_multistar_gallery_uks18.png`:
     8 diverse Pleiades benchmark stars in UKS 18 (Alcyone, Electra, Atlas, Pleione,
     quiet B7V standard Celaeno, fast-rotating Be/SPB star Merope, fast rotator EPIC 211101761,
     and slow 6.18 d rotator EPIC 211050847), pairing full 70.82 d light curves + CBV models
     with 10x Rayleigh-oversampled amplitude spectra and published White+2017 / Rebull+2016 lines.
  2. `figures/cbv_focal_plane_modules_audit.png`:
     Sector-wide verification across all 8 active K2 C4 CCD modules (Modules 8, 9, 10, 13, 14,
     15, 19, 20) and all 913 Campaign 4 Pleiades stars, including off-centre module star examples,
     ensemble underfit-metric / ramp-power distributions, and a 1:1 correlation plot against
     published Rebull et al. (2016a) rotation periods (contrasted with archival whitened HLSP_K2SC).
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import astropy.io.fits as fits
from astropy.time import Time
from astropy.timeseries import LombScargle
from lightkurve.correctors import KeplerCotrendingBasisVectors
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

PROJECT_DIR = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
ARTIFACT_DIR = Path("/Users/benpope/.gemini/antigravity/brain/428c3ea8-a1dd-4181-909a-64e1146cbb0f")
if str(PROJECT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR / "scripts"))

from build_and_apply_ensemble_cbvs import (
    K2SC_BAD_MFLAGS,
    K2SC_V2_BAD_MFLAGS,
    K2_BAD_QUALITY,
    N_CBVS_PROD,
    apply_regularized_lk_cbv_corrector,
    load_archival_k2sc_exact_lc,
    load_dr25_k2sc_v2_patch_lc,
    underfit_metric_k2sc_neighbors,
)
from render_faithful_3octave_sonifications import WHITE2017_FREQS_CPD

MASTER_CSV = PROJECT_DIR / "catalogs" / "pleiades_members_master.csv"
MANIFEST_CSV = PROJECT_DIR / "catalogs" / "pleiades_lightcurves_manifest.csv"
METRICS_CSV = PROJECT_DIR / "catalogs" / "uks018_79stars_cbv_metrics.csv"
CBV_FITS = PROJECT_DIR / "data" / "k2sc_c04_pleiades_cbvs.fits"
CAL_NPZ = PROJECT_DIR / "data" / "k2sc_cbv_calibrated_79.npz"
PATCH_DIR = PROJECT_DIR / "data" / "k2sc_v2_patches"
FIG_GALLERY = PROJECT_DIR / "figures" / "cbv_multistar_gallery_uks18.png"
FIG_MODULES = PROJECT_DIR / "figures" / "cbv_focal_plane_modules_audit.png"


def load_cbv_priors_lookup(hdul: fits.HDUList) -> tuple[dict[tuple[int, int], dict], np.ndarray, np.ndarray]:
    p_df = pd.DataFrame(hdul["CBV_PRIORS"].data)
    ch_meta: dict[tuple[int, int], dict] = {}
    for _, r in p_df.iterrows():
        s_vec = np.array([float(r[f"S_{k}"]) for k in range(1, 7)], dtype=np.float64)
        sig_m = (
            np.array([float(r[f"SIGMA_MODE_{k}"]) for k in range(1, 7)], dtype=np.float64)
            if "SIGMA_MODE_1" in p_df.columns
            else np.array([800e-6, 500e-6, 150e-6, 95e-6, 35e-6, 25e-6], dtype=np.float64)
        )
        ch_meta[(int(r["MODULE"]), int(r["OUTPUT"]))] = {
            "S": s_vec,
            "sigma_modes_frac": sig_m,
            "sigma_ramp1_frac": float(r["SIGMA_RAMP1_FRAC"]),
            "tag": str(r["MODE_TAG"]),
        }
    d15 = hdul["MODOUT_15_4"].data
    cad_grid = np.asarray(d15["CADENCENO"], dtype=np.int64)
    gap = np.asarray(d15["GAPFLAG"], dtype=bool)
    valid_cadencenos = cad_grid[~gap]
    t_bkjd = Time(np.asarray(d15["TIME_MJD"], dtype=np.float64), format="mjd", scale="utc").tdb.jd - 2454833.0
    return ch_meta, valid_cadencenos, t_bkjd


def build_figure1_8star_gallery(
    cal_npz: np.lib.npyio.NpzFile,
    metrics_df: pd.DataFrame,
    master_df: pd.DataFrame,
    t0_ref: float,
) -> None:
    """Render 8x2 multi-regime Pleiades CBV verification gallery (`cbv_multistar_gallery_uks18.png`)."""
    rebull_by_epic = {}
    for _, mr in master_df[master_df["epic_id"].notna()].iterrows():
        ep_m = int(mr["epic_id"])
        if pd.notna(mr["prot_rebull_d"]) and float(mr["prot_rebull_d"]) > 0:
            rebull_by_epic[ep_m] = float(mr["prot_rebull_d"])

    # 8 physically diverse stars across UKS 18
    specs = [
        (200007767, "Alcyone (η Tau · B7IIIe, V=2.87)", "Alcyone", (0.12, 2.20), "Saturated HALO bleed column (Mod 15.4)"),
        (200007769, "Electra (17 Tau · B6IIIe, V=3.70)", "Electra", (0.12, 2.40), "Multi-mode SPB g-modes (Mod 15.3)"),
        (200007768, "Atlas (27 Tau · B8III, V=3.63)", "Atlas", (0.04, 2.90), "Opposite-edge Ch 49 SPB binary (Mod 15.1)"),
        (200007773, "Pleione (28 Tau · B8Vne, V=5.09)", "Pleione", (0.04, 2.60), "Shell Be + fast SPB g-modes (Mod 15.1)"),
        (211082490, "Celaeno (16 Tau · B7V, V=5.46)", None, (0.04, 3.00), "Quiet DR25 B-type star (Mod 15.4)"),
        (200007770, "Merope (23 Tau · B6IVe, V=4.18)", "Merope", (0.10, 4.60), "Fast-rotating Be / SPB star + 2ν₁ harmonic (Mod 15.4)"),
        (211101761, "EPIC 211101761 (Spotted K Dwarf)", None, (0.05, 3.20), "Fast rotator + steep 28,000 ppm ramp (Mod 15.4)"),
        (211050847, "EPIC 211050847 (Slow Rotator, P=6.18 d)", None, (0.03, 1.20), "Slow spot collinearity test (Mod 15.1)"),
    ]

    fig, axes = plt.subplots(8, 2, figsize=(16.2, 22.8), constrained_layout=True)

    for row_i, (ep, title_lbl, w17_key, (flo, fhi), subtitle_tag) in enumerate(specs):
        ax_lc = axes[row_i, 0]
        ax_sp = axes[row_i, 1]

        tc = np.asarray(cal_npz[f"t_{ep}"], dtype=np.float64)
        ypos = np.asarray(cal_npz[f"ypos_{ep}"], dtype=np.float64)
        ycor = np.asarray(cal_npz[f"ycor_{ep}"], dtype=np.float64)
        sys_m = np.asarray(cal_npz[f"sys_{ep}"], dtype=np.float64)
        mrow = metrics_df[metrics_df["epic_id"] == ep].iloc[0]

        dt = tc - t0_ref
        rms_b = float(mrow["rms_before_ppm"])
        rms_a = float(mrow["rms_after_ppm"])
        saw_a = float(mrow["saw_4p08_after_ppm"])
        mod_out = f"{int(mrow['module'])}.{int(mrow['output'])}"

        # Compute clean vertical offset for the calibrated curve so raw+model and calibrated never collide
        p2_raw = float(np.percentile(ypos, 2))
        p98_cor = float(np.percentile(ycor, 98))
        span_raw = max(float(np.percentile(ypos, 98) - p2_raw), 400.0)
        offset_ppm = round((p2_raw - p98_cor - 0.32 * span_raw) / 100.0) * 100.0

        ax_lc.plot(dt, ypos, ".", color="#94a3b8", ms=1.7, alpha=0.62, label=f"Sawtooth-cleaned F_pos (RMS={rms_b:.0f} ppm)")
        ax_lc.plot(dt, sys_m, "-", color="#dc2626", lw=1.45, label=f"6-vector CBV model (Mod {mod_out})")
        ax_lc.axhline(offset_ppm, color="#475569", ls=":", lw=0.8)
        ax_lc.plot(
            dt, ycor + offset_ppm, ".", color="#0f172a", ms=1.7, alpha=0.80,
            label=f"CBV-calibrated ({offset_ppm:+.0f} ppm; RMS={rms_a:.0f}, 4.08d⁻¹={saw_a:.0f} ppm)",
        )
        ax_lc.set_xlim(0.0, 70.85)
        ax_lc.set_ylabel(r"$\Delta F / F$ [ppm]", fontsize=8.8)
        if row_i == 7:
            ax_lc.set_xlabel("Time since Campaign 4 start [d]", fontsize=9.5)
        ax_lc.set_title(f"({chr(97 + 2 * row_i)}) {title_lbl} — {subtitle_tag}", fontweight="bold", fontsize=9.6, loc="left")
        ax_lc.legend(loc="best", fontsize=7.4, framealpha=0.90)
        ax_lc.grid(True, ls=":", alpha=0.32)

        # Right panel: 10x Rayleigh-oversampled Lomb-Scargle Amplitude Spectrum (Before vs After CBVs)
        T_span = max(float(tc[-1] - tc[0]), 1.0)
        fg = np.arange(flo, fhi, 1.0 / (10.0 * T_span))
        amp_bef = 2.0 * np.sqrt(np.maximum(LombScargle(tc - np.mean(tc), ypos).power(fg, normalization="psd"), 0.0) / len(tc))
        amp_aft = 2.0 * np.sqrt(np.maximum(LombScargle(tc - np.mean(tc), ycor).power(fg, normalization="psd"), 0.0) / len(tc))

        ax_sp.plot(fg, amp_bef, color="#94a3b8", lw=0.95, alpha=0.82, label="Before CBVs (F_pos 1/f ramp leakage)")
        ax_sp.plot(fg, amp_aft, color="#1d4ed8", lw=1.20, alpha=0.95, label="After regularized lightkurve CBVs")

        if w17_key and w17_key in WHITE2017_FREQS_CPD:
            w_freqs = [f for f in WHITE2017_FREQS_CPD[w17_key][:5] if flo <= f <= fhi]
            for idx_w, fw in enumerate(w_freqs):
                ax_sp.axvline(
                    fw, color="#dc2626", ls="--" if idx_w == 0 else ":", lw=1.05 if idx_w == 0 else 0.85, alpha=0.80,
                    label=f"White+2017 ν₁ = {fw:.4f} d⁻¹" if idx_w == 0 else None,
                )
        elif ep in rebull_by_epic:
            p_reb = rebull_by_epic[ep]
            f_reb = 1.0 / p_reb
            if flo <= f_reb <= fhi:
                ax_sp.axvline(f_reb, color="#dc2626", ls="--", lw=1.1, alpha=0.85, label=f"Rebull+2016 P_rot = {p_reb:.3f} d")
            if flo <= 2.0 * f_reb <= fhi:
                ax_sp.axvline(2.0 * f_reb, color="#dc2626", ls=":", lw=0.85, alpha=0.70, label="2·f_rot spot harmonic")

        ymax_sp = max(float(np.max(amp_aft)) * 1.22, 65.0)
        if ep == 211082490:
            ymax_sp = 85.0  # Fixed sensitive zoom on quiet B7V Celaeno showing flat ~8 ppm continuum!
        ax_sp.set_xlim(flo, fhi)
        ax_sp.set_ylim(0.0, ymax_sp)
        ax_sp.set_ylabel("Amplitude [ppm]", fontsize=8.8)
        if row_i == 7:
            ax_sp.set_xlabel(r"Frequency $\nu$ [$\mathrm{d}^{-1}$]", fontsize=9.5)
        pk_f = float(fg[int(np.argmax(amp_aft))])
        pk_a = float(np.max(amp_aft))
        ax_sp.set_title(
            f"({chr(97 + 2 * row_i + 1)}) 10× Oversampled Spectrum — Peak {pk_a:.0f} ppm at {pk_f:.4f} d⁻¹",
            fontweight="bold", fontsize=9.6, loc="left",
        )
        ax_sp.legend(loc="upper right", fontsize=7.4, framealpha=0.90)
        ax_sp.grid(True, ls=":", alpha=0.32)

    fig.suptitle(
        "Multi-Star Verification of K2 Campaign 4 Sawtooth-Free Ensemble CBVs Across 8 Pleiades Regimes (Full Day 0.00–70.82 Baseline)",
        fontsize=12.6, fontweight="bold",
    )
    FIG_GALLERY.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_GALLERY, dpi=175)
    plt.close(fig)
    shutil.copy2(FIG_GALLERY, ARTIFACT_DIR / FIG_GALLERY.name)


def build_figure2_focal_plane_and_rebull913_audit(
    master_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
) -> dict:
    """
    Verify `k2sc_c04_pleiades_cbvs.fits` across ALL 8 active Campaign 4 CCD modules and
    ALL 913 Campaign 4 Pleiades stars (including 1:1 period recovery vs Rebull et al. 2016a!).
    """
    k2sc_rows = manifest_df[(manifest_df["mission_group"] == "K2") & (manifest_df["author"] == "K2SC")].drop_duplicates("epic_id").reset_index(drop=True)
    rebull_map = {}
    for _, mr in master_df[master_df["epic_id"].notna()].iterrows():
        if pd.notna(mr["prot_rebull_d"]) and float(mr["prot_rebull_d"]) > 0:
            rebull_map[int(mr["epic_id"])] = float(mr["prot_rebull_d"])

    with fits.open(CBV_FITS, memmap=False) as hdul:
        ch_meta, valid_cadencenos, t_grid = load_cbv_priors_lookup(hdul)
        gap_mask = np.asarray(hdul["MODOUT_15_4"].data["GAPFLAG"], dtype=bool)
        t_valid = t_grid[~gap_mask]
        t0_ref = float(t_valid[0])

        # Pre-cache all 32 `MODOUT_<m>_<o>` 6-vector CBV matrices via `KeplerCotrendingBasisVectors.from_hdu`
        # so evaluating all 913 stars runs in ~5 seconds instead of re-parsing Astropy Time 913 times!
        cad_full = np.asarray(hdul["MODOUT_15_4"].data["CADENCENO"], dtype=np.int64)
        cad_to_idx = {int(c): ix for ix, c in enumerate(cad_full)}
        V_by_mo: dict[tuple[int, int], np.ndarray] = {}
        for mo_key in ch_meta.keys():
            cbv_tmp = KeplerCotrendingBasisVectors.from_hdu(hdul, module=mo_key[0], output=mo_key[1])
            V_by_mo[mo_key] = cbv_tmp.to_designmatrix(cbv_indices=[1, 2, 3, 4, 5, 6]).values

        active_mods = [8, 9, 10, 13, 14, 15, 19, 20]
        cbv1_by_mo = {mo_k: V_by_mo[mo_k][~gap_mask, 0] for mo_k in V_by_mo.keys()}

        f_scan_reb = np.linspace(0.055, 6.0, 2400)
        not_saw_reb = (f_scan_reb < 4.03) | (f_scan_reb > 4.14)
        fg_s1 = np.linspace(0.062, 4.80, 2800)
        not_saw_s1 = (fg_s1 < 4.04) | (fg_s1 > 4.13)
        f_lf = np.linspace(0.014, 0.075, 60)

        all_stats = []
        off_center_cands = {}
        X_quiet_nb = []

        for _, r in k2sc_rows.iterrows():
            ep = int(r["epic_id"])
            patch_p = PATCH_DIR / f"k2sc_v2_{ep}.npz"
            with fits.open(r["local_path"], memmap=False) as h_arch:
                h0 = h_arch[0].header
                da = h_arch["SAP"].data
                mod, out = int(h0["MODULE"]), int(h0["OUTPUT"])
                ta_full = np.asarray(da["time"], dtype=np.float64)
                fa_wh = np.asarray(da["flux"], dtype=np.float64)
                trt = np.asarray(da["trtime"], dtype=np.float64)
                trp = np.asarray(da["trposi"], dtype=np.float64)
                qa = np.asarray(da["quality"], dtype=np.int64)
                mfa = np.asarray(da["mflags"], dtype=np.int64)
                cada = np.asarray(da["cadence"], dtype=np.int64)

            if patch_p.exists():
                with np.load(patch_p) as zp:
                    cp = np.asarray(zp["cadenceno"], dtype=np.int64)
                    rawp = np.asarray(zp["raw_flux"], dtype=np.float64)
                    trpp = np.asarray(zp["tr_position"], dtype=np.float64)
                    qp = np.asarray(zp["quality"], dtype=np.int64)
                    mfp = np.asarray(zp["mflags"], dtype=np.int64)
                    tp = np.asarray(zp["time"], dtype=np.float64)
                okp = np.isfinite(rawp) & np.isfinite(trpp) & ((qp & K2_BAD_QUALITY) == 0) & ((mfp & K2SC_V2_BAD_MFLAGS) == 0) & np.isin(cp, valid_cadencenos)
                if okp.sum() < 600:
                    continue
                unp = rawp - trpp
                fpos_p = unp + float(np.median(rawp[okp]) - np.median(unp[okp]))
                tc = tp[okp]
                cad_c = cp[okp]
                f_c = fpos_p[okp]
            else:
                f_bug = fa_wh + trt - float(np.nanmean(trt))
                f_raw = f_bug + trp - float(np.nanmean(trp))
                oka0 = np.isfinite(f_raw) & np.isfinite(trp) & ((qa & K2_BAD_QUALITY) == 0) & ((mfa & K2SC_BAD_MFLAGS) == 0) & np.isin(cada, valid_cadencenos)
                if oka0.sum() < 600:
                    continue
                una = f_raw - trp
                fpos_a = una + float(np.median(f_raw[oka0]) - np.median(una[oka0]))
                tc = ta_full[oka0]
                cad_c = cada[oka0]
                f_c = fpos_a[oka0]

            med_f = float(np.median(f_c))
            if not np.isfinite(med_f) or med_f <= 0:
                continue
            ypos = (f_c / med_f - 1.0) * 1e6
            rmed = median_filter(ypos, size=25)
            rmad = max(1.4826 * float(np.median(np.abs(ypos - rmed))), 8.0)
            inl = np.abs(ypos - rmed) < 6.0 * rmad
            if inl.sum() < 500:
                continue
            tc, cad_c, f_c, ypos = tc[inl], cad_c[inl], f_c[inl], ypos[inl]
            ypos -= float(np.median(ypos))

            idx_v = np.array([cad_to_idx[int(c)] for c in cad_c], dtype=np.int64)
            X_cbv = V_by_mo[(mod, out)][idx_v]
            ch_i = ch_meta[(mod, out)]
            y_frac = ypos * 1e-6
            sig_ptp = max(1.4826 * float(np.median(np.abs(np.diff(y_frac)))) / np.sqrt(2.0), 12e-6)
            Q0, _ = np.linalg.qr(np.column_stack([X_cbv, np.ones(len(tc))]))
            r1 = y_frac - Q0 @ (Q0.T @ y_frac)

            # Stage-1 single dominant mode check for collinearity protection (keep fg_s1 uniform for O(N log N) NFFT!)
            pls1 = LombScargle(tc - np.mean(tc), r1).power(fg_s1, normalization="psd", method="fast")
            amp1 = 2.0 * np.sqrt(np.maximum(pls1, 0.0) / len(tc))
            bg1 = median_filter(amp1, size=101)
            snr1 = np.where(not_saw_s1, amp1 / np.maximum(bg1, float(np.median(amp1))), 0.0)
            pk1 = int(np.argmax(snr1))

            s_use = ch_i["S"][:N_CBVS_PROD]
            sig_r1 = float(np.clip(max(0.70 * ch_i["sigma_ramp1_frac"], 1.5 * abs(float(X_cbv[:, 0] @ y_frac)) / np.sqrt(len(tc))), 0.00045, 0.065))
            sig_cbv = sig_r1 * np.sqrt(float(len(valid_cadencenos))) * (s_use / s_use[0])

            if float(snr1[pk1]) >= 4.8:
                f_pk = float(fg_s1[pk1])
                Xa = np.column_stack([np.cos(2 * np.pi * f_pk * tc), np.sin(2 * np.pi * f_pk * tc), np.cos(4 * np.pi * f_pk * tc), np.sin(4 * np.pi * f_pk * tc)])
                a_est = max(float(amp1[pk1]) * 1.4, 3.0 * sig_ptp)
                sig_ast = np.array([2.2 * a_est, 2.2 * a_est, 1.0 * a_est, 1.0 * a_est])
                rw_chk = r1 - Xa @ np.linalg.lstsq(Xa, r1, rcond=None)[0]
                sig_eff = float(np.hypot(sig_ptp, np.sqrt(max((1.4826 * float(np.median(np.abs(rw_chk)))) ** 2 - sig_ptp ** 2, 0.0))))
                X_tot = np.column_stack([X_cbv, Xa, np.ones(len(tc))])
                lam = np.diag(np.r_[1.0 / (sig_cbv ** 2), 1.0 / (sig_ast ** 2), 0.0])
            else:
                sig_eff = float(np.hypot(sig_ptp, np.sqrt(max((1.4826 * float(np.median(np.abs(r1)))) ** 2 - sig_ptp ** 2, 0.0))))
                X_tot = np.column_stack([X_cbv, np.ones(len(tc))])
                lam = np.diag(np.r_[1.0 / (sig_cbv ** 2), 0.0])

            w_d = 1.0 / (sig_eff ** 2)
            coef = np.linalg.solve(w_d * (X_tot.T @ X_tot) + lam, w_d * (X_tot.T @ y_frac))
            sys_ppm = (X_cbv @ coef[:N_CBVS_PROD]) * 1e6
            sys_ppm -= float(np.median(sys_ppm))
            ycor = ypos - sys_ppm

            lf_bef = 2.0 * float(np.sqrt(np.mean(np.maximum(LombScargle(tc - np.mean(tc), ypos).power(f_lf, normalization="psd", method="fast"), 0.0)) / len(tc)))
            lf_aft = 2.0 * float(np.sqrt(np.mean(np.maximum(LombScargle(tc - np.mean(tc), ycor).power(f_lf, normalization="psd", method="fast"), 0.0)) / len(tc)))

            p_cbv = np.nan
            p_whitened = np.nan
            p_reb = rebull_map.get(ep, np.nan)
            if np.isfinite(p_reb):
                pw_c = np.where(not_saw_reb, LombScargle(tc - np.mean(tc), ycor).power(f_scan_reb, normalization="psd", method="fast"), 0.0)
                p_cbv = 1.0 / float(f_scan_reb[int(np.argmax(pw_c))])
                oka = np.isfinite(ta_full) & np.isfinite(fa_wh) & ((qa & K2_BAD_QUALITY) == 0) & ((mfa & K2SC_BAD_MFLAGS) == 0)
                if oka.sum() > 500:
                    pw_a = np.where(not_saw_reb, LombScargle(ta_full[oka] - np.mean(ta_full[oka]), fa_wh[oka] - np.median(fa_wh[oka])).power(f_scan_reb, normalization="psd", method="fast"), 0.0)
                    p_whitened = 1.0 / float(f_scan_reb[int(np.argmax(pw_a))])

            if len(X_quiet_nb) < 120 and sig_ptp * 1e6 < 900.0 and np.std(ycor) < 2500.0:
                row_v = np.full(len(t_valid), np.nan)
                _, iv, il = np.intersect1d(valid_cadencenos, cad_c, return_indices=True)
                row_v[iv] = ypos[il] * 1e-6
                X_quiet_nb.append(row_v)

            ramp_drop = float(np.std(ypos) - np.std(ycor))
            if mod in (9, 14, 20) and len(tc) > 2800 and ramp_drop > 350.0 and np.std(ycor) < 4000.0:
                prev = off_center_cands.get(mod)
                score = ramp_drop / max(float(np.std(ycor)), 150.0)
                if prev is None or score > prev["score"]:
                    off_center_cands[mod] = {"score": score, "epic": ep, "local_path": r["local_path"], "p_reb": p_reb}

            all_stats.append({
                "epic": ep, "module": mod, "output": out,
                "rms_bef": float(np.std(ypos)), "rms_aft": float(np.std(ycor)),
                "lf_bef": lf_bef, "lf_aft": lf_aft,
                "p_reb": p_reb, "p_cbv": p_cbv, "p_whitened": p_whitened,
                "cad_c": cad_c, "ypos_rel": ypos * 1e-6, "ycor_rel": ycor * 1e-6,
            })

        # Verify exact Lightkurve `CBVCorrector` class execution on the 3 off-centre showcase modules (9, 14, 20)!
        off_center_examples = {}
        for m_id, ci_d in off_center_cands.items():
            ep_e = ci_d["epic"]
            pp_e = PATCH_DIR / f"k2sc_v2_{ep_e}.npz"
            lc_e = load_dr25_k2sc_v2_patch_lc(pp_e) if pp_e.exists() else load_archival_k2sc_exact_lc(ci_d["local_path"])
            mo_e = (int(lc_e.meta["MODULE"]), int(lc_e.meta["OUTPUT"]))
            res_e = apply_regularized_lk_cbv_corrector(lc_e, hdul, ch_meta[mo_e], valid_cadencenos, n_cbvs=N_CBVS_PROD, protect_slow_astro=True)
            cme = res_e["clean_mask"]
            off_center_examples[m_id] = {
                "epic": ep_e, "module": mo_e[0], "output": mo_e[1],
                "tc": lc_e.time.value[cme],
                "ypos": (lc_e.flux.value[cme] / np.median(lc_e.flux.value[cme]) - 1.0) * 1e6,
                "ycor": (res_e["corrected_lc"].flux.value[cme] / np.median(res_e["corrected_lc"].flux.value[cme]) - 1.0) * 1e6,
                "sys": (res_e["sys_flux"][cme] / res_e["med_flux"]) * 1e6,
                "p_reb": ci_d["p_reb"],
            }

    sdf = pd.DataFrame(all_stats)
    nb_mat = np.array(X_quiet_nb)
    uf_b_list, uf_a_list = [], []
    for _, sr in sdf.iloc[::3].iterrows():  # Subsample 300 stars across all modules for fast neighbour metric CDF
        yb = np.full(len(t_valid), np.nan)
        ya = np.full(len(t_valid), np.nan)
        _, iv, il = np.intersect1d(valid_cadencenos, sr["cad_c"], return_indices=True)
        yb[iv] = sr["ypos_rel"][il]
        ya[iv] = sr["ycor_rel"][il]
        uf_b_list.append(underfit_metric_k2sc_neighbors(yb, np.isfinite(yb), nb_mat))
        uf_a_list.append(underfit_metric_k2sc_neighbors(ya, np.isfinite(ya), nb_mat))

    # Rebull 1:1 & harmonic recovery stats
    reb_sub = sdf[sdf["p_reb"].notna() & sdf["p_cbv"].notna()].copy()
    ratio_cbv = reb_sub["p_cbv"] / reb_sub["p_reb"]
    hit_1to1_cbv = np.abs(ratio_cbv - 1.0) <= 0.10
    hit_harm_cbv = hit_1to1_cbv | (np.abs(ratio_cbv - 0.5) <= 0.06) | (np.abs(ratio_cbv - 2.0) <= 0.16)

    ratio_wh = reb_sub["p_whitened"] / reb_sub["p_reb"]
    hit_1to1_wh = np.abs(ratio_wh - 1.0) <= 0.10
    hit_harm_wh = hit_1to1_wh | (np.abs(ratio_wh - 0.5) <= 0.06) | (np.abs(ratio_wh - 2.0) <= 0.16)

    slow_sub = reb_sub[reb_sub["p_reb"] >= 5.0]
    slow_cbv_ok = float((np.abs(slow_sub["p_cbv"] / slow_sub["p_reb"] - 1.0) <= 0.12).mean() * 100.0) if len(slow_sub) else 0.0
    slow_wh_ok = float((np.abs(slow_sub["p_whitened"] / slow_sub["p_reb"] - 1.0) <= 0.12).mean() * 100.0) if len(slow_sub) else 0.0

    # Render 3x2 Figure 2 (`cbv_focal_plane_modules_audit.png`)
    fig, axes = plt.subplots(3, 2, figsize=(15.6, 13.8), constrained_layout=True)

    # Panel (a): CBV 1 across all 8 active CCD modules (orienting each by physical sign of mean reference loading!)
    ax = axes[0, 0]
    cmap_m = plt.cm.tab10(np.linspace(0, 0.9, len(active_mods)))
    # Measure median raw slope on each module's primary populated channel (avoiding opposite-output sign cancellation!)
    for idx_m, m_id in enumerate(active_mods):
        sub_m = sdf[sdf["module"] == m_id]
        rep_out = int(sub_m["output"].mode().iloc[0]) if len(sub_m) else 1
        sub_mo = sub_m[sub_m["output"] == rep_out]
        v1 = cbv1_by_mo[(m_id, rep_out)].copy()
        projs = []
        for _, smr in sub_mo.head(25).iterrows():
            _, iv, il = np.intersect1d(valid_cadencenos, smr["cad_c"], return_indices=True)
            if len(iv) > 500:
                projs.append(float(v1[iv] @ (smr["ypos_rel"][il] * 1e6)))
        med_amp = float(np.median(projs)) if projs else 1.0
        phys_curve_ppm = v1 * med_amp
        ax.plot(t_valid - t0_ref, phys_curve_ppm, lw=1.65, color=cmap_m[idx_m], label=f"Mod {m_id:2d}.{rep_out} (N={len(sub_m):3d})")
    ax.axhline(0.0, color="0.4", ls=":", lw=0.9)
    ax.set_xlim(0.0, 70.85)
    ax.set_xlabel("Time since Campaign 4 start [d]")
    ax.set_ylabel(r"Median CBV 1 physical drift [ppm]")
    ax.set_title("(a) Focal-Plane Symmetry: Opposite-Sign Thermal/DVA Ramps Across 8 CCD Modules", fontweight="bold", fontsize=10.2)
    ax.legend(loc="best", ncol=2, fontsize=7.8, framealpha=0.92)
    ax.grid(True, ls=":", alpha=0.32)

    # Panels (b, c, d): Three Off-Centre CCD Module Star Examples (Modules 9, 14, 20)
    panel_slots = [(0, 1, 9, "(b)"), (1, 0, 14, "(c)"), (1, 1, 20, "(d)")]
    for r_ax, c_ax, m_id, p_tag in panel_slots:
        ax = axes[r_ax, c_ax]
        ex = off_center_examples[m_id]
        dt_e = ex["tc"] - t0_ref
        off_e = round((np.percentile(ex["ypos"], 3) - np.percentile(ex["ycor"], 97) - 900.0) / 100.0) * 100.0
        ax.plot(dt_e, ex["ypos"], ".", color="#94a3b8", ms=1.8, alpha=0.62, label=f"F_pos (RMS={np.std(ex['ypos']):.0f} ppm)")
        ax.plot(dt_e, ex["sys"], "-", color="#dc2626", lw=1.55, label=f"Mod {ex['module']}.{ex['output']} CBV trend")
        ax.axhline(off_e, color="#475569", ls=":", lw=0.8)
        ax.plot(dt_e, ex["ycor"] + off_e, ".", color="#0f172a", ms=1.8, alpha=0.82, label=f"Calibrated ({off_e:+.0f} ppm; RMS={np.std(ex['ycor']):.0f} ppm)")
        ax.set_xlim(0.0, 70.85)
        ax.set_xlabel("Time since Campaign 4 start [d]")
        ax.set_ylabel(r"$\Delta F / F$ [ppm]")
        reb_txt = f", P_rot={ex['p_reb']:.2f} d" if np.isfinite(ex["p_reb"]) else ""
        ax.set_title(f"{p_tag} Off-Centre Module {ex['module']}.{ex['output']} Verification — EPIC {ex['epic']}{reb_txt}", fontweight="bold", fontsize=10.2)
        ax.legend(loc="best", fontsize=7.8, framealpha=0.92)
        ax.grid(True, ls=":", alpha=0.32)

    # Panel (e): 913-Star Low-Frequency Ramp Amplitude & Sawtooth-Free Neighbour Metric Distribution
    ax = axes[2, 0]
    lf_b_s = np.sort(sdf["lf_bef"].dropna().values)
    lf_a_s = np.sort(sdf["lf_aft"].dropna().values)
    cdf_y = np.linspace(0.0, 1.0, len(lf_b_s))
    ax.semilogx(lf_b_s, cdf_y, "--", color="#dc2626", lw=1.7, label=f"Before CBVs (median <0.075 d⁻¹ amp = {np.median(lf_b_s):.0f} ppm)")
    ax.semilogx(lf_a_s, cdf_y, "-", color="#1d4ed8", lw=1.85, label=f"After CBVs (median <0.075 d⁻¹ amp = {np.median(lf_a_s):.0f} ppm)")
    ax.set_xlim(5.0, 2e4)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel(r"Low-frequency ($0.014\text{–}0.075\,\mathrm{d}^{-1}$) RMS amplitude [ppm]")
    ax.set_ylabel("Cumulative fraction of 912 C4 Pleiades stars")
    ax.set_title(
        f"(e) 912-Star Ramp Suppression & Neighbour Metric ({np.nanmedian(uf_b_list):.3f} → {np.nanmedian(uf_a_list):.3f})",
        fontweight="bold", fontsize=10.1,
    )
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)
    ax.grid(True, which="both", ls=":", alpha=0.32)

    # Panel (f): 1:1 Correlation Plot vs Published Rebull et al. (2016a) Rotation Periods!
    ax = axes[2, 1]
    p_grid = np.logspace(-1.0, 1.45, 200)
    ax.loglog(p_grid, p_grid, "-", color="#0f172a", lw=1.2, alpha=0.75, label="1:1 exact agreement")
    ax.loglog(p_grid, 0.5 * p_grid, ":", color="#64748b", lw=1.0, alpha=0.7, label="1:2 / 2:1 spot harmonic")
    ax.loglog(p_grid, 2.0 * p_grid, ":", color="#64748b", lw=1.0, alpha=0.7)
    ax.scatter(
        reb_sub["p_reb"], reb_sub["p_whitened"], s=11, color="#f59e0b", alpha=0.32,
        label=f"Archival MAST HLSP_K2SC flux (P≥5d: {slow_wh_ok:.1f}%)",
    )
    ax.scatter(
        reb_sub["p_reb"], reb_sub["p_cbv"], s=15, color="#1d4ed8", alpha=0.72,
        label=f"Our K2SC + 913-Star CBVs ({hit_harm_cbv.mean()*100:.1f}% total; P≥5d: {slow_cbv_ok:.1f}%)",
    )
    ax.set_xlim(0.12, 24.0)
    ax.set_ylim(0.12, 24.0)
    ax.set_xlabel(r"Published Rebull et al. (2016a) $P_{\mathrm{rot}}$ [d]")
    ax.set_ylabel(r"Recovered dominant period $P_{\mathrm{LS}}$ [d]")
    ax.set_title(f"(f) 1:1 Rotation Period Benchmark Across N={len(reb_sub)} Rebull+2016 Members", fontweight="bold", fontsize=10.1)
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.92)
    ax.grid(True, which="both", ls=":", alpha=0.32)

    fig.suptitle(
        "Sector-Wide K2 Campaign 4 Ensemble CBV Audit Across All 8 CCD Modules & 912 Pleiades Cluster Members",
        fontsize=12.4, fontweight="bold",
    )
    fig.savefig(FIG_MODULES, dpi=175)
    plt.close(fig)
    shutil.copy2(FIG_MODULES, ARTIFACT_DIR / FIG_MODULES.name)

    return {
        "n_evaluated": len(sdf),
        "n_rebull": len(reb_sub),
        "rebull_1to1_cbv_pct": float(hit_1to1_cbv.mean() * 100.0),
        "rebull_harm_cbv_pct": float(hit_harm_cbv.mean() * 100.0),
        "rebull_1to1_wh_pct": float(hit_1to1_wh.mean() * 100.0),
        "slow_p_ge_5d_cbv_pct": slow_cbv_ok,
        "slow_p_ge_5d_wh_pct": slow_wh_ok,
        "lf_med_bef_ppm": float(np.median(lf_b_s)),
        "lf_med_aft_ppm": float(np.median(lf_a_s)),
        "uf_med_bef": float(np.nanmedian(uf_b_list)),
        "uf_med_aft": float(np.nanmedian(uf_a_list)),
    }


def main() -> None:
    t0 = time.perf_counter()
    master_df = pd.read_csv(MASTER_CSV)
    manifest_df = pd.read_csv(MANIFEST_CSV)
    metrics_df = pd.read_csv(METRICS_CSV)

    with fits.open(CBV_FITS, memmap=False) as hdul:
        _, _, t_grid = load_cbv_priors_lookup(hdul)
        gap = np.asarray(hdul["MODOUT_15_4"].data["GAPFLAG"], dtype=bool)
        t0_ref = float(t_grid[~gap][0])

    with np.load(CAL_NPZ) as cal_npz:
        build_figure1_8star_gallery(cal_npz, metrics_df, master_df, t0_ref=t0_ref)
    print(f"[1/2] Rendered 8-star CBV gallery `{FIG_GALLERY.name}` in {time.perf_counter() - t0:.1f}s.", flush=True)

    summary = build_figure2_focal_plane_and_rebull913_audit(master_df, manifest_df)
    print(f"[2/2] Rendered 8-module & 912-star Rebull audit `{FIG_MODULES.name}` in {time.perf_counter() - t0:.1f}s total:")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
