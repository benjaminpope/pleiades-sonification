#!/usr/bin/env python3
"""
Systematics-Corrected `sippy` Periodograms for All 35 Pleiades Sonification Targets:

  1. Builds per-output-channel K2 Campaign 4 CBV bases from an ensemble of `k2sc`-corrected
     fluxes on screened quiet stars (`sippy.build_basis_from_k2sc` on Module 15 outputs
     `(15, 1)`, `(15, 3)`, and `(15, 4)`), with strict zero-circularity exclusion of all
     35 sonification targets and known eclipsing binaries.
  2. Evaluates `sippy.periodogram` (Woodbury analytically marginalised periodogram) and
     `sippy.systematics_curve` (for visual light-curve display only) in dimensionless
     fractional relative flux for all 31 K2-observed targets (including the 6 SPB Sisters
     and silent HgMn `Maia` audit).
  3. Builds per-sector TESS 120-s SPOC quiet-star CBV bases on target chips `(42, 4, 4)`,
     `(43, 3, 1)`, and `(44, 1, 2)` and runs block-diagonal multi-sector `sippy.periodogram`
     (with per-sector DC offset columns at flat prior `Lambda_off = 1.0`) for all 18
     Bedding et al. (2023) delta Scuti stars, the 4 K2-absent stars, and comparison runs
     for `Celaeno`, `Sterope I`, and `HD 23387`.
  4. Runs empirical null calibration (`sippy.calibrate_null`) on representative K2 and TESS
     stars, validates published White, Pope et al. (2017) & Bedding et al. (2023) modes
     plus leverage eta(f) and systematic suppression, and saves:
       - `data/sippy_periodograms_35stars.npz`
       - `data/sippy_basis_summary.json`
       - `figures/sippy_cbv_bases_and_validation.png`
       - `figures/sippy_tess_and_k2_benchmarks.png`
"""

from __future__ import annotations

import argparse
import json
import resource
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import astropy.io.fits as fits
from astropy.timeseries import LombScargle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sippy
from sippy.spoc import valid_cadences

PROJECT_DIR = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
ARTIFACT_DIR = Path("/Users/benpope/.gemini/antigravity/brain/428c3ea8-a1dd-4181-909a-64e1146cbb0f")
if str(PROJECT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR / "scripts"))

from build_100star_clean_kiosk import KNOWN_EB_TICS
from build_and_apply_ensemble_cbvs import (
    K2_BAD_QUALITY,
    K2SC_BAD_MFLAGS,
    K2SC_V2_BAD_MFLAGS,
    KNOWN_EB_EPICS,
    get_k2_aperture_crowding,
)
from build_asteroseismic_35star_and_maia_hgmn import (
    BEDDING23_F1_HINT,
    SHARED_F_MAX_65,
    SIX_PULSATING_SISTERS,
    VERIFIED_UKS18_TARGETS,
)
from build_universal_2pow25_sonification_and_score import (
    CAL_79_NPZ,
    FIG_DIR,
    MANIFEST_CSV,
    PATCH_DIR,
    SHARED_F_MIN_CPD,
    TOUCH_JSON,
    WHITE2017_FREQS_CPD,
)

OUT_NPZ = PROJECT_DIR / "data" / "sippy_periodograms_35stars.npz"
OUT_JSON = PROJECT_DIR / "data" / "sippy_basis_summary.json"
FIG_CBV = FIG_DIR / "sippy_cbv_bases_and_validation.png"
FIG_BENCH = FIG_DIR / "sippy_tess_and_k2_benchmarks.png"

K2_TARGET_CHANNELS = [(15, 1), (15, 3), (15, 4)]
TESS_TARGET_CHIPS = [(42, 4, 4), (43, 3, 1), (44, 1, 2)]
COMPARISON_STARS = {"Celaeno", "Sterope I", "HD 23387"}
K2_ABSENT_TICS = {67768222, 346626099, 405483707, 405484093}

# Authoritative Bedding et al. (2023, ApJL 946, L10) dominant p-mode hints for validation table
BEDDING23_DOM_REF: dict[str, float] = {
    "HD 23763": 33.28,
    "HD 23489": 22.64,
    "HD 23872": 62.01,
    "V1228 Tau": 32.54,
    "V650 Tau": 32.64,
    "HD 23409": 32.31,
    "HD 23157": 32.46,
    "HD 23886": 56.62,
    "HD 23361": 32.66,
    "HD 23512": 53.64,
    "V1187 Tau": 53.18,
    "HD 23863": 41.47,
    "HD 23246": 23.31,
    "V624 Tau": 39.03,
    "HD 23733": 18.26,
    "V647 Tau": 38.38,
    "V534 Tau": 38.71,
    "HD 23325": 23.23,
}


def rss_mb() -> float:
    """Current peak RSS in MiB (macOS `ru_maxrss` is bytes)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _dedup_sort_by_cad(cad: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Keep strictly unique finite cadence entries sorted by cadence number."""
    ok = np.isfinite(cad)
    cad_i = cad[ok].astype(np.int64)
    _, uniq_idx = np.unique(cad_i, return_index=True)
    idx = np.flatnonzero(ok)[uniq_idx]
    return cad[idx].astype(np.int64), [a[idx] for a in arrays]


def _robust_ptp_sigma(y_rel: np.ndarray, good: np.ndarray) -> float:
    """High-frequency point-to-point scatter estimate from first differences."""
    yg = y_rel[good]
    yg = yg[np.isfinite(yg)]
    if yg.size < 10:
        return 0.0
    d = np.diff(yg)
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2.0))


def _load_k2_star_for_ensemble(
    epic_id: int, fits_path: str, min_med_flux: float = 500.0, min_crowd: float = 0.80, min_flfrc: float = 0.75
) -> tuple[sippy.K2scStar | None, tuple[int, int] | None, str, str]:
    """Load one K2SC star as `sippy.K2scStar`, returning `(star, (mod, out), source_tag, skip_reason)`."""
    patch_p = PATCH_DIR / f"k2sc_v2_{epic_id}.npz"
    if patch_p.exists():
        with np.load(patch_p) as z:
            mod, out = int(z["module"]), int(z["output"])
            cad = np.asarray(z["cadenceno"], dtype=np.float64)
            t = np.asarray(z["time"], dtype=np.float64)
            raw = np.asarray(z["raw_flux"], dtype=np.float64)
            trp = np.asarray(z["tr_position"], dtype=np.float64)
            trt = np.asarray(z["tr_time"], dtype=np.float64)
            qual = np.asarray(z["quality"], dtype=np.int64)
            mf = np.asarray(z["mflags"], dtype=np.int64)
        crowd, flfrc = get_k2_aperture_crowding(epic_id)
        qual_comb = (qual & K2_BAD_QUALITY) | np.where((mf & K2SC_V2_BAD_MFLAGS) != 0, 1 << 24, 0)
        src = "DR25_K2SC_v2"
    else:
        with fits.open(fits_path, memmap=False) as hdul:
            h0 = hdul[0].header
            mod, out = int(h0["MODULE"]), int(h0["OUTPUT"])
            crowd = float(h0.get("CROWDSAP", 1.0) or 1.0)
            flfrc = float(h0.get("FLFRCSAP", 1.0) or 1.0)
            d = hdul["SAP"].data
            t = np.asarray(d["time"], dtype=np.float64)
            fl = np.asarray(d["flux"], dtype=np.float64)
            trt = np.asarray(d["trtime"], dtype=np.float64)
            trp = np.asarray(d["trposi"], dtype=np.float64)
            cad = np.asarray(d["cadence"], dtype=np.float64)
            qual = np.asarray(d["quality"], dtype=np.int64)
            mf = np.asarray(d["mflags"], dtype=np.int64)
        # Archival HLSP_K2SC `flux` already has trtime and trposi subtracted — reconstruct raw flux!
        trt_m = float(np.nanmean(trt)) if np.any(np.isfinite(trt)) else 0.0
        trp_m = float(np.nanmean(trp)) if np.any(np.isfinite(trp)) else 0.0
        raw = fl + (trt - trt_m) + (trp - trp_m)
        # NEVER mask bit 32 (M_PERIODIC) on archival v1 HLSP_K2SC!
        qual_comb = (qual & K2_BAD_QUALITY) | np.where((mf & K2SC_BAD_MFLAGS) != 0, 1 << 24, 0)
        src = "HLSP_K2SC_v1"

    if crowd < min_crowd:
        return None, (mod, out), src, f"low_crowdsap({crowd:.2f})"
    if flfrc < min_flfrc:
        return None, (mod, out), src, f"low_flfrcsap({flfrc:.2f})"

    cad_u, (t_u, raw_u, trp_u, trt_u, qc_u) = _dedup_sort_by_cad(cad, t, raw, trp, trt, qual_comb)
    valid = np.isfinite(t_u) & np.isfinite(raw_u) & np.isfinite(trp_u) & (qc_u == 0)
    if valid.sum() < 100:
        return None, (mod, out), src, "too_few_valid"
    med_f = float(np.median(raw_u[valid]))
    if not (np.isfinite(med_f) and med_f >= min_med_flux):
        return None, (mod, out), src, f"low_flux({med_f:.0f})"

    star = sippy.K2scStar(
        cadenceno=cad_u,
        time=t_u,
        flux=raw_u,
        position=trp_u,
        time_trend=trt_u,
        quality=qc_u,
        success=True,
    )
    return star, (mod, out), src, ""


def _load_k2_target_lc(epic_id: int, halo_path: str | None, k2sc_path: str | None) -> dict:
    """Load one K2 target light curve (HALO or position-detrended K2SC) for `sippy.periodogram`."""
    if halo_path is not None:
        with fits.open(halo_path, memmap=False) as hdul:
            h0 = hdul[0].header
            d = hdul[1].data
            t = np.asarray(d["time"], dtype=np.float64)
            f = np.asarray(d["corr_flux"], dtype=np.float64)
            fe = np.asarray(d["flux_err"], dtype=np.float64)
            cad = np.asarray(d["cadenceno"], dtype=np.float64)
            qual = np.asarray(d["quality"], dtype=np.int64)
            mod, out = int(h0["MODULE"]), int(h0["OUTPUT"])
        qual_comb = qual & K2_BAD_QUALITY
        crowd, flfrc = 1.0, 1.0
        src = "HLSP_HALO_v1"
    else:
        patch_p = PATCH_DIR / f"k2sc_v2_{epic_id}.npz"
        if patch_p.exists():
            with np.load(patch_p) as z:
                mod, out = int(z["module"]), int(z["output"])
                cad = np.asarray(z["cadenceno"], dtype=np.float64)
                t = np.asarray(z["time"], dtype=np.float64)
                raw = np.asarray(z["raw_flux"], dtype=np.float64)
                trp = np.asarray(z["tr_position"], dtype=np.float64)
                fp_saved = np.asarray(z["f_pos"], dtype=np.float64)
                fe = np.asarray(z["raw_err"], dtype=np.float64)
                qual = np.asarray(z["quality"], dtype=np.int64)
                mf = np.asarray(z["mflags"], dtype=np.int64)
            crowd, flfrc = get_k2_aperture_crowding(epic_id)
            good_p = np.isfinite(raw) & np.isfinite(trp) & ((qual & K2_BAD_QUALITY) == 0) & ((mf & K2SC_V2_BAD_MFLAGS) == 0)
            if good_p.sum() > 50:
                unanch = raw - trp
                f = unanch + float(np.median(raw[good_p]) - np.median(unanch[good_p]))
            else:
                f = fp_saved
            qual_comb = (qual & K2_BAD_QUALITY) | np.where((mf & K2SC_V2_BAD_MFLAGS) != 0, 1 << 24, 0)
            src = "DR25_K2SC_v2"
        else:
            with fits.open(k2sc_path, memmap=False) as hdul:
                h0 = hdul[0].header
                mod, out = int(h0["MODULE"]), int(h0["OUTPUT"])
                crowd = float(h0.get("CROWDSAP", 1.0) or 1.0)
                flfrc = float(h0.get("FLFRCSAP", 1.0) or 1.0)
                d = hdul["SAP"].data
                t = np.asarray(d["time"], dtype=np.float64)
                fl = np.asarray(d["flux"], dtype=np.float64)
                trt = np.asarray(d["trtime"], dtype=np.float64)
                trp = np.asarray(d["trposi"], dtype=np.float64)
                fe = np.asarray(d["error"], dtype=np.float64)
                cad = np.asarray(d["cadence"], dtype=np.float64)
                qual = np.asarray(d["quality"], dtype=np.int64)
                mf = np.asarray(d["mflags"], dtype=np.int64)
            trt_m = float(np.nanmean(trt)) if np.any(np.isfinite(trt)) else 0.0
            trp_m = float(np.nanmean(trp)) if np.any(np.isfinite(trp)) else 0.0
            raw = fl + (trt - trt_m) + (trp - trp_m)
            good_p = np.isfinite(raw) & np.isfinite(trp) & ((qual & K2_BAD_QUALITY) == 0) & ((mf & K2SC_BAD_MFLAGS) == 0)
            if good_p.sum() > 50:
                unanch = raw - trp
                f = unanch + float(np.median(raw[good_p]) - np.median(unanch[good_p]))
            else:
                f = fl + (trt - trt_m)
            qual_comb = (qual & K2_BAD_QUALITY) | np.where((mf & K2SC_BAD_MFLAGS) != 0, 1 << 24, 0)
            src = "HLSP_K2SC_v1"

    cad_u, (t_u, f_u, fe_u, qc_u) = _dedup_sort_by_cad(cad, t, f, fe, qual_comb)
    return dict(
        epic_id=epic_id,
        module=mod,
        output=out,
        cadenceno=cad_u,
        time=t_u,
        flux=f_u,
        flux_err=fe_u,
        quality=qc_u,
        crowdsap=crowd,
        flfrcsap=flfrc,
        source=src,
    )


def build_k2_bases(k2_manifest: pd.DataFrame, excluded_epics: set[int]) -> tuple[dict, dict]:
    """Build strict `ls_snr=6.0` `sippy` K2SC quiet-star CBV basis pooled across Module 15 (fallback: All C4)."""
    k2sc_df = k2_manifest[k2_manifest["author"] == "K2SC"].drop_duplicates("epic_id")
    all_entries: list[tuple[sippy.K2scStar, tuple[int, int], int, str]] = []
    sources_all: Counter = Counter()
    skips_all: Counter = Counter()

    n_excluded = 0
    for _, r in k2sc_df.iterrows():
        ep = int(r["epic_id"])
        if ep in excluded_epics:
            n_excluded += 1
            continue
        star, ch, src, reason = _load_k2_star_for_ensemble(ep, str(r["local_path"]))
        if star is None:
            skips_all[reason.split("(")[0]] += 1
            continue
        all_entries.append((star, ch, ep, src))
        sources_all[src] += 1

    print(f"[K2 Basis] Excluded {n_excluded} target/EB EPICs from ensemble (0.00% circularity).")

    def _screen_pool(entries: list[tuple[sippy.K2scStar, tuple[int, int], int, str]], label: str):
        stars = [e[0] for e in entries]
        epics = [e[2] for e in entries]
        srcs = Counter(e[3] for e in entries)
        chs = Counter(f"{e[1][0]}.{e[1][1]}" for e in entries)
        mat_all, grid_all, t_all = sippy.ensemble_matrix(stars, input="k2sc_corrected")
        t_ok = np.isfinite(t_all) & np.isfinite(mat_all).any(axis=0)
        mat_all, grid_all, t_all = mat_all[:, t_ok], grid_all[t_ok], t_all[t_ok]
        sr = sippy.screen_variables(
            t_all, mat_all, n_modes=3, ls_snr=6.0, scatter_sigma=5.0, min_valid=0.7
        )
        surv_idx = np.flatnonzero(sr.survivors)
        reason_counts = Counter()
        for rs in sr.reasons:
            if not rs:
                continue
            for part in rs.split(";"):
                reason_counts[part.split("(")[0]] += 1
        print(
            f"  Pool {label}: input={len(stars)} ({dict(srcs)}, ch={dict(sorted(chs.items()))}), "
            f"quiet={len(surv_idx)}, screen_flags={dict(reason_counts)}"
        )
        return stars, epics, srcs, surv_idx, sr, reason_counts

    stars, epics, srcs, surv_idx, sr, reason_counts = _screen_pool(all_entries, "K2SC_C4_ALL")
    pool_tag = "K2SC_C4_ALL"
    pool_entries = all_entries

    if len(surv_idx) < 20:
        raise RuntimeError(f"Pool {pool_tag} has only {len(surv_idx)} quiet K2SC stars (< 20).")

    quiet_stars = [stars[i] for i in surv_idx]
    quiet_epics = [epics[i] for i in surv_idx]
    quiet_chs = Counter(f"{pool_entries[i][1][0]}.{pool_entries[i][1][1]}" for i in surv_idx)

    mat_q, grid_q, t_q = sippy.ensemble_matrix(quiet_stars, input="k2sc_corrected")
    q_ok = np.isfinite(t_q) & np.isfinite(mat_q).any(axis=0)
    mat_q, grid_q, t_q = mat_q[:, q_ok], grid_q[q_ok], t_q[q_ok]

    k_max = min(12, max(6, len(quiet_stars) // 4))
    ck = sippy.choose_k(mat_q, k_max=k_max, n_folds=5, seed=42)
    k_use = max(6, int(np.clip(ck.k, 5, 10)))
    kb = sippy.build_basis_from_k2sc(quiet_stars, k=k_use, input="k2sc_corrected", cadenceno=grid_q, n_iter=15, delta=1.345)
    lam = sippy.lambda_from_coefficients(kb.basis.physical_coefficients, robust=True, center="zero")
    n_cad_grid = int(grid_q.size)
    lam_rms_ppm = np.sqrt(lam / max(n_cad_grid, 1)) * 1e6
    cad_to_idx = {int(c): i for i, c in enumerate(kb.cadenceno)}

    print(
        f"    {pool_tag}: quiet_ch={dict(sorted(quiet_chs.items()))}, n_cad={n_cad_grid}, "
        f"choose_k: k_1se={ck.k}, k_best={ck.k_best}, k_use={k_use}, "
        f"Lambda_rms_ppm={np.round(lam_rms_ppm, 1).tolist()}, "
        f"Lambda_coeff_std_ppm={np.round(np.sqrt(lam)*1e6, 1).tolist()}"
    )
    basis_info = dict(
        tag=pool_tag,
        kb=kb,
        Lambda=lam,
        n_cad_grid=n_cad_grid,
        lambda_ppm_rms=lam_rms_ppm,
        cad_to_idx=cad_to_idx,
        ck=ck,
        k_use=k_use,
        quiet_epics=quiet_epics,
        n_input=len(stars),
    )
    summary = {
        pool_tag: dict(
            pool=pool_tag,
            n_input=len(stars),
            n_quiet=len(quiet_stars),
            n_cad_grid=n_cad_grid,
            sources=dict(srcs),
            quiet_channels=dict(sorted(quiet_chs.items())),
            skips_all_c4=dict(skips_all),
            screen_flags=dict(reason_counts),
            screen_iters=int(sr.n_iter),
            k_max=int(k_max),
            k_1se=int(ck.k),
            k_best=int(ck.k_best),
            k_use=int(k_use),
            ks=ck.ks.astype(int).tolist(),
            rel_mse=[round(float(x), 5) for x in ck.rel_mse],
            se=[round(float(x), 5) for x in ck.se],
            lambda_rel=[float(x) for x in lam],
            lambda_ppm_std=[round(float(np.sqrt(x) * 1e6), 2) for x in lam],
            lambda_ppm_rms=[round(float(x), 2) for x in lam_rms_ppm],
        )
    }
    return basis_info, summary


def build_tess_bases(manifest: pd.DataFrame, excluded_tics: set[int]) -> tuple[dict[tuple[int, int, int], dict], dict]:
    """Build per-sector TESS 120-s SPOC quiet-star `sippy` bases on `(42,4,4)`, `(43,3,1)`, `(44,1,2)`."""
    ts = manifest[(manifest["mission_group"] == "TESS") & (manifest["author"] == "SPOC") & (manifest["sequence_number"].isin([42, 43, 44]))].copy()
    bases: dict[tuple[int, int, int], dict] = {}
    summary: dict[str, dict] = {}

    for sec, cam, ccd in TESS_TARGET_CHIPS:
        sub = ts[ts["sequence_number"] == sec].drop_duplicates("tic_id")
        candidates = []
        skip_counts = Counter()
        for _, r in sub.iterrows():
            tic = int(r["tic_id"])
            if tic in excluded_tics:
                skip_counts["target_or_eb"] += 1
                continue
            p = str(r["local_path"])
            try:
                with fits.open(p, memmap=False) as hdul:
                    h0 = hdul[0].header
                    if int(h0.get("CAMERA", -1)) != cam or int(h0.get("CCD", -1)) != ccd:
                        continue
                    h1 = hdul[1].header
                    crowd = float(h1.get("CROWDSAP", 1.0) or 1.0)
                    tmag = float(h0.get("TESSMAG", 99.0) or 99.0)
                    if crowd < 0.80:
                        skip_counts["low_crowdsap"] += 1
                        continue
                    d = hdul[1].data
                    cad = np.asarray(d["CADENCENO"], dtype=np.float64)
                    t = np.asarray(d["TIME"], dtype=np.float64)
                    fl = np.asarray(d["SAP_FLUX"], dtype=np.float64)
                    qual = np.asarray(d["QUALITY"], dtype=np.int64)
            except Exception:
                skip_counts["read_error"] += 1
                continue

            cad_u, (t_u, fl_u, q_u) = _dedup_sort_by_cad(cad, t, fl, qual)
            ok = np.isfinite(t_u) & np.isfinite(fl_u) & (q_u == 0)
            frac = float(ok.mean()) if ok.size else 0.0
            if frac < 0.70 or ok.sum() < 500:
                skip_counts["low_valid"] += 1
                continue
            med_f = float(np.median(fl_u[ok]))
            if not (np.isfinite(med_f) and med_f > 0):
                skip_counts["nonpos_flux"] += 1
                continue
            if sec == 44 and frac < 0.80:
                skip_counts["s44_frac_lt_080"] += 1
                continue
            candidates.append((tmag, tic, cad_u, t_u, fl_u, ok, med_f))

        # On S44 (859 non-target stars), keep 200 brightest high-completeness stars for speed & SNR
        candidates.sort(key=lambda z: z[0])
        if sec == 44 and len(candidates) > 200:
            n_total_cand = len(candidates)
            candidates = candidates[:200]
            cap_note = f"brightest_200_of_{n_total_cand}"
        else:
            cap_note = f"all_{len(candidates)}"

        # Align on common cadence grid
        grid = np.unique(np.concatenate([c[2] for c in candidates]))
        mat = np.full((len(candidates), grid.size), np.nan, dtype=np.float64)
        times_mat = np.full((len(candidates), grid.size), np.nan, dtype=np.float64)
        tmags = np.array([c[0] for c in candidates], dtype=np.float64)
        tics = [c[1] for c in candidates]
        for i, (_, _, cad_u, t_u, fl_u, ok, med_f) in enumerate(candidates):
            pos = np.searchsorted(grid, cad_u)
            rel = np.where(ok, fl_u / med_f - 1.0, np.nan)
            mat[i, pos] = rel
            times_mat[i, pos] = np.where(ok, t_u, np.nan)

        t_grid = np.full(grid.size, np.nan, dtype=np.float64)
        have = np.isfinite(times_mat)
        for j in np.flatnonzero(have.any(axis=0)):
            t_grid[j] = np.median(times_mat[have[:, j], j])

        # Drop grid cadences with no finite time (screen_variables expects finite t_days)
        t_ok = np.isfinite(t_grid)
        grid = grid[t_ok]
        t_grid = t_grid[t_ok]
        mat = mat[:, t_ok]

        tmag_arg = tmags if np.all(np.isfinite(tmags) & (tmags < 50.0)) else None
        sr = sippy.screen_variables(
            t_grid, mat, n_modes=3, tmag=tmag_arg, ls_snr=6.0, scatter_sigma=5.0, min_valid=0.7
        )
        surv_idx = np.flatnonzero(sr.survivors)
        reason_counts = Counter()
        for rs in sr.reasons:
            if not rs:
                continue
            for part in rs.split(";"):
                reason_counts[part.split("(")[0]] += 1

        print(
            f"  TESS S{sec} cam{cam} ccd{ccd}: input={len(candidates)} ({cap_note}), "
            f"quiet={len(surv_idx)}, skips={dict(skip_counts)}, flags={dict(reason_counts)}"
        )
        if len(surv_idx) < 15:
            raise RuntimeError(f"TESS ({sec},{cam},{ccd}) has only {len(surv_idx)} quiet stars (< 15).")

        mat_q = mat[surv_idx]
        # Drop cadences unsupported by any quiet star before choose_k/build_basis
        supp = np.isfinite(mat_q).any(axis=0)
        grid_q = grid[supp]
        t_q = t_grid[supp]
        mat_q = mat_q[:, supp]

        k_max = min(10, max(3, len(surv_idx) // 4))
        ck = sippy.choose_k(mat_q, k_max=k_max, n_folds=5, seed=42)
        k_use = int(np.clip(ck.k, 3, 8))
        basis_s = sippy.build_basis(mat_q, None, k=k_use, n_iter=15, delta=1.345)
        lam_s = sippy.lambda_from_coefficients(basis_s.physical_coefficients, robust=True, center="zero")
        n_cad_grid = int(grid_q.size)
        lam_rms_s = np.sqrt(lam_s / max(n_cad_grid, 1)) * 1e6
        cad_to_idx = {int(c): i for i, c in enumerate(grid_q)}

        print(
            f"    choose_k: k_1se={ck.k}, k_best={ck.k_best}, k_use={k_use}, "
            f"Lambda_rms_ppm={np.round(lam_rms_s, 1).tolist()}, "
            f"Lambda_coeff_std_ppm={np.round(np.sqrt(lam_s)*1e6, 1).tolist()}"
        )
        bases[(sec, cam, ccd)] = dict(
            basis=basis_s,
            cadenceno=grid_q,
            time=t_q,
            Lambda=lam_s,
            n_cad_grid=n_cad_grid,
            lambda_ppm_rms=lam_rms_s,
            cad_to_idx=cad_to_idx,
            ck=ck,
            k_use=k_use,
            quiet_tics=[tics[i] for i in surv_idx],
            n_input=len(candidates),
        )
        summary[f"S{sec}_C{cam}D{ccd}"] = dict(
            sector=sec,
            camera=cam,
            ccd=ccd,
            selection=cap_note,
            n_input=len(candidates),
            n_quiet=len(surv_idx),
            n_cad_grid=n_cad_grid,
            skips=dict(skip_counts),
            screen_flags=dict(reason_counts),
            screen_iters=int(sr.n_iter),
            k_max=int(k_max),
            k_1se=int(ck.k),
            k_best=int(ck.k_best),
            k_use=int(k_use),
            ks=ck.ks.astype(int).tolist(),
            rel_mse=[round(float(x), 5) for x in ck.rel_mse],
            se=[round(float(x), 5) for x in ck.se],
            lambda_rel=[float(x) for x in lam_s],
            lambda_ppm_std=[round(float(np.sqrt(x) * 1e6), 2) for x in lam_s],
            lambda_ppm_rms=[round(float(x), 2) for x in lam_rms_s],
        )

    return bases, summary


def evaluate_k2_target(lc: dict, k2_binfo: dict, freqs_k2: np.ndarray) -> dict:
    """Run `sippy.periodogram` + `sippy.systematics_curve` on one K2 target using the pooled Module 15 / C4 basis."""
    ch = (lc["module"], lc["output"])
    kb = k2_binfo["kb"]
    lam = k2_binfo["Lambda"]
    cad_to_idx = k2_binfo["cad_to_idx"]

    cad = lc["cadenceno"]
    t = lc["time"]
    f = lc["flux"]
    fe = lc["flux_err"]
    q = lc["quality"]

    # Match target cadences onto basis grid
    idx_arr = np.array([cad_to_idx.get(int(c), -1) for c in cad], dtype=np.int64)
    matched = idx_arr >= 0
    t = t[matched]
    f = f[matched]
    fe = fe[matched]
    q = q[matched]
    A_t = kb.vectors[idx_arr[matched]]

    good = (q == 0) & np.isfinite(t) & np.isfinite(f) & np.isfinite(fe) & (fe > 0) & (f > 0)
    med_f = float(np.median(f[good]))
    y_rel = f / med_f - 1.0
    sigma_phot = fe / med_f
    sigma_ptp = _robust_ptp_sigma(y_rel, good)
    med_phot = float(np.median(sigma_phot[good]))
    is_halo = (lc["source"] == "HLSP_HALO_v1")
    # Fix inflated HLSP_HALO_v1 flux_err (166x-726x ptp) while still flooring underestimated photon errors
    if is_halo or (med_phot > 3.0 * sigma_ptp and sigma_ptp > 0.0):
        scale_sig = sigma_ptp / max(med_phot, 1e-12)
    else:
        scale_sig = max(1.0, sigma_ptp / max(med_phot, 1e-12))
    sigma_rel = sigma_phot * scale_sig

    ok = good & valid_cadences(t, y_rel, sigma_rel, A_t)
    t_v = t[ok]
    y_v = y_rel[ok]
    sig_v = sigma_rel[ok]
    A_v = A_t[ok]
    lam_use = lam
    basis_src = f"{k2_binfo['tag']}_M{ch[0]}O{ch[1]}"

    # Saturated HLSP_HALO Sisters carry a -20,000 to -25,500 ppm Day 0-25 bleed-column focus ramp
    # absent from unsaturated K2SC quiet stars: jointly marginalize a flat-prior smooth basis in sippy.
    if is_halo:
        dt = t_v - t_v[0]
        u = 2.0 * dt / max(float(dt[-1]), 1.0) - 1.0
        B_raw = np.column_stack([
            np.exp(-dt / 2.0), np.exp(-dt / 6.0), np.exp(-dt / 18.0),
            u, u ** 2, u ** 3,
        ])
        B_raw = B_raw - B_raw.mean(axis=0, keepdims=True)
        Q_b, _ = np.linalg.qr(B_raw)
        A_v = np.hstack([A_v, Q_b])
        lam_use = np.r_[lam, np.full(Q_b.shape[1], np.inf)]
        basis_src = f"{k2_binfo['tag']}+HALOBleed"

    t_ref = float(np.median(t_v))
    t_c = t_v - t_ref

    pg = sippy.periodogram(t_c, y_v, sig_v, freqs_k2, basis=A_v, Lambda=lam_use, fit_mean=True, chunk=128)
    sys_rel = sippy.systematics_curve(t_c, y_v, sig_v, basis=A_v, Lambda=lam_use, fit_mean=True, include_mean=False)
    crowd_c = float(np.clip(lc["crowdsap"], 0.30, 1.0))
    amp_ppm = (pg.amplitude / crowd_c) * 1e6
    y_clean_ppm = ((y_v - sys_rel - float(np.median(y_v - sys_rel))) / crowd_c) * 1e6
    y_raw_ppm = ((y_v - float(np.median(y_v))) / crowd_c) * 1e6
    # sippy uses a0*cos + a1*sin = A*cos(w*t - phase); synthesizer uses cos(w*t + phi)
    phi_audio = -pg.phase

    return dict(
        mission="K2",
        basis_source=basis_src,
        lc_source=lc["source"],
        t_clean=t_v,
        t_ref=t_ref,
        y_clean_ppm=y_clean_ppm,
        y_raw_ppm=y_raw_ppm,
        sys_rel=sys_rel,
        sig_rel=sig_v,
        A_basis=A_v,
        Lambda=lam_use,
        fit_mean=True,
        sigma_scale=scale_sig,
        sigma_ptp_ppm=sigma_ptp * 1e6,
        sigma_phot_med_ppm=med_phot * 1e6,
        crowdsap=crowd_c,
        n_cad=int(t_v.size),
        freqs=pg.freq,
        amp_ppm=amp_ppm,
        z=pg.z,
        leverage=pg.leverage,
        phase_audio=phi_audio,
    )


def evaluate_tess_target(
    tic_id: int, manifest: pd.DataFrame, tess_bases: dict[tuple[int, int, int], dict], chunk: int = 128
) -> dict:
    """Run block-diagonal multi-sector `sippy.periodogram` on one TESS target across S42–S44."""
    rows_m = manifest[
        (manifest["tic_id"] == tic_id)
        & (manifest["mission_group"] == "TESS")
        & (manifest["author"] == "SPOC")
        & (manifest["sequence_number"].isin([42, 43, 44]))
    ].sort_values("sequence_number")

    sec_blocks = []
    crowds = []
    used_secs = []
    for _, sr in rows_m.iterrows():
        sec = int(sr["sequence_number"])
        with fits.open(str(sr["local_path"]), memmap=False) as hdul:
            h0 = hdul[0].header
            h1 = hdul[1].header
            cam, ccd = int(h0.get("CAMERA", -1)), int(h0.get("CCD", -1))
            key = (sec, cam, ccd)
            if key not in tess_bases:
                continue
            crowd = float(h1.get("CROWDSAP", 1.0) or 1.0)
            d = hdul[1].data
            cad = np.asarray(d["CADENCENO"], dtype=np.float64)
            t = np.asarray(d["TIME"], dtype=np.float64)
            f = np.asarray(d["SAP_FLUX"], dtype=np.float64)
            fe = np.asarray(d["SAP_FLUX_ERR"], dtype=np.float64)
            q = np.asarray(d["QUALITY"], dtype=np.int64)

        binfo = tess_bases[key]
        cad_u, (t_u, f_u, fe_u, q_u) = _dedup_sort_by_cad(cad, t, f, fe, q)
        idx_arr = np.array([binfo["cad_to_idx"].get(int(c), -1) for c in cad_u], dtype=np.int64)
        matched = idx_arr >= 0
        t_u, f_u, fe_u, q_u = t_u[matched], f_u[matched], fe_u[matched], q_u[matched]
        A_s = binfo["basis"].vectors[idx_arr[matched]]

        good = (q_u == 0) & np.isfinite(t_u) & np.isfinite(f_u) & np.isfinite(fe_u) & (fe_u > 0) & (f_u > 0)
        if good.sum() < 200:
            continue
        med_f = float(np.median(f_u[good]))
        y_rel = f_u / med_f - 1.0
        sig_phot = fe_u / med_f
        sig_ptp = _robust_ptp_sigma(y_rel, good)
        med_phot = float(np.median(sig_phot[good]))
        scale_sig = max(1.0, sig_ptp / max(med_phot, 1e-12))
        sig_rel = sig_phot * scale_sig

        ok = good & valid_cadences(t_u, y_rel, sig_rel, A_s)
        if ok.sum() < 200:
            continue
        sec_blocks.append(dict(
            sec=sec, cam=cam, ccd=ccd,
            t=t_u[ok], y=y_rel[ok], sig=sig_rel[ok], A=A_s[ok],
            lam=binfo["Lambda"], scale_sig=scale_sig, sig_ptp=sig_ptp, med_phot=med_phot,
        ))
        crowds.append(crowd)
        used_secs.append(sec)

    if not sec_blocks:
        raise RuntimeError(f"No valid TESS SPOC S42–44 sectors matched sippy bases for TIC {tic_id}.")

    t_all = np.concatenate([b["t"] for b in sec_blocks])
    y_all = np.concatenate([b["y"] for b in sec_blocks])
    sig_all = np.concatenate([b["sig"] for b in sec_blocks])
    n_tot = t_all.size
    n_sec = len(sec_blocks)
    n_cbv = sum(b["A"].shape[1] for b in sec_blocks)

    # First n_sec columns: per-sector DC offset indicators with flat prior Lambda_off = 1.0
    A_all = np.zeros((n_tot, n_sec + n_cbv), dtype=np.float64)
    lam_all = np.empty(n_sec + n_cbv, dtype=np.float64)
    lam_all[:n_sec] = 1.0
    r0, c0 = 0, n_sec
    for s_i, b in enumerate(sec_blocks):
        nr, nc = b["A"].shape
        A_all[r0 : r0 + nr, s_i] = 1.0
        A_all[r0 : r0 + nr, c0 : c0 + nc] = b["A"]
        lam_all[c0 : c0 + nc] = b["lam"]
        r0 += nr
        c0 += nc

    t_span = max(float(t_all[-1] - t_all[0]), 1.0)
    df_tess = 1.0 / (5.0 * min(t_span, 78.0))
    freqs_tess = np.arange(SHARED_F_MIN_CPD, SHARED_F_MAX_65, df_tess)
    t_ref = float(np.median(t_all))
    t_c = t_all - t_ref

    pg = sippy.periodogram(t_c, y_all, sig_all, freqs_tess, basis=A_all, Lambda=lam_all, fit_mean=False, chunk=chunk)
    sys_rel = sippy.systematics_curve(t_c, y_all, sig_all, basis=A_all, Lambda=lam_all, fit_mean=False, include_mean=True)
    crowd_c = float(np.clip(np.median(crowds), 0.30, 1.0))
    amp_ppm = (pg.amplitude / crowd_c) * 1e6
    y_clean_ppm = ((y_all - sys_rel - float(np.median(y_all - sys_rel))) / crowd_c) * 1e6
    y_raw_ppm = ((y_all - float(np.median(y_all))) / crowd_c) * 1e6
    phi_audio = -pg.phase

    sec_tag = "_".join(str(s) for s in used_secs)
    return dict(
        mission="TESS",
        basis_source=f"TESS_SPOC_S{sec_tag}",
        lc_source=f"SPOC_SAP_S{sec_tag}",
        sectors=used_secs,
        t_clean=t_all,
        t_ref=t_ref,
        y_clean_ppm=y_clean_ppm,
        y_raw_ppm=y_raw_ppm,
        sys_rel=sys_rel,
        sig_rel=sig_all,
        A_basis=A_all,
        Lambda=lam_all,
        fit_mean=False,
        sigma_scale=float(np.median([b["scale_sig"] for b in sec_blocks])),
        sigma_ptp_ppm=float(np.median([b["sig_ptp"] for b in sec_blocks]) * 1e6),
        sigma_phot_med_ppm=float(np.median([b["med_phot"] for b in sec_blocks]) * 1e6),
        crowdsap=crowd_c,
        n_cad=int(n_tot),
        freqs=pg.freq,
        amp_ppm=amp_ppm,
        z=pg.z,
        leverage=pg.leverage,
        phase_audio=phi_audio,
    )


def _sample_at_freq(freqs: np.ndarray, vals: np.ndarray, f0: float, half_w: float = 0.0) -> float:
    if half_w <= 0.0:
        return float(vals[int(np.argmin(np.abs(freqs - f0)))])
    m = np.abs(freqs - f0) <= half_w
    return float(np.max(vals[m])) if np.any(m) else float(vals[int(np.argmin(np.abs(freqs - f0)))])


def _dom_mode_excluding_k2_sys(res: dict, var_class: str, is_merope: bool) -> tuple[float, float, float]:
    freqs = res["freqs"]
    amp = res["amp_ppm"].copy()
    eta = res["leverage"]
    amp[freqs < 0.20] = 0.0
    amp[eta < 0.50] = 0.0
    if res["mission"] == "K2":
        amp[(freqs >= 0.485) & (freqs <= 0.518)] = 0.0
        if not is_merope:
            for kh in (1, 2, 3, 4, 5):
                amp[np.abs(freqs - kh * 4.076) <= 0.048] = 0.0
    if var_class == "SPB / r-mode star":
        amp[freqs < 0.60] = 0.0
    elif var_class == "γ Doradus star" and res["mission"] == "TESS":
        amp[freqs < 0.40] = 0.0
    elif var_class == "δ Scuti star":
        amp[freqs < 4.5] = 0.0
    pi = int(np.argmax(amp))
    return float(freqs[pi]), float(amp[pi]), float(eta[pi])


def make_diagnostic_plots(
    k2_binfo: dict,
    k2_summary: dict,
    tess_summary: dict,
    k2_results: dict[str, dict],
    tess_results: dict[str, dict],
    chosen_results: dict[str, dict],
    star_meta: dict[str, dict],
) -> None:
    """Create `sippy_cbv_bases_and_validation.png` and `sippy_tess_and_k2_benchmarks.png`."""
    cal_npz = np.load(CAL_79_NPZ)

    # --- Figure 1: K2SC Module 15 CBV basis + choose_k + per-cadence prior RMS + 6 SPB Sisters ---
    fig = plt.figure(figsize=(17.6, 13.8), facecolor="#f8fafc")
    gs = fig.add_gridspec(3, 3, hspace=0.40, wspace=0.26, left=0.055, right=0.975, top=0.915, bottom=0.055)

    kb = k2_binfo["kb"]
    k2_tag = k2_binfo["tag"]
    info = k2_summary[k2_tag]

    # Panel (0, 0): Top 4 K2SC quiet-star CBVs labelled with per-cadence RMS
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_facecolor("#ffffff")
    t_b = kb.time - float(np.nanmin(kb.time))
    cols = ["#1d4ed8", "#dc2626", "#0d9488", "#d97706"]
    for k_i in range(min(4, kb.vectors.shape[1])):
        v_s = kb.vectors[:, k_i]
        v_off = (v_s - np.nanmedian(v_s)) / max(float(np.nanstd(v_s)), 1e-12) * 0.22 + (1.5 - k_i) * 0.72
        ax0.plot(t_b, v_off, lw=0.80, color=cols[k_i], label=f"CBV {k_i+1} (RMS={info['lambda_ppm_rms'][k_i]:.0f} ppm)")
    ax0.set_xlabel("Time [d from C4 start]", fontsize=8.5)
    ax0.set_ylabel("Normalized CBV + offset", fontsize=8.5)
    ax0.set_title(
        f"(a) {k2_tag} CBVs · {info['n_quiet']}/{info['n_input']} quiet (ls_snr=6)",
        fontsize=9.2, fontweight="bold", loc="left",
    )
    ax0.legend(loc="upper right", fontsize=7.0, framealpha=0.92)
    ax0.grid(True, ls=":", alpha=0.35)

    # Panel (0, 1): choose_k CV curve (rel_mse +/- SE vs K)
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_facecolor("#ffffff")
    ks_arr = np.asarray(info["ks"], dtype=int)
    mse_arr = np.asarray(info["rel_mse"], dtype=float)
    se_arr = np.asarray(info["se"], dtype=float)
    ax1.errorbar(ks_arr, mse_arr, yerr=se_arr, fmt="o-", color="#1d4ed8", lw=1.6, ms=5, capsize=3, label="Held-out rel. MSE ± SE")
    ax1.axvline(info["k_best"], color="#64748b", ls=":", lw=1.2, label=f"k_best = {info['k_best']}")
    ax1.axvline(info["k_1se"], color="#0d9488", ls="--", lw=1.3, label=f"k_1se = {info['k_1se']}")
    ax1.axvline(info["k_use"], color="#dc2626", ls="-.", lw=1.2, alpha=0.85, label=f"k_use = {info['k_use']}")
    ax1.set_xlabel("Number of CBV modes K", fontsize=8.5)
    ax1.set_ylabel("Held-out MSE / MSE(K=0)", fontsize=8.5)
    ax1.set_title(f"(b) {k2_tag} Cross-Validation Rank (choose_k)", fontsize=9.2, fontweight="bold", loc="left")
    ax1.legend(loc="upper right", fontsize=7.2, framealpha=0.92)
    ax1.grid(True, ls=":", alpha=0.35)

    # Panel (0, 2): Per-cadence prior RMS sqrt(Lambda_k / N_cad) [ppm] for K2 + TESS S42–S44
    ax2p = fig.add_subplot(gs[0, 2])
    ax2p.set_facecolor("#ffffff")
    ax2p.semilogy(np.arange(1, len(info["lambda_ppm_rms"]) + 1), info["lambda_ppm_rms"], "o-", color="#1d4ed8", lw=1.8, ms=6, label=f"{k2_tag} (N={info['n_quiet']})")
    t_cols = {"S42": "#dc2626", "S43": "#0d9488", "S44": "#d97706"}
    for tk, tinfo in sorted(tess_summary.items()):
        short = tk.split("_")[0]
        ax2p.semilogy(
            np.arange(1, len(tinfo["lambda_ppm_rms"]) + 1),
            tinfo["lambda_ppm_rms"], "s--", color=t_cols.get(short, "#64748b"), lw=1.3, ms=5,
            label=f"TESS {short} (N={tinfo['n_quiet']})",
        )
    ax2p.set_xlabel("CBV mode index k", fontsize=8.5)
    ax2p.set_ylabel(r"Per-cadence prior RMS $\sqrt{\Lambda_k / N_{\mathrm{cad}}}$ [ppm]", fontsize=8.2)
    ax2p.set_title("(c) Quiet-Star Prior RMS Scales (K2 & TESS)", fontsize=9.2, fontweight="bold", loc="left")
    ax2p.legend(loc="upper right", fontsize=7.0, framealpha=0.92)
    ax2p.grid(True, which="both", ls=":", alpha=0.35)

    for idx_s, (sname, ep, vmag, spt, *_w) in enumerate(SIX_PULSATING_SISTERS):
        r_ax = 1 + (idx_s // 3)
        c_ax = idx_s % 3
        ax = fig.add_subplot(gs[r_ax, c_ax])
        ax.set_facecolor("#ffffff")
        res = k2_results[sname]
        fg = res["freqs"]
        amp = res["amp_ppm"]
        eta = res["leverage"]

        # Old lightkurve.CBVCorrector + LombScargle comparison from CAL_79_NPZ
        tc_old = np.asarray(cal_npz[f"t_{ep}"], dtype=np.float64)
        yc_old = np.asarray(cal_npz[f"ycor_{ep}"], dtype=np.float64)
        p_old = LombScargle(tc_old - np.mean(tc_old), yc_old).power(fg, normalization="psd", method="fast")
        amp_old = 2.0 * np.sqrt(np.maximum(p_old, 0.0) / len(tc_old))

        m_plot = (fg >= 0.05) & (fg <= 8.0)
        ax.semilogx(fg[m_plot], amp_old[m_plot], color="#94a3b8", lw=0.85, alpha=0.85, label="Old LK CBV+LS")
        ax.semilogx(fg[m_plot], amp[m_plot], color="#1d4ed8", lw=1.05, alpha=0.95, label="sippy marginalised")
        w17 = WHITE2017_FREQS_CPD[sname]
        for j_w, fw in enumerate(w17[:4]):
            ax.axvline(fw, color="#dc2626", ls="--" if j_w == 0 else ":", lw=0.9 if j_w == 0 else 0.7, alpha=0.8)
        ax.axvline(0.502, color="#d97706", ls="-.", lw=0.8, alpha=0.65, label="0.502/d dump")

        ax2 = ax.twinx()
        ax2.plot(fg[m_plot], eta[m_plot], color="#0d9488", lw=0.75, alpha=0.65, label="leverage η(f)")
        ax2.set_ylim(0.0, 1.08)
        if c_ax == 2:
            ax2.set_ylabel("Leverage η(f)", fontsize=8.0, color="#0d9488")
        ax2.tick_params(axis="y", colors="#0d9488", labelsize=7.5)

        ymax = max(float(np.max(amp[m_plot & (fg >= 0.2)])) * 1.35, 80.0)
        ax.set_ylim(0.0, ymax)
        ax.set_xlim(0.05, 8.0)
        ax.set_xticks([0.1, 0.5, 1.0, 2.0, 5.0])
        ax.set_xticklabels(["0.1", "0.5", "1", "2", "5"])
        ax.set_xlabel(r"Frequency $f$ [$/\,\mathrm{d}$]", fontsize=8.5)
        if c_ax == 0:
            ax.set_ylabel("Amplitude [ppm]", fontsize=8.5)
        e_dom = _sample_at_freq(fg, eta, w17[0])
        ax.set_title(
            f"{sname} ({spt}, {res['basis_source']}) · η(f₁)={e_dom:.2f}",
            fontsize=9.3, fontweight="bold", loc="left",
        )
        if idx_s == 0:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.6, framealpha=0.9)
        ax.grid(True, which="both", ls=":", alpha=0.30)

    fig.suptitle(
        f"sippy K2SC Quiet-Star CBV Basis ({k2_tag}, {info['n_quiet']} Quiet Stars, K={info['k_use']}) + HALO Bleed Basis & Six SPB Sisters",
        fontsize=12.2, fontweight="bold", y=0.968,
    )
    fig.savefig(FIG_CBV, dpi=170)
    plt.close(fig)
    shutil.copy2(FIG_CBV, ARTIFACT_DIR / FIG_CBV.name)

    # --- Figure 2: Fainter K2 SPB / γ Dor & TESS δ Scuti / γ Dor benchmarks ---
    bench_specs = [
        ("18 Tau", "K2", (0.05, 10.0)),
        ("HD 23923", "K2", (0.05, 12.0)),
        ("HD 24076", "K2", (0.05, 10.0)),
        ("Celaeno", "COMPARE", (0.05, 8.0)),
        ("HD 23409", "TESS", (0.05, 65.0)),
        ("HD 23872", "TESS", (0.05, 65.0)),
        ("V624 Tau", "TESS", (0.05, 65.0)),
        ("V1210 Tau", "TESS", (0.05, 12.0)),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(18.4, 9.2), facecolor="#f8fafc")
    fig.subplots_adjust(left=0.048, right=0.972, top=0.895, bottom=0.085, hspace=0.38, wspace=0.30)

    for ax, (nm, mode, (flo, fhi)) in zip(axes.flat, bench_specs):
        ax.set_facecolor("#ffffff")
        if mode == "COMPARE":
            rk = k2_results[nm]
            rt = tess_results[nm]
            mk = (rk["freqs"] >= flo) & (rk["freqs"] <= fhi)
            mt = (rt["freqs"] >= flo) & (rt["freqs"] <= fhi)
            ax.semilogx(rk["freqs"][mk], rk["amp_ppm"][mk], color="#d97706", lw=0.9, alpha=0.85, label="K2 sippy")
            ax.semilogx(rt["freqs"][mt], rt["amp_ppm"][mt], color="#1d4ed8", lw=0.95, alpha=0.92, label="TESS sippy")
            ax.axvline(0.502, color="#dc2626", ls="-.", lw=0.75, alpha=0.7)
            ymax = max(float(np.max(rt["amp_ppm"][mt & (rt["freqs"] >= 0.2)])) * 1.35, 30.0)
            ax.set_ylim(0.0, ymax)
            ax.set_title(f"{nm} — K2 vs TESS sippy", fontsize=9.2, fontweight="bold", loc="left")
            ax.legend(loc="upper right", fontsize=6.8, framealpha=0.9)
        else:
            res = k2_results[nm] if mode == "K2" else tess_results[nm]
            fg = res["freqs"]
            amp = res["amp_ppm"]
            eta = res["leverage"]
            m = (fg >= flo) & (fg <= fhi)
            # Raw Lomb-Scargle comparison (same frequencies) when available
            if res.get("y_raw_ppm") is not None:
                t_r = res["t_clean"] - res["t_ref"]
                y_r = res["y_raw_ppm"]
                step_ls = max(1, int(m.sum() // 4000))
                fg_ls = fg[m][::step_ls]
                p_raw = LombScargle(t_r, y_r).power(fg_ls, normalization="psd", method="fast")
                a_raw = 2.0 * np.sqrt(np.maximum(p_raw, 0.0) / len(t_r))
                ax.semilogx(fg_ls, a_raw, color="#cbd5e1", lw=0.75, label="Raw LS")
            ax.semilogx(fg[m], amp[m], color="#1d4ed8", lw=0.95, label="sippy")
            if nm in BEDDING23_DOM_REF:
                ax.axvline(BEDDING23_DOM_REF[nm], color="#dc2626", ls="--", lw=0.85, label=f"B23 {BEDDING23_DOM_REF[nm]:.1f}/d")
            ax2 = ax.twinx()
            ax2.plot(fg[m], eta[m], color="#0d9488", lw=0.65, alpha=0.6)
            ax2.set_ylim(0.0, 1.08)
            ax2.tick_params(axis="y", colors="#0d9488", labelsize=7.0)
            ymax = max(float(np.max(amp[m & (fg >= 0.25)])) * 1.32, 30.0)
            ax.set_ylim(0.0, ymax)
            ax.set_title(f"{nm} ({res['basis_source']})", fontsize=9.1, fontweight="bold", loc="left")
            ax.legend(loc="upper left" if nm in ("HD 23409", "HD 23872", "V624 Tau") else "upper right", fontsize=6.4, framealpha=0.9)

        ax.set_xlim(flo, fhi)
        ax.set_xlabel(r"Frequency $f$ [$/\,\mathrm{d}$]", fontsize=8.2)
        ax.set_ylabel("Amplitude [ppm]", fontsize=8.2)
        ax.grid(True, which="both", ls=":", alpha=0.30)

    fig.suptitle(
        "sippy Benchmarks: K2 SPB / γ Dor, Celaeno K2 vs TESS Comparison, and Multi-Sector TESS δ Scuti / γ Dor",
        fontsize=12.2, fontweight="bold", y=0.96,
    )
    fig.savefig(FIG_BENCH, dpi=170)
    plt.close(fig)
    shutil.copy2(FIG_BENCH, ARTIFACT_DIR / FIG_BENCH.name)
    cal_npz.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-only", action="store_true", help="Benchmark 1 multi-sector TESS star and exit.")
    parser.add_argument("--reuse-tess", action="store_true", help="Reuse already-saved TESS sippy arrays and summaries from disk.")
    args = parser.parse_args()

    t0_all = time.perf_counter()
    print(f"[sippy] version={sippy.__file__}, jax_enable_x64={bool(sippy.jax.config.jax_enable_x64)}")
    touch = json.loads(TOUCH_JSON.read_text())
    targets = touch["stars"]
    assert len(targets) == 35, f"Expected 35 stars, got {len(targets)}"

    excluded_epics = set(KNOWN_EB_EPICS) | {int(s["epic_id"]) for s in targets if s["epic_id"] is not None}
    excluded_tics = set(KNOWN_EB_TICS) | {int(s["tic_id"]) for s in targets}

    manifest = pd.read_csv(MANIFEST_CSV)
    k2_manifest = manifest[manifest["mission_group"] == "K2"].copy()
    halo_by_epic = {int(r["epic_id"]): str(r["local_path"]) for _, r in k2_manifest[k2_manifest["author"] == "HALO"].iterrows()}
    k2sc_by_epic = {int(r["epic_id"]): str(r["local_path"]) for _, r in k2_manifest[k2_manifest["author"] == "K2SC"].drop_duplicates("epic_id").iterrows()}

    if args.benchmark_only:
        t_b0 = time.perf_counter()
        tess_bases, tess_summary = build_tess_bases(manifest, excluded_tics)
        print(f"[TESS Bases] Done in {time.perf_counter()-t_b0:.1f}s, peak RSS={rss_mb():.1f} MiB.")
        t_bm = time.perf_counter()
        res_bm = evaluate_tess_target(385589694, manifest, tess_bases, chunk=128)  # HD 23409 (S42-44)
        dt_bm = time.perf_counter() - t_bm
        p_idx = int(np.argmax(res_bm["amp_ppm"] * (res_bm["freqs"] > 4.5)))
        print(
            f"[BENCHMARK] HD 23409 ({res_bm['basis_source']}): n_cad={res_bm['n_cad']}, "
            f"n_freq={res_bm['freqs'].size}, time={dt_bm:.2f}s, peak_RSS={rss_mb():.1f} MiB, "
            f"top_p_mode={res_bm['freqs'][p_idx]:.4f}/d ({res_bm['amp_ppm'][p_idx]:.1f} ppm, eta={res_bm['leverage'][p_idx]:.3f})"
        )
        return

    t_k0 = time.perf_counter()
    k2_binfo, k2_summary = build_k2_bases(k2_manifest, excluded_epics)
    print(f"[K2 Basis] Done in {time.perf_counter()-t_k0:.1f}s, peak RSS={rss_mb():.1f} MiB.")

    tess_target_names = [
        s["name"] for s in targets
        if (s["tic_id"] in K2_ABSENT_TICS) or ("Scuti" in s["var_class"]) or (s["name"] in COMPARISON_STARS)
    ]
    prev_summary = json.loads(OUT_JSON.read_text()) if (args.reuse_tess and OUT_JSON.exists()) else None
    if args.reuse_tess and OUT_NPZ.exists() and prev_summary is not None:
        print("[TESS] Reusing cached TESS S42–S44 bases & 22 periodograms from disk (--reuse-tess).")
        tess_summary = prev_summary["tess_bases"]
        prev_npz = np.load(OUT_NPZ)
        tess_results: dict[str, dict] = {}
        star_by_name = {s["name"]: s for s in targets}
        for nm in tess_target_names:
            s = star_by_name[nm]
            tic = int(s["tic_id"])
            p = f"t{tic}"
            sm = prev_summary["stars"][nm]
            tess_results[nm] = dict(
                mission="TESS",
                basis_source=sm["basis_source"],
                lc_source=sm["lc_source"],
                t_clean=np.asarray(prev_npz[f"{p}_t_clean"], dtype=np.float64),
                t_ref=float(prev_npz[f"{p}_t_ref"]),
                y_clean_ppm=np.asarray(prev_npz[f"{p}_y_clean_ppm"], dtype=np.float64),
                y_raw_ppm=None,
                sigma_scale=float(sm["sigma_scale"]),
                sigma_ptp_ppm=float(sm["sigma_ptp_ppm"]),
                sigma_phot_med_ppm=float(sm["sigma_phot_med_ppm"]),
                crowdsap=float(sm["crowdsap"]),
                n_cad=int(sm["n_cad"]),
                freqs=np.asarray(prev_npz[f"{p}_freqs"], dtype=np.float64),
                amp_ppm=np.asarray(prev_npz[f"{p}_amp_ppm"], dtype=np.float64),
                z=np.asarray(prev_npz[f"{p}_z"], dtype=np.float64),
                leverage=np.asarray(prev_npz[f"{p}_leverage"], dtype=np.float64),
                phase_audio=np.asarray(prev_npz[f"{p}_phase_audio"], dtype=np.float64),
            )
        prev_npz.close()
    else:
        t_b0 = time.perf_counter()
        tess_bases, tess_summary = build_tess_bases(manifest, excluded_tics)
        print(f"[TESS Bases] Done in {time.perf_counter()-t_b0:.1f}s, peak RSS={rss_mb():.1f} MiB.")

    # 2. Evaluate all 31 K2-observed targets
    freqs_k2 = np.arange(SHARED_F_MIN_CPD, 24.42, 1.0 / (8.0 * 70.82))
    print(f"\n[K2 Periodograms] Evaluating 31 K2-observed targets on {freqs_k2.size} frequencies...")
    k2_results: dict[str, dict] = {}
    star_meta: dict[str, dict] = {}
    for s in targets:
        nm = s["name"]
        star_meta[nm] = s
        ep = s["epic_id"]
        if ep is None:
            continue
        ep_i = int(ep)
        t_s = time.perf_counter()
        lc = _load_k2_target_lc(ep_i, halo_by_epic.get(ep_i), k2sc_by_epic.get(ep_i))
        res = evaluate_k2_target(lc, k2_binfo, freqs_k2)
        k2_results[nm] = res
        f_dom, a_dom, e_dom = _dom_mode_excluding_k2_sys(res, s["var_class"], is_merope=(nm == "Merope"))
        a_dump = _sample_at_freq(res["freqs"], res["amp_ppm"], 0.502, half_w=0.015)
        a_low = _sample_at_freq(res["freqs"], res["amp_ppm"], 0.10, half_w=0.05)
        print(
            f"  K2 {nm:10s} ({res['basis_source']}, {res['lc_source']:12s}): "
            f"n={res['n_cad']:4d}, σ_scale={res['sigma_scale']:.3f}, dom={f_dom:6.3f}/d ({a_dom:6.1f} ppm, η={e_dom:.3f}), "
            f"A(0.502)={a_dump:6.1f}, A(<0.15)={a_low:6.1f}  [{time.perf_counter()-t_s:.2f}s]"
        )

    # 3. Evaluate all 22 TESS targets (unless reused from disk)
    if not (args.reuse_tess and prev_summary is not None):
        print(f"\n[TESS Periodograms] Evaluating {len(tess_target_names)} TESS targets...")
        tess_results = {}
        for nm in tess_target_names:
            s = star_meta[nm]
            t_s = time.perf_counter()
            res = evaluate_tess_target(int(s["tic_id"]), manifest, tess_bases, chunk=128)
            tess_results[nm] = res
            f_dom, a_dom, e_dom = _dom_mode_excluding_k2_sys(res, s["var_class"], is_merope=False)
            print(
                f"  TESS {nm:10s} ({res['basis_source']}): "
                f"n={res['n_cad']:5d}, nf={res['freqs'].size:5d}, σ_scale={res['sigma_scale']:.2f}, "
                f"dom={f_dom:6.3f}/d ({a_dom:6.1f} ppm, η={e_dom:.3f})  [{time.perf_counter()-t_s:.2f}s]"
            )

    # 4. Choose final mission per target (compare K2 vs TESS on Celaeno, Sterope I, HD 23387)
    chosen_results: dict[str, dict] = {}
    comparison_decisions: dict[str, dict] = {}
    for s in targets:
        nm = s["name"]
        vc = s["var_class"]
        if nm in COMPARISON_STARS:
            rk, rt = k2_results[nm], tess_results[nm]
            fk, ak, ek = _dom_mode_excluding_k2_sys(rk, vc, False)
            ft, at, et = _dom_mode_excluding_k2_sys(rt, vc, False)
            a_dump_k = _sample_at_freq(rk["freqs"], rk["amp_ppm"], 0.502, half_w=0.015)
            a_dump_t = _sample_at_freq(rt["freqs"], rt["amp_ppm"], 0.502, half_w=0.015)
            # Prefer TESS unless K2 suppresses 0.502/d below half the true mode and has higher peak SNR
            snr_k = ak / max(float(np.median(rk["amp_ppm"][rk["freqs"] > 5.0])), 1.0)
            snr_t = at / max(float(np.median(rt["amp_ppm"][rt["freqs"] > 5.0])), 1.0)
            k2_clean = a_dump_k < 0.5 * ak
            pick = "K2" if (k2_clean and snr_k > 1.2 * snr_t) else "TESS"
            chosen_results[nm] = rk if pick == "K2" else rt
            comparison_decisions[nm] = dict(
                picked=pick,
                k2_dom_cpd=round(fk, 4), k2_amp_ppm=round(ak, 2), k2_eta=round(ek, 3), k2_dump_0502=round(a_dump_k, 2), k2_snr=round(snr_k, 1),
                tess_dom_cpd=round(ft, 4), tess_amp_ppm=round(at, 2), tess_eta=round(et, 3), tess_dump_0502=round(a_dump_t, 2), tess_snr=round(snr_t, 1),
            )
            print(f"  [COMPARE] {nm:10s}: pick={pick} | K2 f={fk:.3f} A={ak:.1f} dump={a_dump_k:.1f} SNR={snr_k:.1f} | TESS f={ft:.3f} A={at:.1f} dump={a_dump_t:.1f} SNR={snr_t:.1f}")
        elif nm in tess_results:
            chosen_results[nm] = tess_results[nm]
        else:
            chosen_results[nm] = k2_results[nm]

    # 5. Literature Validation (White+2017 & Bedding+2023)
    print("\n[VALIDATION 1] White, Pope et al. (2017) — 6 Pulsating SPB Sisters + Silent Maia:")
    w17_report = {}
    for sname in [x[0] for x in SIX_PULSATING_SISTERS] + ["Maia"]:
        res = k2_results[sname]
        fg, amp, eta = res["freqs"], res["amp_ppm"], res["leverage"]
        modes_chk = []
        for fw in WHITE2017_FREQS_CPD[sname][: (1 if sname == "Maia" else 4)]:
            m_loc = np.abs(fg - fw) <= 0.015
            ip = int(np.flatnonzero(m_loc)[np.argmax(amp[m_loc])])
            modes_chk.append(dict(
                f_pub=round(float(fw), 4),
                f_sippy=round(float(fg[ip]), 4),
                df=round(float(fg[ip] - fw), 4),
                amp_ppm=round(float(amp[ip]), 2),
                z=round(float(res["z"][ip]), 1),
                eta=round(float(eta[ip]), 3),
            ))
        w17_report[sname] = modes_chk
        a_low = _sample_at_freq(fg, amp, 0.10, half_w=0.05)
        dom_a = modes_chk[0]["amp_ppm"]
        bleed_flag = " [BLEED>2x!]" if (sname != "Maia" and a_low > 2.0 * dom_a) else ""
        print(f"  {sname:8s}: f1_pub={modes_chk[0]['f_pub']:.4f} -> sippy {modes_chk[0]['f_sippy']:.4f} (Δf={modes_chk[0]['df']:+.4f}, A={dom_a:.1f} ppm, η={modes_chk[0]['eta']:.3f}), A(<0.15)={a_low:.1f}{bleed_flag}")

    print("\n[VALIDATION 2] Bedding et al. (2023) — 18 δ Scuti Stars (TESS S42–44 sippy):")
    b23_report = {}
    for nm, f_ref in BEDDING23_DOM_REF.items():
        res = tess_results[nm]
        fg, amp, eta = res["freqs"], res["amp_ppm"], res["leverage"]
        m_loc = np.abs(fg - f_ref) <= 0.10
        ip = int(np.flatnonzero(m_loc)[np.argmax(amp[m_loc])])
        rec = dict(
            f_pub=f_ref,
            f_sippy=round(float(fg[ip]), 4),
            df=round(float(fg[ip] - f_ref), 4),
            amp_ppm=round(float(amp[ip]), 2),
            z=round(float(res["z"][ip]), 1),
            eta=round(float(eta[ip]), 3),
        )
        b23_report[nm] = rec
        print(f"  {nm:10s}: f_B23={f_ref:5.2f} -> sippy {rec['f_sippy']:6.3f} (Δf={rec['df']:+.4f}, A={rec['amp_ppm']:6.1f} ppm, η={rec['eta']:.3f}, z={rec['z']:.0f})")

    # 6. Empirical null calibration on representative K2 and TESS stars (coarse grid, n_sim=20)
    print("\n[NULL CALIBRATION] Running sippy.calibrate_null (n_sim=20, coarse band)...")
    null_cal_report = {}
    rep_list = [("Alcyone", "K2"), ("18 Tau", "K2"), ("HD 24076", "K2"), ("HD 23409", "TESS"), ("HD 23872", "TESS"), ("V1210 Tau", "TESS")]
    for nm, ms in rep_list:
        if ms == "TESS" and args.reuse_tess and prev_summary is not None and nm in prev_summary.get("null_calibration", {}):
            null_cal_report[nm] = prev_summary["null_calibration"][nm]
            nc_r = null_cal_report[nm]
            print(f"  {nm:10s} ({ms}, cached): z_1%(trial)={nc_r['z_fap_001_per_trial']:.2f}, z_5%(max)={nc_r['z_fap_005_max_freq']:.2f}, median noise amp={nc_r['noise_floor_med_ppm']:.2f} ppm")
            continue
        res = k2_results[nm] if ms == "K2" else tess_results[nm]
        f_sub = np.geomspace(SHARED_F_MIN_CPD, 24.0 if ms == "K2" else 64.0, 400)
        nc = sippy.calibrate_null(
            res["t_clean"] - res["t_ref"],
            res["sig_rel"],
            f_sub,
            basis=res["A_basis"],
            Lambda=res["Lambda"],
            fit_mean=res["fit_mean"],
            n_sim=20,
            seed=42,
            chunk=64,
        )
        fap1_pt = nc.fap_level(fap=0.01)
        fap1_fw = nc.fap_level(fap=0.05, max_over_freq=True)
        noise_med_ppm = float(np.sqrt(np.median(nc.noise_amp2())) / res["crowdsap"] * 1e6)
        null_cal_report[nm] = dict(
            mission=ms,
            n_sim=20,
            n_freq_coarse=int(f_sub.size),
            z_fap_001_per_trial=round(fap1_pt, 2),
            z_fap_005_max_freq=round(fap1_fw, 2),
            noise_floor_med_ppm=round(noise_med_ppm, 2),
        )
        print(f"  {nm:10s} ({ms}): z_1%(trial)={fap1_pt:.2f}, z_5%(max)={fap1_fw:.2f}, median noise amp={noise_med_ppm:.2f} ppm")

    # 7. Save full NPZ archive + JSON summary
    npz_dict: dict[str, np.ndarray] = {}
    per_star_summary: dict[str, dict] = {}
    for s in targets:
        nm = s["name"]
        tic = int(s["tic_id"])
        res = chosen_results[nm]
        prefix = f"t{tic}"
        npz_dict[f"{prefix}_t_clean"] = res["t_clean"]
        npz_dict[f"{prefix}_t_ref"] = np.array(res["t_ref"], dtype=np.float64)
        npz_dict[f"{prefix}_y_clean_ppm"] = res["y_clean_ppm"]
        npz_dict[f"{prefix}_freqs"] = res["freqs"]
        npz_dict[f"{prefix}_amp_ppm"] = res["amp_ppm"]
        npz_dict[f"{prefix}_z"] = res["z"]
        npz_dict[f"{prefix}_leverage"] = res["leverage"]
        npz_dict[f"{prefix}_phase_audio"] = res["phase_audio"]
        # Save K2 archival copy when a star also has K2 data (for Sisters / comparison)
        if nm in k2_results:
            rk = k2_results[nm]
            npz_dict[f"{prefix}_k2_freqs"] = rk["freqs"]
            npz_dict[f"{prefix}_k2_amp_ppm"] = rk["amp_ppm"]
            npz_dict[f"{prefix}_k2_leverage"] = rk["leverage"]
            npz_dict[f"{prefix}_k2_phase_audio"] = rk["phase_audio"]
            npz_dict[f"{prefix}_k2_t_clean"] = rk["t_clean"]
            npz_dict[f"{prefix}_k2_t_ref"] = np.array(rk["t_ref"], dtype=np.float64)
            npz_dict[f"{prefix}_k2_y_clean_ppm"] = rk["y_clean_ppm"]

        f_dom, a_dom, e_dom = _dom_mode_excluding_k2_sys(res, s["var_class"], is_merope=(nm == "Merope"))
        per_star_summary[nm] = dict(
            tic_id=tic,
            epic_id=s["epic_id"],
            var_class=s["var_class"],
            mission=res["mission"],
            basis_source=res["basis_source"],
            lc_source=res["lc_source"],
            n_cad=res["n_cad"],
            n_freq=int(res["freqs"].size),
            crowdsap=round(res["crowdsap"], 4),
            sigma_scale=round(res["sigma_scale"], 3),
            sigma_ptp_ppm=round(res["sigma_ptp_ppm"], 2),
            sigma_phot_med_ppm=round(res["sigma_phot_med_ppm"], 2),
            dom_freq_cpd=round(f_dom, 4),
            dom_amp_ppm=round(a_dom, 2),
            dom_leverage=round(e_dom, 3),
        )

    np.savez_compressed(OUT_NPZ, **npz_dict)
    summary_payload = dict(
        sippy_version=str(sippy.__file__),
        k2_bases=k2_summary,
        tess_bases=tess_summary,
        comparison_decisions=comparison_decisions,
        white2017_validation=w17_report,
        bedding2023_validation=b23_report,
        null_calibration=null_cal_report,
        stars=per_star_summary,
        runtime_s=round(time.perf_counter() - t0_all, 1),
        peak_rss_mib=round(rss_mb(), 1),
    )
    OUT_JSON.write_text(json.dumps(summary_payload, indent=2))
    print(f"\n[SAVED] {OUT_NPZ.name} ({OUT_NPZ.stat().st_size/1e6:.2f} MB) & {OUT_JSON.name}")

    # 8. Diagnostic figures
    make_diagnostic_plots(k2_binfo, k2_summary, tess_summary, k2_results, tess_results, chosen_results, star_meta)
    print(f"[PLOTS] Saved {FIG_CBV.name} & {FIG_BENCH.name} (and copied to artifact dir).")
    print(f"[DONE] Total runtime {time.perf_counter()-t0_all:.1f}s, peak RSS={rss_mb():.1f} MiB.")


if __name__ == "__main__":
    main()
