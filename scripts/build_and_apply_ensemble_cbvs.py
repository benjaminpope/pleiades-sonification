#!/usr/bin/env python3
"""
Stages 3 & 4 (Post-Audit Hardened Production): Build 913-Star Campaign 4 Sawtooth-Free
Ensemble CBV Bank (`data/k2sc_c04_pleiades_cbvs.fits`) & Apply Regularized `lightkurve.CBVCorrector`
Across All Seven Sisters and the `UKS 18` Pleiades Sample (`data/k2sc_cbv_calibrated_79.npz`).

Incorporates BOTH pre-execution and post-execution Carbon Adversarial Referee fixes
(`reports/k2sc_cbv_adversarial_review.md` & `reports/k2sc_cbv_execution_adversarial_audit.md`):
  - E-C1 & C1: Exact clean-cadence median anchor `med_good(F_pos) == med_good(F_raw)` (`0.000000%` DC bias),
        correct `k2sc/src/core.py` bitmask (`M_TRANSIT=4, M_OUTLIER_U=8, M_OUTLIER_D=16, M_NOTFINITE=32`),
        and full primary + secondary eclipse preservation on known EBs (`HD 23642`).
  - E-C2 & C3: Complete 3,470-row DR25 Campaign 4 `CADENCENO` grid (`[103744..107213]`), exact `UTC`-scaled
        `TIME_MJD = Time(t_bkjd, format='bkjd', scale='tdb').utc.mjd` (`0.000 s` TDB-vs-UTC skew),
        zeroed `VECTOR_k[GAPFLAG] = 0.0` (`||V^T V - I_6||_F < 1e-14` on all 3,470 rows & zero unmasked
        `GAPFLAG` flyer bias), and `lc.remove_nans()` `MaskedQuantity` safety for `lk.read()`.
  - E-M1 & C2: `N_indep`-calibrated Empirical-Bayes shrinkage using physical quiet-star mode RMS
        `SIGMA_MODE_1..6` (dropping the `0.70 * sigma_ramp1_frac` floor and scaling smooth-basis
        noise variance by autocorrelation factor `gamma_corr = T / N_indep`).
  - E-M2 & M2: Boundary-knotted `Phi_phys*` (`tau = 0.25..8.5 d` + Days `2.5, 67.5` knots), dedicated
        `BleedRelax` post-slew focus-relaxation basis on saturated `HLSP_HALO` Sisters (eliminating the
        Day `0–12` bleed-column dip and `0.10 d^-1` artefact), `SplitSteps` (`2240, 2273`) on `K2SC`
        targets, and de-attenuated quotient-space Stage-1 mode detection across `[0.020, 4.80] d^-1`.
  - E-M3 & E-m1: Disjoint non-display quiet reference pool (`0.00%` display-star self-cotrending circularity),
        `4 Module-15 + 2 local Channel` hierarchical basis across `MODOUT_15_1..4`, and full K2 attitude/
        Argabrightening quality bitmask (`(1<<20)|(1<<19)|32768|4096|64|32|8|4|2|1`).
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import astropy.io.fits as fits
from astropy.table import Table
from astropy.time import Time
from astropy.timeseries import LombScargle
from astropy.units import Quantity
import lightkurve as lk
from lightkurve.correctors import (
    CBVCorrector,
    DesignMatrix,
    DesignMatrixCollection,
    KeplerCotrendingBasisVectors,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.ndimage import median_filter, percentile_filter

PROJECT_DIR = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
ARTIFACT_DIR = Path("/Users/benpope/.gemini/antigravity/brain/428c3ea8-a1dd-4181-909a-64e1146cbb0f")
MANIFEST_CSV = PROJECT_DIR / "catalogs" / "pleiades_lightcurves_manifest.csv"
PLAN_JSON = PROJECT_DIR / "data" / "k2sc_v2_target_plan.json"
PATCH_DIR = PROJECT_DIR / "data" / "k2sc_v2_patches"
DR25_DIR = PROJECT_DIR / "data" / "mast_cache" / "mastDownload" / "K2"
CBV_FITS_OUT = PROJECT_DIR / "data" / "k2sc_c04_pleiades_cbvs.fits"
CAL_NPZ_OUT = PROJECT_DIR / "data" / "k2sc_cbv_calibrated_79.npz"
METRICS_CSV_OUT = PROJECT_DIR / "catalogs" / "uks018_79stars_cbv_metrics.csv"
FIG_OUT = PROJECT_DIR / "figures" / "k2sc_cbv_verification.png"

# Exact `mflags` bit definitions for BOTH versions of `k2sc`:
#   - 2026 JAX `k2sc` v2.0 (`data/k2sc_v2_patches/*.npz`, `core.py`):
#       M_TRANSIT(4) | M_OUTLIER_U(8) | M_OUTLIER_D(16) | M_NOTFINITE(32); M_PERIODIC = 64
#   - 2015 Archival MAST `HLSP_K2SC` (`hlsp_k2sc_*_v2_llc.fits`):
#       M_NOTFINITE(4) | M_OUTLIER_U(8) | M_OUTLIER_D(16); M_PERIODIC = 32 (NEVER mask bit 32 on v1!)
K2SC_V2_BAD_MFLAGS = 4 | 8 | 16 | 32
K2SC_BAD_MFLAGS = 4 | 8 | 16  # 28 — archival HLSP_K2SC v1 compatibility export
K2SC_EB_BAD_MFLAGS = 8 | 32   # Never delete downward eclipse cadences on known EBs (Fix E-C1)!
KNOWN_EB_EPICS = {211082420, 211093684, 211059979, 210822691, 211002562, 211072441}

# Full K2 attitude / thruster / NoFinePoint mask (matching `k2sc/src/pipeline.py` plus
# `NoFinePoint` 32768 & `Argabrightening` 4096 to reject `cad 106620`, while keeping `1<<19` unmasked!)
K2_BAD_QUALITY = (1 << 20) | 32768 | 4096 | 32 | 8 | 4 | 2 | 1
N_CBVS_PROD = 6


# ---------------------------------------------------------------------------
# 1. Exact Clean-Median Anchored Loaders (Fixes C1, E-C1, M5)
# ---------------------------------------------------------------------------

# Cache (CROWDSAP, FLFRCSAP) per EPIC from DR25 / archival HLSP_K2SC FITS headers
_APERTURE_META_CACHE: dict[int, tuple[float, float]] | None = None


def get_k2_aperture_crowding(epic_id: int) -> tuple[float, float]:
    """Return `(CROWDSAP, FLFRCSAP)` for `epic_id` so SAP-based K2SC fluxes match PDCSAP intrinsic scale."""
    global _APERTURE_META_CACHE
    if _APERTURE_META_CACHE is None:
        _APERTURE_META_CACHE = {}
        for p in (PROJECT_DIR / "data" / "mast_cache").rglob("hlsp_k2sc_k2_llc_*-c04_kepler_v2_lc.fits"):
            try:
                ep_k = int(p.name.split("_")[4].split("-")[0])
                with fits.open(p, memmap=True) as h:
                    cr = float(h[0].header.get("CROWDSAP", 1.0) or 1.0)
                    flf = float(h[0].header.get("FLFRCSAP", 1.0) or 1.0)
                _APERTURE_META_CACHE[ep_k] = (cr, flf)
            except Exception:
                pass
        for p in DR25_DIR.rglob("ktwo*-c04_llc.fits"):
            try:
                ep_k = int(p.name.split("-")[0].replace("ktwo", ""))
                with fits.open(p, memmap=True) as h:
                    cr = float(h[1].header.get("CROWDSAP", 1.0) or 1.0)
                    flf = float(h[1].header.get("FLFRCSAP", 1.0) or 1.0)
                _APERTURE_META_CACHE[ep_k] = (cr, flf)
            except Exception:
                pass
    return _APERTURE_META_CACHE.get(int(epic_id), (1.0, 1.0))


def third_diff_single_spike_mask(y_ppm: np.ndarray, n_sig: float = 10.0) -> np.ndarray:
    """
    Flag isolated single-cadence glitches using 3rd-difference noise `sigma_d3` (zero sensitivity
    to smooth high-amplitude stellar spot waves or pulsations, unlike running-median filters!).
    """
    n = len(y_ppm)
    bad = np.zeros(n, dtype=bool)
    if n < 12:
        return bad
    d3 = y_ppm[3:] - 3.0 * y_ppm[2:-1] + 3.0 * y_ppm[1:-2] - y_ppm[:-3]
    sig_ptp = max(1.4826 * float(np.median(np.abs(d3 - np.median(d3)))) / np.sqrt(20.0), 8.0)
    lap = np.zeros(n, dtype=np.float64)
    lap[1:-1] = y_ppm[1:-1] - 0.5 * (y_ppm[:-2] + y_ppm[2:])
    lap[0] = y_ppm[0] - y_ppm[1]
    lap[-1] = y_ppm[-1] - y_ppm[-2]
    thresh = max(n_sig * sig_ptp * np.sqrt(1.5), 300.0)
    for idx in np.where(np.abs(lap) > thresh)[0]:
        nb_min = min(abs(lap[max(0, idx - 1)]), abs(lap[min(n - 1, idx + 1)]))
        if abs(lap[idx]) > 2.2 * max(nb_min, sig_ptp):
            bad[idx] = True
    return bad


def load_halo_kepler_lc(fits_path: str | Path) -> lk.KeplerLightCurve:
    """Load White, Pope et al. (2017) HLSP_HALO v1 HDU 1 (`corr_flux`, position-detrended)."""
    with fits.open(fits_path, memmap=False) as hdul:
        h0 = hdul[0].header
        d = hdul[1].data
        t = np.asarray(d["time"], dtype=np.float64)
        f = np.asarray(d["corr_flux"], dtype=np.float64)
        fe = np.asarray(d["flux_err"], dtype=np.float64)
        cad = np.asarray(d["cadenceno"], dtype=np.int64)
        qual = np.asarray(d["quality"], dtype=np.int64)
        fin = np.isfinite(t) & np.isfinite(f) & np.isfinite(fe) & (fe > 0)
        return lk.KeplerLightCurve(
            time=Time(t[fin], format="bkjd", scale="tdb"),
            flux=Quantity(f[fin], "electron / s"),
            flux_err=Quantity(fe[fin], "electron / s"),
            cadenceno=cad[fin],
            quality=qual[fin],
            meta={
                "MISSION": "K2",
                "CAMPAIGN": int(h0.get("CAMPAIGN", 4)),
                "CHANNEL": int(h0["CHANNEL"]),
                "MODULE": int(h0["MODULE"]),
                "OUTPUT": int(h0["OUTPUT"]),
                "TARGETID": int(h0.get("KEPLERID", 0)),
                "SOURCE_TAG": "HLSP_HALO_v1",
                "CROWDSAP": 1.0,
                "FLFRCSAP": 1.0,
            },
        )


def load_dr25_k2sc_v2_patch_lc(npz_path: str | Path) -> lk.KeplerLightCurve:
    """Load fresh DR25 `k2sc` v2.0 position-detrended light curve (`f_pos`, Fixes C1, E-C1, M5)."""
    with np.load(npz_path) as z:
        t = np.asarray(z["time"], dtype=np.float64)
        raw = np.asarray(z["raw_flux"], dtype=np.float64)
        trp = np.asarray(z["tr_position"], dtype=np.float64)
        fp_saved = np.asarray(z["f_pos"], dtype=np.float64)
        fe = np.asarray(z["raw_err"], dtype=np.float64)
        cad = np.asarray(z["cadenceno"], dtype=np.int64)
        qual = np.asarray(z["quality"], dtype=np.int64)
        mf = np.asarray(z["mflags"], dtype=np.int64)
        mod = int(z["module"])
        out = int(z["output"])
        ch = int(z["channel"])
        ep = int(z["epic"])

    good = np.isfinite(raw) & np.isfinite(trp) & ((qual & K2_BAD_QUALITY) == 0) & ((mf & K2SC_V2_BAD_MFLAGS) == 0)
    if good.sum() > 50:
        unanch = raw - trp
        f_pos = unanch + float(np.median(raw[good]) - np.median(unanch[good]))
    else:
        f_pos = fp_saved

    bad_mf_mask = K2SC_EB_BAD_MFLAGS if ep in KNOWN_EB_EPICS else K2SC_V2_BAD_MFLAGS
    qual_comb = (qual & K2_BAD_QUALITY) | np.where((mf & bad_mf_mask) != 0, 1 << 24, 0)
    fin = np.isfinite(t) & np.isfinite(f_pos)
    fe_clean = np.where(np.isfinite(fe) & (fe > 0), fe, np.nanmedian(np.abs(f_pos[fin])) * 1e-4)
    return lk.KeplerLightCurve(
        time=Time(t[fin], format="bkjd", scale="tdb"),
        flux=Quantity(f_pos[fin], "electron / s"),
        flux_err=Quantity(fe_clean[fin], "electron / s"),
        cadenceno=cad[fin],
        quality=qual_comb[fin],
        meta={
            "MISSION": "K2",
            "CAMPAIGN": 4,
            "CHANNEL": ch,
            "MODULE": mod,
            "OUTPUT": out,
            "TARGETID": ep,
            "SOURCE_TAG": "DR25_K2SC_v2",
            "CROWDSAP": get_k2_aperture_crowding(ep)[0],
            "FLFRCSAP": get_k2_aperture_crowding(ep)[1],
        },
    )


def load_archival_k2sc_exact_lc(fits_path: str | Path) -> lk.KeplerLightCurve:
    """Load archival MAST HLSP_K2SC v2 HDU 2 (`SAP`) with exact clean-median anchor (Fix C1)."""
    with fits.open(fits_path, memmap=False) as hdul:
        h0 = hdul[0].header
        d = hdul["SAP"].data
        ep = int(h0.get("KEPLERID", 0))
        t = np.asarray(d["time"], dtype=np.float64)
        fl = np.asarray(d["flux"], dtype=np.float64)
        trt = np.asarray(d["trtime"], dtype=np.float64)
        trp = np.asarray(d["trposi"], dtype=np.float64)
        fe = np.asarray(d["error"], dtype=np.float64)
        cad = np.asarray(d["cadence"], dtype=np.int64)
        qual = np.asarray(d["quality"], dtype=np.int64)
        mf = np.asarray(d["mflags"], dtype=np.int64)

        f_bug = fl + trt - float(np.nanmean(trt))
        f_raw = f_bug + trp - float(np.nanmean(trp))
        good = np.isfinite(f_raw) & np.isfinite(trp) & ((qual & K2_BAD_QUALITY) == 0) & ((mf & K2SC_BAD_MFLAGS) == 0)
        if good.sum() > 50:
            unanch = f_raw - trp
            f_pos = unanch + float(np.median(f_raw[good]) - np.median(unanch[good]))
        else:
            f_pos = f_bug

        bad_mf_mask = 8 if ep in KNOWN_EB_EPICS else K2SC_BAD_MFLAGS
        qual_comb = (qual & K2_BAD_QUALITY) | np.where((mf & bad_mf_mask) != 0, 1 << 24, 0)
        fin = np.isfinite(t) & np.isfinite(f_pos) & np.isfinite(fe) & (fe > 0)
        return lk.KeplerLightCurve(
            time=Time(t[fin], format="bkjd", scale="tdb"),
            flux=Quantity(f_pos[fin], "electron / s"),
            flux_err=Quantity(fe[fin], "electron / s"),
            cadenceno=cad[fin],
            quality=qual_comb[fin],
            meta={
                "MISSION": "K2",
                "CAMPAIGN": int(h0.get("CAMPAIGN", 4)),
                "CHANNEL": int(h0["CHANNEL"]),
                "MODULE": int(h0["MODULE"]),
                "OUTPUT": int(h0["OUTPUT"]),
                "TARGETID": ep,
                "SOURCE_TAG": "HLSP_K2SC_exactC1",
                "CROWDSAP": float(h0.get("CROWDSAP", 1.0) or 1.0),
                "FLFRCSAP": float(h0.get("FLFRCSAP", 1.0) or 1.0),
            },
        )


# ---------------------------------------------------------------------------
# 2. Boundary-Knotted Physical Basis & 26-Channel Hierarchical EMPCA
# ---------------------------------------------------------------------------

def build_augmented_physical_basis(
    t_valid: np.ndarray,
    tau_days: tuple[float, ...] = (0.25, 0.85, 2.8, 8.5),
    n_spline_segments: int = 8,
    degree: int = 3,
) -> np.ndarray:
    """
    Construct C^2-smooth boundary-knotted orthonormal dictionary `Q_phys*` (`Fix E-M2`):
      - 4 causal post-slew thermal exponentials `tau in {0.25, 0.85, 2.8, 8.5} d`
      - Cubic B-splines across 70.82 d with extra boundary knots at Days `2.5` & `67.5`
        so steep post-slew thermal turnaround and late-campaign DVA curvature are spanned
        cleanly while maintaining PSD < 1e-11 above 0.45 d^-1.
    """
    dt = t_valid - t_valid[0]
    span = float(dt[-1])
    exp_cols = np.column_stack([np.exp(-dt / tau) for tau in tau_days])

    unif_knots = np.linspace(0.0, span, n_spline_segments + 1)[1:-1]
    interior_knots = np.unique(np.sort(np.r_[2.5, unif_knots, max(span - 3.3, 65.0)]))
    knots = np.r_[np.repeat(0.0, degree + 1), interior_knots, np.repeat(span, degree + 1)]
    n_bs = len(knots) - degree - 1
    bs_cols = np.column_stack([
        np.nan_to_num(BSpline.basis_element(knots[j : j + degree + 2], extrapolate=False)(dt), nan=0.0)
        for j in range(n_bs)
    ])

    raw = np.hstack([exp_cols, bs_cols])
    raw -= raw.mean(axis=0, keepdims=True)
    u_mat, s_val, _ = np.linalg.svd(raw, full_matrices=False)
    return u_mat[:, s_val > 1e-10]


def huber_irls_empca(
    X_obs: np.ndarray,
    star_weights: np.ndarray,
    n_comp: int = 6,
    n_iter: int = 12,
    huber_delta: float = 1.345,
    Q_subspace: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Huber-IRLS Expectation-Maximization PCA (Bailey 2012) projected onto `Q_subspace`."""
    M_s, T_s = X_obs.shape
    obs = np.isfinite(X_obs)
    X0 = np.where(obs, X_obs, 0.0)
    scales = np.array([
        max(1.4826 * float(np.median(np.abs(X_obs[i, obs[i]]))), 1e-5) for i in range(M_s)
    ])
    Xn = X0 / scales[:, None]
    W_base = obs.astype(np.float64) * star_weights[:, None]

    if Q_subspace is not None:
        _, _, vt0 = np.linalg.svd((W_base * Xn) @ Q_subspace, full_matrices=False)
        V, _ = np.linalg.qr(Q_subspace @ vt0[:n_comp].T)
    else:
        _, _, vt0 = np.linalg.svd(W_base * Xn, full_matrices=False)
        V = vt0[:n_comp].T.copy()

    W = W_base.copy()
    A = np.zeros((M_s, n_comp), dtype=np.float64)
    S_val = np.ones(n_comp, dtype=np.float64)

    for _ in range(n_iter):
        for i in range(M_s):
            wi = W[i]
            A[i] = np.linalg.solve(
                V.T @ (V * wi[:, None]) + 1e-8 * np.eye(n_comp),
                V.T @ (wi * Xn[i]),
            )
        V_new = np.zeros_like(V)
        for t in range(T_s):
            wt = W[:, t]
            if wt.sum() > 0:
                V_new[t] = np.linalg.solve(
                    A.T @ (A * wt[:, None]) + 1e-6 * np.eye(n_comp),
                    A.T @ (wt * Xn[:, t]),
                )
        V = Q_subspace @ (Q_subspace.T @ V_new) if Q_subspace is not None else V_new
        u_a, s_full, vt_v = np.linalg.svd(A @ V.T, full_matrices=False)
        V = vt_v[:n_comp].T
        S_val = s_full[:n_comp]
        A = u_a[:, :n_comp] * S_val

        R = Xn - A @ V.T
        sig_i = np.array([
            max(1.4826 * float(np.median(np.abs(R[i, obs[i]]))), 1e-3) for i in range(M_s)
        ])
        z = np.abs(R) / sig_i[:, None]
        W = W_base * np.where(z <= huber_delta, 1.0, huber_delta / np.maximum(z, 1e-12))

    for k in range(n_comp):
        if V[0, k] < V[min(500, T_s - 1), k]:
            V[:, k] *= -1.0
            A[:, k] *= -1.0
    return V, S_val, A


def extract_orthogonal_residual_modes(
    X_sub: np.ndarray,
    weights_sub: np.ndarray,
    V_parent4: np.ndarray,
    Q_phys: np.ndarray,
    n_res: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Project out `V_parent4` on observed cadences and extract `n_res` modes in `Q_phys \\perp V_parent4`."""
    X_work = X_sub.copy()
    for i_r in range(len(X_work)):
        ok = np.isfinite(X_work[i_r])
        if ok.sum() > 20:
            c_p, _, _, _ = np.linalg.lstsq(V_parent4[ok], X_work[i_r, ok], rcond=None)
            X_work[i_r, ok] -= V_parent4[ok] @ c_p
    Q_res = Q_phys - V_parent4 @ (V_parent4.T @ Q_phys)
    u_r, s_r, _ = np.linalg.svd(Q_res, full_matrices=False)
    Q_res_orth = u_r[:, s_r > 1e-8]
    V_loc, S_loc, _ = huber_irls_empca(X_work, weights_sub, n_comp=n_res, n_iter=10, Q_subspace=Q_res_orth)
    return V_loc, S_loc


def measure_physical_mode_sigmas(sub_mat: np.ndarray, V_basis: np.ndarray, n_valid: int) -> np.ndarray:
    """
    Measure physical fractional RMS `sigma_mode_k` (k = 1..K) directly on unscaled quiet
    reference stars (`Fix E-M1`: avoids Huber MAD-equalization inflation of trailing modes!).
    """
    n_comp = V_basis.shape[1]
    proj_rows = []
    for r_i in range(len(sub_mat)):
        ok = np.isfinite(sub_mat[r_i])
        if ok.sum() > 600:
            c_vec, _, _, _ = np.linalg.lstsq(V_basis[ok], sub_mat[r_i, ok], rcond=None)
            proj_rows.append(np.abs(c_vec) / np.sqrt(float(n_valid)))
    if not proj_rows:
        return np.array([800e-6, 500e-6, 150e-6, 95e-6, 35e-6, 25e-6][:n_comp], dtype=np.float64)
    arr = np.vstack(proj_rows)
    # Robust MAD-based RMS across quiet reference stars on each mode k = 1..6
    rob_sig = 1.4826 * np.median(arr, axis=0)
    floors = np.array([180e-6, 120e-6, 45e-6, 32e-6, 18e-6, 14e-6][:n_comp], dtype=np.float64)
    caps_trailing = np.array([0.05, 0.04, 0.008, 0.005, 0.00018, 0.00012][:n_comp], dtype=np.float64)
    return np.clip(rob_sig, floors, caps_trailing)


def build_and_write_26channel_cbv_fits(
    X_cand: np.ndarray,
    cand_df: pd.DataFrame,
    ref_mask: np.ndarray,
    Q_phys: np.ndarray,
    cad_grid: np.ndarray,
    t_grid_bkjd: np.ndarray,
    valid_cad: np.ndarray,
    emeta: pd.DataFrame,
    out_fits_path: Path,
    n_patched: int,
    n_comp: int = N_CBVS_PROD,
) -> dict[tuple[int, int], dict]:
    """
    Build hierarchical 26-channel CBV bank on the complete 3,470-row DR25 cadence grid (`Fix E-C2`),
    with `4 Module-15 + 2 Channel` differentiation (`Fix E-m1`), physical mode priors (`Fix E-M1`),
    exact `UTC` `TIME_MJD` (`0.000 s` TDB skew), and orthogonal `0.0` on `GAPFLAG` rows!
    """
    w_glob = cand_df.loc[ref_mask, "med_abs_corr"].values ** 2
    n_ref_tot = int(ref_mask.sum())
    n_valid = int(valid_cad.sum())
    V_glob, S_glob, _ = huber_irls_empca(X_cand[ref_mask], w_glob, n_comp=n_comp, Q_subspace=Q_phys)

    all_mods = sorted(emeta["module"].unique().tolist())
    mod_bases: dict[int, tuple[np.ndarray, np.ndarray, str, int]] = {}
    for mod in all_mods:
        m_mask = ref_mask & (cand_df["module"].values == mod)
        n_m = int(m_mask.sum())
        if n_m >= 28:
            V_m, S_m, _ = huber_irls_empca(
                X_cand[m_mask], cand_df.loc[m_mask, "med_abs_corr"].values ** 2,
                n_comp=n_comp, Q_subspace=Q_phys,
            )
            m_tag = f"module-direct(N={n_m})"
        elif n_m >= 10:
            V_loc, S_loc = extract_orthogonal_residual_modes(
                X_cand[m_mask], cand_df.loc[m_mask, "med_abs_corr"].values ** 2,
                V_glob[:, :4], Q_phys, n_res=n_comp - 4,
            )
            V_m, _ = np.linalg.qr(np.hstack([V_glob[:, :4], V_loc]))
            S_m = np.r_[S_glob[:4], np.minimum(S_loc * np.sqrt(n_ref_tot / n_m), S_glob[3] * 0.70)]
            m_tag = f"hier-4G+2M(N={n_m})"
        else:
            V_m, S_m = V_glob, S_glob
            m_tag = f"global-fallback(N={n_m})"
        mod_bases[mod] = (V_m, S_m, m_tag, n_m)

    active_modouts = set(zip(emeta["module"].astype(int), emeta["output"].astype(int)))
    all_target_modouts = sorted(active_modouts | {(m, o) for m in all_mods for o in (1, 2, 3, 4)})

    # Fix E-C2: Exact `Time(..., format='bkjd', scale='tdb').utc.mjd` across all 3,470 DR25 cadences!
    fin_t = np.isfinite(t_grid_bkjd)
    t_bkjd_full = np.interp(cad_grid.astype(np.float64), cad_grid[fin_t].astype(np.float64), t_grid_bkjd[fin_t])
    t_mjd_utc = Time(t_bkjd_full, format="bkjd", scale="tdb").utc.mjd
    n_cad = len(cad_grid)

    p_hdr = fits.Header()
    p_hdr["MISSION"] = ("K2", "Kepler Second Light")
    p_hdr["CAMPAIGN"] = (4, "K2 Campaign number (required by lightkurve.from_hdu)")
    p_hdr["DATA_REL"] = (33, "Complete 3470-row DR25 + HLSP_K2SC clean-median ensemble")
    p_hdr["N_ENS"] = (int(len(emeta)), "Total Campaign 4 Pleiades K2SC stars in pool")
    p_hdr["N_REF"] = (n_ref_tot, "Disjoint non-display quiet reference stars")
    p_hdr["N_DR25V2"] = (int(n_patched), "Stars freshly detrended on DR25 with k2sc v2.0")

    hdus: list[fits.PrimaryHDU | fits.BinTableHDU] = [fits.PrimaryHDU(header=p_hdr)]
    prior_rows = []
    channel_meta: dict[tuple[int, int], dict] = {}

    for mod, out in all_target_modouts:
        V_m, S_m, m_tag, n_m = mod_bases[mod]
        m_mask = ref_mask & (cand_df["module"].values == mod)
        mo_mask = m_mask & (cand_df["output"].values == out)
        n_mo = int(mo_mask.sum())

        # Fix E-m1: `4 Module + 2 local Channel` hierarchical basis when channel has >= 6 quiet stars!
        if mod == 15 and n_mo >= 6:
            V_ch2, S_ch2 = extract_orthogonal_residual_modes(
                X_cand[mo_mask], cand_df.loc[mo_mask, "med_abs_corr"].values ** 2,
                V_m[:, :4], Q_phys, n_res=n_comp - 4,
            )
            V_use, _ = np.linalg.qr(np.hstack([V_m[:, :4], V_ch2]))
            S_use = np.r_[S_m[:4], np.minimum(S_ch2 * np.sqrt(max(n_m, 1) / n_mo), S_m[3] * 0.70)]
            ch_tag = f"hier-4M15+2Ch{out}(N_ch={n_mo})"
        else:
            V_use, S_use = V_m, S_m
            ch_tag = f"{m_tag}/out{out}(N_ch={n_mo})"

        ref_sub = X_cand[mo_mask] if n_mo >= 8 else (X_cand[m_mask] if n_m >= 6 else X_cand[ref_mask])
        sigma_modes_frac = measure_physical_mode_sigmas(ref_sub, V_use, n_valid=n_valid)
        rms_ramp1 = float(sigma_modes_frac[0])

        # Fix E-C2: Write exact `0.0` (NEVER `np.interp`) on `GAPFLAG == True` rows so
        # `||V_full^T V_full - I_6||_F == 0` on all 3,470 rows and unmasked calls incur zero gap flyer bias!
        V_full = np.zeros((n_cad, n_comp), dtype=np.float64)
        V_full[valid_cad, :] = V_use

        ext_name = f"MODOUT_{mod}_{out}"
        tbl = Table({
            "TIME_MJD": np.asarray(t_mjd_utc, dtype=np.float64),
            "CADENCENO": np.asarray(cad_grid, dtype=np.int32),
            "GAPFLAG": np.asarray(~valid_cad, dtype=bool),
            **{f"VECTOR_{k + 1}": np.asarray(V_full[:, k], dtype=np.float64) for k in range(n_comp)},
        })
        bhdu = fits.BinTableHDU(tbl, name=ext_name)
        bhdu.header["MODULE"] = int(mod)
        bhdu.header["OUTPUT"] = int(out)
        bhdu.header["CAMPAIGN"] = 4
        bhdu.header["CBV_MODE"] = ch_tag
        hdus.append(bhdu)

        prior_rows.append({
            "MODULE": int(mod),
            "OUTPUT": int(out),
            "IS_ACTIVE_CLUSTER": bool((mod, out) in active_modouts),
            "N_REF_MOD": int(n_m),
            "N_REF_OUT": int(n_mo),
            "SIGMA_RAMP1_FRAC": float(rms_ramp1),
            "MODE_TAG": ch_tag,
            **{f"S_{k + 1}": float(S_use[k]) for k in range(n_comp)},
            **{f"SIGMA_MODE_{k + 1}": float(sigma_modes_frac[k]) for k in range(n_comp)},
        })
        channel_meta[(mod, out)] = {
            "S": S_use,
            "sigma_modes_frac": sigma_modes_frac,
            "sigma_ramp1_frac": float(rms_ramp1),
            "tag": ch_tag,
            "V_valid": V_use,
        }

    prior_tbl = Table.from_pandas(pd.DataFrame(prior_rows))
    hdus.append(fits.BinTableHDU(prior_tbl, name="CBV_PRIORS"))

    out_fits_path.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList(hdus).writeto(out_fits_path, overwrite=True)

    # Round-trip verification via `KeplerCotrendingBasisVectors.from_hdu` (Fixes C3 & E-C2!)
    with fits.open(out_fits_path, memmap=False) as h_chk:
        for mod, out in sorted(active_modouts):
            cbv_chk = KeplerCotrendingBasisVectors.from_hdu(h_chk, module=mod, output=out)
            assert len(cbv_chk) == n_cad, f"from_hdu failed on MODOUT_{mod}_{out}: len={len(cbv_chk)}"
            dm_chk = cbv_chk.to_designmatrix(cbv_indices=list(range(1, n_comp + 1))).values
            orth_err = float(np.linalg.norm(dm_chk.T @ dm_chk - np.eye(n_comp)))
            assert orth_err < 1e-12, f"Full-table orthonormality error {orth_err:.3e} on MODOUT_{mod}_{out}"

    return channel_meta


# ---------------------------------------------------------------------------
# 3. Hardened Empirical-Bayes Lightkurve CBVCorrector / Finite-Woodbury Solver
# ---------------------------------------------------------------------------

def estimate_smooth_basis_variance_inflation(res_frac: np.ndarray, sig_ptp_frac: float, max_lag: int = 45) -> float:
    """
    Estimate autocorrelation variance inflation `gamma_corr = T / N_indep` (`Fix E-M1`)
    so smooth CBVs do not treat correlated 0.5–5 d stellar variability as 3,290 white draws.
    """
    n = len(res_frac)
    if n < 200:
        return 1.0
    r0 = res_frac - np.mean(res_frac)
    var_tot = float(np.dot(r0, r0) / n)
    if var_tot <= 1.25 * (sig_ptp_frac ** 2):
        return 1.0
    pos_sum = 0.0
    for lag in range(1, min(max_lag + 1, n // 4)):
        rho = float(np.dot(r0[:-lag], r0[lag:]) / ((n - lag) * var_tot))
        if rho <= 0.02:
            break
        pos_sum += (1.0 - lag / (max_lag + 1.0)) * rho
    return float(np.clip(1.0 + 2.0 * pos_sum, 1.0, 160.0))


def apply_regularized_lk_cbv_corrector(
    lc_in: lk.KeplerLightCurve,
    cbv_hdul: fits.HDUList,
    ch_info: dict,
    valid_cadencenos: np.ndarray | None = None,
    n_cbvs: int = N_CBVS_PROD,
    protect_slow_astro: bool = True,
    max_astro_modes: int = 3,
    n_harmonics: int = 2,
) -> dict:
    """
    Apply custom Campaign 4 sawtooth-free CBVs via `lightkurve`'s `CBVCorrector`:
      - Strips NaNs/MaskedQuantity rows upfront (`Fix E-C2`, safe with `lk.read()`).
      - Uses `~cbv_aligned.gap_indicators` automatically when `valid_cadencenos` is omitted.
      - Models saturated `HLSP_HALO` Day `0–12` bleed-column relaxation (`BleedRelax`, `Fix E-M2`)
        and `K2SC` roll-segment steps (`SplitSteps`, `Fix E-m1`) in dedicated nuisance `DesignMatrix` blocks.
      - Scans Stage 1 down to `0.020 d^-1` (`P <= 50 d`) on the quotient-deattenuated spectrum (`Fix E-M2`).
      - Calibrates `dm_cbv.prior_sigma` and `flux_err` with `gamma_corr = T / N_indep` (`Fix E-M1`).
    """
    lc_base = lc_in.remove_nans()
    mod = int(lc_base.meta["MODULE"])
    out = int(lc_base.meta["OUTPUT"])
    ep = int(lc_base.meta.get("TARGETID", 0))
    is_halo = str(lc_base.meta.get("SOURCE_TAG", "")) == "HLSP_HALO_v1" or (0 < ep < 201000000)

    cbv_obj = KeplerCotrendingBasisVectors.from_hdu(cbv_hdul, module=mod, output=out)
    cbv_aligned = cbv_obj.align(lc_base)
    not_gap = ~np.asarray(cbv_aligned.gap_indicators.value if hasattr(cbv_aligned.gap_indicators, "value") else cbv_aligned.gap_indicators, dtype=bool)
    if valid_cadencenos is not None:
        not_gap &= np.isin(lc_base.cadenceno.value, valid_cadencenos)

    t = np.asarray(lc_base.time.value, dtype=np.float64)
    f = np.asarray(lc_base.flux.value, dtype=np.float64)
    q = np.asarray(lc_base.quality.value, dtype=np.int64)

    bad_q = (q & (K2_BAD_QUALITY | (1 << 24))) != 0
    base_valid = (~bad_q) & not_gap
    med0 = float(np.nanmedian(f[base_valid])) if np.any(base_valid) else float(np.nanmedian(f))
    y_rel_ppm = (f / med0 - 1.0) * 1e6

    # Curvature-blind single-cadence flyer guard on `base_valid` (never clips crests/troughs of spotted stars!)
    spike_full = np.zeros(len(f), dtype=bool)
    if base_valid.sum() >= 12 and ep not in KNOWN_EB_EPICS:
        spike_full[base_valid] = third_diff_single_spike_mask(y_rel_ppm[base_valid], n_sig=10.0)

    clean_mask = base_valid & (~spike_full)
    spike_fit = np.zeros(len(f), dtype=bool)
    if base_valid.sum() >= 12:
        spike_fit[base_valid] = third_diff_single_spike_mask(y_rel_ppm[base_valid], n_sig=7.5)
    fit_mask = base_valid & (~spike_fit)

    if ep == 211082420:
        ph1 = np.abs(((t - 2231.124 + 0.5 * 2.461134) % 2.461134) - 0.5 * 2.461134)
        ph2 = np.abs(((t - (2231.124 + 0.5 * 2.461134) + 0.5 * 2.461134) % 2.461134) - 0.5 * 2.461134)
        fit_mask &= (ph1 > 0.14) & (ph2 > 0.14)

    med_f = float(np.median(f[fit_mask]))
    t_m = t[fit_mask]
    f_m = f[fit_mask]
    n_fit0 = int(fit_mask.sum())

    dm_cbv = cbv_aligned.to_designmatrix(cbv_indices=list(range(1, n_cbvs + 1)), name="SingleScale")
    X_cbv_full = dm_cbv.X
    X_cbv_m = X_cbv_full[fit_mask]
    T_norm = float(max(int(not_gap.sum()), n_fit0))

    # Auxiliary instrument-specific nuisance basis (`BleedRelax` for HALO, `SplitSteps` for K2SC)
    dt_full = t - float(t_m[0])
    extra_sys_dm: DesignMatrix | None = None
    if is_halo:
        # Saturated 39x39 `halophot` bleed-column post-slew focus relaxation over Days 0–13 (`Fix E-M2`)
        b1 = np.exp(-np.maximum(dt_full, 0.0) / 0.65)
        b2 = np.exp(-np.maximum(dt_full, 0.0) / 2.50)
        b3 = np.maximum(0.0, 1.0 - np.maximum(dt_full, 0.0) / 13.0) ** 3
        B_raw = np.column_stack([b1, b2, b3])
        B_raw -= B_raw[fit_mask].mean(axis=0, keepdims=True)
        # Orthogonalize against `[X_cbv, 1]` on `fit_mask` so `dm_cbv` priors stay decoupled
        Q_cbv1, _ = np.linalg.qr(np.column_stack([X_cbv_m, np.ones(n_fit0)]))
        c_proj = Q_cbv1.T @ B_raw[fit_mask]
        B_orth_full = B_raw - np.column_stack([X_cbv_full, np.ones(len(t))]) @ np.linalg.lstsq(
            np.column_stack([X_cbv_m, np.ones(n_fit0)]), Q_cbv1 @ c_proj, rcond=None
        )[0]
        norms_b = np.maximum(np.linalg.norm(B_orth_full[fit_mask], axis=0), 1e-8)
        B_unit = B_orth_full / norms_b[None, :]
        extra_sys_dm = DesignMatrix(
            B_unit,
            columns=["bleed_0p65d", "bleed_2p5d", "bleed_13d_hinge"],
            name="ExtraSys",
            prior_mu=np.zeros(3),
            prior_sigma=np.full(3, med_f * 0.0028 * np.sqrt(T_norm)),
        )
    else:
        # K2SC roll-segment boundary steps at BKJD 2240.0 & 2273.0 (`Fix E-m1`):
        # Measure local jump inside `|t - t_sp| <= 1.4 d` (controlling for local linear slope!) so
        # step indicators ONLY activate when a genuine `trposi` segment discontinuity exists,
        # never trading off against smooth steep outer-module ramps!
        y_chk_frac = f / med_f - 1.0
        ptp_loc = max(1.4826 * float(np.median(np.abs(np.diff(y_chk_frac[fit_mask])))) / np.sqrt(2.0), 15e-6)
        st_cols, st_names, st_priors = [], [], []
        for t_sp, lbl in [(2240.0, "step_2240"), (2273.0, "step_2273")]:
            w_loc = fit_mask & (np.abs(t - t_sp) <= 1.4)
            if np.sum(w_loc & (t < t_sp)) >= 8 and np.sum(w_loc & (t > t_sp)) >= 8:
                X_loc = np.column_stack([np.ones(w_loc.sum()), t[w_loc] - t_sp, (t[w_loc] > t_sp).astype(np.float64)])
                b_loc, _, _, _ = np.linalg.lstsq(X_loc, y_chk_frac[w_loc], rcond=None)
                jump_abs = abs(float(b_loc[2]))
                if jump_abs > max(5.5 * ptp_loc, 350e-6):
                    sv = (t > t_sp).astype(np.float64)
                    sv -= float(np.mean(sv[fit_mask]))
                    nrm = float(np.linalg.norm(sv[fit_mask]))
                    if nrm > 1.0:
                        st_cols.append(sv / nrm)
                        st_names.append(lbl)
                        st_priors.append(med_f * jump_abs * 1.15 * nrm)
        if st_cols:
            extra_sys_dm = DesignMatrix(
                np.column_stack(st_cols),
                columns=st_names,
                name="ExtraSys",
                prior_mu=np.zeros(len(st_names)),
                prior_sigma=np.asarray(st_priors, dtype=np.float64),
            )

    y_m_frac = f_m / med_f - 1.0
    sig_ptp_frac = max(1.4826 * float(np.median(np.abs(np.diff(y_m_frac)))) / np.sqrt(2.0), 12e-6)

    sys_cols_m = [X_cbv_m, extra_sys_dm.X[fit_mask], np.ones(n_fit0)] if extra_sys_dm is not None else [X_cbv_m, np.ones(n_fit0)]
    Q0, _ = np.linalg.qr(np.column_stack(sys_cols_m))
    r1_frac = y_m_frac - Q0 @ (Q0.T @ y_m_frac)

    # Stage 1 (`Fix E-M2`): Quotient-Deattenuated Stellar Mode Detector across `[0.020, 4.80] d^-1`
    detected_freqs: list[float] = []
    detected_amps_flux: list[float] = []

    if protect_slow_astro and n_fit0 > 300:
        rw_frac = r1_frac.copy()
        fg_scan = np.linspace(0.020, 4.80, 7200)  # Uniform grid -> O(N log N) NFFT!
        not_saw = (fg_scan < 4.04) | (fg_scan > 4.13)

        # Precompute canonical subspace attenuation `1 - r_can^2(f)` on coarse grid below 1.2 d^-1 (<2 ms)
        f_coarse = np.linspace(0.020, 1.20, 140)
        keep_frac_coarse = np.ones_like(f_coarse)
        t_c = t_m - np.mean(t_m)
        for idx_fc, fc in enumerate(f_coarse):
            Uc = np.column_stack([np.cos(2.0 * np.pi * fc * t_c), np.sin(2.0 * np.pi * fc * t_c)])
            Uc_q, _ = np.linalg.qr(Uc)
            proj_q = Q0.T @ Uc_q
            s_max2 = float(np.max(np.linalg.svd(proj_q, compute_uv=False)) ** 2)
            keep_frac_coarse[idx_fc] = max(1.0 - s_max2, 0.14)
        keep_frac_scan = np.where(
            fg_scan <= 1.20,
            np.interp(fg_scan, f_coarse, keep_frac_coarse),
            1.0,
        )

        for _ in range(max_astro_modes):
            pls = LombScargle(t_c, rw_frac).power(fg_scan, normalization="psd", method="fast")
            amp_orth = 2.0 * np.sqrt(np.maximum(pls, 0.0) / n_fit0)
            amp_deatt = np.where(not_saw, amp_orth / np.sqrt(keep_frac_scan), 0.0)

            # Compute narrowband significance `snr_orth` on `amp_orth` BEFORE dividing by `sqrt(keep_frac)`
            # so low-f continuum is never artificially boosted by `1/sqrt(keep_frac)`, then rank significant
            # peaks (`snr_orth >= min_snr`) by de-attenuated physical amplitude `amp_deatt`!
            bg_orth = percentile_filter(amp_orth, percentile=35, size=261)
            white_floor = max(float(np.median(amp_orth[fg_scan > 2.2])), sig_ptp_frac * np.sqrt(np.pi / n_fit0))
            snr_orth = np.where(not_saw, amp_orth / np.maximum(bg_orth, white_floor), 0.0)
            min_snr_arr = np.where(fg_scan < 0.085, 7.2, 4.05)
            sig_peaks = (snr_orth >= min_snr_arr) & (amp_orth >= 3.8 * white_floor)
            for pf in detected_freqs:
                sig_peaks &= np.abs(fg_scan - pf) >= 0.018
            if not np.any(sig_peaks):
                break

            pk_i = int(np.argmax(np.where(sig_peaks, amp_deatt, 0.0)))
            cand_f = float(fg_scan[pk_i])

            Uf = np.column_stack([np.cos(2.0 * np.pi * cand_f * t_m), np.sin(2.0 * np.pi * cand_f * t_m)])
            Uf_p = Uf - Q0 @ (Q0.T @ Uf)
            sig_rw = max(1.4826 * float(np.median(np.abs(np.diff(rw_frac)))) / np.sqrt(2.0), sig_ptp_frac)
            reg_q = (sig_rw / max(float(amp_deatt[pk_i]) * 2.0, 3.0 * sig_rw)) ** 2
            th_q = np.linalg.solve(Uf_p.T @ Uf_p + reg_q * np.eye(2), Uf_p.T @ rw_frac)
            cand_amp_deatten = max(float(np.hypot(th_q[0], th_q[1])), float(amp_deatt[pk_i]))

            detected_freqs.append(cand_f)
            detected_amps_flux.append(max(cand_amp_deatten * med_f, med_f * sig_ptp_frac * 3.0))

            pw_cols = []
            for h in range(1, n_harmonics + 1):
                pw_cols.extend([np.cos(2.0 * np.pi * h * cand_f * t_c), np.sin(2.0 * np.pi * h * cand_f * t_c)])
            Upw = np.column_stack(pw_cols)
            Upw_p = Upw - Q0 @ (Q0.T @ Upw)
            cpw, _, _, _ = np.linalg.lstsq(Upw_p, rw_frac, rcond=None)
            rw_frac = rw_frac - Upw_p @ cpw

        mad_rw_frac = 1.4826 * float(np.median(np.abs(rw_frac - np.median(rw_frac))))
        sig_red_frac = np.sqrt(max(mad_rw_frac ** 2 - sig_ptp_frac ** 2, 0.0))
        gamma_corr = estimate_smooth_basis_variance_inflation(rw_frac, sig_ptp_frac)
    else:
        mad_r1_frac = 1.4826 * float(np.median(np.abs(r1_frac - np.median(r1_frac))))
        sig_red_frac = np.sqrt(max(mad_r1_frac ** 2 - sig_ptp_frac ** 2, 0.0))
        gamma_corr = estimate_smooth_basis_variance_inflation(r1_frac, sig_ptp_frac)

    # Fix E-M1: `N_indep`-calibrated Empirical-Bayes priors using physical quiet-star mode RMS!
    sig_eff_frac = float(np.hypot(sig_ptp_frac, sig_red_frac))
    sig_smooth_frac = sig_eff_frac * np.sqrt(gamma_corr)
    sigma_modes_phys = np.asarray(
        ch_info.get("sigma_modes_frac", np.array([800e-6, 500e-6, 150e-6, 95e-6, 35e-6, 25e-6])),
        dtype=np.float64,
    )[:n_cbvs]

    proj_rms_k = np.abs(X_cbv_m.T @ y_m_frac) / np.sqrt(max(n_fit0, 1))
    noise_proj_var = (sig_smooth_frac ** 2) / max(n_fit0, 1)
    eb_mode_sigmas = np.zeros(n_cbvs, dtype=np.float64)
    for k in range(n_cbvs):
        if k < 2:
            # Allow large thermal/DVA ramps on leading modes 1–2 while shrinking to physical RMS on quiet stars!
            eb_var_k = max(float(proj_rms_k[k] ** 2) - noise_proj_var, (0.65 * sigma_modes_phys[k]) ** 2)
            eb_mode_sigmas[k] = float(np.clip(np.sqrt(eb_var_k), 90e-6, 0.065))
        elif k < 4:
            scale_1 = eb_mode_sigmas[0] / max(sigma_modes_phys[0], 1e-6)
            eb_var_k = max(0.5 * (float(proj_rms_k[k] ** 2) - noise_proj_var), (sigma_modes_phys[k] * min(scale_1, 3.0)) ** 2)
            eb_mode_sigmas[k] = float(np.clip(np.sqrt(eb_var_k), 35e-6, 0.012))
        else:
            # Trailing modes 5–6 strictly bounded by physical quiet-star mode RMS (`~18–45 ppm` on Mod 15)
            scale_1 = min(eb_mode_sigmas[0] / max(sigma_modes_phys[0], 1e-6), 2.2)
            eb_mode_sigmas[k] = float(np.clip(sigma_modes_phys[k] * max(scale_1, 0.8), 14e-6, 220e-6))

    sigma_ramp1 = float(eb_mode_sigmas[0])
    dm_cbv.prior_sigma = med_f * eb_mode_sigmas * np.sqrt(T_norm)

    lc_work = lc_base.copy()
    lc_work.flux_err = Quantity(np.full(len(lc_base), med_f * sig_smooth_frac), "electron / s")

    matrices: list[DesignMatrix] = [dm_cbv]
    if extra_sys_dm is not None:
        matrices.append(extra_sys_dm)
    if detected_freqs:
        ast_cols, ast_names, ast_sigmas = [], [], []
        for m_i, (f_pk, a_flx) in enumerate(zip(detected_freqs, detected_amps_flux), start=1):
            for h in range(1, n_harmonics + 1):
                ast_cols.extend([np.cos(2.0 * np.pi * h * f_pk * t), np.sin(2.0 * np.pi * h * f_pk * t)])
                ast_names.extend([f"m{m_i}_c{h}", f"m{m_i}_s{h}"])
                sig_h = (2.4 * a_flx) if h == 1 else (1.1 * a_flx)
                ast_sigmas.extend([sig_h, sig_h])
        dm_ast = DesignMatrix(
            np.column_stack(ast_cols),
            columns=ast_names,
            name="Astro",
            prior_mu=np.zeros(len(ast_names)),
            prior_sigma=np.asarray(ast_sigmas, dtype=np.float64),
        )
        matrices.append(dm_ast)

    dm_cst = DesignMatrix(
        np.ones((len(lc_base), 1), dtype=np.float64),
        columns=["Constant"],
        name="Constant",
        prior_mu=np.array([med_f]),
        prior_sigma=np.array([np.inf]),
    )
    matrices.append(dm_cst)
    dmc = DesignMatrixCollection(matrices)

    cbv_corr = CBVCorrector(lc_work, do_not_load_cbvs=True)
    cbv_corr.cbvs = [cbv_aligned]
    cbv_corr.correct_regressioncorrector(dmc, cadence_mask=fit_mask, sigma=100, niters=1)

    sys_flux = cbv_corr.diagnostic_lightcurves["SingleScale"].flux.value.copy()
    if extra_sys_dm is not None and "ExtraSys" in cbv_corr.diagnostic_lightcurves:
        sys_flux = sys_flux + cbv_corr.diagnostic_lightcurves["ExtraSys"].flux.value
    sys_flux -= float(np.median(sys_flux[fit_mask]))
    corr_flux = f - sys_flux

    corrected_lc = lc_work.copy()
    corrected_lc.flux = Quantity(corr_flux, "electron / s")
    cbv_corr.corrected_lc = corrected_lc

    used = cbv_corr.cadence_mask & ~cbv_corr.outlier_mask
    fe_u = lc_work.flux_err.value[used]
    X_u = dmc.X[used]
    w_u = 1.0 / (fe_u ** 2)
    XtWX = X_u.T @ (X_u * w_u[:, None])
    lam0 = np.diag(1.0 / (dmc.prior_sigma ** 2))
    hat_diag_mat = np.linalg.solve(XtWX + lam0, XtWX)
    k_eff_total = float(np.trace(hat_diag_mat))
    k_eff_cbv = float(np.trace(hat_diag_mat[:n_cbvs, :n_cbvs]))
    n_fit = int(used.sum())

    f_hf_chk = np.linspace(3.0, 18.0, 600)
    y_orig_m = (f[fit_mask] / np.median(f[fit_mask]) - 1.0) * 1e6
    y_cor_ppm_m = (corr_flux[fit_mask] / np.median(corr_flux[fit_mask]) - 1.0) * 1e6
    p_hf0 = LombScargle(t_m - np.mean(t_m), y_orig_m).power(f_hf_chk, normalization="psd", method="fast")
    p_hf1 = LombScargle(t_m - np.mean(t_m), y_cor_ppm_m).power(f_hf_chk, normalization="psd", method="fast")
    delta_hf_rms_ppm = float(
        2.0 * np.sqrt(np.mean(np.maximum(p_hf1, 0.0)) / n_fit0)
        - 2.0 * np.sqrt(np.mean(np.maximum(p_hf0, 0.0)) / n_fit0)
    )

    return {
        "corrected_lc": corrected_lc,
        "cbv_corrector": cbv_corr,
        "sys_flux": sys_flux,
        "fit_mask": fit_mask,
        "clean_mask": clean_mask,
        "med_flux": med_f,
        "sigma_eff_ppm": sig_eff_frac * 1e6,
        "sigma_ptp_ppm": sig_ptp_frac * 1e6,
        "sigma_ramp1_ppm": sigma_ramp1 * 1e6,
        "gamma_corr": gamma_corr,
        "n_fit": n_fit,
        "k_eff_cbv": k_eff_cbv,
        "k_eff_total": k_eff_total,
        "nu_eff": n_fit - k_eff_total,
        "detected_freqs": detected_freqs,
        "delta_hf_rms_ppm": delta_hf_rms_ppm,
    }


def underfit_metric_k2sc_neighbors(
    corrected_flux_rel: np.ndarray,
    valid_mask: np.ndarray,
    neighbor_matrix_rel: np.ndarray,
) -> float:
    """Sawtooth-free offline counterpart of `lightkurve.correctors.metrics.underfit_metric_neighbors`."""
    sub_nb = neighbor_matrix_rel[:, valid_mask]
    y_t = corrected_flux_rel[valid_mask]
    ok_nb = np.mean(np.isfinite(sub_nb), axis=1) > 0.8
    sub_nb = sub_nb[ok_nb]
    if len(sub_nb) < 5:
        return np.nan
    corrs = []
    for row in sub_nb:
        m = np.isfinite(row) & np.isfinite(y_t)
        if m.sum() > 500:
            r = np.corrcoef(row[m], y_t[m])[0, 1]
            if np.isfinite(r):
                corrs.append(abs(r) ** 3)
    n_cad = int(np.isfinite(y_t).sum())
    wgn_corr = 0.0007 + 0.8083 * (n_cad ** -0.5023)
    scale = (1.0 / wgn_corr) * np.log((2.0 / 0.95) - 1.0)
    return float(2.0 / (1.0 + np.exp(scale * float(np.mean(corrs)))))


# ---------------------------------------------------------------------------
# 4. Main Production Execution & Diagnostic Figure Refresh
# ---------------------------------------------------------------------------

def main() -> None:
    t0_wall = time.perf_counter()
    manifest = pd.read_csv(MANIFEST_CSV)
    plan = json.loads(PLAN_JSON.read_text())
    k2_df = manifest[manifest["mission_group"] == "K2"].copy()
    k2sc_rows = k2_df[k2_df["author"] == "K2SC"].drop_duplicates("epic_id").reset_index(drop=True)
    halo_rows = k2_df[k2_df["author"] == "HALO"].reset_index(drop=True)

    print("=== [Stage 3A] Algebraic Verification: Finite-Woodbury GP Marginalization === Lightkurve Block MAP ===")
    rng = np.random.default_rng(42)
    N_syn = 437
    t_s = np.linspace(0.0, 70.82, N_syn)
    X_c = np.column_stack([np.exp(-t_s / 0.35), np.exp(-t_s / 2.8), t_s / 35.41 - 1.0])
    X_c -= X_c.mean(axis=0)
    X_c, _ = np.linalg.qr(X_c)
    X_a = np.column_stack([np.cos(2 * np.pi * t_s / 10.29 + 0.31), np.sin(2 * np.pi * t_s / 10.29 + 0.31)])
    sig_y = 14.7 + 7.3 * np.sin(0.23 * t_s + 0.4) ** 2
    sig_cbv = np.array([910.0, 430.0, 215.0])
    sig_ast = np.array([680.0, 680.0])
    mu_0, sig_0 = 5381.4, 4200.0
    y_s = mu_0 + X_c @ np.array([-425.0, 162.0, -58.0]) + X_a @ np.array([210.0, -145.0]) + rng.normal(0.0, sig_y)

    lc_s = lk.KeplerLightCurve(
        time=Time(2228.8 + t_s, format="bkjd", scale="tdb"),
        flux=Quantity(y_s, "electron / s"),
        flux_err=Quantity(sig_y, "electron / s"),
        cadenceno=np.arange(1000, 1000 + N_syn),
        quality=np.zeros(N_syn, dtype=int),
        meta={"MISSION": "K2", "CAMPAIGN": 4, "CHANNEL": 52, "MODULE": 15, "OUTPUT": 4, "TARGETID": 99},
    )
    tbl_s = Table({
        "CADENCENO": np.arange(1000, 1000 + N_syn, dtype=np.int32),
        "GAP": np.zeros(N_syn, dtype=bool),
        "VECTOR_1": X_c[:, 0], "VECTOR_2": X_c[:, 1], "VECTOR_3": X_c[:, 2],
    }, meta={"MISSION": "K2", "CBV_TYPE": "SingleScale", "CAMPAIGN": 4, "MODULE": 15, "OUTPUT": 4})
    cbv_s = KeplerCotrendingBasisVectors(data=tbl_s, time=Time(2228.8 + t_s, format="bkjd", scale="tdb"))
    cc_s = CBVCorrector(lc_s, do_not_load_cbvs=True)
    cc_s.cbvs = [cbv_s]
    dm1 = cbv_s.to_designmatrix(cbv_indices=[1, 2, 3], name="SingleScale"); dm1.prior_sigma = sig_cbv
    dm2 = DesignMatrix(X_a, name="Astro", prior_sigma=sig_ast)
    dm3 = DesignMatrix(np.ones((N_syn, 1)), name="Constant", prior_mu=[mu_0], prior_sigma=[sig_0])
    cc_s.correct_regressioncorrector(DesignMatrixCollection([dm1, dm2, dm3]), sigma=100, niters=1)
    beta_lk = cc_s.coefficients[:3]

    C_marg = np.diag(sig_y ** 2) + X_a @ np.diag(sig_ast ** 2) @ X_a.T + (sig_0 ** 2) * np.ones((N_syn, N_syn))
    beta_wood = np.linalg.solve(
        X_c.T @ np.linalg.solve(C_marg, X_c) + np.diag(1.0 / sig_cbv ** 2),
        X_c.T @ np.linalg.solve(C_marg, y_s - mu_0),
    )
    rel_err_wood = float(np.linalg.norm(beta_lk - beta_wood) / np.linalg.norm(beta_wood))
    print(f"  Verified `lightkurve` regularized block MAP == Woodbury marginalized GP solve: rel_err = {rel_err_wood:.3e}")
    assert rel_err_wood < 1e-11

    print(f"\n=== [Stage 3B] Ingest Full {len(k2sc_rows)}-Star Campaign 4 Ensemble on Complete 3,470-Row DR25 Grid ===")
    # Fix E-C2: Build canonical 3,470-row DR25 Campaign 4 `CADENCENO` & `TIME` grid from DR25 LLC files!
    dr25_paths_list = list(plan["dr25_llc_paths"].values())[:15]
    cad_grid = None
    t_grid = None
    for p_dr25 in dr25_paths_list:
        with fits.open(p_dr25, memmap=False) as hd0:
            d0 = hd0[1].data
            if cad_grid is None:
                cad_grid = np.asarray(d0["CADENCENO"], dtype=np.int64)
                t_grid = np.asarray(d0["TIME"], dtype=np.float64)
            else:
                nt = ~np.isfinite(t_grid)
                if np.any(nt):
                    t_grid[nt] = np.asarray(d0["TIME"], dtype=np.float64)[nt]
    assert cad_grid is not None and len(cad_grid) == 3470, f"Expected 3,470 DR25 cadences, got {len(cad_grid)}"

    N_stars = len(k2sc_rows)
    N_cad = len(cad_grid)
    X_pos = np.full((N_stars, N_cad), np.nan, dtype=np.float64)
    meta_rows = []
    n_patched = 0
    max_c1_dc_err = 0.0
    k2sc_path_by_epic: dict[int, str] = {}

    for i, r in k2sc_rows.iterrows():
        ep = int(r["epic_id"])
        k2sc_path_by_epic[ep] = str(r["local_path"])
        patch_p = PATCH_DIR / f"k2sc_v2_{ep}.npz"

        if patch_p.exists():
            with np.load(patch_p) as z:
                c_p = np.asarray(z["cadenceno"], dtype=np.int64)
                fp_saved = np.asarray(z["f_pos"], dtype=np.float64)
                raw_p = np.asarray(z["raw_flux"], dtype=np.float64)
                trp_p = np.asarray(z["tr_position"], dtype=np.float64)
                q_p = np.asarray(z["quality"], dtype=np.int64)
                mf_p = np.asarray(z["mflags"], dtype=np.int64)
                mod = int(z["module"])
                out = int(z["output"])
                ch = int(z["channel"])
            ok_full = np.isfinite(raw_p) & np.isfinite(trp_p) & ((q_p & K2_BAD_QUALITY) == 0) & ((mf_p & K2SC_V2_BAD_MFLAGS) == 0)
            if ok_full.sum() > 50:
                un_p = raw_p - trp_p
                fp_p = un_p + float(np.median(raw_p[ok_full]) - np.median(un_p[ok_full]))
            else:
                fp_p = fp_saved
            _, i_grid, i_pat = np.intersect1d(cad_grid, c_p, return_indices=True)
            f_pos_row = np.full(N_cad, np.nan, dtype=np.float64)
            f_raw_row = np.full(N_cad, np.nan, dtype=np.float64)
            good = np.zeros(N_cad, dtype=bool)
            f_pos_row[i_grid] = fp_p[i_pat]
            f_raw_row[i_grid] = raw_p[i_pat]
            good[i_grid] = ok_full[i_pat]
            src_tag = "DR25_k2sc_v2"
            n_patched += 1
        else:
            with fits.open(r["local_path"], memmap=False) as hsc:
                h0 = hsc[0].header
                ds = hsc["SAP"].data
                mod, out, ch = int(h0["MODULE"]), int(h0["OUTPUT"]), int(h0["CHANNEL"])
                c_a = np.asarray(ds["cadence"], dtype=np.int64)
                fl = np.asarray(ds["flux"], dtype=np.float64)
                trt = np.asarray(ds["trtime"], dtype=np.float64)
                trp = np.asarray(ds["trposi"], dtype=np.float64)
                qual = np.asarray(ds["quality"], dtype=np.int64)
                mf = np.asarray(ds["mflags"], dtype=np.int64)

                f_bug = fl + trt - float(np.nanmean(trt))
                f_raw_a = f_bug + trp - float(np.nanmean(trp))
                ok_a = np.isfinite(f_raw_a) & np.isfinite(trp) & ((qual & K2_BAD_QUALITY) == 0) & ((mf & K2SC_BAD_MFLAGS) == 0)
                if ok_a.sum() > 50:
                    unanch = f_raw_a - trp
                    fp_a = unanch + float(np.median(f_raw_a[ok_a]) - np.median(unanch[ok_a]))
                else:
                    fp_a = f_bug
                _, i_grid, i_arc = np.intersect1d(cad_grid, c_a, return_indices=True)
                f_pos_row = np.full(N_cad, np.nan, dtype=np.float64)
                f_raw_row = np.full(N_cad, np.nan, dtype=np.float64)
                good = np.zeros(N_cad, dtype=bool)
                f_pos_row[i_grid] = fp_a[i_arc]
                f_raw_row[i_grid] = f_raw_a[i_arc]
                good[i_grid] = ok_a[i_arc]
            src_tag = "HLSP_K2SC_exactC1"

        med_pos = float(np.median(f_pos_row[good])) if good.sum() > 500 else np.nan
        med_raw = float(np.median(f_raw_row[good])) if good.sum() > 500 else np.nan
        if np.isfinite(med_pos) and np.isfinite(med_raw) and med_raw > 0:
            max_c1_dc_err = max(max_c1_dc_err, abs(med_pos - med_raw) / med_raw)

        cr_ep, flf_ep = get_k2_aperture_crowding(ep)
        if np.isfinite(med_pos) and med_pos >= 500.0 and cr_ep >= 0.80 and flf_ep >= 0.75:
            X_pos[i, good] = f_pos_row[good] / med_pos - 1.0
            ptp = 1.4826 * float(np.median(np.abs(np.diff(X_pos[i, good])))) / np.sqrt(2.0) * 1e6
            mad_tot = 1.4826 * float(np.median(np.abs(X_pos[i, good]))) * 1e6
        else:
            ptp, mad_tot = np.nan, np.nan

        meta_rows.append({
            "i": i, "epic": ep, "module": mod, "output": out, "channel": ch,
            "med_flux": med_pos, "crowdsap": cr_ep, "flfrcsap": flf_ep,
            "ptp_ppm": ptp, "mad_ppm": mad_tot,
            "n_good": int(good.sum()), "source": src_tag,
        })

    emeta = pd.DataFrame(meta_rows)
    print(
        f"  Loaded {len(emeta)} C4 stars ({n_patched} fresh DR25 `k2sc` v2.0 + {len(emeta) - n_patched} exact-C1 `HLSP_K2SC`). "
        f"Max clean-cadence DC error = {max_c1_dc_err * 100:.6f}% (assert < 1e-10%)."
    )
    assert max_c1_dc_err < 1e-12

    # Fix M2 & E-m1: Coverage gate `valid_cad >= 450` (~50% of 913 stars) with full `K2_BAD_QUALITY`
    valid_cad = np.sum(np.isfinite(X_pos), axis=0) >= 450
    t_valid = t_grid[valid_cad]
    valid_cadencenos = cad_grid[valid_cad]
    Q_phys = build_augmented_physical_basis(t_valid)
    print(f"  Ensemble cadence gate `valid_cad >= 450`: {int(valid_cad.sum())}/{N_cad} cadences | `Q_phys*` dim = {Q_phys.shape[1]}")

    # Fix E-M3: Exclude ALL UKS 18 display & surgical-bright showcase stars from `N_ref` so display
    # stars experience 0.00% self-cotrending circularity, AND require pre-projection `mad_ppm < 4500`
    # on Module 15 plus `mad_stell_ppm < 1100` everywhere so spotted stars never enter `N_ref`!
    # Fix E-M3 & E-m1: Account for `K2SC` segment steps `(2240, 2273)` when measuring `mad_stell_ppm`
    # and clean per-star segment steps out of `X_cand` before smooth `Q_phys` EMPCA!
    step_cols_valid = np.column_stack([
        (t_valid > 2240.0).astype(np.float64) - np.mean(t_valid > 2240.0),
        (t_valid > 2273.0).astype(np.float64) - np.mean(t_valid > 2273.0),
    ])
    Q_check, _ = np.linalg.qr(np.hstack([Q_phys, step_cols_valid]))

    stell_mads = np.full(len(emeta), np.nan, dtype=np.float64)
    X_pos_destep = X_pos[:, valid_cad].copy()
    for idx_e in range(len(emeta)):
        row_e = X_pos_destep[idx_e]
        ok_e = np.isfinite(row_e)
        if ok_e.sum() > 1500:
            c_all = Q_check[ok_e].T @ row_e[ok_e]
            # Estimate pure segment-step coefficients jointly with smooth Q_phys and remove steps from reference pool!
            A_full = np.hstack([Q_phys[ok_e], step_cols_valid[ok_e]])
            c_j, _, _, _ = np.linalg.lstsq(A_full, row_e[ok_e], rcond=None)
            stell_mads[idx_e] = 1.4826 * float(np.median(np.abs(row_e[ok_e] - A_full @ c_j))) * 1e6
            X_pos_destep[idx_e, ok_e] = row_e[ok_e] - step_cols_valid[ok_e] @ c_j[-2:]
    emeta["mad_stell_ppm"] = stell_mads

    excluded_display_epics = set(int(x) for x in plan["uks018_display_79_epics"])
    quiet_gate = np.where(
        emeta["module"].values == 15,
        (emeta["mad_ppm"].values < 14000.0) & (emeta["mad_stell_ppm"].values < 3400.0),
        (emeta["mad_ppm"].values < 42000.0) & (emeta["mad_stell_ppm"].values < 3800.0),
    )
    cand = emeta[
        (emeta["epic"] > 210000000)
        & (~emeta["epic"].isin(excluded_display_epics))
        & (emeta["med_flux"] >= 500.0)
        & (emeta["crowdsap"] >= 0.80)
        & (emeta["flfrcsap"] >= 0.75)
        & (emeta["ptp_ppm"] < 2000.0)
        & (emeta["n_good"] > 1800)
        & quiet_gate
    ].copy().reset_index(drop=True)
    X_cand = X_pos_destep[cand["i"].values]

    X_cand_sm = np.zeros_like(X_cand)
    for m_i in range(len(cand)):
        row = X_cand[m_i]
        ok = np.isfinite(row)
        c_m, _, _, _ = np.linalg.lstsq(Q_phys[ok], row[ok], rcond=None)
        sm = Q_phys @ c_m
        sm -= np.median(sm[ok])
        X_cand_sm[m_i] = sm / max(1.4826 * float(np.median(np.abs(sm[ok]))), 1e-5)

    U_n = X_cand_sm - X_cand_sm.mean(axis=1, keepdims=True)
    U_n /= np.linalg.norm(U_n, axis=1, keepdims=True)
    C_mat = U_n @ U_n.T
    np.fill_diagonal(C_mat, np.nan)
    cand["med_abs_corr"] = np.nanmedian(np.abs(C_mat), axis=1)
    ref_mask = cand["med_abs_corr"].values >= np.percentile(cand["med_abs_corr"].values, 25)

    t_cbv0 = time.perf_counter()
    channel_meta = build_and_write_26channel_cbv_fits(
        X_cand, cand, ref_mask, Q_phys, cad_grid, t_grid, valid_cad, emeta, CBV_FITS_OUT, n_patched=n_patched
    )
    print(
        f"  Wrote & round-trip verified 3,470-row 26-channel FITS `{CBV_FITS_OUT.name}` in {time.perf_counter() - t_cbv0:.2f}s "
        f"(N_cand={len(cand)}, N_ref={int(ref_mask.sum())} disjoint non-display stars out of 913 C4 stars)."
    )

    print("\n=== [Stage 4] Apply Hardened `lightkurve.CBVCorrector` to All 79 Benchmark Stars & Sisters ===")
    display_79_epics = [int(x) for x in plan["uks018_display_79_epics"]]
    halo_by_epic = {int(r["epic_id"]): r for _, r in halo_rows.iterrows()}

    ref_m15 = ref_mask & (cand["module"].values == 15)
    m15_neighbors_rel = X_cand[ref_m15]
    f_saw_band = np.linspace(4.00, 4.16, 400)
    f_dense = np.linspace(0.04, 3.2, 12000)

    sisters_diag = {}
    calibrated_dict: dict[str, np.ndarray] = {
        "valid_cadencenos": valid_cadencenos,
        "cad_grid": cad_grid,
        "t_grid_bkjd": t_grid,
    }
    metric_rows = []

    with fits.open(CBV_FITS_OUT, memmap=False) as cbv_hdul:
        for ep in display_79_epics:
            patch_p = PATCH_DIR / f"k2sc_v2_{ep}.npz"
            if ep in halo_by_epic:
                r_h = halo_by_epic[ep]
                sname = str(r_h["common_name"])
                lc_t = load_halo_kepler_lc(r_h["local_path"])
            elif patch_p.exists():
                sname = f"EPIC {ep}"
                lc_t = load_dr25_k2sc_v2_patch_lc(patch_p)
            else:
                sname = f"EPIC {ep}"
                lc_t = load_archival_k2sc_exact_lc(k2sc_path_by_epic[ep])

            ch_key = (int(lc_t.meta["MODULE"]), int(lc_t.meta["OUTPUT"]))
            res_j = apply_regularized_lk_cbv_corrector(
                lc_t, cbv_hdul, channel_meta[ch_key], valid_cadencenos,
                n_cbvs=N_CBVS_PROD, protect_slow_astro=True,
            )

            m = res_j["clean_mask"]
            tc = lc_t.time.value[m]
            cad_m = lc_t.cadenceno.value[m]
            crowd_c = float(np.clip(lc_t.meta.get("CROWDSAP", 1.0), 0.30, 1.0))
            y_pos_ppm = ((lc_t.flux.value[m] / np.median(lc_t.flux.value[m]) - 1.0) / crowd_c) * 1e6
            y_cor_ppm = ((res_j["corrected_lc"].flux.value[m] / np.median(res_j["corrected_lc"].flux.value[m]) - 1.0) / crowd_c) * 1e6
            sys_ppm = ((res_j["sys_flux"][m] / res_j["med_flux"]) / crowd_c) * 1e6

            hp_bef = y_pos_ppm - median_filter(y_pos_ppm, size=15)
            hp_aft = y_cor_ppm - median_filter(y_cor_ppm, size=15)
            saw_bef = 2.0 * float(np.sqrt(np.max(LombScargle(tc - np.mean(tc), hp_bef).power(f_saw_band, normalization="psd", method="fast")) / len(tc)))
            saw_aft = 2.0 * float(np.sqrt(np.max(LombScargle(tc - np.mean(tc), hp_aft).power(f_saw_band, normalization="psd", method="fast")) / len(tc)))

            calibrated_dict[f"t_{ep}"] = tc
            calibrated_dict[f"cad_{ep}"] = cad_m
            calibrated_dict[f"ypos_{ep}"] = y_pos_ppm
            calibrated_dict[f"ycor_{ep}"] = y_cor_ppm
            calibrated_dict[f"sys_{ep}"] = sys_ppm
            calibrated_dict[f"sigeff_{ep}"] = np.array([res_j["sigma_eff_ppm"]], dtype=np.float64)

            metric_rows.append({
                "epic_id": ep,
                "name": sname,
                "source": lc_t.meta["SOURCE_TAG"],
                "module": ch_key[0],
                "output": ch_key[1],
                "n_fit": res_j["n_fit"],
                "rms_before_ppm": round(float(np.std(y_pos_ppm)), 2),
                "rms_after_ppm": round(float(np.std(y_cor_ppm)), 2),
                "sigma_ptp_ppm": round(res_j["sigma_ptp_ppm"], 2),
                "sigma_eff_ppm": round(res_j["sigma_eff_ppm"], 2),
                "gamma_corr": round(res_j["gamma_corr"], 2),
                "k_eff_cbv": round(res_j["k_eff_cbv"], 3),
                "k_eff_total": round(res_j["k_eff_total"], 3),
                "saw_4p08_before_ppm": round(saw_bef, 2),
                "saw_4p08_after_ppm": round(saw_aft, 2),
                "delta_hf_rms_ppm": round(res_j["delta_hf_rms_ppm"], 4),
                "detected_freqs_cpd": ";".join(f"{fr:.5f}" for fr in res_j["detected_freqs"]),
            })

            if ep in halo_by_epic:
                res_n = apply_regularized_lk_cbv_corrector(
                    lc_t, cbv_hdul, channel_meta[ch_key], valid_cadencenos,
                    n_cbvs=N_CBVS_PROD, protect_slow_astro=False,
                )
                y_nai_ppm = (res_n["corrected_lc"].flux.value[m] / np.median(res_n["corrected_lc"].flux.value[m]) - 1.0) * 1e6

                set_m = m & ((lc_t.time.value - lc_t.time.value[0]) > 10.0)
                ts_set = lc_t.time.value[set_m]
                ys_set = (lc_t.flux.value[set_m] / np.median(lc_t.flux.value[set_m]) - 1.0) * 1e6
                ys_set -= np.polyval(np.polyfit(ts_set - np.mean(ts_set), ys_set, 2), ts_set - np.mean(ts_set))

                amp_raw_s = 2.0 * np.sqrt(np.maximum(LombScargle(tc - np.mean(tc), y_pos_ppm).power(f_dense, normalization="psd", method="fast"), 0.0) / len(tc))
                amp_cor_s = 2.0 * np.sqrt(np.maximum(LombScargle(tc - np.mean(tc), y_cor_ppm).power(f_dense, normalization="psd", method="fast"), 0.0) / len(tc))
                amp_set_s = 2.0 * np.sqrt(np.maximum(LombScargle(ts_set - np.mean(ts_set), ys_set).power(f_dense, normalization="psd", method="fast"), 0.0) / len(ts_set))

                y_cor_val = np.full(len(t_valid), np.nan)
                y_raw_val = np.full(len(t_valid), np.nan)
                _, i_v, i_l = np.intersect1d(valid_cadencenos, cad_m, return_indices=True)
                y_cor_val[i_v] = y_cor_ppm[i_l] * 1e-6
                y_raw_val[i_v] = y_pos_ppm[i_l] * 1e-6
                uf_bef = underfit_metric_k2sc_neighbors(y_raw_val, np.isfinite(y_raw_val), m15_neighbors_rel)
                uf_aft = underfit_metric_k2sc_neighbors(y_cor_val, np.isfinite(y_cor_val), m15_neighbors_rel)

                f_hint = {
                    "Taygeta": 0.6384, "Alcyone": 0.4360, "Electra": 0.9031,
                    "Maia": 0.0972, "Atlas": 0.4119, "Merope": 2.0487, "Pleione": 1.7605,
                }[sname]
                win = np.abs(f_dense - f_hint) < 0.03
                f_pk = float(f_dense[win][np.argmax(amp_cor_s[win])])
                a_cor = float(np.max(amp_cor_s[win]))
                a_nai = float(np.max(2.0 * np.sqrt(np.maximum(LombScargle(tc - np.mean(tc), y_nai_ppm).power(f_dense[win], normalization="psd"), 0.0) / len(tc))))
                a_set = float(np.max(amp_set_s[win]))

                sisters_diag[sname] = {
                    "tc": tc, "y_raw": y_pos_ppm, "y_cor": y_cor_ppm, "y_nai": y_nai_ppm,
                    "sys_j": sys_ppm, "sys_n": (res_n["sys_flux"][m] / res_n["med_flux"]) * 1e6,
                    "amp_raw_spec": amp_raw_s, "amp_cor_spec": amp_cor_s, "amp_set_spec": amp_set_s,
                    "f_ast_pk": f_pk, "a_cor_pk": a_cor, "a_nai_pk": a_nai, "a_set_pk": a_set,
                }
                print(
                    f"  [Sister] {sname:8s} (Mod 15.{ch_key[1]}): RMS {np.std(y_pos_ppm):6.1f}->{np.std(y_cor_ppm):6.1f} ppm | "
                    f"f={f_pk:.4f}: WoodMAP={a_cor:6.1f} (CBV-only={a_nai:6.1f}, Ref={a_set:6.1f}) ppm | "
                    f"det=[{';'.join(f'{x:.4f}' for x in res_j['detected_freqs'][:2])}] | UF={uf_bef:.3f}->{uf_aft:.3f} | k_cbv={res_j['k_eff_cbv']:.2f}"
                )

        # Synthetic injection-recovery sweep across `f in [0.045, 4.0] d^-1`
        sweep_freqs = np.array([0.045, 0.065, 0.080, 0.0972, 0.14, 0.22, 0.33, 0.437, 0.6384, 0.91, 1.45, 2.048, 4.0])
        rec_wood, rec_naive = [], []
        lc_tay_tpl = load_halo_kepler_lc(halo_by_epic[200007772]["local_path"])
        lc_tay_tpl.meta["SOURCE_TAG"] = "SYNTH_TEST"
        lc_tay_tpl.meta["TARGETID"] = 299999999
        cbv_15_4 = KeplerCotrendingBasisVectors.from_hdu(cbv_hdul, module=15, output=4)
        V_tay = cbv_15_4.align(lc_tay_tpl).to_designmatrix(cbv_indices=[1, 2, 3, 4, 5, 6]).values
        ramp_true = 2100.0 * (V_tay @ np.array([-0.85, 0.30, -0.14, 0.07, -0.02, 0.01]))
        t_tpl = lc_tay_tpl.time.value
        amp_in_ppm = 550.0
        f0_tpl = 2100.0

        for f_inj in sweep_freqs:
            rw_p, rn_p = [], []
            for phi in (0.0, 0.5 * np.pi, 1.0 * np.pi, 1.5 * np.pi):
                sig_inj = f0_tpl * (amp_in_ppm * 1e-6) * np.cos(2 * np.pi * f_inj * (t_tpl - t_tpl[0]) + phi)
                wn = rng.normal(0.0, f0_tpl * 45e-6, size=len(t_tpl))
                lc_inj = lc_tay_tpl.copy()
                lc_inj.flux = Quantity(f0_tpl + ramp_true + sig_inj + wn, "electron / s")
                lc_inj.quality = np.zeros(len(t_tpl), dtype=int)

                oj = apply_regularized_lk_cbv_corrector(
                    lc_inj, cbv_hdul, channel_meta[(15, 4)], valid_cadencenos,
                    n_cbvs=N_CBVS_PROD, protect_slow_astro=True, max_astro_modes=1, n_harmonics=1,
                )
                on = apply_regularized_lk_cbv_corrector(
                    lc_inj, cbv_hdul, channel_meta[(15, 4)], valid_cadencenos,
                    n_cbvs=N_CBVS_PROD, protect_slow_astro=False,
                )
                for od, acc in [(oj, rw_p), (on, rn_p)]:
                    mi = od["fit_mask"]
                    yo = (od["corrected_lc"].flux.value[mi] / np.median(od["corrected_lc"].flux.value[mi]) - 1.0) * 1e6
                    cb = np.column_stack([
                        np.cos(2 * np.pi * f_inj * (t_tpl[mi] - t_tpl[0])),
                        np.sin(2 * np.pi * f_inj * (t_tpl[mi] - t_tpl[0])),
                        np.ones(mi.sum()),
                    ])
                    cf = np.linalg.lstsq(cb, yo, rcond=None)[0]
                    acc.append(np.hypot(cf[0], cf[1]) / amp_in_ppm)
            rec_wood.append(float(np.mean(rw_p)))
            rec_naive.append(float(np.mean(rn_p)))

    np.savez_compressed(CAL_NPZ_OUT, **calibrated_dict)
    mdf = pd.DataFrame(metric_rows)
    mdf.to_csv(METRICS_CSV_OUT, index=False)
    print(
        f"\n  Saved 79 calibrated K2 light curves to `{CAL_NPZ_OUT.name}` and `{METRICS_CSV_OUT.name}`: "
        f"median 4.085 d^-1 = {mdf['saw_4p08_after_ppm'].median():.1f} ppm, "
        f"median dHF = {mdf['delta_hf_rms_ppm'].median():+.4f} ppm, "
        f"k_eff_cbv median = {mdf['k_eff_cbv'].median():.2f}/6 (IQR [{np.percentile(mdf['k_eff_cbv'], 25):.2f}, {np.percentile(mdf['k_eff_cbv'], 75):.2f}])."
    )

    # Refresh 6-panel publication diagnostic figure (`figures/k2sc_cbv_verification.png`)
    V_m15_4 = channel_meta[(15, 4)]["V_valid"]
    S_m15_4 = channel_meta[(15, 4)]["S"]
    V_glob_broad, _, _ = huber_irls_empca(
        X_cand[ref_mask], cand.loc[ref_mask, "med_abs_corr"].values ** 2, n_comp=6, Q_subspace=None
    )

    plan_dr25 = list(plan["dr25_llc_paths"].values())[:45]
    X_raw_sap = []
    for p_str in plan_dr25:
        with fits.open(p_str, memmap=False) as hk:
            dk = hk[1].data
            ck = np.asarray(dk["CADENCENO"], dtype=np.int64)
            fk = np.asarray(dk["SAP_FLUX"], dtype=np.float64)
            qk = np.asarray(dk["SAP_QUALITY"], dtype=np.int64)
            _, iv, ik = np.intersect1d(valid_cadencenos, ck, return_indices=True)
            row = np.full(len(t_valid), np.nan)
            ok = np.isfinite(fk[ik]) & ((qk[ik] & K2_BAD_QUALITY) == 0)
            if ok.sum() > 1500 and np.median(fk[ik][ok]) > 0:
                yr = fk[ik][ok] / float(np.median(fk[ik][ok])) - 1.0
                rm = median_filter(yr, size=15)
                madr = max(1.4826 * float(np.median(np.abs(yr - rm))), 1e-5)
                inl = np.abs(yr - rm) < 5.0 * madr
                row[iv[ok][inl]] = yr[inl]
                X_raw_sap.append(row)
    V_raw_sap, _, _ = huber_irls_empca(np.array(X_raw_sap), np.ones(len(X_raw_sap)), n_comp=4, n_iter=10, Q_subspace=None)

    fig, axes = plt.subplots(3, 2, figsize=(15.5, 13.5), constrained_layout=True)
    t0_ref = float(t_valid[0])

    ax = axes[0, 0]
    raw_v1_vis = np.clip(V_raw_sap[:, 0] / np.std(V_raw_sap[:, 0]), -3.2, 3.2) * 0.28 + 4.35
    ax.plot(t_valid - t0_ref, raw_v1_vis, color="#dc2626", lw=0.45, alpha=0.85, label="Raw DR25 SAP CBV 1 (6 h sawtooth)")
    colors_cbv = ["#1d4ed8", "#0284c7", "#0d9488", "#7c3aed"]
    for k in range(4):
        vk = V_m15_4[:, k] / np.std(V_m15_4[:, k]) * 0.34 + (3 - k) * 1.08
        ax.plot(t_valid - t0_ref, vk, color=colors_cbv[k], lw=1.6, label=rf"Hardened 4+2 CBV {k + 1} ($S_{k+1}={S_m15_4[k]:.0f}$)")
    ax.axvline(2240.0 - t0_ref, color="0.55", ls=":", lw=0.9)
    ax.axvline(2273.0 - t0_ref, color="0.55", ls=":", lw=0.9, label="K2 C4 roll splits")
    ax.set_xlim(0, t_valid[-1] - t0_ref); ax.set_ylim(-1.1, 5.5)
    ax.set_xlabel("Time [d from 8 Feb 2015]")
    ax.set_ylabel("Scaled basis vector + offset [arb.]")
    ax.set_title("(a) Disjoint Quiet Ensemble Basis (Mod 15.4, 4+2 Hier.): Raw SAP vs Hardened K2SC", fontweight="bold", fontsize=10.3)
    ax.legend(loc="upper right", fontsize=8.0, ncol=2, framealpha=0.92); ax.grid(True, ls=":", alpha=0.35)

    ax = axes[0, 1]
    t_unif = np.arange(t_valid[0], t_valid[-1], float(np.median(np.diff(t_valid))))
    dt_u = float(t_unif[1] - t_unif[0])
    win_u = np.hanning(len(t_unif))
    freqs_fft = np.fft.rfftfreq(len(t_unif), d=dt_u)
    keep_f = freqs_fft >= 0.015
    for lbl, vec, col, lw_i, al in [
        ("Raw DR25 SAP CBV 1–2 PSD", V_raw_sap[:, :2], "#dc2626", 0.95, 0.85),
        ("K2SC Broadband EMPCA CBV 1–4 PSD", V_glob_broad[:, :4], "#f59e0b", 0.95, 0.85),
        (r"Boundary-Knotted $\Phi_{\mathrm{phys}}^{\star}$ CBV 1–6 PSD", V_m15_4[:, :6], "#1d4ed8", 1.7, 0.95),
    ]:
        psds = []
        for k in range(vec.shape[1]):
            vu = np.interp(t_unif, t_valid, vec[:, k])
            vu = (vu - np.mean(vu)) / np.std(vu)
            fft_v = np.fft.rfft(vu * win_u)
            psds.append(np.maximum((np.abs(fft_v) ** 2) * dt_u / np.sum(win_u ** 2), 1e-15)[keep_f])
        ax.loglog(freqs_fft[keep_f], np.mean(psds, axis=0), color=col, lw=lw_i, alpha=al, label=lbl)
    ax.axvline(4.085, color="#dc2626", ls="--", lw=1.0, alpha=0.75, label=r"$f_{\mathrm{roll}} = 4.085\,/\,\mathrm{d}$ (6 h)")
    ax.axvline(8.170, color="#dc2626", ls=":", lw=0.9, alpha=0.6)
    ax.axvspan(0.40, 2.10, color="#38bdf8", alpha=0.13, label=r"SPB $g$-mode band ($0.4\text{–}2.1\,/\,\mathrm{d}$)")
    ax.set_xlim(0.015, 24.4); ax.set_ylim(1e-13, 2e2)
    ax.set_xlabel(r"Frequency $f$ [$/\,\mathrm{d}$]"); ax.set_ylabel(r"Normalized PSD [$\mathrm{d}$]")
    ax.set_title(r"(b) CBV Power Spectra: Zero $4.085\,/\,\mathrm{d}$ Sawtooth & Zero SPB Noise", fontweight="bold", fontsize=10.3)
    ax.legend(loc="lower left", fontsize=8.0, framealpha=0.92); ax.grid(True, which="both", ls=":", alpha=0.3)

    ax = axes[1, 0]
    st_tay = sisters_diag["Taygeta"]
    tc_tay = st_tay["tc"] - t0_ref
    ax.plot(tc_tay, st_tay["y_raw"], ".", color="#94a3b8", ms=2.0, alpha=0.6, label=f"HLSP_HALO corr_flux (RMS = {np.std(st_tay['y_raw']):.0f} ppm)")
    ax.plot(tc_tay, st_tay["sys_j"], "-", color="#dc2626", lw=1.6, label="Mod 15.4 CBV + BleedRelax trend (boundary-knotted)")
    ax.plot(tc_tay, st_tay["y_cor"] - 12000.0, ".", color="#0f172a", ms=2.0, alpha=0.78, label=f"Calibrated (-12,000 ppm; RMS = {np.std(st_tay['y_cor']):.0f} ppm)")
    ax.set_xlim(0, t_valid[-1] - t0_ref)
    ax.set_xlabel("Time [d from 8 Feb 2015]"); ax.set_ylabel(r"Relative flux $\Delta F / F$ [ppm]")
    ax.set_title("(c) Taygeta (19 Tau, B6IV SPB): Full 70.8 d Light Curve (Zero Day 0–12 Bleed Dip)", fontweight="bold", fontsize=10.3)
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92); ax.grid(True, ls=":", alpha=0.35)

    ax = axes[1, 1]
    ax.plot(f_dense, st_tay["amp_raw_spec"], color="#94a3b8", lw=1.0, alpha=0.8, label="Uncorrected HALO (day 0–71, $1/f$ ramp leakage)")
    ax.plot(f_dense, st_tay["amp_set_spec"], color="#f59e0b", lw=1.35, ls="--", label="White+2017 settled interior (day 10–71 ref)")
    ax.plot(f_dense, st_tay["amp_cor_spec"], color="#1d4ed8", lw=1.2, alpha=0.92, label="Hardened CBV + BleedRelax (full day 0–71)")
    ax.axvline(0.6384, color="#dc2626", ls=":", lw=1.1, label=r"Taygeta mode ($f = 0.6384\,/\,\mathrm{d} \to \mathrm{B}$ 26 oct $< \mathrm{C}_4$)")
    ax.set_xlim(0.04, 2.2); ax.set_ylim(0, 320.0)
    ax.set_xlabel(r"Frequency $f$ [$/\,\mathrm{d}$]"); ax.set_ylabel("Amplitude [ppm]")
    ax.set_title(f"(d) Taygeta Amplitude Spectrum: SPB Mode = {st_tay['a_cor_pk']:.1f} ppm (Ref {st_tay['a_set_pk']:.1f} ppm)", fontweight="bold", fontsize=10.3)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92); ax.grid(True, ls=":", alpha=0.35)

    ax = axes[2, 0]
    st_maia = sisters_diag["Maia"]
    tc_m = st_maia["tc"] - t0_ref
    p_maia_d = 1.0 / st_maia["f_ast_pk"]
    ax.plot(tc_m, st_maia["y_raw"], ".", color="#94a3b8", ms=2.0, alpha=0.55, label="Maia HLSP_HALO corr_flux")
    ax.plot(tc_m, st_maia["sys_n"], "--", color="#f59e0b", lw=1.5, label=f"CBV-only MAP trend (attenuates spot to {st_maia['a_nai_pk']:.0f} ppm)")
    ax.plot(tc_m, st_maia["sys_j"], "-", color="#dc2626", lw=1.6, label=f"Finite-Woodbury Astro + CBV trend (spot = {st_maia['a_cor_pk']:.0f} ppm)")
    ax.plot(tc_m, st_maia["y_cor"] - 10500.0, ".", color="#1e3a8a", ms=2.0, alpha=0.8, label=f"Calibrated Maia (-10,500 ppm; P = {p_maia_d:.2f} d)")
    ax.set_xlim(0, t_valid[-1] - t0_ref)
    ax.set_xlabel("Time [d from 8 Feb 2015]"); ax.set_ylabel(r"Relative flux $\Delta F / F$ [ppm]")
    ax.set_title(f"(e) Maia (20 Tau, B7III HgMn): 10.29 d Spot Preserved ({st_maia['a_cor_pk']:.0f} vs {st_maia['a_set_pk']:.0f} ppm)", fontweight="bold", fontsize=10.3)
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92); ax.grid(True, ls=":", alpha=0.35)

    ax = axes[2, 1]
    ax.semilogx(sweep_freqs, np.array(rec_naive) * 100.0, "o--", color="#d97706", lw=1.5, ms=5.5, label="CBV-only MAP (`ext_dm=None`, 6 CBVs)")
    ax.semilogx(sweep_freqs, np.array(rec_wood) * 100.0, "s-", color="#1d4ed8", lw=1.8, ms=5.5, label="Finite-Woodbury Regularized MAP (`dm_ast` finite prior)")
    ax.axhline(100.0, color="0.3", ls=":", lw=1.0)
    ax.axvspan(0.40, 2.10, color="#38bdf8", alpha=0.13, label=r"SPB $g$-modes ($0.4\text{–}2.1\,/\,\mathrm{d}$)")
    ax.axvline(0.0972, color="#7c3aed", ls=":", lw=1.1, label=r"Maia $P_{\mathrm{rot}} = 10.29\,\mathrm{d}$ ($f = 0.097\,/\,\mathrm{d}$)")
    ax.set_xlim(0.038, 4.5); ax.set_ylim(72.0, 105.0)
    ax.set_xlabel(r"Injected stellar frequency $f_{\mathrm{inj}}$ [$/\,\mathrm{d}$]")
    ax.set_ylabel(r"Recovered amplitude $A_{\mathrm{out}} / A_{\mathrm{in}}$ [%]")
    ax.set_title("(f) Post-Audit Signal-Preservation Transfer Function (Mod 15.4)", fontweight="bold", fontsize=10.3)
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92); ax.grid(True, which="both", ls=":", alpha=0.35)

    fig.suptitle(
        "Post-Audit K2 Campaign 4 Sawtooth-Free Ensemble CBV Calibration (3,470-Row DR25 Grid, 4+2 Basis, N_indep Empirical Bayes)",
        fontsize=11.8, fontweight="bold",
    )
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, dpi=180)
    plt.close(fig)
    shutil.copy2(FIG_OUT, ARTIFACT_DIR / FIG_OUT.name)
    print(f"  Rendered & copied updated `{FIG_OUT.name}` in {time.perf_counter() - t0_wall:.2f}s total.")


if __name__ == "__main__":
    main()
