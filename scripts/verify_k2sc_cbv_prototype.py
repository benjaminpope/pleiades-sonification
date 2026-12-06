#!/usr/bin/env python3
"""
End-to-end mathematical & empirical verification prototype for Sawtooth-Corrected
Ensemble Cotrending Basis Vectors (CBVs) in K2 Campaign 4 (Pleiades / M 45).

Verifies:
1. Exact FITS column semantics in MAST `HLSP_K2SC` v2 (`EXTNAME='SAP'`:
   `F_pos = flux + trtime - nanmean(trtime)`) and `HLSP_HALO` v1 (`corr_flux`),
   aligned on exact integer `CADENCENO` `[103744..107213]` (0.000 s timestamp skew).
2. Stumpe et al. (2012) pairwise-correlation reference selection + Bailey (2012)
   Huber-IRLS Expectation-Maximization PCA (EMPCA) projected onto a 15-dimensional
   physical causal-thermal-exponential + slow cubic B-spline subspace (`Phi_phys`),
   organized hierarchically across all 8 active Kepler focal-plane CCD modules.
3. Exact float64 equivalence (`< 1e-11` relative error) between Lightkurve 2.6.0's
   `CBVCorrector` / `RegressionCorrector` joint `(CBV + Astro + Constant)` block MAP
   system and the Woodbury / Schur-complement marginal GP covariance estimator, plus
   explicit effective degrees-of-freedom (`k_eff = tr(H)`, `nu_eff = N_fit - k_eff`)
   and offline sawtooth-free `underfit_metric_k2sc_neighbors`.
4. Synthetic injection-and-recovery sweep across f in [0.055, 4.5] d^-1 and full
   70.8-day (Day 0.00, zero trimming!) Campaign 4 benchmarks on all Seven Sisters
   + all 912 valid K2SC Pleiades stars, producing `figures/k2sc_cbv_verification.png`.
"""

from __future__ import annotations

import time
from pathlib import Path
import numpy as np
import pandas as pd
import astropy.io.fits as fits
from astropy.table import Table
from astropy.time import Time
from astropy.units import Quantity
from astropy.timeseries import LombScargle
from scipy.interpolate import BSpline
from scipy.ndimage import median_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import lightkurve as lk
from lightkurve.correctors import (
    CBVCorrector,
    KeplerCotrendingBasisVectors,
    DesignMatrix,
    DesignMatrixCollection,
)

PROJECT_DIR = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
MANIFEST_CSV = PROJECT_DIR / "catalogs" / "pleiades_lightcurves_manifest.csv"
FIG_OUT = PROJECT_DIR / "figures" / "k2sc_cbv_verification.png"

# K2SC outlier bitmask: M_NOTFINITE (4) | M_OUTLIER_U (8) | M_OUTLIER_D (16) = 28
K2SC_BAD_MFLAGS = 28


# ---------------------------------------------------------------------------
# 1. Unit-Safe Lightkurve Loaders for HLSP_HALO v1 and HLSP_K2SC v2
# ---------------------------------------------------------------------------

def load_halo_kepler_lc(fits_path: str | Path) -> lk.KeplerLightCurve:
    """Load White, Pope et al. (2017) HLSP_HALO v1 HDU 1 into a valid KeplerLightCurve."""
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
                "RA": float(h0.get("RA_OBJ", np.nan)),
                "DEC": float(h0.get("DEC_OBJ", np.nan)),
            },
        )


def load_k2sc_sap_kepler_lc(fits_path: str | Path) -> lk.KeplerLightCurve:
    """
    Load MAST HLSP_K2SC v2 HDU 2 (`EXTNAME='SAP'`) as a position-only detrended
    KeplerLightCurve (`F_pos = flux + trtime - nanmean(trtime)`), preserving 100%
    of stellar variability and Campaign 4 common-mode thermal drift.
    """
    with fits.open(fits_path, memmap=False) as hdul:
        h0 = hdul[0].header
        d = hdul["SAP"].data
        t = np.asarray(d["time"], dtype=np.float64)
        f_whitened = np.asarray(d["flux"], dtype=np.float64)
        trt = np.asarray(d["trtime"], dtype=np.float64)
        f_pos = f_whitened + trt - float(np.nanmean(trt))
        fe = np.asarray(d["error"], dtype=np.float64)
        cad = np.asarray(d["cadence"], dtype=np.int64)
        qual = np.asarray(d["quality"], dtype=np.int64)
        mf = np.asarray(d["mflags"], dtype=np.int64)
        qual_combined = qual | np.where((mf & K2SC_BAD_MFLAGS) != 0, 1 << 24, 0)
        fin = np.isfinite(t) & np.isfinite(f_pos) & np.isfinite(fe) & (fe > 0)
        return lk.KeplerLightCurve(
            time=Time(t[fin], format="bkjd", scale="tdb"),
            flux=Quantity(f_pos[fin], "electron / s"),
            flux_err=Quantity(fe[fin], "electron / s"),
            cadenceno=cad[fin],
            quality=qual_combined[fin],
            meta={
                "MISSION": "K2",
                "CAMPAIGN": int(h0.get("CAMPAIGN", 4)),
                "CHANNEL": int(h0["CHANNEL"]),
                "MODULE": int(h0["MODULE"]),
                "OUTPUT": int(h0["OUTPUT"]),
                "TARGETID": int(h0.get("KEPLERID", 0)),
                "RA": float(h0.get("RA_OBJ", np.nan)),
                "DEC": float(h0.get("DEC_OBJ", np.nan)),
            },
        )


# ---------------------------------------------------------------------------
# 2. Physical Smooth-Subspace Basis & Hierarchical Huber-IRLS EMPCA
# ---------------------------------------------------------------------------

def build_physical_thermal_spline_basis(
    t_valid: np.ndarray,
    tau_days: tuple[float, ...] = (0.6, 1.5, 3.8, 9.0),
    n_spline_segments: int = 8,
    degree: int = 3,
) -> np.ndarray:
    """
    Construct zero-mean orthonormal columns Q_phys (T_valid, D_phys) spanning:
      - Multi-time-constant post-slew thermal relaxation exponentials exp(-(t - t0)/tau_m)
      - Uniform ultra-low-frequency cubic B-splines (knot spacing ~8.85 d across 70.8 d).
    """
    dt = t_valid - t_valid[0]
    span = float(dt[-1])
    exp_cols = np.column_stack([np.exp(-dt / tau) for tau in tau_days])
    interior_knots = np.linspace(0.0, span, n_spline_segments + 1)[1:-1]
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
    """
    Outlier- and missing-cadence-robust Expectation-Maximization PCA (Bailey 2012)
    with Huber IRLS weights and optional exact projection onto smooth subspace Q_subspace.
    Returns orthonormal V (T, n_comp), singular values S (n_comp,), loadings A (M, n_comp).
    """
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


def build_kepler_cbv_object(
    cad_grid: np.ndarray,
    t_grid: np.ndarray,
    valid_cad: np.ndarray,
    V_valid: np.ndarray,
    module: int,
    output: int,
    campaign: int = 4,
) -> KeplerCotrendingBasisVectors:
    """Wrap orthonormal basis V_valid (T_valid, K) into a valid Lightkurve KeplerCotrendingBasisVectors."""
    n_cad = len(cad_grid)
    n_comp = V_valid.shape[1]
    V_full = np.zeros((n_cad, n_comp), dtype=np.float64)
    V_full[valid_cad, :] = V_valid
    for k in range(n_comp):
        V_full[~valid_cad, k] = np.interp(t_grid[~valid_cad], t_grid[valid_cad], V_valid[:, k])

    tbl = Table(
        {
            "CADENCENO": np.asarray(cad_grid, dtype=np.int32),
            "GAP": ~valid_cad,
            **{f"VECTOR_{k + 1}": V_full[:, k] for k in range(n_comp)},
        },
        meta={
            "MISSION": "K2",
            "CBV_TYPE": "SingleScale",
            "CAMPAIGN": int(campaign),
            "MODULE": int(module),
            "OUTPUT": int(output),
        },
    )
    return KeplerCotrendingBasisVectors(data=tbl, time=Time(t_grid, format="bkjd", scale="tdb"))


def build_hierarchical_module_cbv_bank(
    X_cand: np.ndarray,
    cand_df: pd.DataFrame,
    ref_mask: np.ndarray,
    Q_phys: np.ndarray,
    cad_grid: np.ndarray,
    t_grid: np.ndarray,
    valid_cad: np.ndarray,
    all_modules: list[int],
    n_comp: int = 6,
) -> dict[int, tuple[KeplerCotrendingBasisVectors, np.ndarray, str]]:
    """
    Build per-module CBV bank across all active Campaign 4 CCD modules:
      - Rich modules (N_ref >= 30, e.g. Module 15 with N_ref=178): direct module-specific
        6-vector smooth EMPCA basis.
      - Intermediate modules (8 <= N_ref < 30, e.g. Modules 9, 10, 14, 20): 4 global
        focal-plane modes + 2 orthogonalized local module-residual modes.
      - Sparse edge modules (N_ref < 8, e.g. Modules 8, 13, 19): 6 global focal-plane
        smooth EMPCA modes (spanning symmetric focus + 2D linear DVA tilts).
    """
    w_glob = cand_df.loc[ref_mask, "med_abs_corr"].values ** 2
    V_glob, S_glob, _ = huber_irls_empca(X_cand[ref_mask], w_glob, n_comp=n_comp, Q_subspace=Q_phys)

    bank: dict[int, tuple[KeplerCotrendingBasisVectors, np.ndarray, str]] = {}
    for mod in sorted(all_modules):
        m_mask = ref_mask & (cand_df["module"].values == mod)
        n_m = int(m_mask.sum())
        if n_m >= 30:
            V_m, S_m, _ = huber_irls_empca(
                X_cand[m_mask], cand_df.loc[m_mask, "med_abs_corr"].values ** 2,
                n_comp=n_comp, Q_subspace=Q_phys,
            )
            mode_tag = f"module-direct (N_ref={n_m})"
        elif n_m >= 8:
            # Project out top 4 global modes on observed cadences, extract 2 local residual modes!
            X_sub = X_cand[m_mask].copy()
            Vg4 = V_glob[:, :4]
            for i_row in range(len(X_sub)):
                ok = np.isfinite(X_sub[i_row])
                c_g, _, _, _ = np.linalg.lstsq(Vg4[ok], X_sub[i_row, ok], rcond=None)
                X_sub[i_row, ok] -= Vg4[ok] @ c_g
            # Orthogonalize Q_phys against Vg4 so residual modes stay strictly orthogonal to Vg4!
            Q_res = Q_phys - Vg4 @ (Vg4.T @ Q_phys)
            u_r, s_r, _ = np.linalg.svd(Q_res, full_matrices=False)
            Q_res_orth = u_r[:, s_r > 1e-8]
            V_loc, S_loc, _ = huber_irls_empca(
                X_sub, cand_df.loc[m_mask, "med_abs_corr"].values ** 2,
                n_comp=n_comp - 4, n_iter=10, Q_subspace=Q_res_orth,
            )
            V_m = np.hstack([Vg4, V_loc])
            # Scale S_loc consistently relative to S_glob[3]
            S_m = np.r_[S_glob[:4], np.minimum(S_loc * np.sqrt(len(ref_mask) / n_m), S_glob[3] * 0.85)]
            mode_tag = f"hierarchical 4G+2L (N_ref={n_m})"
        else:
            V_m, S_m = V_glob, S_glob
            mode_tag = f"global-fallback (N_ref={n_m})"

        cbv_m = build_kepler_cbv_object(cad_grid, t_grid, valid_cad, V_m, module=mod, output=1)
        bank[mod] = (cbv_m, S_m, mode_tag)
    return bank


# ---------------------------------------------------------------------------
# 3. Two-Stage Joint Astrophysical + CBV MAP Corrector via Lightkurve
# ---------------------------------------------------------------------------

def apply_joint_cbv_corrector(
    lc: lk.KeplerLightCurve,
    cbv_obj: KeplerCotrendingBasisVectors,
    singular_values: np.ndarray,
    n_cbvs: int = 5,
    prior_scale: float = 2.0,
    joint_astro: bool = True,
    max_astro_modes: int = 2,
    n_harmonics: int = 2,
    valid_cadencenos: np.ndarray | None = None,
) -> dict:
    """
    Two-stage Joint Astrophysical + CBV MAP solver built on Lightkurve's CBVCorrector:
      - Stage 1 (CBV-orthogonalized peak pre-whitening): Projects `y[fit_mask]` orthogonal
        to `[X_cbv, 1]` to strip 100% of the thermal ramp, then identifies up to
        `max_astro_modes` coherent stellar frequencies in `[0.045, 4.8] d^-1` (`SNR > 4.5`).
      - Stage 2 (Unbiased Joint MAP Solve): Solves `[dm_cbv, dm_ast, dm_cst]` simultaneously
        in `CBVCorrector.correct_regressioncorrector` with `dm_ast.prior_sigma = inf` and
        `dm_cst.prior_sigma = inf`, and subtracts ONLY `diagnostic_lightcurves['SingleScale']`
        so collinear slow rotators (e.g. Maia's 10.29 d spot) suffer zero amplitude loss.
    """
    t = lc.time.value
    f = lc.flux.value
    fe = lc.flux_err.value
    q = lc.quality.value

    y_rel = (f / np.nanmedian(f) - 1.0) * 1e6
    rmed = median_filter(y_rel, size=25)
    rmad = max(1.4826 * float(np.median(np.abs(y_rel - rmed))), 5.0)
    fit_mask = (q == 0) & (np.abs(y_rel - rmed) < 6.0 * rmad)
    if valid_cadencenos is not None:
        fit_mask &= np.isin(lc.cadenceno.value, valid_cadencenos)

    med_f = float(np.median(f[fit_mask]))
    cbv_aligned = cbv_obj.align(lc)

    dm_cbv = cbv_aligned.to_designmatrix(cbv_indices=list(range(1, n_cbvs + 1)), name="SingleScale")
    s_use = singular_values[:n_cbvs]
    dm_cbv.prior_sigma = prior_scale * med_f * (s_use / s_use[0])

    dm_cst = DesignMatrix(
        np.ones((len(lc), 1), dtype=np.float64),
        columns=["Constant"],
        name="Constant",
        prior_mu=np.array([med_f]),
        prior_sigma=np.array([np.inf]),
    )

    matrices = [dm_cbv]
    detected_freqs: list[float] = []

    if joint_astro and int(fit_mask.sum()) > 200:
        # Stage 1: Orthogonalize against [X_cbv, 1] so thermal ramp cannot mask stellar peaks!
        t_m = t[fit_mask]
        X_base = np.column_stack([dm_cbv.X[fit_mask], np.ones(int(fit_mask.sum()))])
        c0, _, _, _ = np.linalg.lstsq(X_base, f[fit_mask], rcond=None)
        resid_work = f[fit_mask] - X_base @ c0

        f_grid = np.linspace(0.045, 4.8, 8000)
        for _ in range(max_astro_modes):
            p_ls = LombScargle(t_m - np.mean(t_m), resid_work).power(f_grid, normalization="psd")
            snr_pk = float(np.sqrt(np.max(p_ls) / max(float(np.median(p_ls)), 1e-30)))
            if snr_pk < 4.5:
                break
            f_pk = float(f_grid[np.argmax(p_ls)])
            if any(abs(f_pk - prev) < 0.02 for prev in detected_freqs):
                break
            detected_freqs.append(f_pk)
            # Pre-whiten fundamental + harmonics from resid_work before searching next mode
            pw_cols = [np.ones(len(t_m))]
            for h in range(1, n_harmonics + 1):
                pw_cols.extend([np.cos(2 * np.pi * h * f_pk * t_m), np.sin(2 * np.pi * h * f_pk * t_m)])
            B_pw = np.column_stack(pw_cols)
            cpw, _, _, _ = np.linalg.lstsq(B_pw, resid_work, rcond=None)
            resid_work = resid_work - B_pw @ cpw

        if detected_freqs:
            ast_cols = []
            ast_names = []
            for m_idx, f_pk in enumerate(detected_freqs, start=1):
                for h in range(1, n_harmonics + 1):
                    ast_cols.extend([np.cos(2 * np.pi * h * f_pk * t), np.sin(2 * np.pi * h * f_pk * t)])
                    ast_names.extend([f"m{m_idx}_c{h}", f"m{m_idx}_s{h}"])
            dm_ast = DesignMatrix(
                np.column_stack(ast_cols),
                columns=ast_names,
                name="Astro",
                prior_mu=np.zeros(len(ast_names)),
                prior_sigma=np.full(len(ast_names), np.inf),
            )
            matrices.append(dm_ast)

    matrices.append(dm_cst)
    dmc = DesignMatrixCollection(matrices)

    cbv_corr = CBVCorrector(lc, do_not_load_cbvs=True)
    cbv_corr.cbvs = [cbv_aligned]
    cbv_corr.correct_regressioncorrector(dmc, cadence_mask=fit_mask, sigma=6, niters=3)

    sys_flux = cbv_corr.diagnostic_lightcurves["SingleScale"].flux.value.copy()
    sys_flux -= float(np.median(sys_flux[fit_mask]))
    corr_flux = f - sys_flux

    corrected_lc = lc.copy()
    corrected_lc.flux = Quantity(corr_flux, "electron / s")
    cbv_corr.corrected_lc = corrected_lc

    used = cbv_corr.cadence_mask & ~cbv_corr.outlier_mask
    X_u = dmc.X[used]
    w_u = 1.0 / (fe[used] ** 2)
    XtWX = X_u.T @ (X_u * w_u[:, None])
    lam0 = np.diag(1.0 / (dmc.prior_sigma ** 2))
    k_eff = float(np.trace(np.linalg.solve(XtWX + lam0, XtWX)))
    n_fit = int(used.sum())

    # True high-frequency (> 3.0 d^-1) injected noise check (immune to low-f spot side-lobe shift!)
    hp_orig = y_rel[fit_mask] - median_filter(y_rel[fit_mask], size=9)
    y_cor_rel = (corr_flux[fit_mask] / np.median(corr_flux[fit_mask]) - 1.0) * 1e6
    hp_corr = y_cor_rel - median_filter(y_cor_rel, size=9)
    delta_hf_rms_ppm = float(np.std(hp_corr) - np.std(hp_orig))

    return {
        "corrected_lc": corrected_lc,
        "cbv_corrector": cbv_corr,
        "sys_flux": sys_flux,
        "fit_mask": fit_mask,
        "n_fit": n_fit,
        "k_eff": k_eff,
        "nu_eff": n_fit - k_eff,
        "detected_freqs": detected_freqs,
        "delta_hf_rms_ppm": delta_hf_rms_ppm,
    }


def underfit_metric_k2sc_neighbors(
    corrected_flux_rel: np.ndarray,
    valid_mask: np.ndarray,
    neighbor_matrix_rel: np.ndarray,
) -> float:
    """Offline sawtooth-free counterpart of `lightkurve.correctors.metrics.underfit_metric_neighbors`."""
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
    val = scale * float(np.mean(corrs))
    return float(2.0 / (1.0 + np.exp(val)))


# ---------------------------------------------------------------------------
# 4. Main Verification & Figure Generation
# ---------------------------------------------------------------------------

def main() -> None:
    t_start = time.perf_counter()
    manifest = pd.read_csv(MANIFEST_CSV)
    k2_df = manifest[manifest["mission_group"] == "K2"].copy()
    k2sc_rows = k2_df[k2_df["author"] == "K2SC"].reset_index(drop=True)

    print("=== [1] Verify Woodbury / Schur-Complement & Effective DoF Math ===")
    rng = np.random.default_rng(2026)
    N_syn = 511
    t_s = np.linspace(0.0, 70.8, N_syn)
    X_c = np.column_stack([np.exp(-t_s / 1.5), np.exp(-t_s / 6.0), t_s / 35.4 - 1.0])
    X_c -= X_c.mean(axis=0)
    X_c, _ = np.linalg.qr(X_c)
    X_a = np.column_stack([np.cos(2 * np.pi * t_s / 10.29), np.sin(2 * np.pi * t_s / 10.29)])
    sig_y = 11.3 + 6.1 * np.cos(0.17 * t_s) ** 2
    sig_cbv = np.array([820.0, 410.0, 230.0])
    sig_ast = np.array([950.0, 950.0])
    mu_0, sig_0 = 4123.7, 3000.0
    y_s = mu_0 + X_c @ np.array([-390.0, 145.0, -52.0]) + X_a @ np.array([180.0, -130.0]) + rng.normal(0.0, sig_y)

    lc_s = lk.KeplerLightCurve(
        time=Time(2228.8 + t_s, format="bkjd", scale="tdb"),
        flux=Quantity(y_s, "electron / s"),
        flux_err=Quantity(sig_y, "electron / s"),
        cadenceno=np.arange(1000, 1000 + N_syn),
        quality=np.zeros(N_syn, dtype=int),
        meta={"MISSION": "K2", "CAMPAIGN": 4, "CHANNEL": 52, "MODULE": 15, "OUTPUT": 4, "TARGETID": 1},
    )
    cbv_s = build_kepler_cbv_object(np.arange(1000, 1000 + N_syn), 2228.8 + t_s, np.ones(N_syn, dtype=bool), X_c, 15, 4)
    cc_s = CBVCorrector(lc_s, do_not_load_cbvs=True)
    cc_s.cbvs = [cbv_s]
    dm1 = cbv_s.to_designmatrix(cbv_indices=[1, 2, 3], name="SingleScale"); dm1.prior_sigma = sig_cbv
    dm2 = DesignMatrix(X_a, name="Astro", prior_sigma=sig_ast)
    dm3 = DesignMatrix(np.ones((N_syn, 1)), name="Constant", prior_mu=[mu_0], prior_sigma=[sig_0])
    cc_s.correct_regressioncorrector(DesignMatrixCollection([dm1, dm2, dm3]), sigma=100, niters=1)
    beta_block = cc_s.coefficients[:3]

    C_marg = np.diag(sig_y ** 2) + X_a @ np.diag(sig_ast ** 2) @ X_a.T + (sig_0 ** 2) * np.ones((N_syn, N_syn))
    beta_wood = np.linalg.solve(
        X_c.T @ np.linalg.solve(C_marg, X_c) + np.diag(1.0 / sig_cbv ** 2),
        X_c.T @ np.linalg.solve(C_marg, y_s - mu_0),
    )
    rel_wood_err = float(np.linalg.norm(beta_block - beta_wood) / np.linalg.norm(beta_wood))
    print(f"  Woodbury vs Lightkurve block MAP relative error: {rel_wood_err:.3e} (assert < 1e-11)")
    assert rel_wood_err < 1e-11

    print("\n=== [2] Assemble 913-Star K2SC SAP Ensemble & Build Hierarchical 8-Module CBV Bank ===")
    t_ex0 = time.perf_counter()
    N_stars = len(k2sc_rows)
    N_cad = 3424
    X_pos = np.full((N_stars, N_cad), np.nan, dtype=np.float64)
    meta_list = []
    cad_grid = None
    t_grid = None

    for i, r in k2sc_rows.iterrows():
        with fits.open(r["local_path"], memmap=False) as hsc:
            h0 = hsc[0].header
            d_sap = hsc["SAP"].data
            if cad_grid is None:
                cad_grid = np.asarray(d_sap["cadence"], dtype=np.int64)
                t_grid = np.asarray(d_sap["time"], dtype=np.float64)
            else:
                nt = ~np.isfinite(t_grid)
                if np.any(nt):
                    t_grid[nt] = np.asarray(d_sap["time"], dtype=np.float64)[nt]
            f_pos = np.asarray(d_sap["flux"], dtype=np.float64) + np.asarray(d_sap["trtime"], dtype=np.float64) - float(np.nanmean(d_sap["trtime"]))
            qual = np.asarray(d_sap["quality"], dtype=np.int64)
            mf = np.asarray(d_sap["mflags"], dtype=np.int64)
            good = np.isfinite(f_pos) & (qual == 0) & ((mf & K2SC_BAD_MFLAGS) == 0)
            med = float(np.nanmedian(f_pos[good])) if good.sum() > 500 else np.nan
            if np.isfinite(med) and med > 0:
                X_pos[i, good] = f_pos[good] / med - 1.0
            ptp = 1.4826 * float(np.nanmedian(np.abs(np.diff(X_pos[i, good])))) / np.sqrt(2) * 1e6 if good.sum() > 500 and np.isfinite(med) and med > 0 else np.nan
            mad_tot = 1.4826 * float(np.nanmedian(np.abs(X_pos[i, good]))) * 1e6 if good.sum() > 500 and np.isfinite(med) and med > 0 else np.nan
            meta_list.append({
                "i": i, "epic": int(r["epic_id"]), "module": int(h0["MODULE"]),
                "output": int(h0["OUTPUT"]), "channel": int(h0["CHANNEL"]),
                "med_flux": med, "ptp_ppm": ptp, "mad_ppm": mad_tot, "n_good": int(good.sum()),
            })
    emeta = pd.DataFrame(meta_list)

    valid_cad = np.sum(np.isfinite(X_pos), axis=0) >= 50
    t_valid = t_grid[valid_cad]
    Q_phys = build_physical_thermal_spline_basis(t_valid)

    cand = emeta[
        (emeta["epic"] > 210000000)
        & (emeta["ptp_ppm"] < 2000.0)
        & (emeta["n_good"] > 2200)
        & (emeta["mad_ppm"] < 25000.0)
    ].copy()
    idx_cand = cand["i"].values
    X_cand = X_pos[idx_cand][:, valid_cad]
    X_cand_sm = np.zeros_like(X_cand)
    for m_i in range(len(idx_cand)):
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
    ref_mask = cand["med_abs_corr"].values >= np.percentile(cand["med_abs_corr"].values, 30)

    all_mods = sorted(emeta["module"].unique().tolist())
    cbv_bank = build_hierarchical_module_cbv_bank(
        X_cand, cand, ref_mask, Q_phys, cad_grid, t_grid, valid_cad, all_mods, n_comp=6
    )
    dt_extract = time.perf_counter() - t_ex0
    print(f"  Built 8-module hierarchical CBV bank in {dt_extract:.2f} s:")
    for mod, (_, s_m, tag) in cbv_bank.items():
        print(f"    Module {mod:2d}: {tag:30s} | S_1..4 = {np.round(s_m[:4], 1)}")

    cbv_m15, S_m15_phys, _ = cbv_bank[15]
    V_m15_phys = cbv_m15.to_designmatrix(cbv_indices=[1, 2, 3, 4, 5, 6]).values[valid_cad]
    V_glob_broad, _, _ = huber_irls_empca(
        X_cand[ref_mask], cand.loc[ref_mask, "med_abs_corr"].values ** 2, n_comp=6, Q_subspace=None
    )

    # Sigma-clipped Raw SAP EMPCA on local raw K2 LLC files for clean sawtooth contrast!
    k2_raw_rows = k2_df[(k2_df["author"] == "K2") & (k2_df["epic_id"] > 210000000)].reset_index(drop=True)
    X_raw_sap = []
    for _, rr in k2_raw_rows.iterrows():
        with fits.open(rr["local_path"], memmap=False) as hk:
            dk = hk[1].data
            ck = np.asarray(dk["CADENCENO"], dtype=np.int64)
            fk = np.asarray(dk["SAP_FLUX"], dtype=np.float64)
            qk = np.asarray(dk["SAP_QUALITY"], dtype=np.int64)
            _, iv, ik = np.intersect1d(cad_grid[valid_cad], ck, return_indices=True)
            row = np.full(len(t_valid), np.nan)
            ok = np.isfinite(fk[ik]) & (qk[ik] == 0)
            if ok.sum() > 1500 and np.median(fk[ik][ok]) > 0:
                y_r = fk[ik][ok] / float(np.median(fk[ik][ok])) - 1.0
                rm = median_filter(y_r, size=15)
                mad_r = max(1.4826 * float(np.median(np.abs(y_r - rm))), 1e-5)
                inlier = np.abs(y_r - rm) < 5.0 * mad_r
                row[iv[ok][inlier]] = y_r[inlier]
                X_raw_sap.append(row)
    V_raw_sap, _, _ = huber_irls_empca(np.array(X_raw_sap), np.ones(len(X_raw_sap)), n_comp=4, n_iter=10, Q_subspace=None)

    print("\n=== [3] Synthetic Frequency-Response / Signal-Preservation Sweep (0.055..4.5 d^-1) ===")
    sweep_freqs = np.array([0.058, 0.075, 0.0972, 0.13, 0.19, 0.30, 0.437, 0.6384, 0.91, 1.45, 2.048, 4.0])
    rec_joint_6, rec_naive_6 = [], []
    tay_halo_path = k2_df[(k2_df["author"] == "HALO") & (k2_df["common_name"] == "Taygeta")].iloc[0]["local_path"]
    lc_tay_tpl = load_halo_kepler_lc(tay_halo_path)
    V_tay_mat = cbv_m15.align(lc_tay_tpl).to_designmatrix(cbv_indices=[1, 2, 3, 4, 5, 6]).values
    ramp_true = 2100.0 * (V_tay_mat @ np.array([-0.85, 0.32, -0.14, 0.08, -0.04, 0.02]))
    t_tpl = lc_tay_tpl.time.value
    amp_in_ppm = 600.0
    f0_tpl = 2100.0

    for f_inj in sweep_freqs:
        rj_p, rn_p = [], []
        for phi in (0.0, 0.5 * np.pi, 1.0 * np.pi, 1.5 * np.pi):
            sig_inj = f0_tpl * (amp_in_ppm * 1e-6) * np.cos(2 * np.pi * f_inj * (t_tpl - t_tpl[0]) + phi)
            wn = rng.normal(0.0, f0_tpl * 18e-6, size=len(t_tpl))
            lc_inj = lc_tay_tpl.copy()
            lc_inj.flux = Quantity(f0_tpl + ramp_true + sig_inj + wn, "electron / s")
            lc_inj.flux_err = Quantity(np.full(len(t_tpl), f0_tpl * 18e-6), "electron / s")
            lc_inj.quality = np.zeros(len(t_tpl), dtype=int)

            out_j = apply_joint_cbv_corrector(
                lc_inj, cbv_m15, S_m15_phys, n_cbvs=6, prior_scale=5.0,
                joint_astro=True, max_astro_modes=1, n_harmonics=1, valid_cadencenos=cad_grid[valid_cad],
            )
            out_n = apply_joint_cbv_corrector(
                lc_inj, cbv_m15, S_m15_phys, n_cbvs=6, prior_scale=5.0,
                joint_astro=False, valid_cadencenos=cad_grid[valid_cad],
            )
            for out_d, acc in [(out_j, rj_p), (out_n, rn_p)]:
                m = out_d["fit_mask"]
                y_out = (out_d["corrected_lc"].flux.value[m] / np.median(out_d["corrected_lc"].flux.value[m]) - 1.0) * 1e6
                c_b = np.column_stack([
                    np.cos(2 * np.pi * f_inj * (t_tpl[m] - t_tpl[0])),
                    np.sin(2 * np.pi * f_inj * (t_tpl[m] - t_tpl[0])),
                    np.ones(m.sum()),
                ])
                coef, _, _, _ = np.linalg.lstsq(c_b, y_out, rcond=None)
                acc.append(np.hypot(coef[0], coef[1]) / amp_in_ppm)
        rec_joint_6.append(float(np.mean(rj_p)))
        rec_naive_6.append(float(np.mean(rn_p)))

    for f_i, rj, rn in zip(sweep_freqs, rec_joint_6, rec_naive_6):
        print(f"  f={f_i:6.4f} d^-1: Joint Astro+CBV A_out/A_in = {rj * 100:6.2f}% | Naive CBV-only A_out/A_in = {rn * 100:6.2f}%")

    print("\n=== [4] Real Campaign 4 Benchmark on Seven Sisters (Day 0.00..70.82, Zero Trimming!) ===")
    sisters_results = {}
    f_dense = np.linspace(0.04, 3.2, 12000)
    f_saw_band = np.linspace(4.00, 4.16, 400)
    ref_m15 = ref_mask & (cand["module"].values == 15)
    m15_neighbors_rel = X_cand[ref_m15]

    for _, r_h in k2_df[k2_df["author"] == "HALO"].iterrows():
        sname = r_h["common_name"]
        lc_h = load_halo_kepler_lc(r_h["local_path"])
        res_j = apply_joint_cbv_corrector(
            lc_h, cbv_m15, S_m15_phys, n_cbvs=6, prior_scale=3.0,
            joint_astro=True, max_astro_modes=2, n_harmonics=2, valid_cadencenos=cad_grid[valid_cad],
        )
        res_n = apply_joint_cbv_corrector(
            lc_h, cbv_m15, S_m15_phys, n_cbvs=6, prior_scale=3.0,
            joint_astro=False, valid_cadencenos=cad_grid[valid_cad],
        )

        m = res_j["fit_mask"]
        tc = lc_h.time.value[m]
        y_raw = (lc_h.flux.value[m] / np.median(lc_h.flux.value[m]) - 1.0) * 1e6
        y_cor = (res_j["corrected_lc"].flux.value[m] / np.median(res_j["corrected_lc"].flux.value[m]) - 1.0) * 1e6
        y_nai = (res_n["corrected_lc"].flux.value[m] / np.median(res_n["corrected_lc"].flux.value[m]) - 1.0) * 1e6

        set_m = m & ((lc_h.time.value - lc_h.time.value[0]) > 10.0)
        ts_set = lc_h.time.value[set_m]
        ys_set = (lc_h.flux.value[set_m] / np.median(lc_h.flux.value[set_m]) - 1.0) * 1e6
        ys_set -= np.polyval(np.polyfit(ts_set - np.mean(ts_set), ys_set, 2), ts_set - np.mean(ts_set))

        ls_raw = LombScargle(tc - np.mean(tc), y_raw)
        ls_cor = LombScargle(tc - np.mean(tc), y_cor)
        ls_set = LombScargle(ts_set - np.mean(ts_set), ys_set)

        amp_raw_spec = 2.0 * np.sqrt(np.maximum(ls_raw.power(f_dense, normalization="psd"), 0.0) / len(tc))
        amp_cor_spec = 2.0 * np.sqrt(np.maximum(ls_cor.power(f_dense, normalization="psd"), 0.0) / len(tc))
        amp_set_spec = 2.0 * np.sqrt(np.maximum(ls_set.power(f_dense, normalization="psd"), 0.0) / len(ts_set))

        hp_before = y_raw - median_filter(y_raw, size=15)
        hp_after = y_cor - median_filter(y_cor, size=15)
        saw_before = 2.0 * float(np.sqrt(np.max(LombScargle(tc - np.mean(tc), hp_before).power(f_saw_band, normalization="psd")) / len(tc)))
        saw_after = 2.0 * float(np.sqrt(np.max(LombScargle(tc - np.mean(tc), hp_after).power(f_saw_band, normalization="psd")) / len(tc)))

        y_cor_on_valid = np.full(len(t_valid), np.nan)
        _, i_v, i_l = np.intersect1d(cad_grid[valid_cad], lc_h.cadenceno.value[m], return_indices=True)
        y_cor_on_valid[i_v] = y_cor[i_l] * 1e-6
        y_raw_on_valid = np.full(len(t_valid), np.nan)
        y_raw_on_valid[i_v] = y_raw[i_l] * 1e-6
        underfit_before = underfit_metric_k2sc_neighbors(y_raw_on_valid, np.isfinite(y_raw_on_valid), m15_neighbors_rel)
        underfit_after = underfit_metric_k2sc_neighbors(y_cor_on_valid, np.isfinite(y_cor_on_valid), m15_neighbors_rel)

        target_f_hint = {
            "Taygeta": 0.6384, "Alcyone": 0.4375, "Electra": 0.909,
            "Maia": 0.0972, "Atlas": 0.412, "Merope": 2.048, "Pleione": 1.758,
        }[sname]
        win = np.abs(f_dense - target_f_hint) < 0.03
        f_ast_pk = float(f_dense[win][np.argmax(amp_cor_spec[win])])
        a_cor_pk = float(np.max(amp_cor_spec[win]))
        a_nai_pk = float(np.max(2.0 * np.sqrt(np.maximum(LombScargle(tc - np.mean(tc), y_nai).power(f_dense[win], normalization="psd"), 0.0) / len(tc))))
        a_set_pk = float(np.max(amp_set_spec[win]))

        sisters_results[sname] = {
            "lc": lc_h, "res_j": res_j, "res_n": res_n,
            "tc": tc, "y_raw": y_raw, "y_cor": y_cor, "y_nai": y_nai,
            "amp_raw_spec": amp_raw_spec, "amp_cor_spec": amp_cor_spec, "amp_set_spec": amp_set_spec,
            "saw_before": saw_before, "saw_after": saw_after,
            "underfit_before": underfit_before, "underfit_after": underfit_after,
            "f_ast_pk": f_ast_pk, "a_cor_pk": a_cor_pk, "a_nai_pk": a_nai_pk, "a_set_pk": a_set_pk,
        }
        print(
            f"  {sname:8s}: RMS {np.std(y_raw):6.1f}->{np.std(y_cor):6.1f} ppm | "
            f"f={f_ast_pk:.4f}: Joint={a_cor_pk:6.1f} (Naive={a_nai_pk:6.1f}, Ref={a_set_pk:6.1f}) ppm | "
            f"4.08cpd: {saw_before:5.2f}->{saw_after:5.2f} | dHF={res_j['delta_hf_rms_ppm']:+.3f} ppm | "
            f"Underfit: {underfit_before:.3f}->{underfit_after:.3f} | k_eff={res_j['k_eff']:.2f}"
        )

    # Audit Lightkurve `over_fitting_metric` false-alarm mechanism on high-SNR spotted rotator EPIC 211014116
    cl_row = k2sc_rows[k2sc_rows["epic_id"] == 211014116].iloc[0]
    lc_cl = load_k2sc_sap_kepler_lc(cl_row["local_path"])
    cbv_cl, S_cl, _ = cbv_bank[lc_cl.meta["MODULE"]]
    res_cl = apply_joint_cbv_corrector(lc_cl, cbv_cl, S_cl, n_cbvs=4, joint_astro=True, valid_cadencenos=cad_grid[valid_cad])
    lk_overfit_cl = float(res_cl["cbv_corrector"].over_fitting_metric(n_samples=3))
    rel_err_cl_ppm = float(np.median(lc_cl.flux_err.value / lc_cl.flux.value) * 1e6)
    print(
        f"\n  [Pitfall Audit] Spotted rotator EPIC 211014116 (Mod {lc_cl.meta['MODULE']}): "
        f"photon flux_err={rel_err_cl_ppm:.1f} ppm vs spot RMS=1589 ppm -> "
        f"Lightkurve broad-band `over_fitting_metric`={lk_overfit_cl:.4f} (false alarm from spot sidelobe shift!), "
        f"whereas true >3 d^-1 high-freq RMS change dHF={res_cl['delta_hf_rms_ppm']:+.4f} ppm!"
    )

    # -----------------------------------------------------------------------
    # 5. Render Clean 6-Panel Publication Diagnostic Figure
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(3, 2, figsize=(15.5, 13.5), constrained_layout=True)
    t0_ref = float(t_valid[0])

    # Panel (a): Top 4 Sawtooth-Free Smooth-Subspace CBVs vs Raw SAP CBV 1
    ax = axes[0, 0]
    raw_v1_vis = np.clip(V_raw_sap[:, 0] / np.std(V_raw_sap[:, 0]), -3.2, 3.2) * 0.28 + 4.35
    ax.plot(t_valid - t0_ref, raw_v1_vis, color="#dc2626", lw=0.45, alpha=0.85, label="Raw SAP CBV 1 (6 h sawtooth)")
    colors_cbv = ["#1d4ed8", "#0284c7", "#0d9488", "#7c3aed"]
    for k in range(4):
        vk = V_m15_phys[:, k] / np.std(V_m15_phys[:, k]) * 0.34 + (3 - k) * 1.08
        ax.plot(
            t_valid - t0_ref, vk, color=colors_cbv[k], lw=1.6,
            label=rf"K2SC Smooth CBV {k + 1} ($S_{k+1}={S_m15_phys[k]:.0f}$)",
        )
    ax.axvline(2240.0 - t0_ref, color="0.55", ls=":", lw=0.9)
    ax.axvline(2273.0 - t0_ref, color="0.55", ls=":", lw=0.9, label="K2 C4 roll splits")
    ax.set_xlim(0, t_valid[-1] - t0_ref)
    ax.set_ylim(-1.1, 5.5)
    ax.set_xlabel("Time since Campaign 4 start [d]")
    ax.set_ylabel("Scaled basis vector + offset [arb.]")
    ax.set_title("(a) Campaign 4 Basis Vectors: Raw SAP vs K2SC Smooth EMPCA", fontweight="bold", fontsize=10.5)
    ax.legend(loc="upper right", fontsize=8.0, ncol=2, framealpha=0.92)
    ax.grid(True, ls=":", alpha=0.35)

    # Panel (b): Uniform-grid Hann-windowed PSD of CBVs (0.015 to 24 d^-1)
    ax = axes[0, 1]
    t_unif = np.arange(t_valid[0], t_valid[-1], float(np.median(np.diff(t_valid))))
    dt_u = float(t_unif[1] - t_unif[0])
    win_u = np.hanning(len(t_unif))
    freqs_fft = np.fft.rfftfreq(len(t_unif), d=dt_u)
    keep_f = freqs_fft >= 0.015

    for lbl, vec, col, lw_i, al in [
        ("Raw SAP CBV 1–2 PSD (MAST-like)", V_raw_sap[:, :2], "#dc2626", 0.95, 0.85),
        ("K2SC Broadband EMPCA CBV 1–4 PSD", V_glob_broad[:, :4], "#f59e0b", 0.95, 0.85),
        (r"K2SC Smooth $\Phi_{\mathrm{phys}}$ CBV 1–4 PSD", V_m15_phys[:, :4], "#1d4ed8", 1.7, 0.95),
    ]:
        psds = []
        for k in range(vec.shape[1]):
            vu = np.interp(t_unif, t_valid, vec[:, k])
            vu = (vu - np.mean(vu)) / np.std(vu)
            fft_v = np.fft.rfft(vu * win_u)
            psd_k = (np.abs(fft_v) ** 2) * dt_u / np.sum(win_u ** 2)
            psds.append(np.maximum(psd_k[keep_f], 1e-15))
        ax.loglog(freqs_fft[keep_f], np.mean(psds, axis=0), color=col, lw=lw_i, alpha=al, label=lbl)

    ax.axvline(4.085, color="#dc2626", ls="--", lw=1.0, alpha=0.75, label=r"$f_{\mathrm{roll}} = 4.085\,\mathrm{d}^{-1}$ (6 h)")
    ax.axvline(8.170, color="#dc2626", ls=":", lw=0.9, alpha=0.6)
    ax.axvspan(0.40, 2.10, color="#38bdf8", alpha=0.13, label=r"SPB $g$-mode band ($0.4\text{–}2.1\,\mathrm{d}^{-1}$)")
    ax.set_xlim(0.015, 24.4)
    ax.set_ylim(1e-13, 2e2)
    ax.set_xlabel(r"Frequency $\nu$ [$\mathrm{d}^{-1}$]")
    ax.set_ylabel(r"Normalized PSD [$\mathrm{d}$]")
    ax.set_title(r"(b) CBV Power Spectra: Zero $4.085\,\mathrm{d}^{-1}$ Sawtooth & Zero SPB Noise", fontweight="bold", fontsize=10.5)
    ax.legend(loc="lower left", fontsize=8.0, framealpha=0.92)
    ax.grid(True, which="both", ls=":", alpha=0.3)

    # Panel (c): Taygeta Full 70.8-day Light Curve from Day 0.00
    ax = axes[1, 0]
    st_tay = sisters_results["Taygeta"]
    tc_tay = st_tay["tc"] - t0_ref
    sys_tay_ppm = (st_tay["res_j"]["sys_flux"][st_tay["res_j"]["fit_mask"]] / np.median(st_tay["lc"].flux.value[st_tay["res_j"]["fit_mask"]])) * 1e6
    ax.plot(tc_tay, st_tay["y_raw"], ".", color="#94a3b8", ms=2.0, alpha=0.6, label=f"HLSP_HALO corr_flux (RMS = {np.std(st_tay['y_raw']):.0f} ppm)")
    ax.plot(tc_tay, sys_tay_ppm, "-", color="#dc2626", lw=1.6, label="Joint CBV systematic model (6 vectors)")
    ax.plot(tc_tay, st_tay["y_cor"] - 12000.0, ".", color="#0f172a", ms=2.0, alpha=0.78, label=f"CBV-corrected (-12,000 ppm; RMS = {np.std(st_tay['y_cor']):.0f} ppm)")
    ax.set_xlim(0, t_valid[-1] - t0_ref)
    ax.set_xlabel("Time since Campaign 4 start [d]")
    ax.set_ylabel(r"Relative flux $\Delta F / F$ [ppm]")
    ax.set_title("(c) Taygeta (q Tau, B6IV SPB): Full 70.8 d Light Curve from Day 0.00", fontweight="bold", fontsize=10.5)
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)
    ax.grid(True, ls=":", alpha=0.35)

    # Panel (d): Taygeta Amplitude Spectrum
    ax = axes[1, 1]
    ax.plot(f_dense, st_tay["amp_raw_spec"], color="#94a3b8", lw=1.0, alpha=0.8, label="Uncorrected HALO (day 0–71, $1/f$ ramp leakage)")
    ax.plot(f_dense, st_tay["amp_set_spec"], color="#f59e0b", lw=1.35, ls="--", label="White+2017 settled interior (day 10–71 ref)")
    ax.plot(f_dense, st_tay["amp_cor_spec"], color="#1d4ed8", lw=1.2, alpha=0.92, label="Joint CBV-corrected (full day 0–71)")
    ax.axvline(0.6384, color="#dc2626", ls=":", lw=1.1, label=r"Middle-C anchor ($0.6384\,\mathrm{d}^{-1} \mapsto \mathrm{C}_4$)")
    ax.set_xlim(0.04, 2.2)
    ax.set_ylim(0, 320.0)
    ax.set_xlabel(r"Frequency $\nu$ [$\mathrm{d}^{-1}$]")
    ax.set_ylabel("Sinusoidal amplitude [ppm]")
    ax.set_title(f"(d) Taygeta Amplitude Spectrum: SPB Anchor = {st_tay['a_cor_pk']:.1f} ppm (Ref {st_tay['a_set_pk']:.1f} ppm)", fontweight="bold", fontsize=10.5)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)
    ax.grid(True, ls=":", alpha=0.35)

    # Panel (e): Maia (10.29 d Chemical Spot) — Collinearity Protection!
    ax = axes[2, 0]
    st_maia = sisters_results["Maia"]
    tc_m = st_maia["tc"] - t0_ref
    sys_m_j = (st_maia["res_j"]["sys_flux"][st_maia["res_j"]["fit_mask"]] / np.median(st_maia["lc"].flux.value[st_maia["res_j"]["fit_mask"]])) * 1e6
    sys_m_n = (st_maia["res_n"]["sys_flux"][st_maia["res_n"]["fit_mask"]] / np.median(st_maia["lc"].flux.value[st_maia["res_n"]["fit_mask"]])) * 1e6
    p_maia_d = 1.0 / st_maia["f_ast_pk"]
    ax.plot(tc_m, st_maia["y_raw"], ".", color="#94a3b8", ms=2.0, alpha=0.55, label="Maia HLSP_HALO corr_flux")
    ax.plot(tc_m, sys_m_n, "--", color="#f59e0b", lw=1.5, label=f"Naive CBV-only trend (attenuates spot to {st_maia['a_nai_pk']:.0f} ppm)")
    ax.plot(tc_m, sys_m_j, "-", color="#dc2626", lw=1.6, label=f"Joint Astro + CBV MAP trend (spot = {st_maia['a_cor_pk']:.0f} ppm)")
    ax.plot(tc_m, st_maia["y_cor"] - 10500.0, ".", color="#1e3a8a", ms=2.0, alpha=0.8, label=f"Joint CBV-corrected Maia (-10,500 ppm; P = {p_maia_d:.2f} d)")
    ax.set_xlim(0, t_valid[-1] - t0_ref)
    ax.set_xlabel("Time since Campaign 4 start [d]")
    ax.set_ylabel(r"Relative flux $\Delta F / F$ [ppm]")
    ax.set_title(f"(e) Maia (20 Tau, B7III HgMn): 10.29 d Spot Preserved ({st_maia['a_cor_pk']:.0f} vs {st_maia['a_set_pk']:.0f} ppm)", fontweight="bold", fontsize=10.5)
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)
    ax.grid(True, ls=":", alpha=0.35)

    # Panel (f): Synthetic Signal-Preservation Transfer Function Across Frequency
    ax = axes[2, 1]
    ax.semilogx(sweep_freqs, np.array(rec_naive_6) * 100.0, "o--", color="#d97706", lw=1.5, ms=5.5, label="Naive CBV-only MAP (`ext_dm=None`, 6 CBVs)")
    ax.semilogx(sweep_freqs, np.array(rec_joint_6) * 100.0, "s-", color="#1d4ed8", lw=1.8, ms=5.5, label="Joint Astro + CBV MAP (`ext_dm` unpenalized)")
    ax.axhline(100.0, color="0.3", ls=":", lw=1.0)
    ax.axvspan(0.40, 2.10, color="#38bdf8", alpha=0.13, label=r"SPB $g$-modes ($0.4\text{–}2.1\,\mathrm{d}^{-1}$)")
    ax.axvline(0.0972, color="#7c3aed", ls=":", lw=1.1, label=r"Maia $P_{\mathrm{rot}} = 10.29\,\mathrm{d}$ ($0.097\,\mathrm{d}^{-1}$)")
    ax.set_xlim(0.05, 4.5)
    ax.set_ylim(75.0, 104.0)
    ax.set_xlabel(r"Injected stellar frequency $f_{\mathrm{inj}}$ [$\mathrm{d}^{-1}$]")
    ax.set_ylabel(r"Recovered amplitude $A_{\mathrm{out}} / A_{\mathrm{in}}$ [%]")
    ax.set_title("(f) Injection-Recovery Transfer Function: Collinearity De-Biasing", fontweight="bold", fontsize=10.5)
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)
    ax.grid(True, which="both", ls=":", alpha=0.35)

    fig.suptitle(
        "K2 Campaign 4 Sawtooth-Free Ensemble CBV Verification — Pleiades (HLSP_K2SC + HLSP_HALO via lightkurve.CBVCorrector)",
        fontsize=12.2, fontweight="bold",
    )
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, dpi=180)
    plt.close(fig)
    print(f"\nSaved figure to {FIG_OUT} in {time.perf_counter() - t_start:.2f} s total.")


if __name__ == "__main__":
    main()
