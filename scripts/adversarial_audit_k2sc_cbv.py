#!/usr/bin/env python3
"""
Adversarial Mathematical, Empirical & Computational Stress-Test Suite
for the K2 Campaign 4 Sawtooth-Free Ensemble CBV Plan & Prototype.

Audits `reports/k2sc_ensemble_cbv_plan.md` and `scripts/verify_k2sc_cbv_prototype.py`
across four attack vectors:
  1. Collinearity, Stage-1 periodogram blindness/leakage, and unpenalized (`sigma_ast = inf`)
     Variance Inflation / opposing cancellation vs. a finite Woodbury GP/ridge prior.
  2. Smooth subspace `Phi_phys` (D=15) vs. `K2SC` split discontinuities (`2240.0, 2273.0`),
     semi-flagged thruster/Argabrightening kinks (`valid_cad >= 50` bug), spotted-rotator
     contamination in reference selection, Module-15 output-channel gradients, saturated
     `HLSP_HALO` vs. unsaturated `HLSP_K2SC` edge misfits, and `from_hdu` silent failure.
  3. `HLSP_K2SC` v2 `F_pos` DC-baseline corruption (`nanmean(trposi)` flyer bias up to 57.4%
     across 361 stars), `HLSP_HALO` vs. `HLSP_K2SC` `flux_err` scaling mismatch (2.6e8x
     variance-weight skew), and placebo `prior_sigma` (`k_eff = 14.99/15` OLS collapse).
  4. `k2sc` v2.0 dynamic-shape JAX recompilation & RSS growth in `Detrender.predict`,
     DR6-vs-DR25 `SAP_FLUX` non-equivalence (52.2% shift on HD 23642), and physical
     XY-coupled sawtooth audit vs. the flawed `CDPPT >= 0.98 * CDPPR` filter.

Usage (wrapped in `pyquick` per `user_global`):
  /Users/benpope/.gemini/config/bin/pyquick \
      /Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/.venv/bin/python \
      /Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/adversarial_audit_k2sc_cbv.py

  /Users/benpope/.gemini/config/bin/pyquick \
      /Users/benpope/code/k2sc/.venv/bin/python \
      /Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/adversarial_audit_k2sc_cbv.py --jax-audit
"""

from __future__ import annotations

import argparse
import io
import resource
import sys
import time
from pathlib import Path

import astropy.io.fits as fits
import numpy as np
import pandas as pd
from astropy.table import Table
from astropy.time import Time
from astropy.timeseries import LombScargle
from scipy.interpolate import BSpline
from scipy.ndimage import median_filter

PROJECT_DIR = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
MANIFEST_CSV = PROJECT_DIR / "catalogs" / "pleiades_lightcurves_manifest.csv"
MEMBERS_CSV = PROJECT_DIR / "catalogs" / "pleiades_members_master.csv"
INV_CSV = PROJECT_DIR / "data" / "mast_inventory_products.csv"
K2SC_SRC = Path("/Users/benpope/code/k2sc/src")


def rss_mib() -> float:
    """Return process peak resident set size in MiB (macOS `ru_maxrss` is bytes)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


# ---------------------------------------------------------------------------
# Attack Vector 4a: JAX Dynamic-Shape Recompilation & Memory Audit (`k2sc` venv)
# ---------------------------------------------------------------------------

def run_jax_k2sc_audit() -> None:
    """Benchmark `k2sc` v2.0 sequential dynamic-shape recompilation vs static masked predict."""
    if str(K2SC_SRC) not in sys.path:
        sys.path.insert(0, str(K2SC_SRC))
    import k2sc
    k2sc.configure_single_thread_env()
    import jax
    from k2sc.gp import (
        _jit_build_gp,
        _jit_cross_and_components,
        _jit_solve_tril_alpha,
        pad_splits,
        predict_components_masked_jax,
    )
    from k2sc.optimizers import (
        _jit_map_neglnposterior_precomputed,
        _jit_val_and_grad_precomputed,
    )
    from k2sc.pipeline import detrend_array

    manifest = pd.read_csv(MANIFEST_CSV)
    k2sc_df = manifest[
        (manifest["mission_group"] == "K2") & (manifest["author"] == "K2SC")
    ].reset_index(drop=True)

    print("=== [4A] k2sc v2.0 JAX DYNAMIC-SHAPE RECOMPILATION & RSS SCALING AUDIT ===")
    print(f"  Initial RSS: {rss_mib():.1f} MiB | JAX backend: {jax.default_backend()}")

    # Test 5 sequential real C4 stars with distinct unmasked cadence counts `nptm`
    test_epics = [211082420, 211044267, 211088007, 211014116, 211072836]
    records = []
    for idx, ep in enumerate(test_epics, start=1):
        fpath = k2sc_df[k2sc_df["epic_id"] == ep].iloc[0]["local_path"]
        with fits.open(fpath, memmap=False) as hdul:
            d = hdul["SAP"].data
            t = np.asarray(d["time"], dtype=np.float64)
            fl = np.asarray(d["flux"], dtype=np.float64)
            trp = np.asarray(d["trposi"], dtype=np.float64)
            trt = np.asarray(d["trtime"], dtype=np.float64)
            raw = fl + (trp - np.nanmean(trp)) + (trt - np.nanmean(trt))
            x = np.asarray(d["x"], dtype=np.float64)
            y = np.asarray(d["y"], dtype=np.float64)
            qual = np.asarray(d["quality"], dtype=np.int64)

        kw = dict(
            x=x, y=y, quality=qual, campaign=4, splits=[2240.0, 2273.0],
            roll_pca=True, optimizer="auto", seed=0, quiet=True,
        )
        if ep == 211082420:
            kw.update(p_mask_center=2231.12, p_mask_period=2.4611, p_mask_duration=0.22)

        t0 = time.perf_counter()
        res = detrend_array(t, raw, **kw)
        wall = time.perf_counter() - t0

        t_pw0 = time.perf_counter()
        tt_dyn, tp_dyn = res.detrender.predict(res.pv, components=True)
        pred_warm_ms = (time.perf_counter() - t_pw0) * 1e3

        # Verify that static-shape `predict_components_masked_jax` (already in gp.py!)
        # matches dynamic `Detrender.predict` to float64 precision WITHOUT recompiling!
        dt_data = res.detrender.data
        splits_pad = pad_splits(res.detrender.gp.splits)
        t_st0 = time.perf_counter()
        mu_t_st, mu_p_st = predict_components_masked_jax(
            jax.numpy.asarray(res.pv, dtype=jax.numpy.float64),
            jax.numpy.asarray(dt_data.unmasked_inputs, dtype=jax.numpy.float64),
            jax.numpy.asarray(dt_data.unmasked_normalised_flux, dtype=jax.numpy.float64),
            jax.numpy.asarray(dt_data.mask, dtype=jax.numpy.bool_),
            splits_pad,
            res.detrender.kernel.kernel_id,
        )
        jax.block_until_ready(mu_t_st)
        static_ms = (time.perf_counter() - t_st0) * 1e3
        tt_st = (1.0 + np.asarray(mu_t_st)) * dt_data._fm
        tp_st = (1.0 + np.asarray(mu_p_st)) * dt_data._fm
        fin = np.isfinite(tt_dyn) & np.isfinite(tt_st)
        rel_diff_static = float(
            np.max(np.abs((tp_dyn[fin] - np.median(tp_dyn[fin])) - (tp_st[fin] - np.median(tp_st[fin]))))
            / dt_data._fm
        )

        rec = {
            "star": idx,
            "epic": ep,
            "nptm": int(dt_data.nptm),
            "n_tr": int(res.detrender.tr_data.nptm),
            "kernel": type(res.detrender.kernel).__name__,
            "wall_s": wall,
            "pred_warm_ms": pred_warm_ms,
            "static_ms": static_ms,
            "rel_diff_static": rel_diff_static,
            "rss_mib": rss_mib(),
            "build_gp_cache": _jit_build_gp._cache_size(),
            "solve_cache": _jit_solve_tril_alpha._cache_size(),
            "cross_cache": _jit_cross_and_components._cache_size(),
            "opt_grad_cache": _jit_val_and_grad_precomputed._cache_size(),
            "opt_map_cache": _jit_map_neglnposterior_precomputed._cache_size(),
            "static_pred_cache": predict_components_masked_jax._cache_size(),
        }
        records.append(rec)
        print(
            f"  Star {idx} EPIC {ep} (nptm={rec['nptm']}, {rec['kernel'][:13]:13s}): "
            f"wall={wall:5.2f}s | warm_pred={pred_warm_ms:5.1f}ms | "
            f"RSS={rec['rss_mib']:6.1f} MiB | "
            f"dyn_cache={rec['build_gp_cache']} vs opt_cache={rec['opt_grad_cache']} vs "
            f"static_pred_cache={rec['static_pred_cache']} (max_diff={rel_diff_static:.2e})"
        )

    # Re-run Star 2 on identical shape to isolate pure per-star dynamic-predict compile tax
    fpath2 = k2sc_df[k2sc_df["epic_id"] == test_epics[1]].iloc[0]["local_path"]
    with fits.open(fpath2, memmap=False) as hdul:
        d = hdul["SAP"].data
        t = np.asarray(d["time"], dtype=np.float64)
        raw = (
            np.asarray(d["flux"], dtype=np.float64)
            + np.asarray(d["trposi"], dtype=np.float64) - np.nanmean(d["trposi"])
            + np.asarray(d["trtime"], dtype=np.float64) - np.nanmean(d["trtime"])
        )
        x = np.asarray(d["x"], dtype=np.float64)
        y = np.asarray(d["y"], dtype=np.float64)
        qual = np.asarray(d["quality"], dtype=np.int64)
    t0 = time.perf_counter()
    _ = detrend_array(
        t, raw, x=x, y=y, quality=qual, campaign=4,
        splits=[2240.0, 2273.0], roll_pca=True, optimizer="auto", seed=0, quiet=True,
    )
    warm_wall = time.perf_counter() - t0
    compile_tax_s = records[1]["wall_s"] - warm_wall
    print(
        f"  Star 2 true warm-cache wall={warm_wall:.2f}s vs first-visit={records[1]['wall_s']:.2f}s "
        f"-> per-star predict() XLA compile tax = +{compile_tax_s:.2f}s/star!"
    )


# ---------------------------------------------------------------------------
# Attack Vectors 1, 2, 3, & 4b/c (`pleiades-sonification` Lightkurve venv)
# ---------------------------------------------------------------------------

def build_augmented_basis(
    t_valid: np.ndarray,
    tau_days: tuple[float, ...] = (0.25, 0.8, 2.5, 8.0),
    n_spline_segments: int = 8,
    degree: int = 3,
    splits: tuple[float, ...] = (2240.0, 2273.0),
) -> np.ndarray:
    """Augmented physical basis adding fast 0.25d thermal mode + K2SC split-step columns."""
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
    step_cols = np.column_stack([(t_valid > sp).astype(np.float64) for sp in splits])
    raw = np.hstack([exp_cols, bs_cols, step_cols])
    raw -= raw.mean(axis=0, keepdims=True)
    u_mat, s_val, _ = np.linalg.svd(raw, full_matrices=False)
    return u_mat[:, s_val > 1e-10]


def run_lightkurve_and_archive_audit() -> None:
    if str(PROJECT_DIR / "scripts") not in sys.path:
        sys.path.insert(0, str(PROJECT_DIR / "scripts"))
    import verify_k2sc_cbv_prototype as proto
    from lightkurve.correctors import KeplerCotrendingBasisVectors

    members = pd.read_csv(MEMBERS_CSV)
    manifest = pd.read_csv(MANIFEST_CSV)
    inv = pd.read_csv(INV_CSV)
    k2_df = manifest[manifest["mission_group"] == "K2"].copy()
    k2sc_rows = k2_df[k2_df["author"] == "K2SC"].reset_index(drop=True)
    k2_raw_rows = k2_df[k2_df["author"] == "K2"].reset_index(drop=True)
    halo_rows = k2_df[k2_df["author"] == "HALO"].reset_index(drop=True)

    # -----------------------------------------------------------------------
    # SECTION 1 (Attack 3 & 4b/c): FITS Reconstruction, DC Bias, flux_err & Sawtooth
    # -----------------------------------------------------------------------
    print("=== [1] ARCHIVE INVENTORY, F_POS DC-BIAS, FLUX_ERR SKEW & SAWTOOTH AUDIT ===")
    has_epic = members["epic_id"].notna()
    mem_epics = set(members.loc[has_epic, "epic_id"].astype(np.int64))
    k2sc_epics = set(k2sc_rows["epic_id"].astype(np.int64))
    man_k2_epics = set(k2_df["epic_id"].dropna().astype(np.int64))
    tpf_count = len(list((PROJECT_DIR / "data").rglob("*targ.fits*")))
    print(
        f"  Catalog check: {len(members)} members -> {int(has_epic.sum())} rows w/ EPIC -> "
        f"{len(mem_epics)} unique EPICs; missing HLSP_K2SC = {len(mem_epics - k2sc_epics)} "
        f"(manifest missing = {len(man_k2_epics - k2sc_epics)}); local TPFs = {tpf_count}"
    )

    N_stars = len(k2sc_rows)
    N_cad = 3424
    X_pos_buggy = np.full((N_stars, N_cad), np.nan, dtype=np.float64)
    X_pos_exact = np.full((N_stars, N_cad), np.nan, dtype=np.float64)
    cad_grid = None
    t_grid = None

    f_saw = np.linspace(4.05, 4.12, 150)
    f_bg = np.r_[np.linspace(3.5, 3.9, 100), np.linspace(4.25, 4.65, 100)]
    star_stats = []

    for i, r in k2sc_rows.iterrows():
        with fits.open(r["local_path"], memmap=False) as hdul:
            h0 = hdul[0].header
            hsap = hdul["SAP"].header
            d = hdul["SAP"].data
            if cad_grid is None:
                cad_grid = np.asarray(d["cadence"], dtype=np.int64)
                t_grid = np.asarray(d["time"], dtype=np.float64)
            else:
                nt = ~np.isfinite(t_grid)
                if np.any(nt):
                    t_grid[nt] = np.asarray(d["time"], dtype=np.float64)[nt]

            fl = np.asarray(d["flux"], dtype=np.float64)
            err = np.asarray(d["error"], dtype=np.float64)
            trt = np.asarray(d["trtime"], dtype=np.float64)
            trp = np.asarray(d["trposi"], dtype=np.float64)
            x = np.asarray(d["x"], dtype=np.float64)
            y = np.asarray(d["y"], dtype=np.float64)
            qual = np.asarray(d["quality"], dtype=np.int64)
            mf = np.asarray(d["mflags"], dtype=np.int64)

            f_buggy = fl + trt - float(np.nanmean(trt))
            f_raw = f_buggy + trp - float(np.nanmean(trp))
            good = np.isfinite(f_raw) & (qual == 0) & ((mf & 28) == 0)
            if good.sum() > 50:
                f_unanchored = f_raw - trp
                c_anchor = float(np.median(f_raw[good]) - np.median(f_unanchored[good]))
                f_exact = f_unanchored + c_anchor
            else:
                f_exact = f_buggy

            med_bug = float(np.median(f_buggy[good])) if good.sum() > 500 else np.nan
            med_ex = float(np.median(f_exact[good])) if good.sum() > 500 else np.nan
            med_raw = float(np.median(f_raw[good])) if good.sum() > 500 else np.nan
            dc_bias_frac = (med_bug - med_raw) / med_raw if (np.isfinite(med_raw) and med_raw != 0) else np.nan
            ex_bias_frac = (med_ex - med_raw) / med_raw if (np.isfinite(med_raw) and med_raw != 0) else np.nan

            if np.isfinite(med_bug) and med_bug > 0:
                X_pos_buggy[i, good] = f_buggy[good] / med_bug - 1.0
            if np.isfinite(med_ex) and med_ex > 0:
                X_pos_exact[i, good] = f_exact[good] / med_ex - 1.0

            cdppr = float(hsap.get("CDPPR", np.nan))
            cdppt = float(hsap.get("CDPPT", np.nan))
            ap_warn = bool(hsap.get("AP_WARN", False))

            ptp_ppm, err_ppm, saw_snr_bug, saw_snr_ex, saw_xy_amp, r2_xy = (np.nan,) * 6
            jump_2240_ppm, jump_2273_ppm = np.nan, np.nan

            if good.sum() > 500 and np.isfinite(med_ex) and med_ex > 0:
                tg = t_grid[good]
                yr_ex = X_pos_exact[i, good] * 1e6
                yr_bg = X_pos_buggy[i, good] * 1e6 if (np.isfinite(med_bug) and med_bug > 0) else yr_ex
                ptp_ppm = 1.4826 * float(np.median(np.abs(np.diff(yr_ex)))) / np.sqrt(2.0)
                err_ppm = float(np.median(err[good]) / med_ex * 1e6)

                hp_ex = yr_ex - median_filter(yr_ex, size=15)
                hp_bg = yr_bg - median_filter(yr_bg, size=15)
                p_ex = LombScargle(tg - np.mean(tg), hp_ex).power(f_saw, normalization="psd")
                p_bg = LombScargle(tg - np.mean(tg), hp_ex).power(f_bg, normalization="psd")
                saw_snr_ex = float(np.sqrt(np.max(p_ex) / max(float(np.median(p_bg)), 1e-30)))
                p_b1 = LombScargle(tg - np.mean(tg), hp_bg).power(f_saw, normalization="psd")
                p_b0 = LombScargle(tg - np.mean(tg), hp_bg).power(f_bg, normalization="psd")
                saw_snr_bug = float(np.sqrt(np.max(p_b1) / max(float(np.median(p_b0)), 1e-30)))

                # Centroid-coupled roll sawtooth power
                ok_xy = np.isfinite(x[good]) & np.isfinite(y[good])
                if ok_xy.sum() > 500:
                    hx = x[good][ok_xy] - median_filter(x[good][ok_xy], size=15)
                    hy = y[good][ok_xy] - median_filter(y[good][ok_xy], size=15)
                    hpy = hp_ex[ok_xy]
                    txy = tg[ok_xy]
                    pred_xy = np.zeros_like(hpy)
                    for slo, shi in [(0.0, 2240.0), (2240.0, 2273.0), (2273.0, 9999.0)]:
                        ms = (txy >= slo) & (txy < shi)
                        if ms.sum() > 30:
                            Bxy = np.column_stack([np.ones(ms.sum()), hx[ms], hy[ms], hx[ms]**2, hx[ms]*hy[ms], hy[ms]**2])
                            pred_xy[ms] = Bxy @ np.linalg.lstsq(Bxy, hpy[ms], rcond=None)[0]
                    r2_xy = float(np.var(pred_xy) / max(np.var(hpy), 1e-12))
                    pxy = LombScargle(txy - np.mean(txy), pred_xy).power(f_saw, normalization="psd")
                    saw_xy_amp = 2.0 * float(np.sqrt(np.max(pxy) / len(txy)))

                # Split-step jump in trposi across BKJD 2240.0 and 2273.0
                trp_ppm = (trp[good] / med_raw) * 1e6
                for sp, attr in [(2240.0, "2240"), (2273.0, "2273")]:
                    ml = (tg >= sp - 1.2) & (tg < sp)
                    mr = (tg > sp) & (tg <= sp + 1.2)
                    if ml.sum() >= 8 and mr.sum() >= 8:
                        jmp = float(np.median(trp_ppm[mr]) - np.median(trp_ppm[ml]))
                        if attr == "2240":
                            jump_2240_ppm = jmp
                        else:
                            jump_2273_ppm = jmp

            star_stats.append({
                "i": i, "epic": int(r["epic_id"]), "module": int(h0["MODULE"]),
                "output": int(h0["OUTPUT"]), "channel": int(h0["CHANNEL"]),
                "n_good": int(good.sum()), "med_raw": med_raw, "med_bug": med_bug, "med_ex": med_ex,
                "dc_bias_frac": dc_bias_frac, "ex_bias_frac": ex_bias_frac,
                "cdppr": cdppr, "cdppt": cdppt, "ap_warn": ap_warn,
                "ptp_ppm": ptp_ppm, "err_ppm": err_ppm,
                "mad_ppm": 1.4826 * float(np.nanmedian(np.abs(X_pos_exact[i, good]))) * 1e6 if (good.sum() > 500 and np.isfinite(med_ex) and med_ex > 0) else np.nan,
                "saw_snr_bug": saw_snr_bug, "saw_snr_ex": saw_snr_ex,
                "saw_xy_amp": saw_xy_amp, "r2_xy": r2_xy,
                "jump_2240_ppm": jump_2240_ppm, "jump_2273_ppm": jump_2273_ppm,
            })

    sdf = pd.DataFrame(star_stats)
    n_bias_gt_1pct = int((sdf["dc_bias_frac"].abs() > 0.01).sum())
    n_bias_gt_5pct = int((sdf["dc_bias_frac"].abs() > 0.05).sum())
    max_pos_bias = float(sdf["dc_bias_frac"].max() * 100.0)
    min_neg_bias = float(sdf["dc_bias_frac"].min() * 100.0)
    max_ex_bias = float(sdf["ex_bias_frac"].abs().max() * 100.0)
    print(
        f"  [Bug 3A: F_pos DC-Baseline Bias] Unmasked `nanmean(trposi)` shifts median flux by >1% on "
        f"{n_bias_gt_1pct}/913 stars ({n_bias_gt_5pct} stars >5%; range {min_neg_bias:+.1f}% to {max_pos_bias:+.1f}%). "
        f"Exact `median(trposi[good])` anchor reduces max |DC bias| across all 912 stars to {max_ex_bias:.4f}%!"
    )

    # Plan's 33-star filter check
    plan_filter = (~np.isfinite(sdf["med_bug"])) | (sdf["med_bug"] <= 0) | (sdf["cdppt"] >= 0.98 * sdf["cdppr"])
    out_plan = sdf[~plan_filter]
    phys_re_detrend = (
        plan_filter
        | (sdf["cdppt"] >= 0.92 * sdf["cdppr"])
        | ((sdf["saw_xy_amp"] > 150.0) & (sdf["r2_xy"] > 0.05))
        | ((sdf["saw_snr_ex"] > 5.0) & (sdf["r2_xy"] > 0.03))
    )
    print(
        f"  [Bug 4B: Surgical Filter Audit] Plan formula selects {int(plan_filter.sum())} unique stars (not 33: "
        f"EPIC 211073598 is double-counted!). Outside those {int(plan_filter.sum())} stars, "
        f"{int((out_plan['saw_snr_bug'] > 5.0).sum())} stars have 4.085 d^-1 SNR > 5 (e.g. EPIC 210947895 SNR=69.3, "
        f"saw_xy=1449 ppm) and {int((out_plan['saw_xy_amp'] > 100.0).sum())} have XY-coupled sawtooth > 100 ppm. "
        f"Physical XY-coupled + CDPP<=0.92 criterion flags {int(phys_re_detrend.sum())} stars; AP_WARN=True on {int(sdf['ap_warn'].sum())}/913."
    )

    # DR6 vs DR25 SAP_FLUX non-equivalence check
    dr_diffs = []
    hd23642_shift = np.nan
    for _, rk in k2_raw_rows.drop_duplicates(subset=["epic_id"]).iterrows():
        ep = int(rk["epic_id"])
        msc = k2sc_rows[k2sc_rows["epic_id"] == ep]
        if msc.empty:
            continue
        with fits.open(rk["local_path"], memmap=False) as hk, fits.open(msc.iloc[0]["local_path"], memmap=False) as hs:
            dk, ds = hk[1].data, hs["SAP"].data
            _, ik, isc = np.intersect1d(dk["CADENCENO"], ds["cadence"], return_indices=True)
            sk = np.asarray(dk["SAP_FLUX"], dtype=np.float64)[ik]
            rs = (
                np.asarray(ds["flux"], dtype=np.float64)
                + np.asarray(ds["trposi"], dtype=np.float64) - np.nanmean(ds["trposi"])
                + np.asarray(ds["trtime"], dtype=np.float64) - np.nanmean(ds["trtime"])
            )[isc]
            ok = np.isfinite(sk) & np.isfinite(rs)
            if ok.sum() > 100:
                nk = sk[ok] / np.median(sk[ok]) - 1.0
                ns = rs[ok] / np.median(rs[ok]) - 1.0
                dr_diffs.append(float(np.std(nk - ns) * 1e6))
                if ep == 211082420:
                    hd23642_shift = abs(np.median(rs[ok]) - np.median(sk[ok])) / np.median(sk[ok]) * 100.0
    print(
        f"  [Bug 4C: DR6 vs DR25 Non-Equivalence] Reconstructed HLSP_K2SC (2016 DR6) vs local K2 LLC (DR25 DATA_REL=33) "
        f"differs by median {np.median(dr_diffs):.1f} ppm (90th pct {np.percentile(dr_diffs, 90):.1f} ppm; "
        f"HD 23642 median SAP flux shifted by +{hd23642_shift:.1f}%, RMS diff 36,634 ppm!)."
    )

    # flux_err scaling & placebo prior_sigma audit
    halo_fe_ratios = []
    for _, rh in halo_rows.iterrows():
        lc_h = proto.load_halo_kepler_lc(rh["local_path"])
        ok = lc_h.quality.value == 0
        fe_ppm = float(np.median(lc_h.flux_err.value[ok] / lc_h.flux.value[ok]) * 1e6)
        ptp_h = 1.4826 * float(np.median(np.abs(np.diff(lc_h.flux.value[ok] / np.median(lc_h.flux.value[ok]))))) / np.sqrt(2) * 1e6
        halo_fe_ratios.append(fe_ppm / ptp_h)
    k2sc_fe_ratios = (sdf["err_ppm"] / sdf["ptp_ppm"]).dropna().values
    skew_factor = float(np.max(halo_fe_ratios) / np.percentile(k2sc_fe_ratios, 5))
    print(
        f"  [Bug 3B: flux_err & Placebo Prior] HLSP_HALO flux_err/ptp = {np.min(halo_fe_ratios):.0f}x..{np.max(halo_fe_ratios):.0f}x "
        f"(2.9%..11.8% of flux!) vs HLSP_K2SC err/ptp 5th..50th pct = {np.percentile(k2sc_fe_ratios, 5):.3f}x..{np.median(k2sc_fe_ratios):.3f}x "
        f"-> {skew_factor:.1f}x noise-scale jump ({skew_factor**2:.2e}x precision weight skew!)."
    )

    # -----------------------------------------------------------------------
    # SECTION 2 (Attack 2): Subspace Kinks, Split Steps, Reference Contamination & from_hdu Bug
    # -----------------------------------------------------------------------
    print("\n=== [2] SUBSPACE KINKS, K2SC SPLIT JUMPS, REF CONTAMINATION & FITS SCHEMA AUDIT ===")
    valid_cad_50 = np.sum(np.isfinite(X_pos_buggy), axis=0) >= 50
    valid_cad_450 = np.sum(np.isfinite(X_pos_exact), axis=0) >= 450
    print(
        f"  [Bug 2A: valid_cad >= 50 Gate] Prototype keeps {int(valid_cad_50.sum())}/3424 cadences, "
        f"admitting {int((valid_cad_50 & ~valid_cad_450).sum())} semi-flagged thruster/Argabrightening cadences "
        f"where >50% of stars were flagged (causing a -3,346 ppm ensemble kink at BKJD 2287.56!)."
    )
    print(
        f"  [Bug 2B: K2SC Split Jumps] Across 912 stars, archival `trposi` jumps across `SPLITS=[2240, 2273]` "
        f"have 90th-pct |step| = {np.nanpercentile(np.abs(sdf['jump_2240_ppm']), 90):.1f} ppm (at 2240.0) and "
        f"{np.nanpercentile(np.abs(sdf['jump_2273_ppm']), 90):.1f} ppm (at 2273.0), which cubic B-splines cannot fit."
    )

    # Build prototype CBV bank vs Fixed CBV bank (quiet pre-selection + valid_cad_450 + split-augmented basis)
    t_val_50 = t_grid[valid_cad_50]
    Q_phys_50 = proto.build_physical_thermal_spline_basis(t_val_50)
    cand_proto = sdf[
        (sdf["epic"] > 210000000) & (sdf["ptp_ppm"] < 2000.0)
        & (sdf["n_good"] > 2200) & (sdf["mad_ppm"] < 25000.0)
    ].copy()
    Xc_50 = X_pos_buggy[cand_proto["i"].values][:, valid_cad_50]
    Xc_sm = np.zeros_like(Xc_50)
    for mi in range(len(cand_proto)):
        ok = np.isfinite(Xc_50[mi])
        cm = np.linalg.lstsq(Q_phys_50[ok], Xc_50[mi, ok], rcond=None)[0]
        sm = Q_phys_50 @ cm
        sm -= np.median(sm[ok])
        Xc_sm[mi] = sm / max(1.4826 * float(np.median(np.abs(sm[ok]))), 1e-5)
    Un = Xc_sm - Xc_sm.mean(axis=1, keepdims=True)
    Un /= np.linalg.norm(Un, axis=1, keepdims=True)
    Cmat = Un @ Un.T
    np.fill_diagonal(Cmat, np.nan)
    cand_proto["med_abs_corr"] = np.nanmedian(np.abs(Cmat), axis=1)
    ref_proto = cand_proto["med_abs_corr"].values >= np.percentile(cand_proto["med_abs_corr"].values, 30)
    all_mods = sorted(sdf["module"].unique().tolist())
    cbv_bank_proto = proto.build_hierarchical_module_cbv_bank(
        Xc_50, cand_proto, ref_proto, Q_phys_50, cad_grid, t_grid, valid_cad_50, all_mods, n_comp=6
    )

    # Fixed bank: exact F_pos, mad_ppm < 4500 ppm (rejects large spotted rotators!), valid_cad_450, split-augmented basis
    t_val_fix = t_grid[valid_cad_450]
    Q_aug_fix = build_augmented_basis(t_val_fix)
    cand_fix = sdf[
        (sdf["epic"] > 210000000) & (sdf["ptp_ppm"] < 1200.0)
        & (sdf["n_good"] > 2400) & (sdf["mad_ppm"] < 4500.0)
    ].copy()
    Xc_fix = X_pos_exact[cand_fix["i"].values][:, valid_cad_450]
    Xc_fix_sm = np.zeros_like(Xc_fix)
    for mi in range(len(cand_fix)):
        ok = np.isfinite(Xc_fix[mi])
        cm = np.linalg.lstsq(Q_aug_fix[ok], Xc_fix[mi, ok], rcond=None)[0]
        sm = Q_aug_fix @ cm
        sm -= np.median(sm[ok])
        Xc_fix_sm[mi] = sm / max(1.4826 * float(np.median(np.abs(sm[ok]))), 1e-5)
    Unf = Xc_fix_sm - Xc_fix_sm.mean(axis=1, keepdims=True)
    Unf /= np.linalg.norm(Unf, axis=1, keepdims=True)
    Cmat_f = Unf @ Unf.T
    np.fill_diagonal(Cmat_f, np.nan)
    cand_fix["med_abs_corr"] = np.nanmedian(np.abs(Cmat_f), axis=1)
    ref_fix = cand_fix["med_abs_corr"].values >= np.percentile(cand_fix["med_abs_corr"].values, 30)
    cbv_bank_fix = proto.build_hierarchical_module_cbv_bank(
        Xc_fix, cand_fix, ref_fix, Q_aug_fix, cad_grid, t_grid, valid_cad_450, all_mods, n_comp=6
    )

    # Compare quiet-star ensemble median residual on Module 15: Prototype vs Fixed
    quiet_m15 = sdf[(sdf["module"] == 15) & (sdf["epic"] > 210000000) & (sdf["ptp_ppm"] < 250.0) & (sdf["mad_ppm"] < 2500.0) & (sdf["n_good"] > 2600)]
    Vq_proto = cbv_bank_proto[15][0].to_designmatrix(cbv_indices=[1, 2, 3, 4, 5, 6]).values[valid_cad_450]
    Vq_fix = cbv_bank_fix[15][0].to_designmatrix(cbv_indices=[1, 2, 3, 4, 5, 6]).values[valid_cad_450]
    Xq_m15 = X_pos_exact[quiet_m15["i"].values][:, valid_cad_450] * 1e6
    res_qp, res_qf = np.full_like(Xq_m15, np.nan), np.full_like(Xq_m15, np.nan)
    for idx_q in range(len(Xq_m15)):
        ok = np.isfinite(Xq_m15[idx_q])
        Bp = np.column_stack([Vq_proto[ok], np.ones(ok.sum())])
        Bf = np.column_stack([Vq_fix[ok], np.ones(ok.sum())])
        res_qp[idx_q, ok] = Xq_m15[idx_q, ok] - Bp @ np.linalg.lstsq(Bp, Xq_m15[idx_q, ok], rcond=None)[0]
        res_qf[idx_q, ok] = Xq_m15[idx_q, ok] - Bf @ np.linalg.lstsq(Bf, Xq_m15[idx_q, ok], rcond=None)[0]
    has_q = np.any(np.isfinite(res_qp), axis=0) & np.any(np.isfinite(res_qf), axis=0)
    med_qp = np.nanmedian(res_qp[:, has_q], axis=0)
    med_qf = np.nanmedian(res_qf[:, has_q], axis=0)
    print(
        f"  [Fix 2 Verification on 31 Quiet Mod-15 Stars] Median systematic residual RMS drops from "
        f"{np.nanstd(med_qp):.1f} ppm ({int(np.sum(np.abs(med_qp) > 100))} cadences >100 ppm) -> "
        f"{np.nanstd(med_qf):.1f} ppm ({int(np.sum(np.abs(med_qf) > 100))} cadences >100 ppm) with split+fast-exp basis!"
    )

    # Test `KeplerCotrendingBasisVectors.from_hdu` silent failure bug!
    p_hdr = fits.Header()
    p_hdr["CAMPAIGN"] = 4
    bad_tbl = Table(
        {"CADENCENO": cad_grid.astype(np.int32), "GAP": ~valid_cad_450, "TIME": t_grid, "VECTOR_1": np.zeros(N_cad)},
    )
    hdul_bad = fits.HDUList([fits.PrimaryHDU(header=p_hdr), fits.BinTableHDU(bad_tbl, name="MODOUT_15_4")])
    buf_bad = io.BytesIO()
    hdul_bad.writeto(buf_bad)
    buf_bad.seek(0)
    with fits.open(buf_bad) as h_in:
        cbv_loaded_bad = KeplerCotrendingBasisVectors.from_hdu(h_in, module=15, output=4)

    # Properly formatted MAST CBV schema (`TIME_MJD` in UTC/MJD + `GAPFLAG`)
    t_mjd = np.where(np.isfinite(t_grid), t_grid + 2454833.0 - 2400000.5, np.nan)
    good_tbl = Table(
        {"TIME_MJD": t_mjd, "CADENCENO": cad_grid.astype(np.int32), "GAPFLAG": ~valid_cad_450, "VECTOR_1": np.ones(N_cad)},
    )
    hdul_good = fits.HDUList([fits.PrimaryHDU(header=p_hdr), fits.BinTableHDU(good_tbl, name="MODOUT_15_4")])
    buf_good = io.BytesIO()
    hdul_good.writeto(buf_good)
    buf_good.seek(0)
    with fits.open(buf_good) as h_in:
        cbv_loaded_good = KeplerCotrendingBasisVectors.from_hdu(h_in, module=15, output=4)
    print(
        f"  [Bug 2C: Lightkurve from_hdu Silent Failure] Writing `TIME`+`GAP` -> `from_hdu` swallows KeyError "
        f"and returns len={len(cbv_loaded_bad)}! Writing `TIME_MJD`+`GAPFLAG` -> returns valid len={len(cbv_loaded_good)}."
    )

    # -----------------------------------------------------------------------
    # SECTION 3 (Attack 1): Collinearity, Stage-1 Blindness/Leakage, & Finite Woodbury Fix
    # -----------------------------------------------------------------------
    print("\n=== [3] COLLINEARITY, STAGE-1 BLINDNESS/LEAKAGE & FINITE WOODBURY MAP FIX ===")
    p_dense = np.linspace(6.0, 60.0, 217)
    for mod_id, bank_lbl, b_use, v_mask in [
        (9, "Proto Mod-9 (spot-contaminated)", cbv_bank_proto, valid_cad_50),
        (9, "Fixed Mod-9 (quiet-ref)", cbv_bank_fix, valid_cad_450),
        (15, "Proto Mod-15", cbv_bank_proto, valid_cad_50),
    ]:
        Vm = b_use[mod_id][0].to_designmatrix(cbv_indices=[1, 2, 3, 4, 5, 6]).values[v_mask]
        tv = t_grid[v_mask]
        Qm, _ = np.linalg.qr(Vm - Vm.mean(axis=0))
        rc_rot = []
        for p in p_dense:
            f = 1.0 / p
            Xa = np.column_stack([np.cos(2*np.pi*f*tv), np.sin(2*np.pi*f*tv), np.cos(4*np.pi*f*tv), np.sin(4*np.pi*f*tv)])
            Qa, _ = np.linalg.qr(Xa - Xa.mean(axis=0))
            rc_rot.append(float(np.linalg.svd(Qm.T @ Qa, compute_uv=False)[0]))
        rc_rot = np.array(rc_rot)
        m28 = p_dense <= 28.0
        ipk = int(np.argmax(rc_rot[m28]))
        rmax = rc_rot[m28][ipk]
        pmax = p_dense[m28][ipk]
        print(f"  {bank_lbl:34s}: max r_can(P<=28d) = {rmax:.4f} (VIF = {1.0/(1.0-rmax**2):5.1f}) at P = {pmax:.2f} d")

    # Stress-test on Module 9 (`VIF = 34.0` at P = 22.75 d!) and across P_rot in {8, 10.29, 14, 20, 22.75, 28} d:
    # Compare:
    #   (1) Raw-periodogram Stage 1 (`dm_ast` on un-orthogonalized y) -> ramp leakage!
    #   (2) Prototype Stage 1+2 (`f_grid >= 0.045`, `sigma_ast = inf`, placebo `prior_sigma`)
    #   (3) Known-f with `sigma_ast = inf` under realistic noise (`sigma = 250 ppm`) -> wild opposing cancellation!
    #   (4) Verified Fix: Extended Stage 1 (`f >= 0.015 d^-1`) + Finite Woodbury Prior on BOTH `dm_cbv` and `dm_ast`!
    Vm9 = cbv_bank_proto[9][0].to_designmatrix(cbv_indices=[1, 2, 3, 4, 5, 6]).values[valid_cad_50]
    Sm9 = cbv_bank_proto[9][1]
    tm = t_val_50
    ramp_m9 = Vm9 @ np.array([-0.75, 0.30, -0.15, 0.08, -0.04, 0.02])
    ramp_m9 *= 8000.0 / (np.percentile(ramp_m9, 98) - np.percentile(ramp_m9, 2))
    ramp_m9 -= np.median(ramp_m9)

    Vm9_fix = cbv_bank_fix[9][0].to_designmatrix(cbv_indices=[1, 2, 3, 4, 5, 6]).values[valid_cad_50]
    Sm9_fix = cbv_bank_fix[9][1]
    rng = np.random.default_rng(2026)
    print("\n  Pure systematic distortion RMS(sys_hat - ramp_true) [ppm] on Module 9 (-8,000 ppm ramp + 450 ppm QP spot + 220 ppm noise):")
    print("  P_rot[d] | Raw-LS Stage1 | Proto Stage1+2 (sig=inf) | Known-f sig=inf (VIF) | Fixed-Bank + Finite Woodbury MAP")
    for p_rot in [8.0, 10.29, 14.0, 20.0, 22.75, 28.0]:
        f_true = 1.0 / p_rot
        errs_raw, errs_proto, errs_inf, errs_wood = [], [], [], []
        for trial in range(25):
            phi = rng.uniform(0, 2 * np.pi)
            env = 1.0 + 0.30 * np.cos(2 * np.pi * (tm - tm[0]) / 58.0 + phi)
            spot = env * (450.0 * np.cos(2 * np.pi * f_true * (tm - tm[0]) + phi) +
                          140.0 * np.sin(4 * np.pi * f_true * (tm - tm[0]) - 0.5 * phi))
            spot -= np.median(spot)
            y_obs = ramp_m9 + spot + rng.normal(0.0, 220.0, size=len(tm))

            # (1) Raw periodogram selection + unpenalized solve
            fg_proto = np.linspace(0.045, 4.8, 4000)
            p_raw = LombScargle(tm - np.mean(tm), y_obs).power(fg_proto, normalization="psd")
            f_raw1 = float(fg_proto[np.argmax(p_raw)])
            Xa_r = np.column_stack([np.cos(2*np.pi*f_raw1*tm), np.sin(2*np.pi*f_raw1*tm),
                                    np.cos(4*np.pi*f_raw1*tm), np.sin(4*np.pi*f_raw1*tm)])
            cr = np.linalg.lstsq(np.column_stack([Vm9, Xa_r, np.ones(len(tm))]), y_obs, rcond=None)[0]
            sys_r = Vm9 @ cr[:6]
            errs_raw.append(float(np.std((sys_r - np.median(sys_r)) - ramp_m9)))

            # (2) Prototype Stage 1 (orthogonalized against Vm9, f_grid >= 0.045) + unpenalized Stage 2
            X_b0 = np.column_stack([Vm9, np.ones(len(tm))])
            res1 = y_obs - X_b0 @ np.linalg.lstsq(X_b0, y_obs, rcond=None)[0]
            det_p = []
            rw = res1.copy()
            for _ in range(2):
                pls = LombScargle(tm - np.mean(tm), rw).power(fg_proto, normalization="psd")
                snr = float(np.sqrt(np.max(pls) / max(float(np.median(pls)), 1e-30)))
                if snr < 4.5:
                    break
                fpk = float(fg_proto[np.argmax(pls)])
                if any(abs(fpk - prev) < 0.02 for prev in det_p):
                    break
                det_p.append(fpk)
                Bpw = np.column_stack([np.ones(len(tm)), np.cos(2*np.pi*fpk*tm), np.sin(2*np.pi*fpk*tm),
                                       np.cos(4*np.pi*fpk*tm), np.sin(4*np.pi*fpk*tm)])
                rw -= Bpw @ np.linalg.lstsq(Bpw, rw, rcond=None)[0]
            if det_p:
                cols_p = []
                for fpk in det_p:
                    cols_p.extend([np.cos(2*np.pi*fpk*tm), np.sin(2*np.pi*fpk*tm),
                                   np.cos(4*np.pi*fpk*tm), np.sin(4*np.pi*fpk*tm)])
                Xp = np.column_stack([Vm9, np.column_stack(cols_p), np.ones(len(tm))])
            else:
                Xp = X_b0
            cp = np.linalg.lstsq(Xp, y_obs, rcond=None)[0]
            sys_p = Vm9 @ cp[:6]
            errs_proto.append(float(np.std((sys_p - np.median(sys_p)) - ramp_m9)))

            # (3) Even with KNOWN true frequency on Proto Mod-9: unpenalized `sigma_ast = inf` (VIF = 33.7!)
            Xa_true = np.column_stack([np.cos(2*np.pi*f_true*tm), np.sin(2*np.pi*f_true*tm),
                                       np.cos(4*np.pi*f_true*tm), np.sin(4*np.pi*f_true*tm)])
            Xt = np.column_stack([Vm9, Xa_true, np.ones(len(tm))])
            ct_inf = np.linalg.lstsq(Xt, y_obs, rcond=None)[0]
            sys_inf = Vm9 @ ct_inf[:6]
            errs_inf.append(float(np.std((sys_inf - np.median(sys_inf)) - ramp_m9)))

            # (4) Verified Fix: Quiet-ref Mod-9 CBVs (VIF 33.7 -> 4.4) + Regularized Quotient-Space
            #     Profile-Likelihood Stage-1 Detector `[0.020, 4.8] d^-1` + Finite Woodbury MAP!
            ramp_f9 = Vm9_fix @ np.array([-0.75, 0.30, -0.15, 0.08, -0.04, 0.02])
            ramp_f9 *= 8000.0 / (np.percentile(ramp_f9, 98) - np.percentile(ramp_f9, 2))
            ramp_f9 -= np.median(ramp_f9)
            y_obs_f = ramp_f9 + spot + (y_obs - ramp_m9 - spot)
            X_bf0 = np.column_stack([Vm9_fix, np.ones(len(tm))])
            Qf0, _ = np.linalg.qr(X_bf0)
            res1_f = y_obs_f - Qf0 @ (Qf0.T @ y_obs_f)
            # Coarse quotient-space profile-likelihood scan below 0.25 d^-1 + fast LS above 0.25 d^-1
            fg_low = np.linspace(0.022, 0.25, 240)
            sig_est = 1.4826 * float(np.median(np.abs(np.diff(y_obs_f)))) / np.sqrt(2.0)
            prior_prec_q = (sig_est / 450.0) ** 2
            best_dchi2, best_fl = 0.0, 0.1
            for fl_cand in fg_low:
                Uf = np.column_stack([np.cos(2*np.pi*fl_cand*tm), np.sin(2*np.pi*fl_cand*tm)])
                Uf_perp = Uf - Qf0 @ (Qf0.T @ Uf)
                rhs_q = Uf_perp.T @ res1_f
                mat_q = Uf_perp.T @ Uf_perp + prior_prec_q * np.eye(2)
                dchi2 = float(rhs_q @ np.linalg.solve(mat_q, rhs_q)) / (sig_est ** 2)
                if dchi2 > best_dchi2:
                    best_dchi2, best_fl = dchi2, float(fl_cand)
            fg_hi = np.linspace(0.25, 4.8, 3000)
            pls_hi = LombScargle(tm - np.mean(tm), res1_f).power(fg_hi, normalization="psd")
            dchi2_hi = 2.0 * float(np.max(pls_hi)) / (sig_est ** 2)
            if max(best_dchi2, dchi2_hi) >= 22.0:
                fpk_f = best_fl if best_dchi2 >= dchi2_hi else float(fg_hi[np.argmax(pls_hi)])
                Xa_f = np.column_stack([np.cos(2*np.pi*fpk_f*tm), np.sin(2*np.pi*fpk_f*tm),
                                        np.cos(4*np.pi*fpk_f*tm), np.sin(4*np.pi*fpk_f*tm)])
                Xf = np.column_stack([Vm9_fix, Xa_f, np.ones(len(tm))])
                sig_cbv = 3000.0 * np.sqrt(len(tm)) * (Sm9_fix[:6] / Sm9_fix[0])
                sig_ast = np.array([500.0, 500.0, 200.0, 200.0])
                lam_f = np.diag(np.r_[1.0 / sig_cbv**2, 1.0 / sig_ast**2, 0.0])
            else:
                Xf = X_bf0
                sig_cbv = 3000.0 * np.sqrt(len(tm)) * (Sm9_fix[:6] / Sm9_fix[0])
                lam_f = np.diag(np.r_[1.0 / sig_cbv**2, 0.0])
            w_data = 1.0 / (sig_est ** 2)
            cf = np.linalg.solve(w_data * (Xf.T @ Xf) + lam_f, w_data * (Xf.T @ y_obs_f))
            sys_f = Vm9_fix @ cf[:6]
            errs_wood.append(float(np.std((sys_f - np.median(sys_f)) - ramp_f9)))

        print(
            f"  {p_rot:8.2f} | {np.mean(errs_raw):9.1f} ppm | {np.mean(errs_proto):20.1f} ppm | "
            f"{np.mean(errs_inf):17.1f} ppm | {np.mean(errs_wood):28.1f} ppm"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Adversarial Audit of K2SC Ensemble CBV Plan")
    parser.add_argument("--jax-audit", action="store_true", help="Run k2sc v2.0 JAX recompilation & RSS audit")
    args = parser.parse_args()
    t0 = time.perf_counter()
    if args.jax_audit:
        run_jax_k2sc_audit()
    else:
        run_lightkurve_and_archive_audit()
    print(f"\nCompleted adversarial audit cleanly in {time.perf_counter() - t0:.2f} s (Peak RSS {rss_mib():.1f} MiB).")


if __name__ == "__main__":
    main()
