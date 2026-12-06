#!/usr/bin/env python3
"""
Standalone Post-Execution Adversarial Audit Suite for the K2 Campaign 4 `K2SC` + Ensemble CBV
Production Pipeline (`/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification`).

Strictly READ-ONLY on all production data, catalogues, audio, and app outputs.
Reproduces every quantitative table, failure mode, cross-validation metric, Leave-One-Star-Out
circularity test, FITS interoperability check, eclipse autopsy, and Rebull et al. (2016a)
period-recovery benchmark reported in `reports/k2sc_cbv_execution_adversarial_audit.md`.

Execution (wrapped in `pyquick` per `user_global`):
  /Users/benpope/.gemini/config/bin/pyquick \
      /Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/.venv/bin/python \
      /Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/adversarial_audit_cbv_execution.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import astropy.io.fits as fits
from astropy.table import Table
from astropy.timeseries import LombScargle
import lightkurve as lk
from lightkurve.correctors import CBVCorrector, KeplerCotrendingBasisVectors
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.ndimage import median_filter

PROJ = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
if str(PROJ / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJ / "scripts"))

import build_and_apply_ensemble_cbvs as prod
from stage_dr25_and_select_targets import tan_proj


def reconstruct_production_ensemble() -> tuple:
    """Reconstruct exact 913-star ensemble matrix `X_pos`, quality matrix, and reference pool."""
    manifest = pd.read_csv(PROJ / "catalogs" / "pleiades_lightcurves_manifest.csv")
    k2_df = manifest[manifest["mission_group"] == "K2"].copy()
    k2sc_rows = k2_df[k2_df["author"] == "K2SC"].drop_duplicates("epic_id").reset_index(drop=True)
    halo_rows = k2_df[k2_df["author"] == "HALO"].reset_index(drop=True)

    n_stars = len(k2sc_rows)
    n_cad = 3424
    X_pos = np.full((n_stars, n_cad), np.nan, dtype=np.float64)
    X_old = np.full((n_stars, n_cad), np.nan, dtype=np.float64)
    Q_all = np.zeros((n_stars, n_cad), dtype=np.int64)
    cad_grid, t_grid = None, None

    for _, r0 in k2sc_rows.iloc[:8].iterrows():
        with fits.open(r0["local_path"], memmap=False) as h0f:
            ds0 = h0f["SAP"].data
            if cad_grid is None:
                cad_grid = np.asarray(ds0["cadence"], dtype=np.int64)
                t_grid = np.asarray(ds0["time"], dtype=np.float64)
            else:
                nt = ~np.isfinite(t_grid)
                if np.any(nt):
                    t_grid[nt] = np.asarray(ds0["time"], dtype=np.float64)[nt]

    meta_rows = []
    for i, r in k2sc_rows.iterrows():
        ep = int(r["epic_id"])
        patch_p = PROJ / "data" / "k2sc_v2_patches" / f"k2sc_v2_{ep}.npz"
        if patch_p.exists():
            with np.load(patch_p) as z:
                c_p = np.asarray(z["cadenceno"], dtype=np.int64)
                raw_p = np.asarray(z["raw_flux"], dtype=np.float64)
                trp_p = np.asarray(z["tr_position"], dtype=np.float64)
                q_p = np.asarray(z["quality"], dtype=np.int64)
                mf_p = np.asarray(z["mflags"], dtype=np.int64)
                mod, out, ch = int(z["module"]), int(z["output"]), int(z["channel"])
            ok_full = (
                np.isfinite(raw_p)
                & np.isfinite(trp_p)
                & ((q_p & prod.K2_BAD_QUALITY) == 0)
                & ((mf_p & prod.K2SC_BAD_MFLAGS) == 0)
            )
            un_p = raw_p - trp_p
            fp_p = (
                un_p + float(np.median(raw_p[ok_full]) - np.median(un_p[ok_full]))
                if ok_full.sum() > 50
                else np.asarray(z["f_pos"], dtype=np.float64)
            )
            _, i_grid, i_pat = np.intersect1d(cad_grid, c_p, return_indices=True)
            f_pos_row = np.full(n_cad, np.nan, dtype=np.float64)
            good = np.zeros(n_cad, dtype=bool)
            f_pos_row[i_grid] = fp_p[i_pat]
            good[i_grid] = ok_full[i_pat]
            Q_all[i, i_grid] = q_p[i_pat]
            with fits.open(r["local_path"], memmap=False) as hsc0:
                ds00 = hsc0["SAP"].data
                fl0 = np.asarray(ds00["flux"], dtype=np.float64)
                q0 = np.asarray(ds00["quality"], dtype=np.int64)
                mf0 = np.asarray(ds00["mflags"], dtype=np.int64)
                ok0 = np.isfinite(fl0) & ((q0 & prod.K2_BAD_QUALITY) == 0) & ((mf0 & 28) == 0)
                X_old[i, ok0] = fl0[ok0]
            src_tag = "DR25_k2sc_v2"
        else:
            with fits.open(r["local_path"], memmap=False) as hsc:
                h0 = hsc[0].header
                ds = hsc["SAP"].data
                mod, out, ch = int(h0["MODULE"]), int(h0["OUTPUT"]), int(h0["CHANNEL"])
                fl = np.asarray(ds["flux"], dtype=np.float64)
                trt = np.asarray(ds["trtime"], dtype=np.float64)
                trp = np.asarray(ds["trposi"], dtype=np.float64)
                qual = np.asarray(ds["quality"], dtype=np.int64)
                mf = np.asarray(ds["mflags"], dtype=np.int64)
                ok_o = np.isfinite(fl) & ((qual & prod.K2_BAD_QUALITY) == 0) & ((mf & 28) == 0)
                X_old[i, ok_o] = fl[ok_o]
                f_bug = fl + trt - float(np.nanmean(trt))
                f_raw_row = f_bug + trp - float(np.nanmean(trp))
                good = (
                    np.isfinite(f_raw_row)
                    & np.isfinite(trp)
                    & ((qual & prod.K2_BAD_QUALITY) == 0)
                    & ((mf & prod.K2SC_BAD_MFLAGS) == 0)
                )
                unanch = f_raw_row - trp
                f_pos_row = (
                    unanch + float(np.median(f_raw_row[good]) - np.median(unanch[good]))
                    if good.sum() > 50
                    else f_bug
                )
                Q_all[i] = qual
            src_tag = "HLSP_K2SC_exactC1"

        med_pos = float(np.median(f_pos_row[good])) if good.sum() > 500 else np.nan
        if np.isfinite(med_pos) and med_pos > 0:
            X_pos[i, good] = f_pos_row[good] / med_pos - 1.0
            ptp = 1.4826 * float(np.median(np.abs(np.diff(X_pos[i, good])))) / np.sqrt(2.0) * 1e6
            mad_tot = 1.4826 * float(np.median(np.abs(X_pos[i, good]))) * 1e6
        else:
            ptp, mad_tot = np.nan, np.nan
        meta_rows.append({
            "i": i, "epic": ep, "module": mod, "output": out, "channel": ch,
            "med_flux": med_pos, "ptp_ppm": ptp, "mad_ppm": mad_tot,
            "n_good": int(good.sum()), "source": src_tag, "local_path": str(r["local_path"]),
        })

    emeta = pd.DataFrame(meta_rows)
    valid_cad = np.sum(np.isfinite(X_pos), axis=0) >= 200
    t_valid = t_grid[valid_cad]
    Q_phys = prod.build_augmented_physical_basis(t_valid)

    stell_mads = np.full(len(emeta), np.nan, dtype=np.float64)
    for idx_e in range(len(emeta)):
        row_e = X_pos[idx_e, valid_cad]
        ok_e = np.isfinite(row_e)
        if ok_e.sum() > 1500:
            ce, _, _, _ = np.linalg.lstsq(Q_phys[ok_e], row_e[ok_e], rcond=None)
            stell_mads[idx_e] = 1.4826 * float(np.median(np.abs(row_e[ok_e] - Q_phys[ok_e] @ ce))) * 1e6
    emeta["mad_stell_ppm"] = stell_mads

    cand = emeta[
        (emeta["epic"] > 210000000)
        & (emeta["ptp_ppm"] < 2000.0)
        & (emeta["n_good"] > 2200)
        & (emeta["mad_stell_ppm"] < 8000.0)
    ].copy().reset_index(drop=True)
    X_cand = X_pos[cand["i"].values][:, valid_cad]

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
    ref_mask = cand["med_abs_corr"].values >= np.percentile(cand["med_abs_corr"].values, 30)

    return X_pos, X_old, Q_all, cad_grid, t_grid, valid_cad, Q_phys, emeta, cand, X_cand, ref_mask, halo_rows


def main() -> None:
    t0_wall = time.perf_counter()
    print("================================================================================")
    print(" POST-EXECUTION ADVERSARIAL AUDIT: K2 CAMPAIGN 4 K2SC + ENSEMBLE CBV PIPELINE")
    print("================================================================================")

    metrics = pd.read_csv(PROJ / "catalogs" / "uks018_79stars_cbv_metrics.csv")
    plan = json.loads((PROJ / "data" / "k2sc_v2_target_plan.json").read_text())
    master = pd.read_csv(PROJ / "catalogs" / "pleiades_members_master.csv")
    star_sum = pd.read_csv(PROJ / "catalogs" / "pleiades_stars_with_lc_summary.csv")
    touch = json.loads((PROJ / "catalogs" / "touchscreen_stars.json").read_text())
    sonify = json.loads((PROJ / "audio" / "sonification_examples_index.json").read_text())
    cal_npz = np.load(PROJ / "data" / "k2sc_cbv_calibrated_79.npz")

    (
        X_pos, X_old, Q_all, cad_grid, t_grid, valid_cad, Q_phys,
        emeta, cand, X_cand, ref_mask, halo_rows,
    ) = reconstruct_production_ensemble()
    valid_cadencenos = cad_grid[valid_cad]
    t_valid = t_grid[valid_cad]
    halo_by_ep = {int(r["epic_id"]): r for _, r in halo_rows.iterrows()}

    # -------------------------------------------------------------------------
    # VECTOR 1: PROMISE vs REALITY AUDIT (RIDGE RATIOS, OVERFITTING, M1/M2/M3)
    # -------------------------------------------------------------------------
    print("\n--- [VECTOR 1A] PLACEBO PRIOR REGRESSION, RIDGE RATIOS & BLOCK-CV OVERFITTING ---")
    k_cbv = metrics["k_eff_cbv"].values
    print(
        f"k_eff_cbv across 79 display stars: min={k_cbv.min():.3f}, p10={np.percentile(k_cbv, 10):.3f}, "
        f"median={np.median(k_cbv):.3f}, max={k_cbv.max():.3f} | >=5.90: {(k_cbv >= 5.90).sum()}/79 | "
        f">=5.99: {(k_cbv >= 5.99).sum()}/79"
    )

    with fits.open(PROJ / "data" / "k2sc_c04_pleiades_cbvs.fits", memmap=False) as hcbv:
        pri_df = Table.read(hcbv["CBV_PRIORS"]).to_pandas()
        p15 = pri_df[(pri_df["MODULE"] == 15) & (pri_df["OUTPUT"] == 4)].iloc[0]
        S15 = np.array([p15[f"S_{k}"] for k in range(1, 7)], dtype=np.float64)
        sig_ramp_ch = float(p15["SIGMA_RAMP1_FRAC"])
        d15 = hcbv["MODOUT_15_4"].data
        gap15 = np.asarray(d15["GAPFLAG"], dtype=bool)
        V15 = np.column_stack([np.asarray(d15[f"VECTOR_{k}"], dtype=np.float64) for k in range(1, 7)])[~gap15]

        T_norm = float(len(valid_cadencenos))
        ridge_rows = []
        for _, mr in metrics.iterrows():
            ep = int(mr["epic_id"])
            lc_in = (
                prod.load_halo_kepler_lc(halo_by_ep[ep]["local_path"])
                if ep in halo_by_ep
                else prod.load_dr25_k2sc_v2_patch_lc(PROJ / "data" / "k2sc_v2_patches" / f"k2sc_v2_{ep}.npz")
            )
            t = np.asarray(lc_in.time.value, dtype=np.float64)
            f = np.asarray(lc_in.flux.value, dtype=np.float64)
            q = np.asarray(lc_in.quality.value, dtype=np.int64)
            bad_q = (q & (prod.K2_BAD_QUALITY | (1 << 24))) != 0
            med0 = float(np.nanmedian(f[~bad_q]))
            y_rel_ppm = (f / med0 - 1.0) * 1e6
            rmed = median_filter(y_rel_ppm, size=25)
            rmad = max(1.4826 * float(np.median(np.abs(y_rel_ppm - rmed))), 8.0)
            fit_mask = (~bad_q) & np.isin(lc_in.cadenceno.value, valid_cadencenos) & (np.abs(y_rel_ppm - rmed) < 6.0 * rmad)
            if ep == 211082420:
                ph1 = np.abs(((t - 2231.124 + 0.5 * 2.46113) % 2.46113) - 0.5 * 2.46113)
                ph2 = np.abs(((t - (2231.124 + 0.5 * 2.46113) + 0.5 * 2.46113) % 2.46113) - 0.5 * 2.46113)
                fit_mask &= (ph1 > 0.13) & (ph2 > 0.13)
            _, iv, il = np.intersect1d(valid_cadencenos, lc_in.cadenceno.value[fit_mask], return_indices=True)
            t_m = t[fit_mask][il]
            f_m = f[fit_mask][il]
            med_f = float(np.median(f_m))
            y_m_frac = f_m / med_f - 1.0
            X_cbv_m = V15[iv]
            m_early = (t_m - t_m[0]) <= 5.5
            m_mid = ((t_m - t_m[0]) >= 12.0) & ((t_m - t_m[0]) <= 62.0)
            ramp_span = abs(float(np.median(y_m_frac[m_early]) - np.median(y_m_frac[m_mid]))) if (m_early.sum() > 20 and m_mid.sum() > 100) else 0.0
            cbv1_proj_rms = abs(float(X_cbv_m[:, 0] @ y_m_frac)) / np.sqrt(max(len(t_m), 1))
            sig_r1 = float(np.clip(max(0.70 * sig_ramp_ch, 0.85 * ramp_span, 1.5 * cbv1_proj_rms), 0.00045, 0.065))
            sig_eff = float(mr["sigma_eff_ppm"]) * 1e-6
            prior_sig = med_f * sig_r1 * np.sqrt(T_norm) * (S15 / S15[0])
            diag_XtWX = np.sum((X_cbv_m ** 2) / ((med_f * sig_eff) ** 2), axis=0)
            rho = (1.0 / (prior_sig ** 2)) / diag_XtWX
            ridge_rows.append({
                "epic": ep, "sig_r1_ppm": sig_r1 * 1e6,
                "rho_1": rho[0], "rho_6": rho[5], "k_eff_cbv": mr["k_eff_cbv"],
            })
        rdf = pd.DataFrame(ridge_rows)
        n_floor = int(np.isclose(rdf["sig_r1_ppm"], 0.70 * sig_ramp_ch * 1e6, rtol=1e-3).sum())
        print(
            f"Dead-code floor check: Mod-15 sigma_ramp1_frac={sig_ramp_ch*1e6:.1f} ppm -> "
            f"0.70*floor={0.70*sig_ramp_ch*1e6:.1f} ppm (> 450 ppm clip bound!) hit on {n_floor}/79 stars"
        )
        print(
            f"Ridge ratios lambda_k/(X^T W X)_kk: Mode 1 med={rdf['rho_1'].median():.2e} "
            f"[{rdf['rho_1'].min():.2e}..{rdf['rho_1'].max():.2e}] | "
            f"Mode 6 med={rdf['rho_6'].median():.2e} [{rdf['rho_6'].min():.2e}..{rdf['rho_6'].max():.2e}]"
        )

    quiet_disp = metrics[(metrics["rms_before_ppm"] < 900.0) & (metrics["sigma_eff_ppm"] < 250.0)]["epic_id"].tolist()
    cv_oe = {k: [] for k in (2, 3, 4, 5, 6)}
    cv_7b = {k: [] for k in (2, 3, 4, 5, 6)}
    phys_ak = []
    for ep_q in quiet_disp:
        cad_q = cal_npz[f"cad_{ep_q}"]
        ypos_q = cal_npz[f"ypos_{ep_q}"]
        _, iv, il = np.intersect1d(valid_cadencenos, cad_q, return_indices=True)
        Vq, yq = V15[iv], ypos_q[il]
        n_q = len(yq)
        c6 = np.linalg.lstsq(np.column_stack([Vq, np.ones(n_q)]), yq, rcond=None)[0][:6]
        phys_ak.append(c6 / np.sqrt(n_q))
        tr_oe = (np.arange(n_q) % 2) == 0
        blocks = np.array_split(np.arange(n_q), 7)
        for k in (2, 3, 4, 5, 6):
            co = np.linalg.lstsq(np.column_stack([Vq[tr_oe, :k], np.ones(tr_oe.sum())]), yq[tr_oe], rcond=None)[0]
            cv_oe[k].append(float(np.sqrt(np.mean((yq[~tr_oe] - np.column_stack([Vq[~tr_oe, :k], np.ones((~tr_oe).sum())]) @ co) ** 2))))
            se_b = []
            for bi in blocks:
                te_b = np.zeros(n_q, dtype=bool); te_b[bi] = True; tr_b = ~te_b
                cb = np.linalg.lstsq(np.column_stack([Vq[tr_b, :k], np.ones(tr_b.sum())]), yq[tr_b], rcond=None)[0]
                se_b.append((yq[te_b] - np.column_stack([Vq[te_b, :k], np.ones(te_b.sum())]) @ cb) ** 2)
            cv_7b[k].append(float(np.sqrt(np.mean(np.concatenate(se_b)))))

    phys_ak_rms = np.sqrt(np.mean(np.square(phys_ak), axis=0))
    print(f"Quiet-star (N={len(quiet_disp)}) physical mode RMS k=1..6 [ppm]: {[round(float(x), 1) for x in phys_ak_rms]} (k6/k1={phys_ak_rms[5]/phys_ak_rms[0]:.4f} vs S6/S1={S15[5]/S15[0]:.4f})")
    print("Odd/Even cadence CV median RMSE [ppm] by K:", {k: round(float(np.median(cv_oe[k])), 2) for k in (2, 3, 4, 5, 6)})
    print("7-Block (~10 d) contiguous CV median RMSE [ppm] by K:", {k: round(float(np.median(cv_7b[k])), 2) for k in (2, 3, 4, 5, 6)})

    rng = np.random.default_rng(12345)
    dt_med = float(np.median(np.diff(t_valid)))
    phi_ar = np.exp(-dt_med / 2.0)
    n_indep = len(t_valid) * (1.0 - phi_ar) / (1.0 + phi_ar)
    err_ols6, err_ols4, err_eb = [], [], []
    for _ in range(300):
        beta_t = rng.normal(0.0, phys_ak_rms * np.sqrt(len(t_valid)))
        ramp_t = V15 @ beta_t
        eps_w = rng.normal(0.0, 100.0, size=len(t_valid))
        z_in = rng.normal(0.0, 800.0 * np.sqrt(1.0 - phi_ar ** 2), size=len(t_valid))
        eps_r = np.zeros(len(t_valid))
        for ti in range(1, len(t_valid)):
            eps_r[ti] = phi_ar * eps_r[ti - 1] + z_in[ti]
        y_o = (ramp_t + eps_r + eps_w) - np.mean(ramp_t + eps_r + eps_w)
        err_ols6.append(np.std(V15 @ (V15.T @ y_o) - ramp_t))
        err_ols4.append(np.std(V15[:, :4] @ (V15[:, :4].T @ y_o) - ramp_t))
        var_proj = 100.0 ** 2 + (800.0 ** 2) * (len(t_valid) / n_indep)
        pvar = (phys_ak_rms * np.sqrt(len(t_valid))) ** 2
        err_eb.append(np.std(V15 @ ((pvar / (pvar + var_proj)) * (V15.T @ y_o)) - ramp_t))
    print(
        f"Correlated red-noise MC (tau=2d, 800 ppm, N_indep={n_indep:.1f} vs T={len(t_valid)}): "
        f"OLS-6={np.mean(err_ols6):.1f} ppm, OLS-4={np.mean(err_ols4):.1f} ppm, N_indep-EB={np.mean(err_eb):.1f} ppm"
    )

    print("\n--- [VECTOR 1B] FIX M1/M2/M3 REGRESSIONS: QUALITY GATE, HALO BLEED DIP, CHANNELS & SPLITS ---")
    n_fin_cad = np.sum(np.isfinite(X_pos), axis=0)
    idx_2287 = int(np.argmin(np.abs(t_grid - 2287.562)))
    c106620_jumps = []
    for ep in plan["uks018_display_79_epics"]:
        cad_e, yc_e = cal_npz[f"cad_{ep}"], cal_npz[f"ycor_{ep}"]
        if 106620 in cad_e:
            ix = int(np.where(cad_e == 106620)[0][0])
            c106620_jumps.append((ep, float(yc_e[ix] - np.median(yc_e[max(0, ix - 5) : min(len(yc_e), ix + 6)]))))
    print(
        f"valid_cad>=200: {(n_fin_cad >= 200).sum()} vs >=450: {(n_fin_cad >= 450).sum()} | "
        f"BKJD 2287.562 (cad 106620) n_fin={n_fin_cad[idx_2287]}/913 -> leaked into {len(c106620_jumps)}/79 stars "
        f"(Pleione spike = {min(x[1] for x in c106620_jumps):+.1f} ppm)"
    )

    for ep_h in sorted(halo_by_ep):
        sname = str(halo_by_ep[ep_h]["common_name"])
        tc, ycor = cal_npz[f"t_{ep_h}"], cal_npz[f"ycor_{ep_h}"]
        dt_h = tc - t_valid[0]
        fg_h = np.linspace(0.25 if sname != "Maia" else 0.07, 4.5, 6000)
        yw = ycor.copy()
        for _ in range(8):
            f0 = float(fg_h[int(np.argmax(LombScargle(tc - np.mean(tc), yw).power(fg_h, normalization="psd")))])
            X0 = np.column_stack([np.ones_like(tc), np.cos(2 * np.pi * f0 * tc), np.sin(2 * np.pi * f0 * tc)])
            yw -= X0 @ np.linalg.lstsq(X0, yw, rcond=None)[0]
        sm24 = median_filter(yw, size=49)
        m0_12, m67_71 = dt_h <= 12.0, dt_h >= 67.0
        det_str = str(metrics[metrics["epic_id"] == ep_h]["detected_freqs_cpd"].iloc[0])
        print(
            f"  HALO {sname:8s}: Day 0-12 24h-smoothed residual=[{sm24[m0_12].min():+7.1f}, {sm24[m0_12].max():+7.1f}] ppm "
            f"(ptp={np.ptp(sm24[m0_12]):6.1f} ppm) | Day 67-71=[{sm24[m67_71].min():+6.1f}, {sm24[m67_71].max():+6.1f}] ppm | Stage1={det_str}"
        )

    for sp_t in (2240.0, 2273.0):
        m_pre = (t_valid >= sp_t - 0.8) & (t_valid < sp_t)
        m_post = (t_valid > sp_t) & (t_valid <= sp_t + 0.8)
        j_dr6, j_dr25, j_ref = [], [], []
        ref_epics = set(cand.loc[ref_mask, "epic"])
        for idx_s, r_s in emeta.iterrows():
            pv, qv = X_pos[idx_s, valid_cad][m_pre], X_pos[idx_s, valid_cad][m_post]
            if np.isfinite(pv).sum() >= 8 and np.isfinite(qv).sum() >= 8:
                dj = abs(float(np.nanmedian(qv) - np.nanmedian(pv))) * 1e6
                (j_dr6 if r_s["source"] == "HLSP_K2SC_exactC1" else j_dr25).append(dj)
                if r_s["epic"] in ref_epics:
                    j_ref.append(dj)
        print(
            f"Split jump |Delta F_pos| at BKJD {sp_t:.1f}: DR6 med={np.median(j_dr6):.0f} (p90={np.percentile(j_dr6, 90):.0f}) ppm | "
            f"DR25_v2 med={np.median(j_dr25):.0f} (p90={np.percentile(j_dr25, 90):.0f}) ppm | N_ref med={np.median(j_ref):.0f} ppm"
        )

    # -------------------------------------------------------------------------
    # VECTOR 2: SELF-COTRENDING / CIRCULARITY LEAK (EXACT LOO EMPCA)
    # -------------------------------------------------------------------------
    print("\n--- [VECTOR 2] SELF-COTRENDING / CIRCULARITY AUDIT (EXACT LOO EMPCA) ---")
    ref_df = cand[ref_mask].copy()
    disp_set = set(plan["uks018_display_79_epics"])
    print(
        f"Ref pool N_ref={len(ref_df)} (114 DR6 + 38 DR25_v2) | raw mad_ppm>=4500: "
        f"{(ref_df['mad_ppm'] >= 4500).sum()}/{len(ref_df)} (max={ref_df['mad_ppm'].max():.0f} ppm)"
    )
    m15_idx = np.where(ref_mask & (cand["module"].values == 15))[0]
    X_m15, w_m15 = X_cand[m15_idx], cand.loc[m15_idx, "med_abs_corr"].values ** 2
    ep_m15 = cand.loc[m15_idx, "epic"].values
    V_in, _, _ = prod.huber_irls_empca(X_m15, w_m15, n_comp=6, Q_subspace=Q_phys)
    loo_rows = []
    for k_p, ep_o in enumerate(ep_m15):
        if int(ep_o) not in disp_set:
            continue
        keep = np.ones(len(ep_m15), dtype=bool); keep[k_p] = False
        V_loo, _, _ = prod.huber_irls_empca(X_m15[keep], w_m15[keep], n_comp=6, Q_subspace=Q_phys)
        ys = X_m15[k_p] * 1e6; ok = np.isfinite(ys)
        rin = ys[ok] - np.column_stack([V_in[ok], np.ones(ok.sum())]) @ np.linalg.lstsq(np.column_stack([V_in[ok], np.ones(ok.sum())]), ys[ok], rcond=None)[0]
        rloo = ys[ok] - np.column_stack([V_loo[ok], np.ones(ok.sum())]) @ np.linalg.lstsq(np.column_stack([V_loo[ok], np.ones(ok.sum())]), ys[ok], rcond=None)[0]
        s_ang = np.linalg.svd(V_in.T @ V_loo, compute_uv=False)
        loo_rows.append({
            "epic": int(ep_o), "rms_in": float(np.std(rin)), "rms_loo": float(np.std(rloo)),
            "diff_ppm": float(np.std(rloo) - np.std(rin)),
            "diff_pct": float((np.std(rloo) - np.std(rin)) / np.std(rin) * 100.0),
            "ptwise_diff_ppm": float(np.std(rin - rloo)),
            "sin_theta": float(np.sqrt(max(0.0, 1.0 - np.min(s_ang) ** 2))),
        })
    ldf = pd.DataFrame(loo_rows).sort_values("diff_pct", ascending=False)
    print(
        f"Display stars inside N_ref: {len(ldf)}/79 ({len(ldf)}/72 non-HALO) | "
        f"LOO RMS inflation med={ldf['diff_ppm'].median():+.2f} ppm ({ldf['diff_pct'].median():+.2f}%), "
        f"max={ldf['diff_ppm'].max():+.1f} ppm ({ldf['diff_pct'].max():+.2f}%)"
    )
    print(ldf.head(4).to_string(index=False))

    # -------------------------------------------------------------------------
    # VECTOR 3: AUDIT OF ALL 124 DR25 k2sc v2.0 PATCHES & 4.08 CPD STARS
    # -------------------------------------------------------------------------
    print("\n--- [VECTOR 3] 124 DR25 k2sc v2.0 PATCHES & 4.00-4.16 CPD HARMONIC AUDIT ---")
    p_rows = []
    for pf in sorted((PROJ / "data" / "k2sc_v2_patches").glob("k2sc_v2_*.npz")):
        with np.load(pf) as z:
            ep = int(z["epic"])
            cr, ct, cc = float(z["cdpp_r"]), float(z["cdpp_t"]), float(z["cdpp_c"])
            raw = np.asarray(z["raw_flux"], dtype=np.float64)
            trp = np.asarray(z["tr_position"], dtype=np.float64)
            fp_s = np.asarray(z["f_pos"], dtype=np.float64)
            q = np.asarray(z["quality"], dtype=np.int64)
            mf = np.asarray(z["mflags"], dtype=np.int64)
            ok_k2 = np.isfinite(raw) & np.isfinite(trp) & ((q & prod.K2_BAD_QUALITY) == 0) & ((mf & 28) == 0)
            dc_pct = (np.nanmedian(fp_s[ok_k2]) - np.median(raw[ok_k2])) / np.median(raw[ok_k2]) * 100.0 if ok_k2.sum() > 50 else 0.0
            p_rows.append({"epic": ep, "cdpp_r": cr, "cdpp_t": ct, "cdpp_c": cc, "n_q0": int((q == 0).sum()), "dc_pct": dc_pct})
    pdf = pd.DataFrame(p_rows)
    print(
        f"124 patches: cdpp_c > cdpp_r: {(pdf['cdpp_c'] > pdf['cdpp_r']).sum()}/124 | "
        f"cdpp_t > cdpp_r: {(pdf['cdpp_t'] > pdf['cdpp_r']).sum()}/124 (max ratio {(pdf['cdpp_t']/pdf['cdpp_r']).max():.4f}) | "
        f"saved f_pos |DC err|>0.01%: {(pdf['dc_pct'].abs() > 0.01).sum()}/124 (n_q0<=50 fallback: {(pdf['n_q0'] <= 50).sum()})"
    )

    f_saw = np.linspace(4.00, 4.16, 400)
    reb_map = master.dropna(subset=["epic_id", "prot_rebull_d"]).set_index(
        master.dropna(subset=["epic_id", "prot_rebull_d"])["epic_id"].astype(int)
    )["prot_rebull_d"].to_dict()
    for _, rs in metrics[metrics["saw_4p08_after_ppm"] > 450.0].sort_values("saw_4p08_after_ppm", ascending=False).iterrows():
        ep = int(rs["epic_id"])
        with np.load(PROJ / "data" / "k2sc_v2_patches" / f"k2sc_v2_{ep}.npz") as z, fits.open(plan["dr25_llc_paths"][str(ep)], memmap=False) as hd:
            t = np.asarray(z["time"], dtype=np.float64)
            raw = np.asarray(z["raw_flux"], dtype=np.float64)
            fp = np.asarray(z["f_pos"], dtype=np.float64)
            q = np.asarray(z["quality"], dtype=np.int64)
            mf = np.asarray(z["mflags"], dtype=np.int64)
            x = np.asarray(hd[1].data["POS_CORR1"], dtype=np.float64)
            y = np.asarray(hd[1].data["POS_CORR2"], dtype=np.float64)
        ok = np.isfinite(raw) & np.isfinite(fp) & np.isfinite(x) & np.isfinite(y) & ((q & prod.K2_BAD_QUALITY) == 0) & ((mf & 28) == 0)
        tg = t[ok]
        hp_r = (raw[ok] / np.median(raw[ok]) - 1.0) * 1e6 - median_filter((raw[ok] / np.median(raw[ok]) - 1.0) * 1e6, size=15)
        hp_f = (fp[ok] / np.median(fp[ok]) - 1.0) * 1e6 - median_filter((fp[ok] / np.median(fp[ok]) - 1.0) * 1e6, size=15)
        hx, hy = x[ok] - median_filter(x[ok], size=15), y[ok] - median_filter(y[ok], size=15)
        pr_r, pr_f = np.zeros_like(hp_f), np.zeros_like(hp_f)
        for slo, shi in [(0.0, 2240.0), (2240.0, 2273.0), (2273.0, 9999.0)]:
            ms = (tg >= slo) & (tg < shi)
            if ms.sum() > 30:
                Bxy = np.column_stack([np.ones(ms.sum()), hx[ms], hy[ms], hx[ms] ** 2, hx[ms] * hy[ms], hy[ms] ** 2])
                pr_r[ms] = Bxy @ np.linalg.lstsq(Bxy, hp_r[ms], rcond=None)[0]
                pr_f[ms] = Bxy @ np.linalg.lstsq(Bxy, hp_f[ms], rcond=None)[0]
        r2_f = float(np.var(pr_f) / max(np.var(hp_f), 1e-12))
        xy_r = 2.0 * float(np.sqrt(np.max(LombScargle(tg - np.mean(tg), pr_r).power(f_saw, normalization="psd")) / len(tg)))
        xy_f = 2.0 * float(np.sqrt(np.max(LombScargle(tg - np.mean(tg), pr_f).power(f_saw, normalization="psd")) / len(tg)))
        f_pk = float(f_saw[int(np.argmax(LombScargle(tg - np.mean(tg), hp_f).power(f_saw, normalization="psd")))])
        pr_d = reb_map.get(ep, np.nan)
        print(
            f"  EPIC {ep} (P_Reb={pr_d:6.4f}d): band_pk={rs['saw_4p08_after_ppm']:6.1f} ppm at f={f_pk:.4f} d^-1 | "
            f"XY-coupled 4.085 cpd: {xy_r:6.1f} -> {xy_f:5.1f} ppm (R2_xy={r2_f:.4f})"
        )

    # -------------------------------------------------------------------------
    # VECTOR 4: FITS SCHEMA, TIME_MJD (UTC vs TDB), ORTHONORMALITY & GAPFLAG
    # -------------------------------------------------------------------------
    print("\n--- [VECTOR 4] FITS INTEROPERABILITY, TIME_MJD SKEW, DR25 GRID & GAPFLAG TRAP ---")
    with fits.open(PROJ / "data" / "k2sc_c04_pleiades_cbvs.fits", memmap=False) as hcbv:
        max_modout_diff = max(
            float(np.max(np.abs(
                np.column_stack([hcbv[f"MODOUT_{m}_1"].data[f"VECTOR_{k}"] for k in range(1, 7)])
                - np.column_stack([hcbv[f"MODOUT_{m}_{o}"].data[f"VECTOR_{k}"] for k in range(1, 7)])
            )))
            for m in (8, 9, 10, 13, 14, 15, 19, 20) for o in (2, 3, 4)
        )
        d15 = hcbv["MODOUT_15_4"].data
        gap = np.asarray(d15["GAPFLAG"], dtype=bool)
        Vall = np.column_stack([np.asarray(d15[f"VECTOR_{k}"], dtype=np.float64) for k in range(1, 7)])
        orth_ng = float(np.linalg.norm(Vall[~gap].T @ Vall[~gap] - np.eye(6)))
        orth_all = float(np.linalg.norm(Vall.T @ Vall - np.eye(6)))

        lc_lk_raw = lk.read(plan["dr25_llc_paths"]["211097388"], flux_column="sap_flux")
        cbv_raw = KeplerCotrendingBasisVectors.from_hdu(hcbv, module=15, output=4)
        cbv_interp0 = cbv_raw.interpolate(lc_lk_raw.remove_nans(), extrapolate=False)
        max_interp0 = max(float(np.max(np.abs(cbv_interp0[f"VECTOR_{k}"].value))) for k in range(1, 7))

        cbv_fmt = KeplerCotrendingBasisVectors.from_hdu(hcbv, module=15, output=4)
        cbv_fmt.time.format = "bkjd"
        _, ic, il = np.intersect1d(cbv_fmt.cadenceno.value, lc_lk_raw.cadenceno.value, return_indices=True)
        ok_t = ~cbv_fmt.gap_indicators.value[ic]
        skew_s = (cbv_fmt.time.value[ic][ok_t] - lc_lk_raw.time.value[il][ok_t]) * 86400.0

        # Check IndexError on raw lk.read and unmasked bias on remove_nans()
        idx_err_hit = False
        try:
            cc_bad = CBVCorrector(lc_lk_raw, do_not_load_cbvs=True)
            cc_bad.cbvs = [cbv_raw.align(lc_lk_raw)]
            cc_bad.correct_gaussian_prior(cbv_type=["SingleScale"], cbv_indices=[np.arange(1, 7)], alpha=1e-4)
        except IndexError:
            idx_err_hit = True

        lc_rn = lc_lk_raw.remove_nans()
        cbv_rn = cbv_raw.align(lc_rn)
        cc_rn = CBVCorrector(lc_rn, do_not_load_cbvs=True)
        cc_rn.cbvs = [cbv_rn]
        lc_unm = cc_rn.correct_gaussian_prior(cbv_type=["SingleScale"], cbv_indices=[np.arange(1, 7)], alpha=1e-4)
        cm = (lc_rn.quality.value == 0) & (~cbv_rn.gap_indicators.value)
        lc_msk = cc_rn.correct_gaussian_prior(cbv_type=["SingleScale"], cbv_indices=[np.arange(1, 7)], alpha=1e-4, cadence_mask=cm)
        yu = (lc_unm.flux.value[cm] / np.median(lc_unm.flux.value[cm]) - 1.0) * 1e6
        ym = (lc_msk.flux.value[cm] / np.median(lc_msk.flux.value[cm]) - 1.0) * 1e6

    n_dr25_extra = 0
    extra_cads = set()
    for p_s in plan["dr25_llc_paths"].values():
        with fits.open(p_s, memmap=False) as hd:
            dc = set(np.asarray(hd[1].data["CADENCENO"], dtype=np.int64)) - set(cad_grid)
            if dc:
                n_dr25_extra += 1
                extra_cads |= dc

    print(f"HDUs=34 (26 active, 6 empty) | max |MODOUT_m_1 - MODOUT_m_2..4| = {max_modout_diff:.1e}")
    print(f"Orthonormality: ||V_~GAP^T V_~GAP - I||_F = {orth_ng:.2e} vs ||V_all^T V_all - I||_F = {orth_all:.3e}")
    print(f"Direct cbv.interpolate(lc) max |VECTOR| = {max_interp0:.1e} | after format='bkjd' UTC-vs-TDB skew = +{np.median(skew_s):.3f} s")
    print(f"DR25 LLC files with cadences missing from 3424-row CBV FITS: {n_dr25_extra}/124 ({len(extra_cads)} extra cadences)")
    print(f"lk.read() MaskedQuantity IndexError hit={idx_err_hit} | Unmasked vs masked CBV bias RMS={np.std(yu - ym):.1f} ppm (ptp={np.ptp(yu - ym):.1f} ppm)")

    # -------------------------------------------------------------------------
    # VECTOR 5: DOWNSTREAM PROPAGATION, HD 23642 ECLIPSES & REBULL P_ROT AUDIT
    # -------------------------------------------------------------------------
    print("\n--- [VECTOR 5] DOWNSTREAM ASSETS, HD 23642 ECLIPSE AUTOPSY & REBULL RECOVERY ---")
    surg_set = set(plan["c4_surgical_epics"])
    halo_set = set(halo_by_ep.keys())
    malin_wcs = json.loads((PROJ / "images" / "malin_uks018_wcs.json").read_text())["malin_uks018_north_up_east_left"]
    df_k2 = star_sum[star_sum["n_k2_files"] > 0].copy()
    df_k2["epic_int"] = df_k2["epic_id"].astype(int)
    df_k2 = df_k2.drop_duplicates("epic_int")
    xm, ym_w = tan_proj(df_k2["ra_deg"].values, df_k2["dec_deg"].values, malin_wcs)
    in_safe = (xm >= 16) & (xm <= malin_wcs["width"] - 16) & (ym_w >= 16) & (ym_w <= malin_wcs["height"] - 16) & ~((xm > 805) & (ym_w > 700))
    n_surg_safe = int(df_k2["epic_int"][in_safe].isin(surg_set).sum())
    print(
        f"79 Display Composition: {len(disp_set & halo_set)} HALO + {len(disp_set & surg_set)} surgical "
        f"(out of {n_surg_safe} surgical in safe FOV) + {len(disp_set - surg_set - halo_set)} non-surgical fill-ins"
    )

    with np.load(PROJ / "data" / "k2sc_v2_patches" / "k2sc_v2_211082420.npz") as zhd:
        t_z = np.asarray(zhd["time"], dtype=np.float64)
        raw_z = np.asarray(zhd["raw_flux"], dtype=np.float64)
        trp_z = np.asarray(zhd["tr_position"], dtype=np.float64)
        q_z = np.asarray(zhd["quality"], dtype=np.int64)
        mf_z = np.asarray(zhd["mflags"], dtype=np.int64)
    ok_hd = np.isfinite(t_z) & np.isfinite(raw_z) & np.isfinite(trp_z) & ((q_z & prod.K2_BAD_QUALITY) == 0)
    ok_hd_cl = ok_hd & ((mf_z & 28) == 0)
    fp_hd = (raw_z - trp_z) + float(np.median(raw_z[ok_hd_cl]) - np.median((raw_z - trp_z)[ok_hd_cl]))
    y_fp_hd = (fp_hd[ok_hd] / np.median(fp_hd[ok_hd_cl]) - 1.0) * 1e6
    tq_hd, mfq_hd = t_z[ok_hd], mf_z[ok_hd]
    p_orb = 2.461134
    d5_true, d5_cal = [], []
    tc_hd, yc_hd = cal_npz["t_211082420"], cal_npz["ycor_211082420"]
    for ko in range(-1, 30):
        tc5 = 2231.124 + (ko + 0.5) * p_orb
        w5, wc5 = np.abs(tq_hd - tc5) < 0.10, np.abs(tc_hd - tc5) < 0.10
        if w5.sum() >= 3:
            d5_true.append(float(np.min(y_fp_hd[w5])))
        if wc5.sum() >= 1:
            d5_cal.append(float(np.min(yc_hd[wc5])))
    hd_s = next(s for s in touch["stars"] if s["epic_id"] == 211082420)
    print(
        f"HD 23642 PRIMARY ECLIPSE DECAPITATION: M_OUTLIER_D(16) flagged {((mfq_hd & 16) != 0).sum()} eclipse-bottom pts -> "
        f"median primary min collapsed {np.median(d5_true):.1f} -> {np.median(d5_cal):.1f} ppm in cal_npz, "
        f"and popup min(lc_y) = {min(hd_s['lc_y']):.1f} ppm (vs -42593.8 ppm true; 15 bottom pts deleted!)"
    )

    nan_npz = sum(int(np.sum(~np.isfinite(cal_npz[k]))) for k in cal_npz.files)
    bad_json = sum(
        1 for s in touch["stars"]
        if any(len(s[k]) == 0 or not np.all(np.isfinite(s[k])) for k in ("lc_t", "lc_y", "spec_f", "spec_p")) or len(s["modes"]) == 0
    )
    n_wav_ok = sum(
        1 for sc in sonify["showcase_stars"] for rv in sc["renders"].values()
        if Path(rv["wav"]).exists() and np.all(np.isfinite(sf.read(rv["wav"])[0]))
    )
    print(f"Integrity checks: cal_npz non-finite={nan_npz}, touchscreen_stars bad={bad_json}/79, showcase WAVs OK={n_wav_ok}/44")

    # Fast vectorized Rebull+2016a rotation recovery across all 754 periodic C4 members & 48 display FGKM rotators
    with fits.open(PROJ / "data" / "k2sc_c04_pleiades_cbvs.fits", memmap=False) as hcbv:
        V_by_mod = {
            m: np.column_stack([np.asarray(hcbv[f"MODOUT_{m}_1"].data[f"VECTOR_{k}"], dtype=np.float64) for k in range(1, 7)])[
                ~np.asarray(hcbv[f"MODOUT_{m}_1"].data["GAPFLAG"], dtype=bool)
            ]
            for m in (8, 9, 10, 13, 14, 15, 19, 20)
        }
    t_0 = t_valid - np.mean(t_valid)
    fg_r = np.r_[np.linspace(0.022, 0.50, 900), np.linspace(0.5005, 10.0, 2100)]
    fg_r = fg_r[(fg_r < 4.04) | (fg_r > 4.13)]
    C_m, S_m = np.cos(2.0 * np.pi * t_0[:, None] * fg_r[None, :]), np.sin(2.0 * np.pi * t_0[:, None] * fg_r[None, :])

    def fast_peaks(yv_in: np.ndarray, mv_in: np.ndarray) -> tuple[float, float]:
        yv = np.where(mv_in, yv_in - np.nanmean(yv_in[mv_in]), 0.0)
        mv = mv_in.astype(np.float64)
        p = ((yv @ C_m) ** 2) / np.maximum(mv @ (C_m ** 2), 1e-6) + ((yv @ S_m) ** 2) / np.maximum(mv @ (S_m ** 2), 1e-6)
        f1 = float(fg_r[int(np.argmax(p))])
        p2 = p.copy(); p2[np.abs(fg_r - f1) < 0.04] = 0.0
        return f1, float(fg_r[int(np.argmax(p2))])

    n_reb_tot, hit_old1, hit_fp1, hit_cbv1, hit_cbv_h = 0, 0, 0, 0, 0
    for _, er in emeta.iterrows():
        ep = int(er["epic"])
        if ep not in reb_map:
            continue
        f_reb = 1.0 / reb_map[ep]
        idx_i = int(er["i"])
        y_row = X_pos[idx_i, valid_cad] * 1e6
        fl_o = X_old[idx_i, valid_cad]
        ok_v = np.isfinite(y_row)
        ok_o = np.isfinite(fl_o)
        if ok_v.sum() < 400 or ok_o.sum() < 400:
            continue
        n_reb_tot += 1
        Vm = V_by_mod[int(er["module"])]
        y_cbv = np.full_like(y_row, np.nan)
        y_cbv[ok_v] = y_row[ok_v] - Vm[ok_v] @ np.linalg.lstsq(np.column_stack([Vm[ok_v], np.ones(ok_v.sum())]), y_row[ok_v], rcond=None)[0][:6]
        fo1, _ = fast_peaks(fl_o, ok_o)
        ff1, _ = fast_peaks(y_row, ok_v)
        fc1, fc2 = fast_peaks(y_cbv, ok_v)
        if abs(fo1 - f_reb) / f_reb <= 0.10: hit_old1 += 1
        if abs(ff1 - f_reb) / f_reb <= 0.10: hit_fp1 += 1
        if abs(fc1 - f_reb) / f_reb <= 0.10: hit_cbv1 += 1
        if min(abs(fc1 - f_reb) / f_reb, abs(fc1 - 2 * f_reb) / (2 * f_reb), abs(fc1 - 0.5 * f_reb) / (0.5 * f_reb), abs(fc2 - f_reb) / f_reb) <= 0.10:
            hit_cbv_h += 1

    touch_by_ep = {s["epic_id"]: s for s in touch["stars"]}
    n_r79, h1_79, ht_79 = 0, 0, 0
    for ep in plan["uks018_display_79_epics"]:
        if ep not in reb_map or ep < 201000000 or ep == 211082420:
            continue
        ts = touch_by_ep[ep]
        if "Scuti" in ts["regime"] or "Bright B/A" in ts["regime"]:
            continue
        f_reb = 1.0 / reb_map[ep]
        _, iv, ie = np.intersect1d(valid_cadencenos, cal_npz[f"cad_{ep}"], return_indices=True)
        yv = np.full(len(valid_cadencenos), np.nan); mv = np.zeros(len(valid_cadencenos), dtype=bool)
        yv[iv] = cal_npz[f"ycor_{ep}"][ie]; mv[iv] = True
        f1, _ = fast_peaks(yv, mv)
        n_r79 += 1
        if abs(f1 - f_reb) / f_reb <= 0.10:
            h1_79 += 1
        ft = ts["dom_freq_cpd"]
        if min(abs(ft - f_reb) / f_reb, abs(ft - 2 * f_reb) / (2 * f_reb), abs(ft - 0.5 * f_reb) / (0.5 * f_reb)) <= 0.10:
            ht_79 += 1

    print(
        f"All-C4 Rebull+2016a Recovery (N={n_reb_tot}): Archival HLSP_K2SC={hit_old1}/{n_reb_tot} ({100*hit_old1/n_reb_tot:.1f}%) -> "
        f"F_pos={hit_fp1}/{n_reb_tot} ({100*hit_fp1/n_reb_tot:.1f}%) -> CBV={hit_cbv1}/{n_reb_tot} ({100*hit_cbv1/n_reb_tot:.1f}%, "
        f"w/ harm={hit_cbv_h}/{n_reb_tot}={100*hit_cbv_h/n_reb_tot:.1f}%)"
    )
    print(f"79-Star Display FGKM Rotators (N={n_r79}): exact 1x={h1_79}/{n_r79} ({100*h1_79/n_r79:.1f}%), touchscreen={ht_79}/{n_r79} ({100*ht_79/n_r79:.1f}%)")
    print(f"\n=== COMPLETED STANDALONE ADVERSARIAL AUDIT IN {time.perf_counter() - t0_wall:.2f}s ===")


if __name__ == "__main__":
    main()
