#!/usr/bin/env python3
"""
Stage 1 of K2SC + Ensemble CBV Production Pipeline:
  1. Identify all 79 surgical K2SC Campaign 4 targets across the 913-star Pleiades ensemble
     using the Adversarial Review's exact XY-coupled sawtooth & CDPP criterion.
  2. Select the exact 79 K2 Pleiades member stars inside David Malin's UKS 18 FOV for the
     uncrowded touchscreen display (all 7 Seven Sisters + K2 showcase stars + visible in-FOV
     surgical & bright high-SNR K2 Pleiades members with >=10 px circle separation).
  3. Download missing MAST DR25 `ktwo<epic>-c04_llc.fits` files (~380 KB each) for the union
     of C4 surgical stars and the 79-star UKS 18 K2 display set so all fresh `k2sc` v2.0 runs
     operate on genuine DR25 `SAP_FLUX` rather than 2015 DR6 reconstructions.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import urllib.parse
import urllib.request

import astropy.io.fits as fits
from astropy.timeseries import LombScargle
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

PROJ = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
MASTER_CSV = PROJ / "catalogs" / "pleiades_members_master.csv"
STAR_SUM_CSV = PROJ / "catalogs" / "pleiades_stars_with_lc_summary.csv"
MANIFEST_CSV = PROJ / "catalogs" / "pleiades_lightcurves_manifest.csv"
INV_CSV = PROJ / "data" / "mast_inventory_products.csv"
MALIN_WCS_JSON = PROJ / "images" / "malin_uks018_wcs.json"
OUT_PLAN_JSON = PROJ / "data" / "k2sc_v2_target_plan.json"
DR25_DIR = PROJ / "data" / "mast_cache" / "mastDownload" / "K2"

HALO_EPICS = {200007767, 200007768, 200007769, 200007770, 200007771, 200007772, 200007773}
SHOWCASE_K2_EPICS = HALO_EPICS | {211082420, 211044267, 211088007, 211063000}


def tan_proj(ra_deg: np.ndarray, dec_deg: np.ndarray, w: dict) -> tuple[np.ndarray, np.ndarray]:
    ra, dec = np.deg2rad(ra_deg), np.deg2rad(dec_deg)
    ra0, dec0 = np.deg2rad(w["crval_deg"][0]), np.deg2rad(w["crval_deg"][1])
    dra = ra - ra0
    cos_c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(dra)
    xi = np.rad2deg(np.cos(dec) * np.sin(dra) / cos_c)
    eta = np.rad2deg((np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(dra)) / cos_c)
    inv_cd = np.linalg.inv(np.asarray(w["cd_matrix"], dtype=float))
    dx = inv_cd[0, 0] * xi + inv_cd[0, 1] * eta
    dy = inv_cd[1, 0] * xi + inv_cd[1, 1] * eta
    return (w["crpix_1based"][0] - 1.0) + dx, w["height"] - (w["crpix_1based"][1] + dy)


def download_one_dr25(epic: int, data_uri: str) -> tuple[int, str, bool]:
    obs_dir = DR25_DIR / f"ktwo{epic}-c04_lc"
    obs_dir.mkdir(parents=True, exist_ok=True)
    dest = obs_dir / f"ktwo{epic}-c04_llc.fits"
    if dest.exists() and dest.stat().st_size > 50_000:
        return epic, str(dest), True
    url = "https://mast.stsci.edu/api/v0.1/Download/file?uri=" + urllib.parse.quote(data_uri, safe=":/")
    req = urllib.request.Request(url, headers={"User-Agent": "PleiadesSonification/1.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        payload = resp.read()
    if len(payload) < 20_000:
        return epic, "", False
    dest.write_bytes(payload)
    return epic, str(dest), True


def main():
    master = pd.read_csv(MASTER_CSV)
    star_sum = pd.read_csv(STAR_SUM_CSV)
    manifest = pd.read_csv(MANIFEST_CSV)
    inv = pd.read_csv(INV_CSV)
    malin_wcs = json.loads(MALIN_WCS_JSON.read_text())["malin_uks018_north_up_east_left"]

    k2sc_rows = manifest[(manifest["mission_group"] == "K2") & (manifest["author"] == "K2SC")].drop_duplicates("epic_id").reset_index(drop=True)

    # Exact Adversarial Review physical surgical selector across all 913 K2SC stars
    f_saw = np.linspace(4.05, 4.12, 120)
    f_bg = np.r_[np.linspace(3.5, 3.9, 80), np.linspace(4.25, 4.65, 80)]
    surgical_epics = set()

    for _, r in k2sc_rows.iterrows():
        ep = int(r["epic_id"])
        with fits.open(r["local_path"], memmap=False) as hdul:
            hsap = hdul["SAP"].header
            d = hdul["SAP"].data
            t = np.asarray(d["time"], dtype=np.float64)
            fl = np.asarray(d["flux"], dtype=np.float64)
            trt = np.asarray(d["trtime"], dtype=np.float64)
            trp = np.asarray(d["trposi"], dtype=np.float64)
            x = np.asarray(d["x"], dtype=np.float64)
            y = np.asarray(d["y"], dtype=np.float64)
            qual = np.asarray(d["quality"], dtype=np.int64)
            mf = np.asarray(d["mflags"], dtype=np.int64)

            f_buggy = fl + trt - float(np.nanmean(trt))
            f_raw = f_buggy + trp - float(np.nanmean(trp))
            good = np.isfinite(f_raw) & (qual == 0) & ((mf & 28) == 0)
            cdppr = float(hsap.get("CDPPR", np.nan))
            cdppt = float(hsap.get("CDPPT", np.nan))

            if good.sum() <= 500:
                surgical_epics.add(ep)
                continue
            med_bug = float(np.median(f_buggy[good]))
            f_unanch = f_raw - trp
            f_ex = f_unanch + float(np.median(f_raw[good]) - np.median(f_unanch[good]))
            med_ex = float(np.median(f_ex[good]))
            if not np.isfinite(med_bug) or med_bug <= 0 or not np.isfinite(med_ex) or med_ex <= 0:
                surgical_epics.add(ep)
                continue
            if np.isfinite(cdppr) and np.isfinite(cdppt) and cdppt >= 0.92 * cdppr:
                surgical_epics.add(ep)
                continue

            tg = t[good]
            yr_ex = (f_ex[good] / med_ex - 1.0) * 1e6
            hp_ex = yr_ex - median_filter(yr_ex, size=15)
            p_ex = LombScargle(tg - np.mean(tg), hp_ex).power(f_saw, normalization="psd")
            p_bg = LombScargle(tg - np.mean(tg), hp_ex).power(f_bg, normalization="psd")
            saw_snr_ex = float(np.sqrt(np.max(p_ex) / max(float(np.median(p_bg)), 1e-30)))

            ok_xy = np.isfinite(x[good]) & np.isfinite(y[good])
            saw_xy_amp, r2_xy = 0.0, 0.0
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

            if ((saw_xy_amp > 150.0) and (r2_xy > 0.05)) or ((saw_snr_ex > 5.0) and (r2_xy > 0.03)):
                surgical_epics.add(ep)

    print(f"Identified {len(surgical_epics)} surgical C4 stars across the 913-star ensemble.")

    # Build the exact 79-star K2 Pleiades display sample inside David Malin's UKS 18 FOV!
    df_m = star_sum[star_sum["n_k2_files"] > 0].merge(
        master[["gaia_dr3_source_id", "hd_id", "hip_id", "prot_rebull_d"]],
        on="gaia_dr3_source_id", how="left", suffixes=("", "_m")
    )
    df_m["epic_int"] = df_m["epic_id"].astype(int)
    df_m = df_m.sort_values("g_mag").drop_duplicates("epic_int").reset_index(drop=True)
    xm, ym = tan_proj(df_m["ra_deg"].values, df_m["dec_deg"].values, malin_wcs)
    df_m["x_malin"], df_m["y_malin"] = xm, ym
    # Safe padded UKS 18 FOV avoiding lower-right AAO logo (x > 805 & y > 700)
    df_m["in_malin_safe"] = (
        (xm >= 16) & (xm <= malin_wcs["width"] - 16)
        & (ym >= 16) & (ym <= malin_wcs["height"] - 16)
        & ~((xm > 805) & (ym > 700))
    )

    fov_df = df_m[df_m["in_malin_safe"]].copy()
    selected_epics = []
    selected_xy = []

    def try_add(row_s, min_sep_px: float = 11.0, force: bool = False):
        ep_s = int(row_s["epic_int"])
        if ep_s in selected_epics:
            return False
        xs, ys = float(row_s["x_malin"]), float(row_s["y_malin"])
        if not force and selected_xy:
            dists = [np.hypot(xs - px, ys - py) for px, py in selected_xy]
            if min(dists) < min_sep_px:
                return False
        selected_epics.append(ep_s)
        selected_xy.append((xs, ys))
        return True

    # Tier 1: All in-FOV K2 showcase stars (7 Seven Sisters + HD 23642 + V650 Tau + V624 Tau + EPIC 211063000)
    for _, rs in fov_df[fov_df["epic_int"].isin(SHOWCASE_K2_EPICS)].sort_values("g_mag").iterrows():
        try_add(rs, force=True)

    # Tier 2: Visible (G <= 15.0) surgical K2 Pleiades stars in UKS 18 FOV
    surg_vis = fov_df[fov_df["epic_int"].isin(surgical_epics) & (fov_df["g_mag"] <= 15.0)].sort_values("g_mag")
    for _, rs in surg_vis.iterrows():
        if len(selected_epics) >= 79:
            break
        try_add(rs, min_sep_px=12.0)

    # Tier 3: Fill up to exact N = 79 uncrowded visible K2 Pleiades stars in UKS 18 FOV (ordered by G mag)
    for _, rs in fov_df.sort_values("g_mag").iterrows():
        if len(selected_epics) >= 79:
            break
        try_add(rs, min_sep_px=13.0)

    assert len(selected_epics) == 79, f"Expected 79 display stars, got {len(selected_epics)}"
    pts = np.array(selected_xy)
    dmat = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1])
    np.fill_diagonal(dmat, 1e9)
    print(
        f"Selected exact {len(selected_epics)} uncrowded K2 Pleiades stars in UKS 18 FOV: "
        f"G_max = {fov_df[fov_df['epic_int'].isin(selected_epics)]['g_mag'].max():.2f}, "
        f"median NN = {np.median(dmat.min(axis=1)):.1f} px, min NN = {dmat.min():.1f} px"
    )

    # Union of non-HALO EPICs needing fresh DR25 `ktwo*-c04_llc.fits` for `k2sc` v2.0!
    k2sc_run_epics = sorted((surgical_epics | set(selected_epics)) - HALO_EPICS)
    print(f"Total non-HALO EPICs queued for fresh DR25 `k2sc` v2.0 detrending: {len(k2sc_run_epics)}")

    # Map EPIC -> MAST DR25 LLC `dataURI` from `mast_inventory_products.csv`
    k2_inv = inv[(inv["mission_group"] == "K2") & (inv["author"] == "K2") & inv["productFilename"].astype(str).str.endswith("_llc.fits")].copy()
    uri_by_epic = {}
    for _, ir in k2_inv.iterrows():
        tname = str(ir["target_name"]).replace("ktwo", "").strip()
        if tname.isdigit():
            uri_by_epic[int(tname)] = str(ir["dataURI"])

    # Also check already-downloaded local K2 LLC paths
    dr25_paths = {}
    missing_jobs = []
    for ep in k2sc_run_epics:
        cand_p = DR25_DIR / f"ktwo{ep}-c04_lc" / f"ktwo{ep}-c04_llc.fits"
        if cand_p.exists() and cand_p.stat().st_size > 50_000:
            dr25_paths[str(ep)] = str(cand_p)
        elif ep in uri_by_epic:
            missing_jobs.append((ep, uri_by_epic[ep]))
        else:
            # Construct standard MAST K2 C4 DR25 URI pattern: mast:K2/url/missions/k2/lightcurves/c4/211000000/44000/ktwo211044267-c04_llc.fits
            ep_s = f"{ep:09d}"
            uri_guess = f"mast:K2/url/missions/k2/lightcurves/c4/{ep_s[:4]}00000/{ep_s[4:6]}000/ktwo{ep}-c04_llc.fits"
            missing_jobs.append((ep, uri_guess))

    print(f"Downloading {len(missing_jobs)} missing DR25 LLC FITS files (~{len(missing_jobs)*0.38:.1f} MB) from MAST...")
    ok_dl, fail_dl = 0, 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(download_one_dr25, ep, uri) for ep, uri in missing_jobs]
        for fut in as_completed(futs):
            ep, p_str, ok = fut.result()
            if ok:
                dr25_paths[str(ep)] = p_str
                ok_dl += 1
            else:
                fail_dl += 1
    print(f"DR25 staging complete: {len(dr25_paths)}/{len(k2sc_run_epics)} DR25 LLC FITS ready locally (downloaded {ok_dl}, failed {fail_dl}).")

    OUT_PLAN_JSON.write_text(json.dumps({
        "c4_surgical_epics": sorted(surgical_epics),
        "uks018_display_79_epics": selected_epics,
        "k2sc_v2_run_epics": k2sc_run_epics,
        "dr25_llc_paths": dr25_paths,
    }, indent=2))
    print(f"Wrote {OUT_PLAN_JSON}")


if __name__ == "__main__":
    main()
