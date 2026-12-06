#!/usr/bin/env python3
"""
Acquire, colour-manage, astrometrically solve (TAN WCS), and verify David Malin's
Anglo-Australian Observatory (AAO) / UK Schmidt Telescope (UKST) three-colour
photograph of the Pleiades (UKS 18 and wide-field companion UKS 18a).

Outputs (owned exclusively by malin-hunter):
  - images/malin_uks018_datacentral_1000x800.jpg  (untouched archived DataCentral JPEG)
  - images/malin_uks018a_datacentral_1000x800.jpg (untouched archived DataCentral UKS 18a JPEG)
  - images/malin_uks018_north_up_east_left.jpg    (sRGB colour-managed, verified North-up East-left)
  - images/malin_uks018_wcs.json                  (exact TAN WCS + JS-compatible params for UKS 18 & UKS 18a)
  - images/malin_uks018_wcs_verification.png      (multi-panel astrometric verification figure)
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.wcs import WCS
from PIL import Image, ImageCms
from scipy.ndimage import center_of_mass, gaussian_filter, maximum_filter
from scipy.optimize import least_squares

PROJECT_DIR = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
IMAGES_DIR = PROJECT_DIR / "images"
MASTER_CSV = PROJECT_DIR / "catalogs" / "pleiades_members_master.csv"
RECON_DIR = Path("/tmp/malin_recon")

SOURCES = {
    "uks018": {
        "cached": RECON_DIR / "dc_uks018_img_1000x800_618b38cecae1.jpg",
        "wayback_url": "https://web.archive.org/web/20190323195138id_/https://images.datacentral.org.au/malin/UKS/018?img",
        "original_url": "https://images.datacentral.org.au/malin/UKS/018?img",
        "page_url": "https://web.archive.org/web/20190318122222id_/https://images.datacentral.org.au/malin/UKS/018",
        "dest": IMAGES_DIR / "malin_uks018_datacentral_1000x800.jpg",
        "expected_sha256_12": "618b38cecae1",
    },
    "uks018a": {
        "cached": RECON_DIR / "dc_uks018a_img_1000x800_094ca260865f.jpg",
        "wayback_url": "https://web.archive.org/web/2id_/https://images.datacentral.org.au/malin/UKS/018a?img",
        "original_url": "https://images.datacentral.org.au/malin/UKS/018a?img",
        "page_url": "https://web.archive.org/web/20190318122254id_/https://images.datacentral.org.au/malin/UKS/018a",
        "dest": IMAGES_DIR / "malin_uks018a_datacentral_1000x800.jpg",
        "expected_sha256_12": "094ca260865f",
    },
}


def ensure_archival_files() -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    ua = "PleiadesSonification/1.0 (Macquarie University astronomy outreach) python-urllib/3"
    for key, spec in SOURCES.items():
        dest: Path = spec["dest"]
        if not dest.exists():
            if spec["cached"].exists():
                shutil.copy2(spec["cached"], dest)
            else:
                req = urllib.request.Request(spec["wayback_url"], headers={"User-Agent": ua})
                with urllib.request.urlopen(req, timeout=30.0) as resp:
                    dest.write_bytes(resp.read())
        sha = hashlib.sha256(dest.read_bytes()).hexdigest()[:12]
        assert sha == spec["expected_sha256_12"], f"SHA mismatch for {key}: {sha}"
        print(f"Verified archival copy: {dest.name} (sha256={sha}, {dest.stat().st_size/1024:.1f} KB)")


def js_style_tan_world_to_image_px(
    ra_deg: np.ndarray, dec_deg: np.ndarray, params: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Exact pure-math gnomonic TAN projection matching scripts/verify_math_and_wcs.py & JS frontend."""
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    ra0 = np.deg2rad(params["crval_deg"][0])
    dec0 = np.deg2rad(params["crval_deg"][1])
    dra = ra - ra0
    cos_c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(dra)
    xi_deg = np.rad2deg(np.cos(dec) * np.sin(dra) / cos_c)
    eta_deg = np.rad2deg((np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(dra)) / cos_c)
    cd = np.asarray(params["cd_matrix"], dtype=float)
    inv_cd = np.linalg.inv(cd)
    dx_fits = inv_cd[0, 0] * xi_deg + inv_cd[0, 1] * eta_deg
    dy_fits = inv_cd[1, 0] * xi_deg + inv_cd[1, 1] * eta_deg
    x_img = (params["crpix_1based"][0] - 1.0) + dx_fits
    y_fits_1based = params["crpix_1based"][1] + dy_fits
    y_img = params["height"] - y_fits_1based
    return x_img, y_img


def detect_bright_peaks(img_rgb: np.ndarray, n_peaks: int = 28, min_sep: int = 18) -> np.ndarray:
    """Detect the brightest stellar cores in an astronomical RGB image (ignoring bottom-right AAO logo)."""
    H, W = img_rgb.shape[:2]
    luma = 0.2126 * img_rgb[:, :, 0] + 0.7152 * img_rgb[:, :, 1] + 0.0722 * img_rgb[:, :, 2]
    # Use a mild blur directly on luma (NOT tight background subtraction, which suppresses
    # bright nebular stars like Alcyone/Maia/Merope!). Saturated bright stars stand out at ~240-255.
    smooth = gaussian_filter(luma, sigma=2.5)
    smooth[int(0.86 * H) :, int(0.80 * W) :] = 0.0
    smooth[:12, :] = 0.0
    smooth[-12:, :] = 0.0
    smooth[:, :12] = 0.0
    smooth[:, -12:] = 0.0

    local_max = (smooth == maximum_filter(smooth, size=min_sep)) & (smooth > 90.0)
    ys, xs = np.where(local_max)
    vals = smooth[ys, xs]
    order = np.argsort(vals)[::-1]
    peaks = []
    for idx in order:
        px, py = float(xs[idx]), float(ys[idx])
        if all(np.hypot(px - qx, py - qy) >= min_sep for qx, qy in peaks):
            ix, iy = int(round(px)), int(round(py))
            patch = np.clip(luma[iy - 4 : iy + 5, ix - 4 : ix + 5] - np.min(luma[iy - 4 : iy + 5, ix - 4 : ix + 5]), 0, None)
            if patch.sum() > 0:
                dy_s, dx_s = center_of_mass(patch)
                peaks.append((ix - 4 + dx_s, iy - 4 + dy_s))
            else:
                peaks.append((px, py))
        if len(peaks) >= n_peaks:
            break
    return np.array(peaks, dtype=float)


def bootstrap_tan_wcs(img_rgb: np.ndarray, master: pd.DataFrame, approx_fov_deg: float) -> dict:
    """
    Solve an initial 4-DOF TAN WCS (crval, scale, PA, parity) blindly via pair-matching
    the brightest Pleiades stars against detected image peaks (handles arbitrary rotation/flip).
    """
    H, W = img_rgb.shape[:2]
    peaks = detect_bright_peaks(img_rgb, n_peaks=28, min_sep=16)
    print(f"  Detected {len(peaks)} bright stellar peaks; top 5: {np.round(peaks[:5], 1).tolist()}")
    # Bright catalog stars within 1.5 deg of Alcyone
    bright = master[master["sep_alcyone_deg"] < 1.5].sort_values("g_mag").head(18).copy()
    ra0, dec0 = 56.87125, 24.1049444  # Alcyone tangent point
    ra_r = np.deg2rad(bright["ra_deg"].values)
    dec_r = np.deg2rad(bright["dec_deg"].values)
    ra0_r, dec0_r = np.deg2rad(ra0), np.deg2rad(dec0)
    dra = ra_r - ra0_r
    cos_c = np.sin(dec0_r) * np.sin(dec_r) + np.cos(dec0_r) * np.cos(dec_r) * np.cos(dra)
    xi = np.rad2deg(np.cos(dec_r) * np.sin(dra) / cos_c)
    eta = np.rad2deg((np.cos(dec0_r) * np.sin(dec_r) - np.sin(dec0_r) * np.cos(dec_r) * np.cos(dra)) / cos_c)
    cat_xy = np.column_stack([xi, eta])  # deg, East=+xi, North=+eta

    scale_nom = W / approx_fov_deg
    best_score = -1.0
    best_model = None

    for parity in (-1.0, +1.0):
        for j_cat in range(1, 7):
            v_cat = np.array([parity * (cat_xy[j_cat, 0] - cat_xy[0, 0]), -(cat_xy[j_cat, 1] - cat_xy[0, 1])])
            d_cat = np.hypot(v_cat[0], v_cat[1])
            ang_cat = np.arctan2(v_cat[1], v_cat[0])
            for i_pk in range(min(15, len(peaks))):
                for j_pk in range(min(20, len(peaks))):
                    if i_pk == j_pk:
                        continue
                    v_pk = peaks[j_pk] - peaks[i_pk]
                    d_pk = np.hypot(v_pk[0], v_pk[1])
                    sc = d_pk / d_cat
                    if not (0.50 * scale_nom <= sc <= 1.80 * scale_nom):
                        continue
                    rot = np.arctan2(v_pk[1], v_pk[0]) - ang_cat
                    c, s = np.cos(rot), np.sin(rot)
                    pred_x = peaks[i_pk, 0] + sc * (c * parity * (cat_xy[:, 0] - cat_xy[0, 0]) - s * (-(cat_xy[:, 1] - cat_xy[0, 1])))
                    pred_y = peaks[i_pk, 1] + sc * (s * parity * (cat_xy[:, 0] - cat_xy[0, 0]) + c * (-(cat_xy[:, 1] - cat_xy[0, 1])))
                    dists = np.hypot(pred_x[:, None] - peaks[None, :, 0], pred_y[:, None] - peaks[None, :, 1])
                    min_d = dists.min(axis=1)
                    matches = int((min_d < 8.0).sum())
                    score = matches * 100.0 - float(min_d[min_d < 8.0].sum()) if matches >= 5 else -1.0
                    if score > best_score:
                        best_score = score
                        M = sc * np.array([[c * parity, s], [-s * parity, c]])
                        cd = np.linalg.inv(M)
                        crpix1 = peaks[i_pk, 0] + 1.0
                        crpix2 = H - peaks[i_pk, 1]
                        best_model = {
                            "crval_deg": [ra0, dec0],
                            "crpix_1based": [float(crpix1), float(crpix2)],
                            "cd_matrix": cd.tolist(),
                            "height": H,
                            "width": W,
                            "matches": matches,
                            "parity": parity,
                        }

    assert best_model is not None, "Blind WCS bootstrap failed!"
    print(f"  Bootstrap matched {best_model['matches']}/16 brightest stars (parity={best_model['parity']:+.0f})")
    return best_model


def solve_refined_tan_wcs(img_path: Path, master: pd.DataFrame, approx_fov_deg: float, label: str) -> dict:
    """Solve sub-pixel 6-DOF TAN WCS using unsaturated Gaia DR3 Pleiades members."""
    print(f"\n=== Solving Sub-Pixel TAN WCS for {label} ({img_path.name}) ===")
    img_rgb = np.asarray(Image.open(img_path).convert("RGB"))
    H, W = img_rgb.shape[:2]
    luma = 0.2126 * img_rgb[:, :, 0] + 0.7152 * img_rgb[:, :, 1] + 0.0722 * img_rgb[:, :, 2]

    init_params = bootstrap_tan_wcs(img_rgb, master, approx_fov_deg)

    # First-pass refinement on moderately bright unsaturated stars (G = 7.5 .. 13.5),
    # avoiding bright halos around G < 6.0 and the AAO logo in bottom-right.
    bright_avoid = master[master["g_mag"] < 6.0]
    bx_av, by_av = js_style_tan_world_to_image_px(bright_avoid["ra_deg"].values, bright_avoid["dec_deg"].values, init_params)

    def measure_centroids(params: dict, g_lo: float, g_hi: float, r_box: int, max_shift: float):
        cand = master[(master["g_mag"] >= g_lo) & (master["g_mag"] <= g_hi)].copy()
        x0, y0 = js_style_tan_world_to_image_px(cand["ra_deg"].values, cand["dec_deg"].values, params)
        margin = r_box + 8
        in_box = (x0 > margin) & (x0 < W - margin) & (y0 > margin) & (y0 < H - margin)
        # Exclude bottom-right AAO watermark zone
        not_logo = ~((x0 > 0.79 * W) & (y0 > 0.85 * H))
        keep = in_box & not_logo
        cand = cand[keep].copy()
        x0, y0 = x0[keep], y0[keep]

        # Also check nearest catalog neighbor (avoid blended double stars within 6 px)
        all_x, all_y = js_style_tan_world_to_image_px(master["ra_deg"].values, master["dec_deg"].values, params)

        mx, my, ra_l, dec_l, g_l = [], [], [], [], []
        for i, row in enumerate(cand.itertuples()):
            # Avoid bright star halation rings (< 42 px from G < 6 stars)
            if len(bx_av) > 0 and np.min(np.hypot(x0[i] - bx_av, y0[i] - by_av)) < 42.0:
                continue
            # Avoid crowded pairs
            d_all = np.hypot(x0[i] - all_x, y0[i] - all_y)
            if np.sum((d_all > 0.01) & (d_all < 6.0)) > 0:
                continue

            cx, cy = int(round(x0[i])), int(round(y0[i]))
            patch = luma[cy - r_box : cy + r_box + 1, cx - r_box : cx + r_box + 1].astype(float)
            bg = np.percentile(patch, 25)
            sig = patch - bg
            pk = float(sig.max())
            if pk < 35.0 or pk > 245.0:
                continue
            py_loc, px_loc = np.unravel_index(np.argmax(sig), sig.shape)
            if np.hypot(px_loc - r_box, py_loc - r_box) > max_shift:
                continue
            if 2 <= px_loc <= 2 * r_box - 2 and 2 <= py_loc <= 2 * r_box - 2:
                sub = np.clip(sig[py_loc - 2 : py_loc + 3, px_loc - 2 : px_loc + 3] - 0.20 * pk, 0.0, None)
                if sub.sum() > 0:
                    dy_s, dx_s = center_of_mass(sub)
                    mx.append((cx - r_box) + (px_loc - 2) + dx_s)
                    my.append((cy - r_box) + (py_loc - 2) + dy_s)
                    ra_l.append(row.ra_deg)
                    dec_l.append(row.dec_deg)
                    g_l.append(row.g_mag)
        return np.array(mx), np.array(my), np.array(ra_l), np.array(dec_l), np.array(g_l)

    # Re-center CRPIX at exact image center (W/2 + 0.5, H/2 + 0.5)
    crpix1, crpix2 = W / 2.0 + 0.5, H / 2.0 + 0.5
    w_tmp = WCS(naxis=2)
    w_tmp.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w_tmp.wcs.crval = init_params["crval_deg"]
    w_tmp.wcs.crpix = init_params["crpix_1based"]
    w_tmp.wcs.cd = np.array(init_params["cd_matrix"])
    center_sky = w_tmp.pixel_to_world(crpix1 - 1.0, crpix2 - 1.0)
    p0 = [
        float(center_sky.ra.deg),
        float(center_sky.dec.deg),
        float(init_params["cd_matrix"][0][0]),
        float(init_params["cd_matrix"][0][1]),
        float(init_params["cd_matrix"][1][0]),
        float(init_params["cd_matrix"][1][1]),
    ]

    # Two-pass refinement: pass 1 tightens bootstrap; pass 2 tightens centroid box to +/- 5 px
    p_curr = np.array(p0, dtype=float)
    for pass_idx, (r_box, max_sh) in enumerate([(8, 5.5), (5, 3.0)], start=1):
        curr_params = {
            "crval_deg": [float(p_curr[0]), float(p_curr[1])],
            "crpix_1based": [float(crpix1), float(crpix2)],
            "cd_matrix": [[float(p_curr[2]), float(p_curr[3])], [float(p_curr[4]), float(p_curr[5])]],
            "height": H,
            "width": W,
        }
        mx_arr, my_arr, ra_arr, dec_arr, g_arr = measure_centroids(curr_params, 7.5, 13.8, r_box=r_box, max_shift=max_sh)
        print(f"  Pass {pass_idx}: measured {len(mx_arr)} clean unsaturated Gaia Pleiades stars (G=7.5..13.8)")

        def model_xy(p):
            pr = {
                "crval_deg": [p[0], p[1]],
                "crpix_1based": [crpix1, crpix2],
                "cd_matrix": [[p[2], p[3]], [p[4], p[5]]],
                "height": H,
            }
            return js_style_tan_world_to_image_px(ra_arr, dec_arr, pr)

        res1 = least_squares(
            lambda p: np.concatenate([model_xy(p)[0] - mx_arr, model_xy(p)[1] - my_arr]),
            p_curr,
            loss="soft_l1",
            f_scale=0.5,
        )
        px1, py1 = model_xy(res1.x)
        dr1 = np.hypot(px1 - mx_arr, py1 - my_arr)
        inliers = dr1 < max(1.2, 2.8 * np.median(dr1))
        res2 = least_squares(
            lambda p: np.concatenate([
                model_xy(p)[0][inliers] - mx_arr[inliers],
                model_xy(p)[1][inliers] - my_arr[inliers],
            ]),
            res1.x,
            loss="linear",
        )
        p_curr = res2.x

    # Final residual statistics
    final_params = {
        "name": label,
        "projection": "TAN",
        "width": W,
        "height": H,
        "crval_deg": [float(p_curr[0]), float(p_curr[1])],
        "crpix_1based": [float(crpix1), float(crpix2)],
        "cd_matrix": [[float(p_curr[2]), float(p_curr[3])], [float(p_curr[4]), float(p_curr[5])]],
    }
    px_f, py_f = js_style_tan_world_to_image_px(ra_arr, dec_arr, final_params)
    dx_in = px_f[inliers] - mx_arr[inliers]
    dy_in = py_f[inliers] - my_arr[inliers]
    dr_in = np.hypot(dx_in, dy_in)

    cd = np.array(final_params["cd_matrix"])
    det_cd = float(np.linalg.det(cd))
    scale_x_arcsec = float(np.hypot(cd[0, 0], cd[1, 0]) * 3600.0)
    scale_y_arcsec = float(np.hypot(cd[0, 1], cd[1, 1]) * 3600.0)
    scale_mean_arcsec = 0.5 * (scale_x_arcsec + scale_y_arcsec)
    # PA of North (clockwise from +y_fits up, i.e., atan2(cd12, cd22))
    # For standard North-up East-left (cd11 < 0, cd22 > 0): PA = atan2(-cd[0,1], cd[1,1])?
    # Let's check directly using pixel_to_world at center and center + (0, +10 px up)!
    w_fin = WCS(naxis=2)
    w_fin.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w_fin.wcs.crval = final_params["crval_deg"]
    w_fin.wcs.crpix = final_params["crpix_1based"]
    w_fin.wcs.cd = cd
    c0 = w_fin.pixel_to_world(crpix1 - 1.0, crpix2 - 1.0)
    c_up = w_fin.pixel_to_world(crpix1 - 1.0, crpix2 - 1.0 + 10.0)   # +y_fits = upward in image!
    c_right = w_fin.pixel_to_world(crpix1 - 1.0 + 10.0, crpix2 - 1.0)
    pa_up_deg = float(c0.position_angle(c_up).to(u.deg).value)
    pa_right_deg = float(c0.position_angle(c_right).to(u.deg).value)
    # Normalize pa_up_deg to [-180, 180]
    if pa_up_deg > 180.0:
        pa_up_deg -= 360.0

    # Verify JS gnomonic formula matches astropy.wcs.WCS to < 1e-8 px!
    ax_x, ax_y_fits0 = w_fin.world_to_pixel(SkyCoord(ra_arr * u.deg, dec_arr * u.deg))
    ax_y_img = H - (ax_y_fits0 + 1.0)
    js_diff = float(np.max(np.hypot(ax_x - px_f, ax_y_img - py_f)))
    assert js_diff < 1e-8, f"JS vs astropy mismatch: {js_diff}"

    rms_px = float(np.sqrt(np.mean(dr_in ** 2)))
    rms_x_px = float(np.sqrt(np.mean(dx_in ** 2)))
    rms_y_px = float(np.sqrt(np.mean(dy_in ** 2)))
    med_px = float(np.median(dr_in))
    max_px = float(np.max(dr_in))

    # Seven Sisters positions in image coordinates
    sisters = master[master["is_white2017"] == True].copy()
    sx, sy = js_style_tan_world_to_image_px(sisters["ra_deg"].values, sisters["dec_deg"].values, final_params)
    sisters_dict = {}
    all_inside = True
    for i, row in enumerate(sisters.itertuples()):
        inside = bool((0 <= sx[i] < W) and (0 <= sy[i] < H))
        all_inside = all_inside and inside
        sisters_dict[row.common_name] = {
            "ra_deg": round(float(row.ra_deg), 6),
            "dec_deg": round(float(row.dec_deg), 6),
            "x_px": round(float(sx[i]), 2),
            "y_px": round(float(sy[i]), 2),
            "inside_frame": inside,
            "margin_px": round(float(min(sx[i], W - sx[i], sy[i], H - sy[i])), 1),
        }

    final_params.update({
        "pixel_scale_arcsec_per_px": round(scale_mean_arcsec, 4),
        "pixel_scale_x_arcsec": round(scale_x_arcsec, 4),
        "pixel_scale_y_arcsec": round(scale_y_arcsec, 4),
        "fov_arcmin": [round(W * scale_x_arcsec / 60.0, 2), round(H * scale_y_arcsec / 60.0, 2)],
        "orientation_det_cd": det_cd,
        "is_east_left_north_up": bool(det_cd < 0 and abs(pa_up_deg) < 5.0),
        "pa_up_deg": round(pa_up_deg, 3),
        "pa_right_deg": round(pa_right_deg, 3),
        "n_astrometric_stars": int(inliers.sum()),
        "n_candidates_measured": int(len(mx_arr)),
        "rms_px": round(rms_px, 4),
        "rms_x_px": round(rms_x_px, 4),
        "rms_y_px": round(rms_y_px, 4),
        "median_err_px": round(med_px, 4),
        "max_inlier_err_px": round(max_px, 4),
        "rms_arcsec": round(rms_px * scale_mean_arcsec, 3),
        "median_err_arcsec": round(med_px * scale_mean_arcsec, 3),
        "js_vs_astropy_max_diff_px": float(f"{js_diff:.3e}"),
        "all_seven_sisters_inside": all_inside,
        "seven_sisters_px": sisters_dict,
    })

    print(
        f"  SOLVED {label}: scale={scale_mean_arcsec:.3f}\"/px, FOV={final_params['fov_arcmin'][0]:.1f}'x{final_params['fov_arcmin'][1]:.1f}', "
        f"PA_up={pa_up_deg:+.3f} deg, PA_right={pa_right_deg:.2f} deg (East-left North-up={final_params['is_east_left_north_up']})"
    )
    print(
        f"  Residuals on {inliers.sum()} unsaturated Gaia DR3 stars: "
        f"RMS={rms_px:.3f} px ({rms_px*scale_mean_arcsec:.2f}\"), "
        f"median={med_px:.3f} px ({med_px*scale_mean_arcsec:.2f}\"), "
        f"max={max_px:.3f} px | JS vs astropy={js_diff:.2e} px"
    )
    print(f"  All 7 White+2017 Sisters inside frame: {all_inside}")
    for nm, info in sisters_dict.items():
        print(f"    {nm:8s}: ({info['x_px']:6.1f}, {info['y_px']:6.1f}) px  margin={info['margin_px']:5.1f} px")

    diagnostics = {
        "mx": mx_arr[inliers],
        "my": my_arr[inliers],
        "px": px_f[inliers],
        "py": py_f[inliers],
        "dx": dx_in,
        "dy": dy_in,
        "dr": dr_in,
        "g_mag": g_arr[inliers],
        "sisters_x": sx,
        "sisters_y": sy,
        "sisters_names": list(sisters["common_name"].values),
    }
    return final_params, diagnostics


def export_clean_srgb_north_up_east_left(src_path: Path, dst_path: Path, wcs_params: dict) -> None:
    """
    Convert Adobe RGB (1998) ICC profile to sRGB (for faithful web/touchscreen colour)
    while preserving exact pixel dimensions & North-up, East-left orientation (zero resampling!).
    """
    im = Image.open(src_path)
    icc = im.info.get("icc_profile")
    assert wcs_params["is_east_left_north_up"], (
        f"Expected UKS 18 to be already North-up East-left (PA_up={wcs_params['pa_up_deg']} deg)!"
    )
    if icc:
        src_prof = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        srgb_prof = ImageCms.createProfile("sRGB")
        im_srgb = ImageCms.profileToProfile(im.convert("RGB"), src_prof, srgb_prof, outputMode="RGB")
        prof_name = ImageCms.getProfileDescription(src_prof).strip()
        print(f"\nConverted colour profile '{prof_name}' -> sRGB (preserving native {im.size[0]}x{im.size[1]} grid)")
    else:
        im_srgb = im.convert("RGB")
        print(f"\nNo ICC profile embedded; saved clean sRGB copy ({im.size[0]}x{im.size[1]})")
    # Preserve standard sRGB ICC profile and high quality (95, 4:4:4 subsampling=0)
    srgb_bytes = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    im_srgb.save(dst_path, format="JPEG", quality=95, subsampling=0, optimize=True, icc_profile=srgb_bytes)
    print(f"Saved North-up, East-left sRGB display file: {dst_path.name} ({dst_path.stat().st_size/1024:.1f} KB)")


def make_verification_figure(img_path: Path, wcs_params: dict, diag: dict, master: pd.DataFrame, out_png: Path) -> None:
    img = np.asarray(Image.open(img_path).convert("RGB"))
    H, W = img.shape[:2]
    scale = wcs_params["pixel_scale_arcsec_per_px"]

    fig = plt.figure(figsize=(16.5, 9.4), dpi=160, facecolor="#0b101b")
    gs = fig.add_gridspec(2, 3, width_ratios=[2.05, 1.0, 1.05], height_ratios=[1.12, 1.0], wspace=0.40, hspace=0.34)

    # Panel A: Full image with Seven Sisters, bright Pleiades, astrometric stars & compass
    ax_main = fig.add_subplot(gs[:, 0])
    ax_main.imshow(img, origin="upper")
    # Overlay unsaturated Gaia astrometric stars (green circles)
    ax_main.scatter(
        diag["px"], diag["py"], s=28, facecolors="none", edgecolors="#22c55e", linewidths=0.9,
        label=f"Unsaturated Gaia DR3 stars (N={wcs_params['n_astrometric_stars']})",
    )
    # Overlay Seven Sisters (cyan diamonds + labels)
    ax_main.scatter(
        diag["sisters_x"], diag["sisters_y"], s=110, facecolors="none", edgecolors="#38bdf8",
        linewidths=1.6, marker="D", label="White+2017 Seven Sisters (all 7 in frame)",
    )
    offsets = {
        "Alcyone": (14, -18),
        "Atlas": (-16, 22),
        "Pleione": (-18, -22),
        "Electra": (16, 16),
        "Maia": (-52, -16),
        "Merope": (14, 18),
        "Taygeta": (14, -14),
    }
    for nm, sx, sy in zip(diag["sisters_names"], diag["sisters_x"], diag["sisters_y"]):
        ox, oy = offsets.get(nm, (12, -12))
        ax_main.annotate(
            nm, (sx, sy), xytext=(sx + ox, sy + oy),
            color="#e0f2fe", fontsize=9.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="#0f172a", ec="#38bdf8", alpha=0.82, lw=0.7),
            arrowprops=dict(arrowstyle="-", color="#38bdf8", lw=0.8),
        )
    # Overlay compass (North up, East left) in upper-left corner
    cx0, cy0 = 78, 92
    ax_main.annotate("", xy=(cx0, cy0 - 52), xytext=(cx0, cy0), arrowprops=dict(arrowstyle="->", color="#facc15", lw=1.8))
    ax_main.annotate("", xy=(cx0 - 52, cy0), xytext=(cx0, cy0), arrowprops=dict(arrowstyle="->", color="#facc15", lw=1.8))
    ax_main.text(cx0, cy0 - 59, "N", color="#facc15", ha="center", va="bottom", fontweight="bold", fontsize=10)
    ax_main.text(cx0 - 58, cy0, "E", color="#facc15", ha="right", va="center", fontweight="bold", fontsize=10)
    # Scale bar (10 arcmin)
    bar_px = 600.0 / scale
    ax_main.plot([36, 36 + bar_px], [H - 36, H - 36], color="#f8fafc", lw=2.5)
    ax_main.text(36 + 0.5 * bar_px, H - 46, "10'", color="#f8fafc", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax_main.set_xlim(0, W)
    ax_main.set_ylim(H, 0)
    ax_main.set_xlabel("Image X (pixels)", color="#e2e8f0", fontsize=10)
    ax_main.set_ylabel("Image Y (pixels, top-down)", color="#e2e8f0", fontsize=10)
    ax_main.set_title(
        f"David Malin AAO / UKST Plate UKS 18 ({W}×{H} px)\n"
        f"FOV {wcs_params['fov_arcmin'][0]:.1f}'×{wcs_params['fov_arcmin'][1]:.1f}' | "
        f"{scale:.2f}\"/px | PA = {wcs_params['pa_up_deg']:+.2f}°",
        color="#f8fafc", fontsize=10.5, fontweight="bold", pad=10,
    )
    ax_main.tick_params(colors="#cbd5e1")
    ax_main.legend(loc="upper right", fontsize=8.5, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    # Panel B: Spatial quiver plot of astrometric residuals (x30 magnified)
    ax_q = fig.add_subplot(gs[0, 1])
    ax_q.set_facecolor("#0f172a")
    q = ax_q.quiver(
        diag["mx"], diag["my"], diag["dx"], -diag["dy"],
        diag["dr"] * scale, cmap="viridis", angles="xy", scale_units="xy", scale=0.012, width=0.006,
    )
    cbar = fig.colorbar(q, ax=ax_q, pad=0.02)
    cbar.set_label("Radial error (arcsec)", color="#e2e8f0", fontsize=8.5)
    cbar.ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax_q.set_xlim(0, W)
    ax_q.set_ylim(H, 0)
    ax_q.set_xlabel("X (px)", color="#e2e8f0", fontsize=9)
    ax_q.set_ylabel("Y (px)", color="#e2e8f0", fontsize=9)
    ax_q.set_title("WCS Residual Vectors (83× mag)", color="#f8fafc", fontsize=10, fontweight="bold")
    ax_q.tick_params(colors="#cbd5e1", labelsize=8)
    ax_q.grid(color="#1e293b", lw=0.5)

    # Panel C: Residual scatter (dx vs dy in px and arcsec)
    ax_sc = fig.add_subplot(gs[0, 2])
    ax_sc.set_facecolor("#0f172a")
    sc = ax_sc.scatter(diag["dx"], diag["dy"], c=diag["g_mag"], cmap="plasma_r", s=26, alpha=0.9, edgecolors="none")
    cbar2 = fig.colorbar(sc, ax=ax_sc, pad=0.02)
    cbar2.set_label("Gaia G (mag)", color="#e2e8f0", fontsize=8.5)
    cbar2.ax.tick_params(colors="#cbd5e1", labelsize=8)
    th = np.linspace(0, 2 * np.pi, 128)
    for r_circ, ls in [(0.5, "--"), (1.0, ":")]:
        ax_sc.plot(r_circ * np.cos(th), r_circ * np.sin(th), color="#94a3b8", ls=ls, lw=0.9)
    ax_sc.axhline(0, color="#475569", lw=0.7)
    ax_sc.axvline(0, color="#475569", lw=0.7)
    lim = max(1.1, float(np.max(np.abs(np.concatenate([diag["dx"], diag["dy"]]))) * 1.15))
    ax_sc.set_xlim(-lim, lim)
    ax_sc.set_ylim(-lim, lim)
    ax_sc.set_aspect("equal")
    ax_sc.set_xlabel("ΔX (px)", color="#e2e8f0", fontsize=9)
    ax_sc.set_ylabel("ΔY (px)", color="#e2e8f0", fontsize=9)
    ax_sc.set_title(
        f"ΔX, ΔY Residuals\nRMS = {wcs_params['rms_px']:.3f} px ({wcs_params['rms_arcsec']:.2f}\")",
        color="#f8fafc", fontsize=9.8, fontweight="bold", pad=6,
    )
    ax_sc.tick_params(colors="#cbd5e1", labelsize=8)

    # Panel D: Radial residual histogram
    ax_h = fig.add_subplot(gs[1, 1])
    ax_h.set_facecolor("#0f172a")
    ax_h.hist(diag["dr"], bins=14, color="#38bdf8", edgecolor="#0f172a", alpha=0.88)
    ax_h.axvline(wcs_params["median_err_px"], color="#facc15", lw=1.6, ls="--", label=f"Median {wcs_params['median_err_px']:.3f} px")
    ax_h.axvline(wcs_params["rms_px"], color="#f97316", lw=1.6, ls="-", label=f"RMS {wcs_params['rms_px']:.3f} px")
    ax_h.set_xlabel("Radial WCS residual (px)", color="#e2e8f0", fontsize=9)
    ax_h.set_ylabel("Star count", color="#e2e8f0", fontsize=9)
    ax_h.set_title("Radial Error Distribution", color="#f8fafc", fontsize=10, fontweight="bold")
    ax_h.tick_params(colors="#cbd5e1", labelsize=8)
    ax_h.legend(fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    # Panel E: Zoomed 2x2 montage on 4 unsaturated Gaia stars (crosshairs vs star cores)
    ax_z = fig.add_subplot(gs[1, 2])
    ax_z.set_facecolor("#0f172a")
    # Pick 4 well-spread inlier stars (nearest quartiles in X)
    order_x = np.argsort(diag["mx"])
    picks = [order_x[int(f * (len(order_x) - 1))] for f in (0.15, 0.38, 0.62, 0.85)]
    half = 12
    tile = 2 * half + 1
    mosaic = np.zeros((2 * tile + 2, 2 * tile + 2, 3), dtype=np.uint8)
    cross_pts = []
    for k, idx in enumerate(picks):
        r0 = (k // 2) * (tile + 2)
        c0 = (k % 2) * (tile + 2)
        cx, cy = int(round(diag["mx"][idx])), int(round(diag["my"][idx]))
        mosaic[r0 : r0 + tile, c0 : c0 + tile] = img[cy - half : cy + half + 1, cx - half : cx + half + 1]
        # Predicted WCS position inside tile
        wx = c0 + half + (diag["px"][idx] - cx)
        wy = r0 + half + (diag["py"][idx] - cy)
        cross_pts.append((wx, wy, diag["dr"][idx]))
    ax_z.imshow(mosaic, origin="upper", interpolation="nearest")
    for wx, wy, dr_v in cross_pts:
        ax_z.plot(wx, wy, "+", color="#22c55e", markersize=11, markeredgewidth=1.4)
        ax_z.text(wx + 2.5, wy - 3.5, f"{dr_v:.2f}px", color="#facc15", fontsize=7.5, fontweight="bold")
    ax_z.set_xticks([])
    ax_z.set_yticks([])
    ax_z.set_title("WCS Crosshairs on 4 Gaia Stars (25×25 px)", color="#f8fafc", fontsize=10, fontweight="bold")

    fig.suptitle(
        "Astrometric TAN WCS Verification — David Malin UKS 18 (AAO / UK Schmidt Telescope, 1983 Oct/Dec Plates)",
        color="#f8fafc", fontsize=13, fontweight="bold", y=0.985,
    )
    fig.savefig(out_png, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved WCS verification figure: {out_png.name}")


def main() -> None:
    ensure_archival_files()
    master = pd.read_csv(MASTER_CSV)

    # 1. Solve TAN WCS on UKS 18 (standard Pleiades view, ~100' wide)
    uks18_path = SOURCES["uks018"]["dest"]
    wcs_18, diag_18 = solve_refined_tan_wcs(uks18_path, master, approx_fov_deg=1.67, label="malin_uks018_1000x800")

    # 2. Export sRGB-converted, verified North-up East-left display file (same pixel grid)
    out_display = IMAGES_DIR / "malin_uks018_north_up_east_left.jpg"
    export_clean_srgb_north_up_east_left(uks18_path, out_display, wcs_18)

    # Re-verify WCS directly on the exported sRGB display JPEG!
    wcs_18_disp, diag_18_disp = solve_refined_tan_wcs(out_display, master, approx_fov_deg=1.67, label="malin_uks018_north_up_east_left")

    # 3. Also solve TAN WCS on UKS 18a (wide-field companion, ~2.8 deg wide)
    uks18a_path = SOURCES["uks018a"]["dest"]
    wcs_18a, _ = solve_refined_tan_wcs(uks18a_path, master, approx_fov_deg=2.8, label="malin_uks018a_1000x800")

    # 4. Write combined WCS JSON matching refined_display_wcs.json conventions
    out_wcs_json = IMAGES_DIR / "malin_uks018_wcs.json"
    payload = {
        "provenance": {
            "catalogue_id": "UKS 18",
            "wide_field_catalogue_id": "UKS 18a",
            "title": "The Pleiades cluster of stars (M45)",
            "creator": "David Malin",
            "telescope": "1.2-metre UK Schmidt Telescope (UKST), Siding Spring Observatory, NSW",
            "institution": "Anglo-Australian Observatory (AAO; now Australian Astronomical Optics, Macquarie University)",
            "plates": "B8960 (IIa-O/GG 385, 30 min), V8826 (IIa-D/GG 495, 30 min), R8935 (098-04/RG 630, 40 min)",
            "plate_epochs": "1983 October (V/G) and 1983 December (B, R)",
            "composite_created": "1984-08-17",
            "copyright": "© Australian Astronomical Observatory (AAO) / David Malin",
            "uks018_wayback_url": SOURCES["uks018"]["wayback_url"],
            "uks018_page_wayback_url": SOURCES["uks018"]["page_url"],
            "uks018a_wayback_url": SOURCES["uks018a"]["wayback_url"],
            "uks018a_page_wayback_url": SOURCES["uks018a"]["page_url"],
            "uks018_sha256_12": SOURCES["uks018"]["expected_sha256_12"],
            "uks018a_sha256_12": SOURCES["uks018a"]["expected_sha256_12"],
        },
        "malin_uks018_north_up_east_left": wcs_18_disp,
        "malin_uks018_archival_raw": wcs_18,
        "malin_uks018a_wide_field": wcs_18a,
    }
    out_wcs_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved WCS JSON: {out_wcs_json}")

    # 5. Generate verification figure
    out_png = IMAGES_DIR / "malin_uks018_wcs_verification.png"
    make_verification_figure(out_display, wcs_18_disp, diag_18_disp, master, out_png)
    print("\nALL DAVID MALIN UKS 18 ACQUISITION & WCS CHECKS PASSED.")


if __name__ == "__main__":
    main()
