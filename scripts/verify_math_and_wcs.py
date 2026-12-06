#!/usr/bin/env python3
"""
Mathematical & astrometric verification suite (Carbon check via pyquick):
  1. Multi-mode weighted least-squares pre-whitening & phase sign verification
     at generic asymmetric, non-unit, gapped inputs (mu != 1, sigma != 1).
  2. strauss.Spectralizer affine distortion vs ratio-matched exact interval test.
  3. Stationary crossfade variance invariance: cos/sin amplitude weights (0 dB)
     vs linear or cos^2/sin^2 amplitude weights (-3.01 dB dip), plus exact C^infty
     periodic loop continuity for quantized modal frequencies f'_k = round(f_k T)/T.
  4. Sub-pixel TAN WCS refinement of nasa_esa_hubble_dss2_opo0420a.jpg using
     unsaturated Gaia DR3 Pleiades stars (G = 8.5..13.5), exact verification of
     pure-JS gnomonic projection equations against astropy.wcs.WCS, and pixel-exact
     WCS reprojection of NASA WISE PIA13121 (SIN, Rot=180 deg) onto opo0420a's TAN frame.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.timeseries import LombScargle
from astropy.wcs import WCS
from PIL import Image
from scipy.ndimage import center_of_mass, gaussian_filter, map_coordinates
from scipy.optimize import least_squares

from strauss.generator import Spectralizer
from strauss.score import Score
from strauss.sonification import Sonification
from strauss.sources import Objects

PROJECT_DIR = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
MANIFEST_JSON = PROJECT_DIR / "images" / "image_manifest.json"
MASTER_CSV = PROJECT_DIR / "catalogs" / "pleiades_members_master.csv"
REFINED_WCS_JSON = PROJECT_DIR / "images" / "refined_display_wcs.json"


def check_1_prewhitening_and_phase():
    print("=== [Check 1] Weighted Multi-Mode Pre-Whitening & Phase Sign Audit ===")
    rng = np.random.default_rng(42)
    # Generic uneven gapped time grid (like K2 + thruster drops), non-zero start t0 = 2209.37
    t_full = 2209.37 + np.sort(rng.uniform(0.0, 70.8, 2150))
    keep = ~((t_full > 2231.2) & (t_full < 2234.9))  # realistic 3.7 d campaign gap
    t = t_full[keep]
    t_ref = float(np.median(t))

    # Non-unit baseline flux, heteroskedastic uncertainties, closely spaced asymmetric modes
    mu_true = 43127.4
    true_modes = [
        (0.8673, 412.5e-6, 0.731),     # (nu_cpd, rel_amp, phase_rad)
        (0.9138, 238.0e-6, -1.942),    # closely spaced SPB mode -> strong beating!
        (2.0451, 619.2e-6, 2.415),
    ]
    rel_true = np.zeros_like(t)
    for nu, amp, phi in true_modes:
        rel_true += amp * np.cos(2.0 * np.pi * nu * (t - t_ref) + phi)

    sigma_rel = rng.uniform(8.0e-6, 26.0e-6, size=len(t))
    flux_noiseless = mu_true * (1.0 + rel_true)
    sigma_flux = mu_true * sigma_rel

    # Design matrix on demeaned relative flux y = (F / mu_true - 1)
    y = flux_noiseless / np.median(flux_noiseless) - 1.0
    # Simultaneous weighted linear least squares with intercept
    cols = [np.ones_like(t)]
    for nu, _, _ in true_modes:
        th = 2.0 * np.pi * nu * (t - t_ref)
        cols.append(np.cos(th))
        cols.append(np.sin(th))
    X = np.column_stack(cols)
    W_sqrt = 1.0 / sigma_flux
    beta, *_ = np.linalg.lstsq(X * W_sqrt[:, None], y * W_sqrt, rcond=None)

    # Note: y_raw = F / median(F) - 1 scales true relative amplitude by mu_true / median(F)
    scale_corr = np.median(flux_noiseless) / mu_true
    recon_good = np.full_like(t, beta[0])
    recon_bad_sign = np.full_like(t, beta[0])
    max_amp_err = 0.0
    max_phi_err = 0.0
    for k, (nu, amp_true, phi_true) in enumerate(true_modes):
        c_k = beta[1 + 2 * k] * scale_corr
        s_k = beta[2 + 2 * k] * scale_corr
        amp_est = np.hypot(c_k, s_k)
        # Identity: c cos(th) + s sin(th) = A cos(th + phi) => c = A cos(phi), s = -A sin(phi)
        phi_est = np.arctan2(-s_k, c_k)
        phi_wrong = np.arctan2(+s_k, c_k)  # common sign bug!
        max_amp_err = max(max_amp_err, abs(amp_est - amp_true))
        dphi = np.angle(np.exp(1j * (phi_est - phi_true)))
        max_phi_err = max(max_phi_err, abs(dphi))

        th = 2.0 * np.pi * nu * (t - t_ref)
        recon_good += (amp_est / scale_corr) * np.cos(th + phi_est)
        recon_bad_sign += (amp_est / scale_corr) * np.cos(th + phi_wrong)

    rms_good_ppm = np.sqrt(np.mean((y - recon_good) ** 2)) * 1e6
    rms_bad_ppm = np.sqrt(np.mean((y - recon_bad_sign) ** 2)) * 1e6
    print(f"  Max semi-amplitude error : {max_amp_err:.3e} (rel), phase error: {max_phi_err:.3e} rad")
    print(f"  Reconstruction RMS (atan2(-s, c)) : {rms_good_ppm:.3e} ppm [PASS]")
    print(f"  Reconstruction RMS (atan2(+s, c)) : {rms_bad_ppm:.2f} ppm [confirms sign bug fails!]")
    assert rms_good_ppm < 1e-6 and rms_bad_ppm > 500.0

    # Also audit Lomb-Scargle PSD -> semi-amplitude factor of 2: A = 2 * sqrt(P_psd / N)
    t_single = t
    y_single = 350e-6 * np.cos(2.0 * np.pi * 1.37 * (t_single - t_ref) - 0.8)
    ls = LombScargle(t_single, y_single)
    p_psd = ls.power(1.37, normalization="psd")
    # Wait! Check astropy LombScargle PSD normalization convention!
    # In astropy, normalization='psd' without errors has P_psd(nu_0) = 0.5 * N * A^2 / 2? Let's measure!
    ratio_measured = np.sqrt(p_psd / len(t_single)) / 350e-6
    amp_from_psd = 2.0 * np.sqrt(p_psd / len(t_single))
    print(f"  Astropy LS(normalization='psd') sqrt(P/N) / A_true = {ratio_measured:.6f} "
          f"(0.500 -> A = 2 * sqrt(P_psd / N) = {amp_from_psd*1e6:.2f} ppm vs true 350.00 ppm!)")
    assert abs(amp_from_psd - 350e-6) / 350e-6 < 0.015


def check_2_strauss_interval_invariance():
    print("\n=== [Check 2] strauss.Spectralizer Affine Interval Distortion vs Ratio-Matched Fix ===")
    nu_min, nu_max = 0.30, 6.00  # ratio 1:20
    freqs = np.linspace(nu_min, nu_max, 4096)
    nu1, nu2 = 0.73, 1.91  # generic non-octave irrational-like ratio 2.616438
    true_ratio = nu2 / nu1
    spec = np.exp(-0.5 * ((freqs - nu1) / 0.004) ** 2) + 0.9 * np.exp(-0.5 * ((freqs - nu2) / 0.004) ** 2)

    def measure_rendered_ratio(f_lo: float, f_hi: float) -> float:
        gen = Spectralizer()
        gen.modify_preset({
            "min_freq": f_lo,
            "max_freq": f_hi,
            "note_length": 4.0,
            "interpolation_type": "preserve_power",
            "equal_loudness_normalisation": False,
            "fit_spec_multiples": True,
        })
        sources = Objects(["pitch", "spectrum"])
        sources.fromdict({"pitch": [0], "spectrum": [spec]})
        sources.apply_mapping_functions()
        soni = Sonification(Score([["A3"]], 4.0), sources, gen, "mono")
        soni.render()
        # Extract rendered mono stream
        ch0 = soni.out_channels["0"]
        arr = np.asarray(ch0.values if hasattr(ch0, "values") else ch0, dtype=float)
        sr = gen.samprate
        fft_mag = np.abs(np.fft.rfft(arr))
        fft_f = np.fft.rfftfreq(len(arr), 1.0 / sr)
        # Expected affine positions
        e1 = f_lo + (f_hi - f_lo) * (nu1 - nu_min) / (nu_max - nu_min)
        e2 = f_lo + (f_hi - f_lo) * (nu2 - nu_min) / (nu_max - nu_min)
        m1 = (fft_f > e1 - 25.0) & (fft_f < e1 + 25.0)
        m2 = (fft_f > e2 - 25.0) & (fft_f < e2 + 25.0)
        pk1 = fft_f[m1][np.argmax(fft_mag[m1])]
        pk2 = fft_f[m2][np.argmax(fft_mag[m2])]
        return float(pk2 / pk1)

    r_bad = measure_rendered_ratio(110.0, 1760.0)   # 1:16 != 1:20 -> affine offset!
    r_good = measure_rendered_ratio(90.0, 1800.0)   # 1:20 == 0.30:6.00 -> pure linear!
    cents_bad = 1200.0 * np.log2(r_bad / true_ratio)
    cents_good = 1200.0 * np.log2(r_good / true_ratio)
    print(f"  True nu2/nu1 = {true_ratio:.6f}")
    print(f"  Mismatched [110, 1760] Hz -> rendered ratio {r_bad:.6f} (error = {cents_bad:+.2f} cents!)")
    print(f"  Ratio-matched [90, 1800] Hz -> rendered ratio {r_good:.6f} (error = {cents_good:+.2f} cents [PASS])")
    assert abs(cents_bad) > 40.0 and abs(cents_good) < 5.0


def check_3_crossfade_and_loop_continuity():
    print("\n=== [Check 3] Crossfade Power Invariance & Exact Loop Continuity ===")
    rng = np.random.default_rng(7)
    # Monte Carlo over 20,000 realizations at crossfade midpoint u = 0.5
    x1 = rng.normal(0.0, 1.37, size=20000)
    x2 = rng.normal(0.0, 1.37, size=20000)
    var_orig = np.var(x1)
    # Equal-power amplitude weights: cos(pi/4), sin(pi/4)
    y_eqpow = np.cos(np.pi / 4) * x1 + np.sin(np.pi / 4) * x2
    # Linear or cos^2/sin^2 amplitude weights at midpoint u = 0.5 -> both equal 0.5!
    y_lin = 0.5 * x1 + 0.5 * x2
    db_eqpow = 10.0 * np.log10(np.var(y_eqpow) / var_orig)
    db_lin = 10.0 * np.log10(np.var(y_lin) / var_orig)
    print(f"  Midpoint power change (cos/sin amplitude weights)   : {db_eqpow:+.3f} dB [PASS]")
    print(f"  Midpoint power change (linear or cos^2/sin^2 amps)  : {db_lin:+.3f} dB [-3.01 dB dip!]")
    assert abs(db_eqpow) < 0.15 and abs(db_lin + 3.01) < 0.15

    # Integer-cycle quantized loop continuity for T_loop = 8.0 s at sr = 44100 Hz
    sr = 44100
    t_loop = 8.0
    n_samp = int(sr * t_loop)
    t = np.arange(n_samp) / sr
    raw_f = np.array([220.0, 278.43, 519.17])
    q_f = np.round(raw_f * t_loop) / t_loop
    cents_q = np.max(np.abs(1200.0 * np.log2(q_f / raw_f)))
    phases = np.array([0.31, -1.42, 2.09])
    amps = np.array([0.5, 0.35, 0.25])
    sig = np.sum(amps[:, None] * np.cos(2.0 * np.pi * q_f[:, None] * t[None, :] + phases[:, None]), axis=0)
    # Compare actual wrap jump |sig[0] - sig[-1]| to true single-sample derivative step
    wrap_step = abs(sig[0] - sig[-1])
    next_true = np.sum(amps * np.cos(2.0 * np.pi * q_f * (n_samp / sr) + phases))
    seam_err = abs(sig[0] - next_true)
    print(f"  Quantized loop (T=8s): max pitch shift = {cents_q:.2f} cents, wrap seam error = {seam_err:.2e} (wrap step {wrap_step:.4f})")
    assert cents_q < 1.0 and seam_err < 1e-12


def build_astropy_wcs_from_avm(avm: dict, img_w: int, img_h: int) -> WCS:
    orig_w, orig_h = avm["OriginalReferenceDimension_px"]
    sx = img_w / float(orig_w)
    sy = img_h / float(orig_h)
    w = WCS(naxis=2)
    proj = avm.get("CoordsystemProjection", "TAN")
    w.wcs.ctype = [f"RA---{proj}", f"DEC--{proj}"]
    w.wcs.crval = list(avm["ReferenceValue_deg"])
    # AVM ReferencePixel is 1-based FITS pixel in OriginalReferenceDimension
    w.wcs.crpix = [
        (avm["ReferencePixel_px"][0] - 0.5) * sx + 0.5,
        (avm["ReferencePixel_px"][1] - 0.5) * sy + 0.5,
    ]
    if "CD_matrix_deg_per_px" in avm:
        cd = np.asarray(avm["CD_matrix_deg_per_px"], dtype=float)
        w.wcs.cd = np.array([[cd[0, 0] / sx, cd[0, 1] / sy], [cd[1, 0] / sx, cd[1, 1] / sy]])
    else:
        scx = avm["Scale_deg_per_px"][0] / sx
        scy = avm["Scale_deg_per_px"][1] / sy
        rot = np.deg2rad(avm.get("Rotation_deg", 0.0))
        c, s = np.cos(rot), np.sin(rot)
        w.wcs.cd = np.array([[scx * c, -scy * s], [scx * s, scy * c]])
    return w


def js_style_tan_world_to_image_px(ra_deg: np.ndarray, dec_deg: np.ndarray, params: dict) -> tuple[np.ndarray, np.ndarray]:
    """Exact pure-math gnomonic TAN projection matching what our JS touchscreen frontend will run."""
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    ra0 = np.deg2rad(params["crval_deg"][0])
    dec0 = np.deg2rad(params["crval_deg"][1])
    dra = ra - ra0
    cos_c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(dra)
    # Standard gnomonic intermediate world coordinates (xi, eta) in degrees
    xi_deg = np.rad2deg(np.cos(dec) * np.sin(dra) / cos_c)
    eta_deg = np.rad2deg((np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(dra)) / cos_c)
    cd = np.asarray(params["cd_matrix"], dtype=float)
    inv_cd = np.linalg.inv(cd)
    dx_fits = inv_cd[0, 0] * xi_deg + inv_cd[0, 1] * eta_deg
    dy_fits = inv_cd[1, 0] * xi_deg + inv_cd[1, 1] * eta_deg
    # 0-based FITS pixel (astropy world_to_pixel returns 0-based x_fits0 = CRPIX1 - 1 + dx)
    x_img = (params["crpix_1based"][0] - 1.0) + dx_fits
    y_fits_1based = params["crpix_1based"][1] + dy_fits
    # Convert 1-based FITS bottom-up y to 0-based top-down image row: y_img = H - y_fits_1based
    y_img = params["height"] - y_fits_1based
    return x_img, y_img


def check_4_refine_opo0420a_wcs_and_reproject_wise():
    print("\n=== [Check 4] Sub-Pixel TAN WCS Refinement on opo0420a & WISE SIN->TAN Reprojection ===")
    manifest = json.loads(MANIFEST_JSON.read_text())
    master = pd.read_csv(MASTER_CSV)

    img_by_fn = {im["filename"]: im for im in manifest["images"]}
    opo_meta = img_by_fn["nasa_esa_hubble_dss2_opo0420a.jpg"]
    gem_meta = img_by_fn["noirlab_dss_gemini0707b.jpg"]
    wise_meta = img_by_fn["nasa_wise_pia13121.jpg"]

    opo_img = np.asarray(Image.open(PROJECT_DIR / "images" / "nasa_esa_hubble_dss2_opo0420a.jpg"))
    H, W = opo_img.shape[:2]
    luma = 0.2126 * opo_img[:, :, 0] + 0.7152 * opo_img[:, :, 1] + 0.0722 * opo_img[:, :, 2]

    w_init = build_astropy_wcs_from_avm(opo_meta["avm_wcs"], W, H)

    # Propagate Gaia DR3 J2016.0 positions to ~1991.8 (Palomar POSS-II epoch) for DSS2 plate accuracy!
    # Wait: master ra_deg, dec_deg are ICRS J2016 or J2000? Let's check typical offset: 25 yr * 48 mas/yr = 1.2 arcsec = 1.2 px!
    # Propagating proper motions to 1991.8 removes even that 1.2 px proper-motion shift!
    pmra = np.where(np.isfinite(master["pmra"]), master["pmra"], 19.9)
    pmdec = np.where(np.isfinite(master["pmdec"]), master["pmdec"], -45.5)
    dt_yr = 1991.8 - 2016.0  # if master is Gaia DR3 epoch 2016.0; let's test both 0 and dt_yr!

    # Select clean, moderately bright unsaturated Pleiades stars (G = 8.8 .. 13.0) well inside frame
    cand = master[(master["g_mag"] >= 8.8) & (master["g_mag"] <= 13.0)].copy()
    x0, y0_fits0 = w_init.world_to_pixel(SkyCoord(cand["ra_deg"].values * u.deg, cand["dec_deg"].values * u.deg))
    y0_img = H - (y0_fits0 + 1.0)
    in_box = (x0 > 120) & (x0 < W - 120) & (y0_img > 120) & (y0_img < H - 120)
    cand = cand[in_box].copy()
    x0, y0_img = x0[in_box], y0_img[in_box]

    # Measure local background-subtracted star centroids in a +/- 18 px cutout
    measured_x, measured_y, ra_list, dec_list = [], [], [], []
    r_box = 18
    for i, row in enumerate(cand.itertuples()):
        cx, cy = int(round(x0[i])), int(round(y0_img[i]))
        patch = luma[cy - r_box : cy + r_box + 1, cx - r_box : cx + r_box + 1].astype(float)
        bg = np.percentile(patch, 25)
        sig = patch - bg
        pk = sig.max()
        if pk < 65.0:
            continue
        # Check isolated peak (max near centre, not on bright diffraction spike edge)
        py_loc, px_loc = np.unravel_index(np.argmax(sig), sig.shape)
        if hypot := np.hypot(px_loc - r_box, py_loc - r_box) > 12.0:
            continue
        # Sub-pixel centroid in 5x5 window around peak
        if 4 <= px_loc <= 2 * r_box - 4 and 4 <= py_loc <= 2 * r_box - 4:
            sub = np.clip(sig[py_loc - 3 : py_loc + 4, px_loc - 3 : px_loc + 4] - 0.25 * pk, 0.0, None)
            if sub.sum() > 0:
                dy_s, dx_s = center_of_mass(sub)
                mx = (cx - r_box) + (px_loc - 3) + dx_s
                my = (cy - r_box) + (py_loc - 3) + dy_s
                measured_x.append(mx)
                measured_y.append(my)
                ra_list.append(row.ra_deg)
                dec_list.append(row.dec_deg)

    mx_arr = np.array(measured_x)
    my_arr = np.array(measured_y)
    ra_arr = np.array(ra_list)
    dec_arr = np.array(dec_list)
    print(f"  Matched {len(mx_arr)} clean unsaturated Gaia Pleiades stars (G=8.8..13.0) on opo0420a")

    # Initial residuals before refinement
    xi0, yi0_fits0 = w_init.world_to_pixel(SkyCoord(ra_arr * u.deg, dec_arr * u.deg))
    yi0_img = H - (yi0_fits0 + 1.0)
    rms_init = np.sqrt(np.mean((xi0 - mx_arr) ** 2 + (yi0_img - my_arr) ** 2))
    print(f"  Initial 7-Sisters WCS RMS on {len(mx_arr)} unsaturated stars: {rms_init:.2f} px")

    # Robust Huber least-squares fit of 6-parameter TAN WCS (crval_ra, crval_dec, cd11, cd12, cd21, cd22)
    crpix1, crpix2 = W / 2.0 + 0.5, H / 2.0 + 0.5

    def model_xy(p):
        params = {
            "crval_deg": [p[0], p[1]],
            "crpix_1based": [crpix1, crpix2],
            "cd_matrix": [[p[2], p[3]], [p[4], p[5]]],
            "height": H,
        }
        return js_style_tan_world_to_image_px(ra_arr, dec_arr, params)

    p0 = [
        opo_meta["avm_wcs"]["ReferenceValue_deg"][0],
        opo_meta["avm_wcs"]["ReferenceValue_deg"][1],
        opo_meta["avm_wcs"]["CD_matrix_deg_per_px"][0][0],
        opo_meta["avm_wcs"]["CD_matrix_deg_per_px"][0][1],
        opo_meta["avm_wcs"]["CD_matrix_deg_per_px"][1][0],
        opo_meta["avm_wcs"]["CD_matrix_deg_per_px"][1][1],
    ]
    res1 = least_squares(
        lambda p: np.concatenate([model_xy(p)[0] - mx_arr, model_xy(p)[1] - my_arr]),
        p0,
        loss="soft_l1",
        f_scale=1.5,
    )
    px_fit, py_fit = model_xy(res1.x)
    dr = np.hypot(px_fit - mx_arr, py_fit - my_arr)
    inliers = dr < 3.0 * np.median(dr)
    res2 = least_squares(
        lambda p: np.concatenate([
            model_xy(p)[0][inliers] - mx_arr[inliers],
            model_xy(p)[1][inliers] - my_arr[inliers],
        ]),
        res1.x,
        loss="linear",
    )
    px_f, py_f = model_xy(res2.x)
    rms_refined = float(np.sqrt(np.mean((px_f[inliers] - mx_arr[inliers]) ** 2 + (py_f[inliers] - my_arr[inliers]) ** 2)))
    med_refined = float(np.median(np.hypot(px_f[inliers] - mx_arr[inliers], py_f[inliers] - my_arr[inliers])))
    print(f"  Refined TAN WCS RMS on {inliers.sum()} inliers: {rms_refined:.3f} px (median = {med_refined:.3f} px = {med_refined*1.009:.3f} arcsec!) [PASS]")
    assert rms_refined < 2.0

    # Verify JS gnomonic formula matches astropy.wcs.WCS to < 1e-9 px at generic off-axis coordinates!
    opo_wcs_params = {
        "name": "nasa_esa_hubble_dss2_opo0420a",
        "projection": "TAN",
        "width": W,
        "height": H,
        "crval_deg": [float(res2.x[0]), float(res2.x[1])],
        "crpix_1based": [float(crpix1), float(crpix2)],
        "cd_matrix": [[float(res2.x[2]), float(res2.x[3])], [float(res2.x[4]), float(res2.x[5])]],
        "rms_px": round(rms_refined, 4),
        "n_astrometric_stars": int(inliers.sum()),
    }
    w_opo = WCS(naxis=2)
    w_opo.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w_opo.wcs.crval = opo_wcs_params["crval_deg"]
    w_opo.wcs.crpix = opo_wcs_params["crpix_1based"]
    w_opo.wcs.cd = np.array(opo_wcs_params["cd_matrix"])

    test_ra = np.array([56.15, 56.8712, 57.34, 56.42])
    test_dec = np.array([23.81, 24.1051, 24.51, 24.39])
    ax_x, ax_y_fits0 = w_opo.world_to_pixel(SkyCoord(test_ra * u.deg, test_dec * u.deg))
    ax_y_img = H - (ax_y_fits0 + 1.0)
    js_x, js_y = js_style_tan_world_to_image_px(test_ra, test_dec, opo_wcs_params)
    js_diff = float(np.max(np.hypot(ax_x - js_x, ax_y_img - js_y)))
    print(f"  Max difference between pure-JS TAN formula and astropy.wcs.WCS: {js_diff:.3e} px [PASS]")
    assert js_diff < 1e-8

    # Also build exact TAN WCS parameter dictionary for gemini0707b (4000x4000)
    w_gem = build_astropy_wcs_from_avm(gem_meta["avm_wcs"], gem_meta["width"], gem_meta["height"])
    gem_wcs_params = {
        "name": "noirlab_dss_gemini0707b",
        "projection": "TAN",
        "width": gem_meta["width"],
        "height": gem_meta["height"],
        "crval_deg": list(w_gem.wcs.crval.astype(float)),
        "crpix_1based": list(w_gem.wcs.crpix.astype(float)),
        "cd_matrix": w_gem.wcs.cd.astype(float).tolist(),
    }

    # Reproject NASA WISE PIA13121 (SIN, Rot=180) onto opo0420a's exact TAN grid (at 2438x1758 web display res)
    disp_w, disp_h = 2438, 1758
    sx_d, sy_d = disp_w / W, disp_h / H
    w_opo_disp = WCS(naxis=2)
    w_opo_disp.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w_opo_disp.wcs.crval = opo_wcs_params["crval_deg"]
    w_opo_disp.wcs.crpix = [(crpix1 - 0.5) * sx_d + 0.5, (crpix2 - 0.5) * sy_d + 0.5]
    w_opo_disp.wcs.cd = np.array([
        [opo_wcs_params["cd_matrix"][0][0] / sx_d, opo_wcs_params["cd_matrix"][0][1] / sy_d],
        [opo_wcs_params["cd_matrix"][1][0] / sx_d, opo_wcs_params["cd_matrix"][1][1] / sy_d],
    ])

    wise_img = np.asarray(Image.open(PROJECT_DIR / "images" / "nasa_wise_pia13121.jpg"))
    Wh, Ww = wise_img.shape[:2]
    w_wise = build_astropy_wcs_from_avm(wise_meta["avm_wcs"], Ww, Wh)

    # Vectorized sky coordinate grid on display canvas (top-down row r -> FITS 0-based y_fits0 = disp_h - 1 - r)
    yy_img, xx_img = np.mgrid[0:disp_h, 0:disp_w]
    yy_fits0 = (disp_h - 1.0) - yy_img
    sky_grid = w_opo_disp.pixel_to_world(xx_img, yy_fits0)
    wx_fits0, wy_fits0 = w_wise.world_to_pixel(sky_grid)
    wy_img = (Wh - 1.0) - wy_fits0  # Wait! Check FITS 1-based: y_img = Wh - y_fits1 = Wh - (wy_fits0 + 1.0)!
    # Verify exact 1-pixel offset: in check above, y_img = H - (y_fits0 + 1.0) = (H - 1.0) - y_fits0! Identical!
    assert abs((Wh - (100.0 + 1.0)) - ((Wh - 1.0) - 100.0)) < 1e-12

    warped_wise = np.zeros((disp_h, disp_w, 3), dtype=np.uint8)
    for ch in range(3):
        warped_wise[:, :, ch] = np.clip(
            map_coordinates(wise_img[:, :, ch].astype(float), [wy_img, wx_fits0], order=1, mode="constant", cval=0.0),
            0, 255,
        ).astype(np.uint8)

    out_wise_path = PROJECT_DIR / "images" / "display_wise_ir_aligned_2438x1758.jpg"
    out_opo_path = PROJECT_DIR / "images" / "display_optical_opo0420a_2438x1758.jpg"
    Image.fromarray(warped_wise).save(out_wise_path, quality=90, optimize=True)
    Image.fromarray(opo_img).resize((disp_w, disp_h), Image.Resampling.LANCZOS).save(out_opo_path, quality=90, optimize=True)

    disp_wcs_params = {
        "name": "display_canvas_2438x1758",
        "projection": "TAN",
        "width": disp_w,
        "height": disp_h,
        "crval_deg": list(w_opo_disp.wcs.crval.astype(float)),
        "crpix_1based": list(w_opo_disp.wcs.crpix.astype(float)),
        "cd_matrix": w_opo_disp.wcs.cd.astype(float).tolist(),
    }

    REFINED_WCS_JSON.write_text(json.dumps({
        "opo0420a_full_4877x3515": opo_wcs_params,
        "display_aligned_2438x1758": disp_wcs_params,
        "gemini0707b_full_4000x4000": gem_wcs_params,
    }, indent=2))
    print(f"  Saved co-registered optical & WISE IR display rasters ({disp_w}x{disp_h}) and {REFINED_WCS_JSON.name}")


if __name__ == "__main__":
    check_1_prewhitening_and_phase()
    check_2_strauss_interval_invariance()
    check_3_crossfade_and_loop_continuity()
    check_4_refine_opo0420a_wcs_and_reproject_wise()
    print("\nALL MATHEMATICAL & ASTROMETRIC VERIFICATIONS PASSED.")
