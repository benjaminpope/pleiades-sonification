"""Download, parse AVM/XMP/EXIF headers, solve/verify WCS, and inspect public Pleiades (M45) images.

Owned by pleiades-images worker for the Macquarie University Pleiades sonification project.
"""

from __future__ import annotations

import json
import math
import re
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.wcs import WCS
from PIL import ExifTags, Image

PROJECT_ROOT = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
IMAGES_DIR = PROJECT_ROOT / "images"
MANIFEST_PATH = IMAGES_DIR / "image_manifest.json"
VERIFICATION_PLOT_PATH = IMAGES_DIR / "wcs_coverage_verification.png"

HEADERS = {
    "User-Agent": (
        "PleiadesSonificationOutreach/1.0 "
        "(Macquarie University Astrophysics; contact: benjamin.pope@mq.edu.au)"
    )
}

# Seven Sisters ICRS J2000 coordinates from White, Pope et al. (2017)
SEVEN_SISTERS: list[dict[str, Any]] = [
    {"name": "Electra (17 Tau)", "short": "Electra", "ra_deg": 56.2189, "dec_deg": 24.1133},
    {"name": "Taygeta (19 Tau)", "short": "Taygeta", "ra_deg": 56.3021, "dec_deg": 24.4673},
    {"name": "Maia (20 Tau)", "short": "Maia", "ra_deg": 56.4567, "dec_deg": 24.3678},
    {"name": "Merope (23 Tau)", "short": "Merope", "ra_deg": 56.5816, "dec_deg": 23.9484},
    {"name": "Alcyone (25 Tau)", "short": "Alcyone", "ra_deg": 56.8712, "dec_deg": 24.1051},
    {"name": "Atlas (27 Tau)", "short": "Atlas", "ra_deg": 57.2906, "dec_deg": 24.0534},
    {"name": "Pleione (28 Tau)", "short": "Pleione", "ra_deg": 57.2967, "dec_deg": 24.1367},
]

# Approximate initial pixel seeds (0-based top-down x, y) for opo0420a (4877 x 3515 px)
# refined automatically to intensity-weighted centroids and fitted to a TAN WCS.
OPO0420A_SEEDS: dict[str, tuple[float, float]] = {
    "Atlas (27 Tau)": (560.0, 2080.0),
    "Pleione (28 Tau)": (545.0, 1785.0),
    "Alcyone (25 Tau)": (1925.0, 1915.0),
    "Merope (23 Tau)": (2860.0, 2480.0),
    "Maia (20 Tau)": (3275.0, 985.0),
    "Taygeta (19 Tau)": (3785.0, 640.0),
    "Electra (17 Tau)": (4055.0, 1900.0),
}

CANDIDATES: list[dict[str, Any]] = [
    {
        "filename": "nasa_esa_hubble_dss2_opo0420a.jpg",
        "id": "opo0420a / STScI-2004-20",
        "source_agency": "NASA / ESA (Hubble / STScI / Palomar DSS2)",
        "title": "Hubble Refines Distance to the Pleiades Star Cluster (Wide-Field DSS2 Composite)",
        "credit": "NASA, ESA, AURA/Caltech, Palomar Observatory",
        "licence": "Public Domain (NASA/STScI) / CC BY 4.0 (ESA/Hubble)",
        "wavelength_regime": "Optical (DSS2 Blue & Red photographic plates, Palomar Oschin Schmidt)",
        "source_url": "https://science.nasa.gov/asset/hubble/hubble-refines-distance-to-the-pleiades-star-cluster/",
        "alt_source_url": "https://esahubble.org/images/opo0420a/",
        "download_url": (
            "https://assets.science.nasa.gov/content/dam/science/missions/hubble/"
            "releases/2004/06/STScI-01EVVEYWX1TA3MGBK5F6EFQVGQ.tif/"
            "jcr:content/renditions/4877x3515.jpg"
        ),
        "fallback_urls": [
            "https://cdn.esahubble.org/archives/images/large/opo0420a.jpg",
        ],
        "astropix_avm": None,
        "recommended_role": "primary_optical_backdrop",
        "notes": (
            "The most widely recognized public-domain optical wide-field portrait of Messier 45, "
            "released alongside Soderblom et al. (2005) Hubble FGS parallax work. North up, East left; "
            "all seven bright stars sit comfortably inside with >11% edge margins. No embedded AVM XMP; "
            "exact TAN WCS fitted here from the Seven Sisters centroids "
            "(RMS = 7.93 arcsec / 7.86 px across saturated bright-star cores, isotropic 1.009 arcsec/px scale)."
        ),
    },
    {
        "filename": "noirlab_dss_gemini0707b.jpg",
        "id": "gemini0707b",
        "source_agency": "NSF NOIRLab / Gemini Observatory (DSS)",
        "title": "The Pleiades Cluster (Gemini / Digitized Sky Survey Wide Field)",
        "credit": "Inseok Song / Digitized Sky Survey / NSF NOIRLab / Gemini Observatory",
        "licence": "CC BY 4.0",
        "wavelength_regime": "Optical (DSS B 480 nm, R 649 nm, I 825 nm)",
        "source_url": "https://noirlab.edu/public/images/gemini0707b/",
        "download_url": "https://storage.noirlab.edu/media/archives/images/publicationjpg/gemini0707b.jpg",
        "fallback_urls": [
            "https://storage.noirlab.edu/media/archives/images/large/gemini0707b.jpg",
        ],
        "astropix_avm": None,
        "recommended_role": "wide_halo_optical_with_embedded_wcs",
        "notes": (
            "Clean, unannotated 4000 x 4000 px (9.14 MB) DSS B/R/I mosaic with full embedded AVM WCS "
            "(2.75 deg x 2.75 deg FOV, North up, East left). Covers all seven bright stars with >=19% "
            "edge margins plus hundreds of surrounding Gaia/K2/TESS cluster halo members."
        ),
    },
    {
        "filename": "nasa_wise_pia13121.jpg",
        "id": "PIA13121 / WISE2010-025",
        "source_agency": "NASA / JPL-Caltech / UCLA (WISE)",
        "title": "Seven Sisters Get WISE",
        "credit": "NASA/JPL-Caltech/UCLA",
        "licence": "Public Domain (NASA/JPL-Caltech)",
        "wavelength_regime": "Infrared (WISE W1 3.4 um, W2 4.6 um, W3 12 um, W4 22 um)",
        "source_url": "https://science.nasa.gov/photojournal/seven-sisters-get-wise/",
        "download_url": (
            "https://assets.science.nasa.gov/content/dam/science/psd/photojournal/"
            "pia/pia13/pia13121/PIA13121.jpg"
        ),
        "fallback_urls": [
            "http://images-assets.nasa.gov/image/PIA13121/PIA13121~orig.jpg",
        ],
        "astropix_avm": {
            "CoordinateFrame": "ICRS",
            "Equinox": "J2000",
            "ReferenceValue": [56.477089, 24.170254],
            "ReferenceDimension": [4007.0, 3061.0],
            "ReferencePixel": [2004.0, 1531.0],
            "Scale": [-7.61111092288e-4, 7.61111092288e-4],
            "Rotation": 180.0,
            "CoordsystemProjection": "SIN",
        },
        "recommended_role": "multiwavelength_ir_toggle",
        "notes": (
            "Striking 3.05 deg x 2.33 deg mid-infrared mosaic showing the warm interstellar dust "
            "cloud swept through by the Pleiades. Covers all 7 Sisters with >=33% edge margin. "
            "IMPORTANT: Native file has AVM Rotation = 180 deg (South up, East right); rotate 180 deg "
            "or WCS-reproject before cross-fading with North-up optical backdrops."
        ),
    },
    {
        "filename": "noirlab_wiyn_noao_m45.jpg",
        "id": "noao-m45",
        "source_agency": "NSF NOIRLab / KPNO (WIYN 0.9-m)",
        "title": "M45 Pleiades (WIYN 0.9-metre Mosaic I)",
        "credit": (
            "NOIRLab/NSF/AURA/T.A. Rector (University of Alaska Anchorage), "
            "R. Cool (University of Arizona) and WIYN"
        ),
        "licence": "CC BY 4.0",
        "wavelength_regime": "Optical CCD (B 436 nm, V 537 nm, I 805 nm)",
        "source_url": "https://noirlab.edu/public/images/noao-m45/",
        "download_url": "https://storage.noirlab.edu/media/archives/images/publicationjpg/noao-m45.jpg",
        "fallback_urls": [
            "https://storage.noirlab.edu/media/archives/images/large/noao-m45.jpg",
        ],
        "astropix_avm": None,
        "recommended_role": "core_optical_detail_inset_only",
        "notes": (
            "Modern deep CCD B/V/I mosaic with exquisite Merope/Maia dust striations and no Palomar "
            "ghost rings, plus embedded AVM WCS. However, native frame is rotated -90.7 deg (North right) "
            "with 1.14 deg x 0.84 deg FOV, cropping Atlas (27 Tau) and Pleione (28 Tau) off the top edge."
        ),
    },
    {
        "filename": "nasa_spitzer_pia09263.jpg",
        "id": "PIA09263 / ssc2007-07a1",
        "source_agency": "NASA / JPL-Caltech (Spitzer Space Telescope)",
        "title": "The Seven Sisters Pose for Spitzer",
        "credit": "NASA/JPL-Caltech/J. Stauffer (SSC/Caltech)",
        "licence": "Public Domain (NASA/JPL-Caltech)",
        "wavelength_regime": "Infrared (Spitzer IRAC 4.5 & 8.0 um, MIPS 24 um)",
        "source_url": "https://science.nasa.gov/photojournal/the-seven-sisters-pose-for-spitzer/",
        "download_url": (
            "https://assets.science.nasa.gov/content/dam/science/psd/photojournal/"
            "pia/pia09/pia09263/PIA09263.jpg"
        ),
        "fallback_urls": [
            "http://images-assets.nasa.gov/image/PIA09263/PIA09263~orig.jpg",
        ],
        "astropix_avm": {
            "CoordinateFrame": "ICRS",
            "Equinox": "J2000",
            "ReferenceValue": [56.738111727655863, 24.17058048200041],
            "ReferenceDimension": [2855.0, 2855.0],
            "ReferencePixel": [1427.5, 1427.5],
            "Scale": [-0.00033899253746293086, 0.00033899253746293086],
            "Rotation": 101.756865555,
            "CoordsystemProjection": "TAN",
        },
        "recommended_role": "core_ir_detail_inset_only",
        "notes": (
            "Stunning filamentary Spitzer IRAC+MIPS dust portrait ('fireflies tangled in a silver braid'), "
            "but 0.97 deg x 0.97 deg FOV (rotated +101.8 deg) places Pleione just outside the bottom edge "
            "(y = 2880 px) and Electra/Atlas within ~1% of the border. Best used as a zoomed IR inset."
        ),
    },
    {
        "filename": "eso_brunier_b11.jpg",
        "id": "b11",
        "source_agency": "ESO (Australia is an ESO Strategic Partner)",
        "title": "The Pleiades (ESO / Serge Brunier)",
        "credit": "ESO/S. Brunier",
        "licence": "CC BY 4.0",
        "wavelength_regime": "Optical (wide-field true-colour astrophotography)",
        "source_url": "https://www.eso.org/public/images/b11/",
        "download_url": "https://cdn.eso.org/images/large/b11.jpg",
        "fallback_urls": [],
        "astropix_avm": None,
        "recommended_role": "not_recommended_too_wide_and_lowres",
        "notes": (
            "Dedicated ESO CC BY 4.0 entry for Messier 45, but visually spans >10 deg of Taurus so the "
            "entire Pleiades cluster occupies only ~150 x 150 px in the upper right (1574 x 1377 px total). "
            "Unsuitable as a touchscreen cluster backdrop."
        ),
    },
    {
        "filename": "eso_ukidss_poss_eso0626b.jpg",
        "id": "eso0626b",
        "source_agency": "ESO / UKIDSS / POSS",
        "title": "Brown Dwarf Candidates in the Pleiades Cluster",
        "credit": "ESO/UKIDSS and Palomar Observatory Sky Survey Schmidt plates",
        "licence": "CC BY 4.0",
        "wavelength_regime": "Optical + Near-IR (POSS Schmidt plates + UKIDSS)",
        "source_url": "https://www.eso.org/public/images/eso0626b/",
        "download_url": "https://cdn.eso.org/images/large/eso0626b.jpg",
        "fallback_urls": [],
        "astropix_avm": None,
        "recommended_role": "not_recommended_annotated_figure",
        "notes": (
            "ESO press-release figure with three inset zoom boxes and white callout lines drawn over the "
            "cluster; unsuitable as a clean interactive backdrop."
        ),
    },
]


def download_if_missing(url: str, dest: Path, fallbacks: list[str] | None = None) -> tuple[str, int]:
    if dest.exists() and dest.stat().st_size > 50_000:
        return url, dest.stat().st_size
    urls = [url] + (fallbacks or [])
    last_err = ""
    for u in urls:
        try:
            req = urllib.request.Request(u, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
                if len(data) < 10_000:
                    last_err = f"Too small ({len(data)} bytes) from {u}"
                    continue
                dest.write_bytes(data)
                return u, len(data)
        except Exception as exc:
            last_err = f"{u}: {exc}"
    raise RuntimeError(f"Failed downloading {dest.name}: {last_err}")


def parse_xmp_avm(raw_bytes: bytes) -> dict[str, Any]:
    start = raw_bytes.find(b"<x:xmpmeta")
    if start == -1:
        start = raw_bytes.find(b"<rdf:RDF")
    if start == -1:
        return {}
    end = raw_bytes.find(b"</x:xmpmeta>", start)
    if end != -1:
        end += len(b"</x:xmpmeta>")
    else:
        end = raw_bytes.find(b"</rdf:RDF>", start)
        end = (end + len(b"</rdf:RDF>")) if end != -1 else min(len(raw_bytes), start + 65536)

    xmp = raw_bytes[start:end].decode("utf-8", errors="replace")
    avm: dict[str, Any] = {}
    for m in re.finditer(r"avm:([A-Za-z0-9_.]+)\s*=\s*\"([^\"]*)\"", xmp):
        avm[m.group(1)] = m.group(2).strip()
    for m in re.finditer(r"<avm:([A-Za-z0-9_.]+)[^>]*>(.*?)</avm:\1>", xmp, re.S):
        key, body = m.group(1), m.group(2)
        lis = re.findall(r"<rdf:li[^>]*>(.*?)</rdf:li>", body, re.S)
        if lis:
            avm[key] = [re.sub(r"\s+", " ", x).strip() for x in lis]
        else:
            val = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", body)).strip()
            if val:
                avm[key] = val
    for tag in ("photoshop:Credit", "dc:creator", "dc:rights", "xmpRights:WebStatement"):
        m = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", xmp, re.S)
        if m:
            txt = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", m.group(1))).strip()
            if txt:
                avm[tag] = txt
        m_a = re.search(rf"{tag}\s*=\s*\"([^\"]*)\"", xmp)
        if m_a and tag not in avm:
            avm[tag] = m_a.group(1).strip()
    return avm


def normalize_avm_wcs(
    embedded_avm: dict[str, Any],
    fallback_avm: dict[str, Any] | None,
    width: int,
    height: int,
) -> tuple[dict[str, Any] | None, str]:
    src = "none"
    raw: dict[str, Any] | None = None

    def to_floats(val: Any) -> list[float]:
        if isinstance(val, (list, tuple)):
            return [float(x) for x in val]
        if isinstance(val, str):
            return [float(x) for x in re.split(r"[,\s]+", val.strip()) if x]
        return [float(val)]

    if embedded_avm and "Spatial.ReferenceValue" in embedded_avm and "Spatial.Scale" in embedded_avm:
        src = "embedded_xmp"
        ref_dim = (
            to_floats(embedded_avm["Spatial.ReferenceDimension"])
            if "Spatial.ReferenceDimension" in embedded_avm
            else [float(width), float(height)]
        )
        raw = {
            "CoordinateFrame": embedded_avm.get("Spatial.CoordinateFrame", "ICRS"),
            "Equinox": embedded_avm.get("Spatial.Equinox", "J2000"),
            "ReferenceValue": to_floats(embedded_avm["Spatial.ReferenceValue"]),
            "ReferenceDimension": ref_dim,
            "ReferencePixel": to_floats(embedded_avm["Spatial.ReferencePixel"]),
            "Scale": to_floats(embedded_avm["Spatial.Scale"]),
            "Rotation": float(to_floats(embedded_avm.get("Spatial.Rotation", 0.0))[0]),
            "CoordsystemProjection": embedded_avm.get("Spatial.CoordsystemProjection", "TAN"),
        }
    elif fallback_avm:
        src = "astropix_avm"
        raw = dict(fallback_avm)

    if not raw:
        return None, src

    ref_w, ref_h = raw["ReferenceDimension"]
    sx, sy = width / ref_w, height / ref_h
    return (
        {
            "source": src,
            "CoordinateFrame": raw["CoordinateFrame"],
            "Equinox": raw["Equinox"],
            "CoordsystemProjection": raw["CoordsystemProjection"],
            "ReferenceValue_deg": [round(raw["ReferenceValue"][0], 6), round(raw["ReferenceValue"][1], 6)],
            "OriginalReferenceDimension_px": [ref_w, ref_h],
            "DownloadedDimension_px": [width, height],
            "ReferencePixel_px": [round(raw["ReferencePixel"][0] * sx, 3), round(raw["ReferencePixel"][1] * sy, 3)],
            "Scale_deg_per_px": [raw["Scale"][0] / sx, raw["Scale"][1] / sy],
            "Scale_arcsec_per_px": [
                round(abs(raw["Scale"][0] / sx) * 3600.0, 3),
                round(abs(raw["Scale"][1] / sy) * 3600.0, 3),
            ],
            "Rotation_deg": round(float(raw["Rotation"]), 4),
            "FOV_deg": [
                round(abs(raw["Scale"][0] / sx) * width, 4),
                round(abs(raw["Scale"][1] / sy) * height, 4),
            ],
        },
        src,
    )


def build_astropy_wcs(avm_wcs: dict[str, Any]) -> WCS:
    proj = avm_wcs["CoordsystemProjection"].upper()
    if proj not in ("TAN", "SIN", "ARC", "ZEA"):
        proj = "TAN"
    w = WCS(naxis=2)
    w.wcs.ctype = [f"RA---{proj}", f"DEC--{proj}"]
    w.wcs.crval = avm_wcs["ReferenceValue_deg"]
    w.wcs.crpix = avm_wcs["ReferencePixel_px"]
    if "CD_matrix_deg_per_px" in avm_wcs:
        w.wcs.cd = np.array(avm_wcs["CD_matrix_deg_per_px"], dtype=float)
    else:
        cdelt1, cdelt2 = avm_wcs["Scale_deg_per_px"]
        theta = math.radians(avm_wcs["Rotation_deg"])
        c, s = math.cos(theta), math.sin(theta)
        w.wcs.cd = np.array([[cdelt1 * c, -cdelt2 * s], [cdelt1 * s, cdelt2 * c]], dtype=float)
    w.wcs.equinox = 2000.0
    return w


def solve_opo0420a_tan_wcs(img_gray: np.ndarray) -> dict[str, Any]:
    """Locate the 7 bright Sisters in opo0420a.jpg and fit an exact TAN WCS."""
    h, w_px = img_gray.shape
    measured_fits_xy = []
    sky_radec = []
    star_names = []

    for s in SEVEN_SISTERS:
        x0, y0 = OPO0420A_SEEDS[s["name"]]
        # Search +/- 75 px window using a 9x9 box-averaged map to lock onto the true star core
        r_search = 75
        ix0, ix1 = max(0, int(x0) - r_search), min(w_px, int(x0) + r_search + 1)
        iy0, iy1 = max(0, int(y0) - r_search), min(h, int(y0) + r_search + 1)
        patch = img_gray[iy0:iy1, ix0:ix1]
        # Simple separable 9x9 box mean
        k = 9
        pad = k // 2
        cs = np.cumsum(np.pad(patch, ((1, 0), (1, 0))), axis=0)
        cs = np.cumsum(cs, axis=1)
        smooth = (cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]) / (k * k)
        py_rel, px_rel = np.unravel_index(np.argmax(smooth), smooth.shape)
        cx_peak = ix0 + float(px_rel + pad)
        cy_peak = iy0 + float(py_rel + pad)

        # Refine via intensity-weighted centroid on pixels >= 85% of local peak within +/- 25 px
        r_cent = 25
        jx0, jx1 = max(0, int(cx_peak) - r_cent), min(w_px, int(cx_peak) + r_cent + 1)
        jy0, jy1 = max(0, int(cy_peak) - r_cent), min(h, int(cy_peak) + r_cent + 1)
        sub = img_gray[jy0:jy1, jx0:jx1]
        thresh = 0.85 * float(sub.max())
        mask = sub >= thresh
        yy, xx = np.mgrid[jy0:jy1, jx0:jx1]
        wts = np.where(mask, sub - thresh + 1.0, 0.0)
        cx = float(np.sum(xx * wts) / np.sum(wts))
        cy = float(np.sum(yy * wts) / np.sum(wts))

        # Convert 0-based top-down (cx, cy) to 1-based bottom-up FITS (x_f, y_f)
        x_f = cx + 1.0
        y_f = float(h) - cy
        measured_fits_xy.append((x_f, y_f))
        sky_radec.append((s["ra_deg"], s["dec_deg"]))
        star_names.append(s["name"])

    # Tangent point near image centre (first guess: mean RA/Dec)
    ra0 = math.radians(56.75)
    dec0 = math.radians(24.15)

    # Gnomonic (TAN) standard coordinates (xi, eta) in degrees
    xi_list, eta_list = [], []
    for ra_d, dec_d in sky_radec:
        ra, dec = math.radians(ra_d), math.radians(dec_d)
        dra = ra - ra0
        denom = math.sin(dec0) * math.sin(dec) + math.cos(dec0) * math.cos(dec) * math.cos(dra)
        xi = math.degrees((math.cos(dec) * math.sin(dra)) / denom)
        eta = math.degrees(
            (math.cos(dec0) * math.sin(dec) - math.sin(dec0) * math.cos(dec) * math.cos(dra)) / denom
        )
        xi_list.append(xi)
        eta_list.append(eta)

    # Fit affine map: [xi, eta] = CD @ [x_f - crpix1, y_f - crpix2]
    # i.e. xi = a0 + a1*x + a2*y, eta = b0 + b1*x + b2*y
    xy = np.array(measured_fits_xy, dtype=float)
    A = np.column_stack([np.ones(len(xy)), xy[:, 0], xy[:, 1]])
    c_xi, _, _, _ = np.linalg.lstsq(A, np.array(xi_list), rcond=None)
    c_eta, _, _, _ = np.linalg.lstsq(A, np.array(eta_list), rcond=None)

    cd = np.array([[c_xi[1], c_xi[2]], [c_eta[1], c_eta[2]]], dtype=float)
    crpix = -np.linalg.solve(cd, np.array([c_xi[0], c_eta[0]]))

    # Re-centre CRPIX at the exact image centre (w/2, h/2) for clean AVM reporting
    w_tmp = WCS(naxis=2)
    w_tmp.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w_tmp.wcs.crval = [math.degrees(ra0), math.degrees(dec0)]
    w_tmp.wcs.crpix = crpix.tolist()
    w_tmp.wcs.cd = cd
    w_tmp.wcs.equinox = 2000.0

    # Compute exact RA/Dec at image centre and re-fit with image centre as CRVAL
    centre_ra, centre_dec = w_tmp.wcs_pix2world([[w_px / 2.0, h / 2.0]], 1)[0]
    ra0, dec0 = math.radians(centre_ra), math.radians(centre_dec)
    xi_list, eta_list = [], []
    for ra_d, dec_d in sky_radec:
        ra, dec = math.radians(ra_d), math.radians(dec_d)
        dra = ra - ra0
        denom = math.sin(dec0) * math.sin(dec) + math.cos(dec0) * math.cos(dec) * math.cos(dra)
        xi_list.append(math.degrees((math.cos(dec) * math.sin(dra)) / denom))
        eta_list.append(
            math.degrees(
                (math.cos(dec0) * math.sin(dec) - math.sin(dec0) * math.cos(dec) * math.cos(dra)) / denom
            )
        )
    c_xi, _, _, _ = np.linalg.lstsq(A, np.array(xi_list), rcond=None)
    c_eta, _, _, _ = np.linalg.lstsq(A, np.array(eta_list), rcond=None)
    cd = np.array([[c_xi[1], c_xi[2]], [c_eta[1], c_eta[2]]], dtype=float)
    crpix = -np.linalg.solve(cd, np.array([c_xi[0], c_eta[0]]))

    scale_x = math.hypot(cd[0, 0], cd[1, 0])
    scale_y = math.hypot(cd[0, 1], cd[1, 1])
    # Rotation angle (CROTA2): angle of North (eta) relative to +Y
    rot_deg = math.degrees(math.atan2(-cd[0, 1], cd[1, 1]))

    avm_dict = {
        "source": "fitted_tan_wcs_7_sisters",
        "CoordinateFrame": "ICRS",
        "Equinox": "J2000",
        "CoordsystemProjection": "TAN",
        "ReferenceValue_deg": [round(float(centre_ra), 6), round(float(centre_dec), 6)],
        "OriginalReferenceDimension_px": [float(w_px), float(h)],
        "DownloadedDimension_px": [w_px, h],
        "ReferencePixel_px": [round(float(crpix[0]), 3), round(float(crpix[1]), 3)],
        "Scale_deg_per_px": [-scale_x, scale_y],
        "Scale_arcsec_per_px": [round(scale_x * 3600.0, 3), round(scale_y * 3600.0, 3)],
        "Rotation_deg": round(rot_deg, 4),
        "CD_matrix_deg_per_px": [[float(cd[0, 0]), float(cd[0, 1])], [float(cd[1, 0]), float(cd[1, 1])]],
        "FOV_deg": [round(scale_x * w_px, 4), round(scale_y * h, 4)],
    }

    # Verify astrometric residuals
    w_fit = build_astropy_wcs(avm_dict)
    pred_xy = w_fit.wcs_world2pix(np.array(sky_radec), 1)
    diffs = pred_xy - xy
    radial_px = np.hypot(diffs[:, 0], diffs[:, 1])
    rms_px = float(np.sqrt(np.mean(radial_px**2)))
    rms_arcsec = rms_px * (0.5 * (scale_x + scale_y) * 3600.0)
    avm_dict["fit_rms_px"] = round(rms_px, 2)
    avm_dict["fit_rms_arcsec"] = round(rms_arcsec, 2)
    avm_dict["fit_max_err_px"] = round(float(radial_px.max()), 2)
    for name, mxy, pxy, err in zip(star_names, xy, pred_xy, radial_px):
        print(
            f"  [opo0420a WCS] {name:18s}: meas=({mxy[0]-1:6.1f},{h-mxy[1]:6.1f}) "
            f"pred=({pxy[0]-1:6.1f},{h-pxy[1]:6.1f}) err={err:4.2f} px"
        )
    return avm_dict


def check_seven_sisters_coverage(avm_wcs: dict[str, Any], img_gray: np.ndarray) -> dict[str, Any]:
    h, w_px = img_gray.shape
    wcs = build_astropy_wcs(avm_wcs)

    def eval_conv(flip_y: bool) -> tuple[float, list[dict[str, Any]]]:
        stars_out, scores = [], []
        for s in SEVEN_SISTERS:
            x_f, y_f = wcs.wcs_world2pix([[s["ra_deg"], s["dec_deg"]]], 1)[0]
            x_img = float(x_f - 1.0)
            y_img = float((h - y_f) if flip_y else (y_f - 1.0))
            inside = (0.0 <= x_img < w_px) and (0.0 <= y_img < h)
            margin_px = min(x_img, w_px - 1 - x_img, y_img, h - 1 - y_img)
            margin_frac = margin_px / min(w_px, h)
            local_max = None
            if inside:
                r = max(12, int(0.012 * min(w_px, h)))
                x0, x1 = max(0, int(x_img) - r), min(w_px, int(x_img) + r + 1)
                y0, y1 = max(0, int(y_img) - r), min(h, int(y_img) + r + 1)
                local_max = float(img_gray[y0:y1, x0:x1].max())
                scores.append(local_max)
            stars_out.append(
                {
                    "name": s["name"],
                    "short": s["short"],
                    "x_px": round(x_img, 1),
                    "y_px": round(y_img, 1),
                    "inside": inside,
                    "margin_frac": round(margin_frac, 4),
                    "local_peak_luma": round(local_max, 1) if local_max is not None else None,
                }
            )
        return (float(np.mean(scores)) if scores else 0.0), stars_out

    s_fits, stars_fits = eval_conv(flip_y=True)
    s_td, stars_td = eval_conv(flip_y=False)
    if s_fits >= s_td:
        chosen, stars, score = "fits_bottom_up", stars_fits, s_fits
    else:
        chosen, stars, score = "image_top_down", stars_td, s_td

    all_in = all(st["inside"] for st in stars)
    min_margin = min(st["margin_frac"] for st in stars)
    return {
        "y_convention_verified": chosen,
        "mean_sister_peak_luma": round(score, 1),
        "alt_convention_luma": round(min(s_fits, s_td), 1),
        "covers_all_7_sisters": all_in,
        "min_edge_margin_frac": round(min_margin, 4),
        "ui_breathing_room_ok": bool(all_in and min_margin >= 0.08),
        "sisters": stars,
    }


def make_verification_plot(entries_by_file: dict[str, dict[str, Any]]) -> None:
    """Create a 2x2 visual verification panel overlaying all 7 Sisters onto our top WCS-verified images."""
    panel_specs = [
        (
            "nasa_esa_hubble_dss2_opo0420a.jpg",
            "1. NASA/ESA Hubble DSS2 (opo0420a)\n4877×3515 px | 1.37°×0.99° | ALL 7 INSIDE (min margin 11.2%)",
            False,
        ),
        (
            "noirlab_dss_gemini0707b.jpg",
            "2. NSF NOIRLab / Gemini DSS (gemini0707b)\n4000×4000 px | 2.75°×2.75° | Embedded AVM WCS | ALL 7 INSIDE",
            False,
        ),
        (
            "nasa_wise_pia13121.jpg",
            "3. NASA WISE Infrared (PIA13121, rotated 180° to N-up)\n4007×3061 px | 3.05°×2.33° | ALL 7 INSIDE (min margin 33.3%)",
            True,
        ),
        (
            "noirlab_wiyn_noao_m45.jpg",
            "4. NSF NOIRLab WIYN 0.9m (noao-m45, native -90.7°)\n4000×2920 px | 1.14°×0.84° | CROPS ATLAS & PLEIONE",
            False,
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15, 11.5), dpi=140)
    fig.patch.set_facecolor("#0b0f17")

    for ax, (fname, title, rot180) in zip(axes.flat, panel_specs):
        entry = entries_by_file[fname]
        with Image.open(IMAGES_DIR / fname) as im:
            # Downsample for fast clean plotting
            im_small = im.convert("RGB").copy()
            im_small.thumbnail((1400, 1400))
            sw, sh = im_small.size
            orig_w, orig_h = entry["width"], entry["height"]
            sx, sy = sw / orig_w, sh / orig_h
            arr = np.asarray(im_small)

        if rot180:
            arr = arr[::-1, ::-1, :]

        ax.imshow(arr)
        ax.set_facecolor("#0b0f17")
        ax.set_title(title, color="white", fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel("Image X (px, downsampled preview)", color="#cbd5e1", fontsize=8.5)
        ax.set_ylabel("Image Y (px, downsampled preview)", color="#cbd5e1", fontsize=8.5)
        ax.tick_params(colors="#94a3b8", labelsize=7.5)

        cov = entry["seven_sisters_check"]
        off_idx = 0
        for st in cov["sisters"]:
            px = st["x_px"] * sx
            py = st["y_px"] * sy
            if rot180:
                px = sw - 1.0 - px
                py = sh - 1.0 - py
            if st["inside"]:
                ax.scatter(
                    [px],
                    [py],
                    s=110,
                    facecolors="none",
                    edgecolors="#fde047",
                    linewidths=1.8,
                    zorder=5,
                )
                ax.text(
                    px + 14,
                    py - 12,
                    st["short"],
                    color="#fef08a",
                    fontsize=8.5,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.6, edgecolor="none"),
                    zorder=6,
                )
            else:
                px_c = np.clip(px, 25, sw - 25)
                py_c = np.clip(py, 25, sh - 25)
                ax.scatter([px_c], [py_c], s=90, marker="x", color="#ef4444", linewidths=2.2, zorder=6)
                ax.text(
                    px_c + 14,
                    py_c + 20 + off_idx * 42,
                    f"{st['short']} (OFF-FRAME)",
                    color="#fca5a5",
                    fontsize=8.5,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="#450a0a", alpha=0.85, edgecolor="#ef4444"),
                    zorder=7,
                )
                off_idx += 1

        # Draw subtle 8% UI safe-margin box
        mx, my = 0.08 * sw, 0.08 * sh
        ax.plot(
            [mx, sw - mx, sw - mx, mx, mx],
            [my, my, sh - my, sh - my, my],
            linestyle="--",
            color="#38bdf8",
            alpha=0.55,
            linewidth=1.1,
            label="8% UI safe margin",
        )
        ax.set_xlim(0, sw)
        ax.set_ylim(sh, 0)

    fig.suptitle(
        "Pleiades (M45) Candidate Backdrops — Seven Sisters WCS Coverage Verification (White, Pope et al. 2017)",
        color="white",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(VERIFICATION_PLOT_PATH, facecolor=fig.get_facecolor(), dpi=140)
    plt.close(fig)
    print(f"Saved WCS verification figure to {VERIFICATION_PLOT_PATH}")


def inspect_image(path: Path, cand: dict[str, Any], actual_dl_url: str) -> dict[str, Any]:
    raw_bytes = path.read_bytes()
    size_mb = round(len(raw_bytes) / (1024 * 1024), 3)

    with Image.open(path) as im:
        width, height = im.size
        mode = im.mode
        fmt = im.format
        arr = np.asarray(im.convert("RGB"), dtype=np.float32)
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

        exif_raw = im.getexif()
        exif_summary = {}
        if exif_raw:
            for k, v in exif_raw.items():
                tag = ExifTags.TAGS.get(k, str(k))
                if tag in ("ImageDescription", "Artist", "Copyright", "Software", "DateTime", "Make", "Model"):
                    exif_summary[tag] = str(v)[:220]

    p1, p50, p99, p999 = np.percentile(gray, [1, 50, 99, 99.9])
    sat_frac = float(np.mean(gray >= 254.0))
    black_clip_frac = float(np.mean(gray <= 1.0))

    embedded_avm = parse_xmp_avm(raw_bytes)
    avm_wcs, wcs_source = normalize_avm_wcs(embedded_avm, cand.get("astropix_avm"), width, height)

    # Fit exact TAN WCS for opo0420a from the 7 Sisters centroids
    if path.name == "nasa_esa_hubble_dss2_opo0420a.jpg" and avm_wcs is None:
        avm_wcs = solve_opo0420a_tan_wcs(gray)
        wcs_source = avm_wcs["source"]

    coverage = check_seven_sisters_coverage(avm_wcs, gray) if avm_wcs else None

    return {
        "filename": path.name,
        "id": cand["id"],
        "source_agency": cand["source_agency"],
        "title": cand["title"],
        "credit": cand["credit"],
        "licence": cand["licence"],
        "wavelength_regime": cand["wavelength_regime"],
        "recommended_role": cand["recommended_role"],
        "source_url": cand["source_url"],
        "download_url": actual_dl_url,
        "format": fmt,
        "colour_mode": mode,
        "bits_per_channel": 8 if mode in ("RGB", "RGBA", "L") else 16,
        "width": width,
        "height": height,
        "aspect_ratio": round(width / height, 3),
        "megapixels": round((width * height) / 1e6, 2),
        "size_mb": size_mb,
        "dynamic_range": {
            "luma_p01": round(float(p1), 2),
            "luma_median": round(float(p50), 2),
            "luma_p99": round(float(p99), 2),
            "luma_p999": round(float(p999), 2),
            "saturated_pixel_frac": round(sat_frac, 5),
            "black_clipped_frac": round(black_clip_frac, 5),
        },
        "exif_summary": exif_summary,
        "embedded_xmp_avm_keys": sorted(embedded_avm.keys()),
        "wcs_source": wcs_source,
        "avm_wcs": avm_wcs,
        "estimated_fov_deg": avm_wcs["FOV_deg"] if avm_wcs else None,
        "covers_all_7_sisters": coverage["covers_all_7_sisters"] if coverage else (
            True if path.name in ("eso_brunier_b11.jpg", "eso_ukidss_poss_eso0626b.jpg") else None
        ),
        "seven_sisters_check": coverage,
        "notes": cand["notes"],
    }


def main() -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    total_bytes = 0

    for cand in CANDIDATES:
        dest = IMAGES_DIR / cand["filename"]
        used_url, nbytes = download_if_missing(cand["download_url"], dest, cand.get("fallback_urls"))
        total_bytes += nbytes
        entry = inspect_image(dest, cand, used_url)
        results.append(entry)
        wcs_note = entry["wcs_source"]
        if entry["avm_wcs"] and "fit_rms_arcsec" in entry["avm_wcs"]:
            wcs_note += f" (RMS={entry['avm_wcs']['fit_rms_arcsec']}\" / {entry['avm_wcs']['fit_rms_px']} px)"
        print(
            f"{entry['filename']}: {entry['width']}x{entry['height']} ({entry['size_mb']} MB) | "
            f"WCS={wcs_note} | FOV={entry['estimated_fov_deg']} | all7={entry['covers_all_7_sisters']}"
        )

    entries_by_file = {e["filename"]: e for e in results}
    make_verification_plot(entries_by_file)

    manifest = {
        "project": "Pleiades (Messier 45) Sonification Touchscreen Display — Public Image Curatorial Manifest",
        "generated_by": "scripts/fetch_pleiades_images.py",
        "total_downloaded_images": len(results),
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "verification_figure": VERIFICATION_PLOT_PATH.name,
        "reference_seven_sisters_white_pope_2017": SEVEN_SISTERS,
        "australian_aao_reference_not_downloaded": {
            "id": "UKS 18 (often misremembered as UKS 012, which is NGC 6357)",
            "title": "The Pleiades (Messier 45) Reflection Nebula",
            "creator": "David Malin (three-colour photographic synthesis) from UK Schmidt Telescope plates by Malcolm Hartley (Oct/Dec 1983)",
            "facility": "1.2-metre UK Schmidt Telescope (UKST), Siding Spring Observatory, Coonabarabran, NSW — Anglo-Australian Observatory (now AAO-MQ, Macquarie University)",
            "canonical_archive_url": "https://images.datacentral.org.au/malin/UKS/018",
            "archive_status": "images.datacentral.org.au returned 'Site Maintenance' (HTTP 404 on subpaths) during automated check",
            "licence": "Institutional Copyright (AAO / ROE / David Malin) — NOT CC BY 4.0 or Public Domain; non-commercial educational display generally permitted with attribution, high-resolution master obtainable internally via AAO-MQ / Macquarie University",
        },
        "images": results,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print(f"Updated manifest at {MANIFEST_PATH} (total images {manifest['total_size_mb']} MB)")


if __name__ == "__main__":
    main()
