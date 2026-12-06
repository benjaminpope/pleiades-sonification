#!/usr/bin/env python3
"""
Build the authoritative cross-matched Pleiades (Melotte 22 / M 45) master catalogue.

Combines:
  1. Hunt & Reffert (2024, J/A+A/686/A42/members) Gaia DR3 membership (Prob >= 0.5)
  2. Cantat-Gaudin et al. (2020, J/A+A/640/A1/nodup) Gaia DR2 membership (proba >= 0.5)
  3. Lodieu et al. (2019, J/A+A/628/A66/pleiades) Gaia DR2 core + halo census (<= 5 deg)
  4. Rebull et al. (2016a, J/AJ/152/113/table2,table3) K2 C4 rotation periods & EPIC IDs
  5. White, Pope et al. (2017) & Pope et al. (2019) Seven Sisters + naked-eye/showcase
     Pleiades stars via SIMBAD Harvard TAP (catching bright stars saturated in Gaia)
  6. ESA Gaia DR3 TAP backfill for non-HR24 additions
  7. TIC v8.2 (VizieR IV/39/tic82, concurrent 35-star chunks) + MAST K2 C4 EPIC cross-match

Output:
  /Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/catalogs/pleiades_members_master.csv
"""

from __future__ import annotations

import concurrent.futures
import re
import time
import warnings
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
import pyvo
from astropy.coordinates import SkyCoord, match_coordinates_sky
from astroquery.mast import Observations
from astroquery.vizier import Vizier

warnings.filterwarnings("ignore")

PROJECT_DIR = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
OUT_CSV = PROJECT_DIR / "catalogs" / "pleiades_members_master.csv"

# Alcyone (eta Tau) cluster reference centre (ICRS)
ALCYONE_RA = 56.871152
ALCYONE_DEC = 24.105144
MAX_RADIUS_DEG = 5.0

# Typical Pleiades proper motion (mas/yr) for fallback epoch propagation
PLEIADES_PMRA = 19.9
PLEIADES_PMDEC = -45.5

# Explicit showcase stars guaranteed 100% inclusion
# (common_name, hd_query, category, is_white2017, is_pope2019, forced_halo_epic)
SHOWCASE_SPECS = [
    ("Alcyone", "HD 23630", "seven_sisters", True, True, 200007767),
    ("Atlas", "HD 23850", "seven_sisters", True, True, 200007768),
    ("Electra", "HD 23302", "seven_sisters", True, True, 200007769),
    ("Merope", "HD 23480", "seven_sisters", True, True, 200007770),
    ("Maia", "HD 23408", "seven_sisters", True, True, 200007771),
    ("Taygeta", "HD 23338", "seven_sisters", True, True, 200007772),
    ("Pleione", "HD 23862", "seven_sisters", True, True, 200007773),
    ("Celaeno", "HD 23288", "bright_naked_eye", False, False, None),
    ("Sterope I", "HD 23432", "bright_naked_eye", False, False, None),
    ("Sterope II", "HD 23441", "bright_naked_eye", False, False, None),
    ("18 Tau", "HD 23324", "bright_naked_eye", False, False, None),
    ("24 Tau", "HD 23629", "bright_naked_eye", False, False, None),
    ("V624 Tau", "HD 23156", "delta_scuti", False, False, None),
    ("V650 Tau", "HD 23643", "delta_scuti", False, False, None),
    ("V534 Tau", "HD 23567", "delta_scuti", False, False, None),
    ("V647 Tau", "HD 23607", "delta_scuti", False, False, None),
    ("HD 23628", "HD 23628", "delta_scuti", False, False, None),
    ("HD 23642", "HD 23642", "eclipsing_binary", False, False, None),
]


def safe_float(val) -> float:
    if val is None or np.ma.is_masked(val):
        return np.nan
    try:
        f = float(val)
        return f if np.isfinite(f) else np.nan
    except Exception:
        return np.nan


def safe_int_str(val) -> str:
    if val is None or np.ma.is_masked(val):
        return ""
    s = str(val).strip()
    if s in ("", "--", "nan", "None", "NaN"):
        return ""
    try:
        return str(int(float(s)))
    except Exception:
        return re.sub(r"\.0$", "", s)


def parse_simbad_ids(ids_pipe: str) -> dict[str, str]:
    out = {"hd": "", "hip": "", "tic": "", "epic": "", "gaia_dr3": ""}
    if not ids_pipe or ids_pipe == "--":
        return out
    for token in str(ids_pipe).split("|"):
        t = " ".join(token.strip().split())
        if t.startswith("HD ") and not out["hd"]:
            out["hd"] = t
        elif t.startswith("HIP ") and not out["hip"]:
            out["hip"] = t
        elif t.startswith("TIC ") and not out["tic"]:
            out["tic"] = safe_int_str(t.replace("TIC ", ""))
        elif t.startswith("EPIC ") and not out["epic"]:
            out["epic"] = safe_int_str(t.replace("EPIC ", ""))
        elif t.startswith("Gaia DR3 ") and not out["gaia_dr3"]:
            out["gaia_dr3"] = safe_int_str(t.replace("Gaia DR3 ", ""))
    return out


def propagate_to_j2000(
    ra: np.ndarray, dec: np.ndarray, pmra: np.ndarray, pmdec: np.ndarray, dt_yr: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    pmra_use = np.where(np.isfinite(pmra), pmra, PLEIADES_PMRA)
    pmdec_use = np.where(np.isfinite(pmdec), pmdec, PLEIADES_PMDEC)
    cos_dec = np.cos(np.deg2rad(dec))
    ra_2000 = ra - (pmra_use * dt_yr) / (3.6e6 * np.clip(cos_dec, 0.1, 1.0))
    dec_2000 = dec - (pmdec_use * dt_yr) / 3.6e6
    return ra_2000, dec_2000


def sep_from_alcyone(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    c_ref = SkyCoord(ALCYONE_RA * u.deg, ALCYONE_DEC * u.deg)
    c = SkyCoord(ra * u.deg, dec * u.deg)
    return c.separation(c_ref).deg


def make_vizier(columns=None) -> Vizier:
    Vizier.VIZIER_SERVER = "vizier.cfa.harvard.edu"
    v = Vizier(columns=columns or ["*"], row_limit=-1)
    v.VIZIER_SERVER = "vizier.cfa.harvard.edu"
    v.TIMEOUT = 90
    return v


def empty_row(**kwargs) -> dict:
    base = {
        "gaia_dr3_source_id": "",
        "tic_id": "",
        "epic_id": "",
        "common_name": "",
        "main_id": "",
        "hd_id": "",
        "hip_id": "",
        "sp_type": "",
        "otype": "",
        "ra_deg": np.nan,
        "dec_deg": np.nan,
        "coord_epoch": 2016.0,
        "pmra": np.nan,
        "pmdec": np.nan,
        "parallax_mas": np.nan,
        "g_mag": np.nan,
        "bp_rp": np.nan,
        "v_mag": np.nan,
        "t_mag": np.nan,
        "k_mag": np.nan,
        "vk0_rebull": np.nan,
        "prot_rebull_d": np.nan,
        "per2_rebull_d": np.nan,
        "amp_rebull": np.nan,
        "mm_rebull": "",
        "is_white2017": False,
        "is_pope2019": False,
        "is_showcase": False,
        "showcase_category": "",
        "member_prob": np.nan,
        "in_hr24": False,
        "in_cg20": False,
        "in_lodieu19": False,
        "in_rebull16": False,
    }
    base.update(kwargs)
    return base


def fetch_vizier_members() -> dict[str, pd.DataFrame]:
    t0 = time.time()
    v = make_vizier(["*"])

    print("[1/7] Fetching Hunt & Reffert (2024, J/A+A/686/A42/members) for Melotte_22...", flush=True)
    hr24 = v.query_constraints(catalog="J/A+A/686/A42/members", Name="Melotte_22")[0].to_pandas()
    print(f"      HR24 total={len(hr24)}, Prob>=0.5: {(hr24['Prob'] >= 0.5).sum()} ({time.time()-t0:.1f}s)", flush=True)

    print("[1/7] Fetching Cantat-Gaudin et al. (2020, J/A+A/640/A1/nodup) for Melotte_22...", flush=True)
    cg20 = v.query_constraints(catalog="J/A+A/640/A1/nodup", Cluster="Melotte_22")[0].to_pandas()
    print(f"      CG20 total={len(cg20)}, proba>=0.5: {(cg20['proba'] >= 0.5).sum()}", flush=True)

    print("[1/7] Fetching Lodieu et al. (2019, J/A+A/628/A66/pleiades)...", flush=True)
    l19 = v.get_catalogs("J/A+A/628/A66/pleiades")[0].to_pandas()
    l19["sep_alcyone"] = sep_from_alcyone(l19["RA_ICRS"].to_numpy(float), l19["DE_ICRS"].to_numpy(float))
    print(f"      Lodieu19 total={len(l19)}, within {MAX_RADIUS_DEG} deg: {(l19['sep_alcyone'] <= MAX_RADIUS_DEG).sum()}", flush=True)

    print("[1/7] Fetching Rebull et al. (2016a, J/AJ/152/113 table2 & table3)...", flush=True)
    reb2 = v.get_catalogs("J/AJ/152/113/table2")[0].to_pandas()
    reb3 = v.get_catalogs("J/AJ/152/113/table3")[0].to_pandas()
    print(f"      Rebull16 periodic={len(reb2)}, non-periodic={len(reb3)}", flush=True)

    return {"hr24": hr24, "cg20": cg20, "l19": l19, "reb2": reb2, "reb3": reb3}


def build_base_membership(cats: dict[str, pd.DataFrame]) -> pd.DataFrame:
    print("[2/7] Merging Gaia DR3/DR2 membership catalogues...", flush=True)
    hr24 = cats["hr24"].copy()
    hr24_hi = hr24[hr24["Prob"] >= 0.5].reset_index(drop=True)
    hr24_lo = hr24[hr24["Prob"] < 0.5].reset_index(drop=True)

    rows = []
    for _, r in hr24_hi.iterrows():
        bp = safe_float(r.get("BPmag"))
        rp = safe_float(r.get("RPmag"))
        rows.append(
            empty_row(
                gaia_dr3_source_id=safe_int_str(r["GaiaDR3"]),
                ra_deg=safe_float(r["RA_ICRS"]),
                dec_deg=safe_float(r["DE_ICRS"]),
                coord_epoch=2016.0,
                pmra=safe_float(r.get("pmRA")),
                pmdec=safe_float(r.get("pmDE")),
                parallax_mas=safe_float(r.get("Plx")),
                g_mag=safe_float(r.get("Gmag")),
                bp_rp=(bp - rp) if (np.isfinite(bp) and np.isfinite(rp)) else np.nan,
                member_prob=safe_float(r["Prob"]),
                in_hr24=True,
            )
        )
    df = pd.DataFrame(rows)
    sep_hr = sep_from_alcyone(df["ra_deg"].to_numpy(), df["dec_deg"].to_numpy())
    print(f"      HR24 Prob>=0.5: {len(df)} stars, sep range [{sep_hr.min():.3f}, {sep_hr.max():.3f}] deg", flush=True)

    # Cross-check Cantat-Gaudin (2020)
    cg20 = cats["cg20"].reset_index(drop=True)
    c_base = SkyCoord(df["ra_deg"].to_numpy() * u.deg, df["dec_deg"].to_numpy() * u.deg)
    c_cg = SkyCoord(cg20["RA_ICRS"].to_numpy(float) * u.deg, cg20["DE_ICRS"].to_numpy(float) * u.deg)
    idx, sep2d, _ = match_coordinates_sky(c_cg, c_base)

    c_hrlo = SkyCoord(hr24_lo["RA_ICRS"].to_numpy(float) * u.deg, hr24_lo["DE_ICRS"].to_numpy(float) * u.deg)
    idx_lo, sep_lo, _ = match_coordinates_sky(c_cg, c_hrlo)

    matched_cg = 0
    extra_cg = []
    for pos, r in cg20.iterrows():
        if sep2d[pos].arcsec < 2.0:
            df.at[idx[pos], "in_cg20"] = True
            matched_cg += 1
        else:
            proba = safe_float(r.get("proba"))
            ra_i, dec_i = safe_float(r["RA_ICRS"]), safe_float(r["DE_ICRS"])
            if proba >= 0.5 and sep_from_alcyone(np.array([ra_i]), np.array([dec_i]))[0] <= MAX_RADIUS_DEG:
                gdr3_id = ""
                in_hr = False
                if sep_lo[pos].arcsec < 2.0:
                    gdr3_id = safe_int_str(hr24_lo.iloc[idx_lo[pos]]["GaiaDR3"])
                    in_hr = True
                extra_cg.append(
                    empty_row(
                        gaia_dr3_source_id=gdr3_id,
                        ra_deg=ra_i,
                        dec_deg=dec_i,
                        coord_epoch=2015.5,
                        pmra=safe_float(r.get("pmRA*")),
                        pmdec=safe_float(r.get("pmDE")),
                        parallax_mas=safe_float(r.get("Plx")),
                        g_mag=safe_float(r.get("Gmag")),
                        bp_rp=safe_float(r.get("BP-RP")),
                        member_prob=proba,
                        in_hr24=in_hr,
                        in_cg20=True,
                    )
                )
    if extra_cg:
        df = pd.concat([df, pd.DataFrame(extra_cg)], ignore_index=True)
    print(f"      CG20 matched={matched_cg}, added={len(extra_cg)} (total={len(df)})", flush=True)

    # Cross-check Lodieu et al. (2019) within 5.0 deg of Alcyone
    l19_in = cats["l19"][cats["l19"]["sep_alcyone"] <= MAX_RADIUS_DEG].reset_index(drop=True)
    c_base = SkyCoord(df["ra_deg"].to_numpy() * u.deg, df["dec_deg"].to_numpy() * u.deg)
    c_l19 = SkyCoord(l19_in["RA_ICRS"].to_numpy(float) * u.deg, l19_in["DE_ICRS"].to_numpy(float) * u.deg)
    idx, sep2d, _ = match_coordinates_sky(c_l19, c_base)
    idx_lo, sep_lo, _ = match_coordinates_sky(c_l19, c_hrlo)

    matched_l19 = 0
    extra_l19 = []
    for pos, r in l19_in.iterrows():
        if sep2d[pos].arcsec < 2.0:
            df.at[idx[pos], "in_lodieu19"] = True
            matched_l19 += 1
        else:
            plx = safe_float(r.get("PlxCP"))
            pmra = safe_float(r.get("pmRACP"))
            pmdec = safe_float(r.get("pmDECP"))
            if (5.0 <= plx <= 10.5) and (10.0 <= pmra <= 30.0) and (-58.0 <= pmdec <= -32.0):
                gdr3_id = ""
                prob_est = 0.75
                in_hr = False
                if sep_lo[pos].arcsec < 2.0:
                    hr_row = hr24_lo.iloc[idx_lo[pos]]
                    gdr3_id = safe_int_str(hr_row["GaiaDR3"])
                    prob_est = max(0.5, safe_float(hr_row["Prob"]))
                    in_hr = True
                extra_l19.append(
                    empty_row(
                        gaia_dr3_source_id=gdr3_id,
                        ra_deg=safe_float(r["RA_ICRS"]),
                        dec_deg=safe_float(r["DE_ICRS"]),
                        coord_epoch=2015.5,
                        pmra=pmra,
                        pmdec=pmdec,
                        parallax_mas=plx,
                        g_mag=safe_float(r.get("GmagCP")),
                        member_prob=prob_est,
                        in_hr24=in_hr,
                        in_lodieu19=True,
                    )
                )
    if extra_l19:
        df = pd.concat([df, pd.DataFrame(extra_l19)], ignore_index=True)
    print(f"      Lodieu19 (<=5 deg) matched={matched_l19}, added={len(extra_l19)} (total={len(df)})", flush=True)

    # Cross-match Rebull et al. (2016a) table2 (periodic) + table3 (non-periodic)
    reb = pd.concat([cats["reb2"], cats["reb3"]], ignore_index=True)
    reb = reb.drop_duplicates(subset=["EPIC"], keep="first").reset_index(drop=True)

    ra_2000, dec_2000 = propagate_to_j2000(
        df["ra_deg"].to_numpy(),
        df["dec_deg"].to_numpy(),
        df["pmra"].to_numpy(),
        df["pmdec"].to_numpy(),
        df["coord_epoch"].to_numpy() - 2000.0,
    )
    c_base_2000 = SkyCoord(ra_2000 * u.deg, dec_2000 * u.deg)
    c_reb = SkyCoord(reb["RAJ2000"].to_numpy(float) * u.deg, reb["DEJ2000"].to_numpy(float) * u.deg)
    idx, sep2d, _ = match_coordinates_sky(c_reb, c_base_2000)

    matched_reb = 0
    extra_reb = []
    for pos, r in reb.iterrows():
        epic_s = safe_int_str(r["EPIC"])
        prot = safe_float(r.get("Prot"))
        per2 = safe_float(r.get("Per2"))
        amp = safe_float(r.get("Amp"))
        vk0 = safe_float(r.get("(V-K)0"))
        vmag = safe_float(r.get("Vmag"))
        kmag = safe_float(r.get("Ksmag"))
        mm = str(r.get("Mm", "")).strip()
        if mm == "nan":
            mm = ""
        if sep2d[pos].arcsec < 3.5:
            m = idx[pos]
            df.at[m, "in_rebull16"] = True
            if not df.at[m, "epic_id"]:
                df.at[m, "epic_id"] = epic_s
            if np.isfinite(prot):
                df.at[m, "prot_rebull_d"] = prot
            if np.isfinite(per2):
                df.at[m, "per2_rebull_d"] = per2
            if np.isfinite(amp):
                df.at[m, "amp_rebull"] = amp
            if np.isfinite(vk0):
                df.at[m, "vk0_rebull"] = vk0
            if np.isfinite(vmag) and not np.isfinite(df.at[m, "v_mag"]):
                df.at[m, "v_mag"] = vmag
            if np.isfinite(kmag) and not np.isfinite(df.at[m, "k_mag"]):
                df.at[m, "k_mag"] = kmag
            if mm:
                df.at[m, "mm_rebull"] = mm
            matched_reb += 1
        else:
            ra_i, dec_i = safe_float(r["RAJ2000"]), safe_float(r["DEJ2000"])
            sep_a = sep_from_alcyone(np.array([ra_i]), np.array([dec_i]))[0]
            if sep_a <= MAX_RADIUS_DEG and mm.lower() in ("best", "ok", ""):
                extra_reb.append(
                    empty_row(
                        epic_id=epic_s,
                        ra_deg=ra_i,
                        dec_deg=dec_i,
                        coord_epoch=2000.0,
                        v_mag=vmag,
                        k_mag=kmag,
                        vk0_rebull=vk0,
                        prot_rebull_d=prot,
                        per2_rebull_d=per2,
                        amp_rebull=amp,
                        mm_rebull=mm,
                        member_prob=0.9 if mm.lower() == "best" else 0.7,
                        in_rebull16=True,
                    )
                )
    if extra_reb:
        df = pd.concat([df, pd.DataFrame(extra_reb)], ignore_index=True)
    print(f"      Rebull16 matched={matched_reb}, added={len(extra_reb)} (total={len(df)})", flush=True)
    return df


def enrich_with_simbad_and_showcase(df: pd.DataFrame) -> pd.DataFrame:
    print("[3/7] Querying SIMBAD Harvard TAP for showcase stars & all G/V < 10.5 stars...", flush=True)
    sim = pyvo.dal.TAPService("https://simbad.harvard.edu/simbad/sim-tap")

    hd_list = ",".join([f"'{spec[1]}'" for spec in SHOWCASE_SPECS])
    q_show = f"""
    SELECT i.id AS query_id, b.main_id, b.ra, b.dec, b.pmra, b.pmdec, b.plx_value,
           b.sp_type, b.otype, f.V, f.G, f.K, ids.ids
    FROM ident AS i
    JOIN basic AS b ON b.oid = i.oidref
    LEFT JOIN allfluxes AS f ON f.oidref = b.oid
    LEFT JOIN ids AS ids ON ids.oidref = b.oid
    WHERE i.id IN ({hd_list})
    """
    sim_show = sim.run_sync(q_show).to_table()
    sim_show_map = {" ".join(str(row["query_id"]).split()): row for row in sim_show}

    ra_2000, dec_2000 = propagate_to_j2000(
        df["ra_deg"].to_numpy(),
        df["dec_deg"].to_numpy(),
        df["pmra"].to_numpy(),
        df["pmdec"].to_numpy(),
        df["coord_epoch"].to_numpy() - 2000.0,
    )
    c_df = SkyCoord(ra_2000 * u.deg, dec_2000 * u.deg)

    added_show = 0
    for common_name, hd_query, cat, is_w17, is_p19, forced_epic in SHOWCASE_SPECS:
        row = sim_show_map.get(hd_query)
        if row is None:
            print(f"      WARNING: Showcase star {common_name} ({hd_query}) not found in SIMBAD!", flush=True)
            continue
        parsed = parse_simbad_ids(row["ids"])
        ra_s, dec_s = safe_float(row["ra"]), safe_float(row["dec"])
        c_s = SkyCoord(ra_s * u.deg, dec_s * u.deg)
        sep = c_df.separation(c_s).arcsec
        best_i = int(np.argmin(sep))
        gdr3_match = (df["gaia_dr3_source_id"] == parsed["gaia_dr3"]) & (parsed["gaia_dr3"] != "")
        if gdr3_match.any():
            m = int(df.index[gdr3_match][0])
        elif sep[best_i] < 4.0:
            m = best_i
        else:
            new_row = empty_row(
                gaia_dr3_source_id=parsed["gaia_dr3"],
                tic_id=parsed["tic"],
                epic_id=str(forced_epic) if forced_epic else parsed["epic"],
                common_name=common_name,
                main_id=" ".join(str(row["main_id"]).split()),
                hd_id=parsed["hd"] or hd_query,
                hip_id=parsed["hip"],
                sp_type=str(row["sp_type"]).strip() if not np.ma.is_masked(row["sp_type"]) else "",
                otype=str(row["otype"]).strip() if not np.ma.is_masked(row["otype"]) else "",
                ra_deg=ra_s,
                dec_deg=dec_s,
                coord_epoch=2000.0,
                pmra=safe_float(row["pmra"]),
                pmdec=safe_float(row["pmdec"]),
                parallax_mas=safe_float(row["plx_value"]),
                g_mag=safe_float(row["G"]),
                v_mag=safe_float(row["V"]),
                k_mag=safe_float(row["K"]),
                is_white2017=is_w17,
                is_pope2019=is_p19,
                is_showcase=True,
                showcase_category=cat,
                member_prob=1.0,
            )
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            ra_2000, dec_2000 = propagate_to_j2000(
                df["ra_deg"].to_numpy(),
                df["dec_deg"].to_numpy(),
                df["pmra"].to_numpy(),
                df["pmdec"].to_numpy(),
                df["coord_epoch"].to_numpy() - 2000.0,
            )
            c_df = SkyCoord(ra_2000 * u.deg, dec_2000 * u.deg)
            added_show += 1
            continue

        df.at[m, "common_name"] = common_name
        df.at[m, "main_id"] = " ".join(str(row["main_id"]).split())
        df.at[m, "hd_id"] = parsed["hd"] or hd_query
        df.at[m, "hip_id"] = parsed["hip"]
        if parsed["gaia_dr3"] and not df.at[m, "gaia_dr3_source_id"]:
            df.at[m, "gaia_dr3_source_id"] = parsed["gaia_dr3"]
        if parsed["tic"] and not df.at[m, "tic_id"]:
            df.at[m, "tic_id"] = parsed["tic"]
        if forced_epic is not None:
            df.at[m, "epic_id"] = str(forced_epic)
        elif parsed["epic"] and not df.at[m, "epic_id"]:
            df.at[m, "epic_id"] = parsed["epic"]
        if not np.ma.is_masked(row["sp_type"]):
            df.at[m, "sp_type"] = str(row["sp_type"]).strip()
        if not np.ma.is_masked(row["otype"]):
            df.at[m, "otype"] = str(row["otype"]).strip()
        if np.isfinite(safe_float(row["V"])):
            df.at[m, "v_mag"] = safe_float(row["V"])
        if np.isfinite(safe_float(row["G"])) and not np.isfinite(df.at[m, "g_mag"]):
            df.at[m, "g_mag"] = safe_float(row["G"])
        if np.isfinite(safe_float(row["K"])) and not np.isfinite(df.at[m, "k_mag"]):
            df.at[m, "k_mag"] = safe_float(row["K"])
        if np.isfinite(safe_float(row["pmra"])) and not np.isfinite(df.at[m, "pmra"]):
            df.at[m, "pmra"] = safe_float(row["pmra"])
        if np.isfinite(safe_float(row["pmdec"])) and not np.isfinite(df.at[m, "pmdec"]):
            df.at[m, "pmdec"] = safe_float(row["pmdec"])
        if np.isfinite(safe_float(row["plx_value"])) and not np.isfinite(df.at[m, "parallax_mas"]):
            df.at[m, "parallax_mas"] = safe_float(row["plx_value"])
        df.at[m, "is_white2017"] = bool(is_w17)
        df.at[m, "is_pope2019"] = bool(is_p19)
        df.at[m, "is_showcase"] = True
        df.at[m, "showcase_category"] = cat
        if not np.isfinite(df.at[m, "member_prob"]) or df.at[m, "member_prob"] < 0.9:
            df.at[m, "member_prob"] = 1.0

    print(f"      Showcase stars verified: {len(SHOWCASE_SPECS)} ({added_show} newly added beyond Gaia catalogs)", flush=True)

    # 3b. Query ALL bright stars (V < 10.5 or G < 10.5) within 5.5 deg of Alcyone from SIMBAD
    q_bright = f"""
    SELECT b.main_id, b.ra, b.dec, b.pmra, b.pmdec, b.plx_value,
           b.sp_type, b.otype, f.V, f.G, f.K, ids.ids
    FROM basic AS b
    LEFT JOIN allfluxes AS f ON f.oidref = b.oid
    LEFT JOIN ids AS ids ON ids.oidref = b.oid
    WHERE CONTAINS(POINT('ICRS', b.ra, b.dec), CIRCLE('ICRS', {ALCYONE_RA}, {ALCYONE_DEC}, 5.5)) = 1
      AND (f.V < 10.5 OR f.G < 10.5)
    """
    sim_bright = sim.run_sync(q_bright).to_table()
    print(f"      SIMBAD bright stars (V or G < 10.5, <=5.5 deg): {len(sim_bright)}", flush=True)

    ra_2000, dec_2000 = propagate_to_j2000(
        df["ra_deg"].to_numpy(),
        df["dec_deg"].to_numpy(),
        df["pmra"].to_numpy(),
        df["pmdec"].to_numpy(),
        df["coord_epoch"].to_numpy() - 2000.0,
    )
    c_df = SkyCoord(ra_2000 * u.deg, dec_2000 * u.deg)
    c_sb = SkyCoord(np.array(sim_bright["ra"], dtype=float) * u.deg, np.array(sim_bright["dec"], dtype=float) * u.deg)
    idx, sep2d, _ = match_coordinates_sky(c_sb, c_df)

    enriched = 0
    extra_bright = []
    for pos, row in enumerate(sim_bright):
        parsed = parse_simbad_ids(row["ids"])
        main_id = " ".join(str(row["main_id"]).split())
        sp = str(row["sp_type"]).strip() if not np.ma.is_masked(row["sp_type"]) else ""
        ot = str(row["otype"]).strip() if not np.ma.is_masked(row["otype"]) else ""
        vmag = safe_float(row["V"])
        gmag = safe_float(row["G"])
        kmag = safe_float(row["K"])

        if sep2d[pos].arcsec < 3.5:
            m = idx[pos]
            if not df.at[m, "main_id"]:
                df.at[m, "main_id"] = main_id
            if parsed["hd"] and not df.at[m, "hd_id"]:
                df.at[m, "hd_id"] = parsed["hd"]
            if parsed["hip"] and not df.at[m, "hip_id"]:
                df.at[m, "hip_id"] = parsed["hip"]
            if sp and not df.at[m, "sp_type"]:
                df.at[m, "sp_type"] = sp
            if ot and not df.at[m, "otype"]:
                df.at[m, "otype"] = ot
            if np.isfinite(vmag) and not np.isfinite(df.at[m, "v_mag"]):
                df.at[m, "v_mag"] = vmag
            if np.isfinite(kmag) and not np.isfinite(df.at[m, "k_mag"]):
                df.at[m, "k_mag"] = kmag
            if parsed["tic"] and not df.at[m, "tic_id"]:
                df.at[m, "tic_id"] = parsed["tic"]
            if parsed["epic"] and not df.at[m, "epic_id"] and not df.at[m, "is_white2017"]:
                df.at[m, "epic_id"] = parsed["epic"]
            if parsed["gaia_dr3"] and not df.at[m, "gaia_dr3_source_id"]:
                df.at[m, "gaia_dr3_source_id"] = parsed["gaia_dr3"]
            enriched += 1
        else:
            pmra = safe_float(row["pmra"])
            pmdec = safe_float(row["pmdec"])
            plx = safe_float(row["plx_value"])
            ra_s, dec_s = safe_float(row["ra"]), safe_float(row["dec"])
            sep_a = sep_from_alcyone(np.array([ra_s]), np.array([dec_s]))[0]
            if (
                sep_a <= MAX_RADIUS_DEG
                and (vmag < 8.5 or gmag < 8.5)
                and (13.0 <= pmra <= 27.0)
                and (-53.0 <= pmdec <= -37.0)
                and (5.5 <= plx <= 9.5)
            ):
                extra_bright.append(
                    empty_row(
                        gaia_dr3_source_id=parsed["gaia_dr3"],
                        tic_id=parsed["tic"],
                        epic_id=parsed["epic"],
                        main_id=main_id,
                        hd_id=parsed["hd"],
                        hip_id=parsed["hip"],
                        sp_type=sp,
                        otype=ot,
                        ra_deg=ra_s,
                        dec_deg=dec_s,
                        coord_epoch=2000.0,
                        pmra=pmra,
                        pmdec=pmdec,
                        parallax_mas=plx,
                        g_mag=gmag,
                        v_mag=vmag,
                        k_mag=kmag,
                        member_prob=0.95,
                    )
                )

    if extra_bright:
        df = pd.concat([df, pd.DataFrame(extra_bright)], ignore_index=True)
    print(f"      SIMBAD enriched={enriched} bright members, added={len(extra_bright)} bright kinematic members (total={len(df)})", flush=True)
    return df


def backfill_gaia_dr3_esa(df: pd.DataFrame) -> pd.DataFrame:
    missing_mask = (df["gaia_dr3_source_id"] == "") | (~np.isfinite(df["bp_rp"]))
    miss_idx = df.index[missing_mask].to_list()
    print(f"[4/7] Backfilling Gaia DR3 via ESA Gaia TAP for {len(miss_idx)} stars missing DR3 ID or BP-RP...", flush=True)
    if not miss_idx:
        return df

    gaia_tap = pyvo.dal.TAPService("https://gea.esac.esa.int/tap-server/tap")
    eps = 0.0012  # ~4.3 arcsec box
    chunk_size = 30
    filled = 0

    for start in range(0, len(miss_idx), chunk_size):
        sub_idx = miss_idx[start : start + chunk_size]
        sub = df.loc[sub_idx]
        dt = 2016.0 - sub["coord_epoch"].to_numpy()
        ra16, dec16 = propagate_to_j2000(
            sub["ra_deg"].to_numpy(),
            sub["dec_deg"].to_numpy(),
            sub["pmra"].to_numpy(),
            sub["pmdec"].to_numpy(),
            -dt,
        )
        clauses = [
            f"(ra BETWEEN {r-eps:.5f} AND {r+eps:.5f} AND dec BETWEEN {d-eps:.5f} AND {d+eps:.5f})"
            for r, d in zip(ra16, dec16)
        ]
        q = f"""
        SELECT source_id, ra, dec, pmra, pmdec, parallax, phot_g_mean_mag, bp_rp
        FROM gaiadr3.gaia_source
        WHERE {' OR '.join(clauses)}
        """
        try:
            rg = gaia_tap.run_sync(q).to_table().to_pandas()
        except Exception as e:
            print(f"      ESA Gaia chunk {start} err: {e}", flush=True)
            continue
        if len(rg) == 0:
            continue

        c_g = SkyCoord(rg["ra"].to_numpy(float) * u.deg, rg["dec"].to_numpy(float) * u.deg)
        c_sub = SkyCoord(ra16 * u.deg, dec16 * u.deg)
        for loc_i, row_i in enumerate(sub_idx):
            seps = c_g.separation(c_sub[loc_i]).arcsec
            cand = rg[seps < 3.5].copy()
            if len(cand) == 0:
                continue
            cand["_sep"] = seps[seps < 3.5]
            existing_g = df.at[row_i, "gaia_dr3_source_id"]
            if existing_g:
                ex = cand[cand["source_id"].map(safe_int_str) == existing_g]
                if len(ex) > 0:
                    cand = ex
            elif np.isfinite(df.at[row_i, "g_mag"]):
                cand["_dg"] = (cand["phot_g_mean_mag"] - df.at[row_i, "g_mag"]).abs().fillna(99.0)
                cand = cand.sort_values(["_dg", "_sep"])
            else:
                cand = cand.sort_values("_sep")
            best = cand.iloc[0]
            if not df.at[row_i, "gaia_dr3_source_id"]:
                df.at[row_i, "gaia_dr3_source_id"] = safe_int_str(best["source_id"])
            if not np.isfinite(df.at[row_i, "g_mag"]):
                df.at[row_i, "g_mag"] = safe_float(best["phot_g_mean_mag"])
            if not np.isfinite(df.at[row_i, "bp_rp"]):
                df.at[row_i, "bp_rp"] = safe_float(best["bp_rp"])
            if not np.isfinite(df.at[row_i, "pmra"]):
                df.at[row_i, "pmra"] = safe_float(best["pmra"])
            if not np.isfinite(df.at[row_i, "pmdec"]):
                df.at[row_i, "pmdec"] = safe_float(best["pmdec"])
            if not np.isfinite(df.at[row_i, "parallax_mas"]):
                df.at[row_i, "parallax_mas"] = safe_float(best["parallax"])
            filled += 1
        if (start // chunk_size) % 5 == 0:
            print(f"      ESA Gaia progress: {min(start+chunk_size, len(miss_idx))}/{len(miss_idx)} (filled={filled})", flush=True)

    print(f"      ESA Gaia DR3 filled {filled}/{len(miss_idx)} stars; total with Gaia DR3 ID: {(df['gaia_dr3_source_id'] != '').sum()}", flush=True)
    return df


def _query_tic_chunk(args: tuple[list[int], np.ndarray, np.ndarray, float]) -> tuple[list[int], pd.DataFrame | None]:
    sub_idx, ra_arr, dec_arr, radius_arcsec = args
    v = make_vizier(["TIC", "RAJ2000", "DEJ2000", "GAIA", "Tmag", "Vmag", "Gmag", "Kmag", "BPmag", "RPmag", "Disp", "+_r"])
    coords = SkyCoord(ra_arr * u.deg, dec_arr * u.deg)
    for attempt in range(2):
        try:
            res = v.query_region(coords, radius=radius_arcsec * u.arcsec, catalog="IV/39/tic82")
            if len(res) == 0:
                return sub_idx, None
            return sub_idx, res[0].to_pandas()
        except Exception:
            if attempt == 0:
                time.sleep(2.0)
    # Fallback: split chunk in half
    if len(sub_idx) > 8:
        mid = len(sub_idx) // 2
        _, df1 = _query_tic_chunk((sub_idx[:mid], ra_arr[:mid], dec_arr[:mid], radius_arcsec))
        _, df2 = _query_tic_chunk((sub_idx[mid:], ra_arr[mid:], dec_arr[mid:], radius_arcsec))
        parts = []
        if df1 is not None:
            parts.append(df1)
        if df2 is not None:
            df2 = df2.copy()
            df2["_q"] = df2["_q"] + mid
            parts.append(df2)
        return sub_idx, (pd.concat(parts, ignore_index=True) if parts else None)
    return sub_idx, None


def crossmatch_tic_v82(df: pd.DataFrame) -> pd.DataFrame:
    t0 = time.time()
    print(f"[5/7] Cross-matching {len(df)} stars against TIC v8.2 (VizieR IV/39/tic82, 4 workers x 35-star chunks)...", flush=True)
    ra_2000, dec_2000 = propagate_to_j2000(
        df["ra_deg"].to_numpy(),
        df["dec_deg"].to_numpy(),
        df["pmra"].to_numpy(),
        df["pmdec"].to_numpy(),
        df["coord_epoch"].to_numpy() - 2000.0,
    )

    def apply_chunk(sub_idx: list[int], tbl: pd.DataFrame | None) -> int:
        if tbl is None or len(tbl) == 0:
            return 0
        matched = 0
        for q_num, grp in tbl.groupby("_q"):
            row_i = sub_idx[int(q_num) - 1]
            # Exclude ONLY DUPLICATE (keep SPLIT because bright binaries like Atlas are Disp='SPLIT')
            if "Disp" in grp.columns:
                clean = grp[~grp["Disp"].astype(str).str.upper().isin(["DUPLICATE"])]
                if len(clean) > 0:
                    grp = clean
            existing_tic = df.at[row_i, "tic_id"]
            if existing_tic:
                exact_t = grp[grp["TIC"].map(safe_int_str) == existing_tic]
                if len(exact_t) > 0:
                    grp = exact_t
            g_id = df.at[row_i, "gaia_dr3_source_id"]
            if len(grp) > 1 and g_id and "GAIA" in grp.columns:
                exact_g = grp[grp["GAIA"].map(safe_int_str) == g_id]
                if len(exact_g) > 0:
                    grp = exact_g
            g_ref = df.at[row_i, "g_mag"] if np.isfinite(df.at[row_i, "g_mag"]) else df.at[row_i, "v_mag"]
            if len(grp) > 1 and np.isfinite(g_ref) and "Gmag" in grp.columns:
                grp = grp.assign(_dg=(grp["Gmag"] - g_ref).abs().fillna(99.0)).sort_values(["_dg", "_r"])
            else:
                grp = grp.sort_values("_r")
            best = grp.iloc[0]

            if not df.at[row_i, "tic_id"]:
                df.at[row_i, "tic_id"] = safe_int_str(best["TIC"])
            tmag = safe_float(best.get("Tmag"))
            if np.isfinite(tmag):
                df.at[row_i, "t_mag"] = tmag
            vmag = safe_float(best.get("Vmag"))
            if np.isfinite(vmag) and not np.isfinite(df.at[row_i, "v_mag"]):
                df.at[row_i, "v_mag"] = vmag
            gmag = safe_float(best.get("Gmag"))
            if np.isfinite(gmag) and not np.isfinite(df.at[row_i, "g_mag"]):
                df.at[row_i, "g_mag"] = gmag
            kmag = safe_float(best.get("Kmag"))
            if np.isfinite(kmag) and not np.isfinite(df.at[row_i, "k_mag"]):
                df.at[row_i, "k_mag"] = kmag
            bp, rp = safe_float(best.get("BPmag")), safe_float(best.get("RPmag"))
            if not np.isfinite(df.at[row_i, "bp_rp"]) and np.isfinite(bp) and np.isfinite(rp):
                df.at[row_i, "bp_rp"] = bp - rp
            matched += 1
        return matched

    chunk_size = 35
    tasks = []
    all_idx = list(df.index)
    for start in range(0, len(all_idx), chunk_size):
        sub_idx = all_idx[start : start + chunk_size]
        tasks.append((sub_idx, ra_2000[sub_idx], dec_2000[sub_idx], 4.0))

    matched_total = 0
    done_chunks = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for sub_idx, tbl in ex.map(_query_tic_chunk, tasks):
            matched_total += apply_chunk(sub_idx, tbl)
            done_chunks += 1
            if done_chunks % 10 == 0 or done_chunks == len(tasks):
                print(
                    f"      TIC pass1: {done_chunks}/{len(tasks)} chunks ({matched_total} matched, {time.time()-t0:.1f}s)",
                    flush=True,
                )

    still_miss = df.index[df["tic_id"] == ""].to_list()
    if still_miss:
        print(f"      TIC pass2 (8 arcsec) for {len(still_miss)} remaining stars...", flush=True)
        tasks2 = [
            (still_miss[s : s + 25], ra_2000[still_miss[s : s + 25]], dec_2000[still_miss[s : s + 25]], 8.0)
            for s in range(0, len(still_miss), 25)
        ]
        m2 = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            for sub_idx, tbl in ex.map(_query_tic_chunk, tasks2):
                m2 += apply_chunk(sub_idx, tbl)
        print(f"      TIC pass2 matched {m2}/{len(still_miss)}", flush=True)

    print(f"      Total with tic_id: {(df['tic_id'] != '').sum()}/{len(df)} ({time.time()-t0:.1f}s)", flush=True)
    return df


def crossmatch_k2_c4_epics(df: pd.DataFrame) -> pd.DataFrame:
    print("[6/7] Cross-matching against MAST K2 Campaign 4 timeseries targets...", flush=True)
    t0 = time.time()
    obs_k2 = Observations.query_criteria(
        obs_collection="K2",
        sequence_number=4,
        dataproduct_type="timeseries",
        s_ra=[50.5, 63.5],
        s_dec=[18.0, 30.0],
    )
    epics, ras, decs = [], [], []
    seen = set()
    for row in obs_k2:
        tname = str(row["target_name"]).strip().lower()
        if not tname.startswith("ktwo"):
            continue
        epic_num = re.sub(r"\D", "", tname)
        if not epic_num or epic_num in seen:
            continue
        ra_v, dec_v = safe_float(row["s_ra"]), safe_float(row["s_dec"])
        if np.isfinite(ra_v) and np.isfinite(dec_v):
            seen.add(epic_num)
            epics.append(epic_num)
            ras.append(ra_v)
            decs.append(dec_v)
    print(f"      Fetched {len(epics)} unique K2 C4 ktwo targets in {time.time()-t0:.1f}s", flush=True)
    if not epics:
        return df

    c_k2 = SkyCoord(np.array(ras) * u.deg, np.array(decs) * u.deg)
    ra_2000, dec_2000 = propagate_to_j2000(
        df["ra_deg"].to_numpy(),
        df["dec_deg"].to_numpy(),
        df["pmra"].to_numpy(),
        df["pmdec"].to_numpy(),
        df["coord_epoch"].to_numpy() - 2000.0,
    )
    c_df = SkyCoord(ra_2000 * u.deg, dec_2000 * u.deg)
    idx, sep2d, _ = match_coordinates_sky(c_df, c_k2)

    added_epics = 0
    for i in range(len(df)):
        if df.at[i, "is_white2017"]:
            continue
        if not df.at[i, "epic_id"] and sep2d[i].arcsec < 4.0:
            df.at[i, "epic_id"] = epics[idx[i]]
            added_epics += 1
    print(f"      Newly attached {added_epics} K2 C4 EPIC IDs; total with epic_id: {(df['epic_id'] != '').sum()}/{len(df)}", flush=True)
    return df


def deduplicate_and_finalize(df: pd.DataFrame) -> pd.DataFrame:
    print("[7/7] Deduplicating, computing tiers, and saving master catalogue...", flush=True)
    df["_rank"] = (
        df["is_white2017"].astype(int) * 100
        + df["is_showcase"].astype(int) * 50
        + df["in_hr24"].astype(int) * 20
        + df["in_rebull16"].astype(int) * 10
        + (df["tic_id"] != "").astype(int) * 5
    )
    df = df.sort_values("_rank", ascending=False).reset_index(drop=True)

    # Merge duplicate Gaia DR3 IDs preserving flags
    has_g = df["gaia_dr3_source_id"] != ""
    dup_indices = set()
    for gid, grp in df[has_g].groupby("gaia_dr3_source_id"):
        if len(grp) > 1:
            idxs = list(grp.index)
            keep = idxs[0]
            for drop_i in idxs[1:]:
                for col in ("in_hr24", "in_cg20", "in_lodieu19", "in_rebull16", "is_white2017", "is_pope2019", "is_showcase"):
                    df.at[keep, col] = bool(df.at[keep, col]) or bool(df.at[drop_i, col])
                for col in ("tic_id", "epic_id", "common_name", "main_id", "hd_id", "hip_id", "sp_type", "otype"):
                    if not df.at[keep, col] and df.at[drop_i, col]:
                        df.at[keep, col] = df.at[drop_i, col]
                for col in ("prot_rebull_d", "per2_rebull_d", "amp_rebull", "vk0_rebull", "v_mag", "g_mag", "t_mag", "k_mag", "bp_rp"):
                    if not np.isfinite(df.at[keep, col]) and np.isfinite(df.at[drop_i, col]):
                        df.at[keep, col] = df.at[drop_i, col]
                dup_indices.add(drop_i)
    if dup_indices:
        print(f"      Merged {len(dup_indices)} duplicate Gaia DR3 rows", flush=True)
        df = df.drop(index=list(dup_indices)).reset_index(drop=True)

    # Deduplicate any remaining close sky pairs (< 1.5 arcsec)
    ra_2000, dec_2000 = propagate_to_j2000(
        df["ra_deg"].to_numpy(),
        df["dec_deg"].to_numpy(),
        df["pmra"].to_numpy(),
        df["pmdec"].to_numpy(),
        df["coord_epoch"].to_numpy() - 2000.0,
    )
    c = SkyCoord(ra_2000 * u.deg, dec_2000 * u.deg)
    idx1, idx2, _, _ = c.search_around_sky(c, 1.5 * u.arcsec)
    drop_indices = set()
    for a, b in zip(idx1, idx2):
        if a < b and a not in drop_indices and b not in drop_indices:
            for col in ("in_hr24", "in_cg20", "in_lodieu19", "in_rebull16", "is_white2017", "is_pope2019", "is_showcase"):
                df.at[a, col] = bool(df.at[a, col]) or bool(df.at[b, col])
            for col in ("gaia_dr3_source_id", "tic_id", "epic_id", "common_name", "main_id", "hd_id", "hip_id", "sp_type", "otype"):
                if not df.at[a, col] and df.at[b, col]:
                    df.at[a, col] = df.at[b, col]
            for col in ("prot_rebull_d", "per2_rebull_d", "amp_rebull", "vk0_rebull", "v_mag", "g_mag", "t_mag", "k_mag", "bp_rp"):
                if not np.isfinite(df.at[a, col]) and np.isfinite(df.at[b, col]):
                    df.at[a, col] = df.at[b, col]
            drop_indices.add(b)
    if drop_indices:
        print(f"      Merged {len(drop_indices)} close sky duplicate pairs (<1.5 arcsec)", flush=True)
        df = df.drop(index=list(drop_indices)).reset_index(drop=True)

    df["sep_alcyone_deg"] = sep_from_alcyone(df["ra_deg"].to_numpy(), df["dec_deg"].to_numpy())
    df = df[(df["sep_alcyone_deg"] <= 6.0) | df["is_showcase"]].reset_index(drop=True)

    best_mag = np.where(np.isfinite(df["g_mag"]), df["g_mag"], df["v_mag"])
    best_mag = np.where(np.isfinite(best_mag), best_mag, df["t_mag"])
    df["_sort_mag"] = np.where(np.isfinite(best_mag), best_mag, 99.0)

    is_tier1 = (
        df["is_white2017"]
        | df["is_pope2019"]
        | df["is_showcase"]
        | (df["v_mag"] < 8.5)
        | (df["g_mag"] < 8.5)
    )
    df["tier"] = np.where(is_tier1, 1, 2)

    df = df.sort_values(
        by=["tier", "is_white2017", "is_showcase", "_sort_mag"],
        ascending=[True, False, False, True],
    ).reset_index(drop=True)

    out_cols = [
        "gaia_dr3_source_id",
        "tic_id",
        "epic_id",
        "common_name",
        "main_id",
        "hd_id",
        "hip_id",
        "sp_type",
        "otype",
        "ra_deg",
        "dec_deg",
        "pmra",
        "pmdec",
        "parallax_mas",
        "g_mag",
        "bp_rp",
        "v_mag",
        "t_mag",
        "k_mag",
        "vk0_rebull",
        "prot_rebull_d",
        "per2_rebull_d",
        "amp_rebull",
        "mm_rebull",
        "is_white2017",
        "is_pope2019",
        "is_showcase",
        "showcase_category",
        "member_prob",
        "in_hr24",
        "in_cg20",
        "in_lodieu19",
        "in_rebull16",
        "sep_alcyone_deg",
        "tier",
    ]
    df = df[out_cols]

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved master catalogue -> {OUT_CSV}", flush=True)
    print(f"Total bona fide Pleiades members: {len(df)}", flush=True)
    print(f"  Tier 1 (bright/showcase): {(df['tier'] == 1).sum()}", flush=True)
    print(f"  Tier 2 (remaining):       {(df['tier'] == 2).sum()}", flush=True)
    print(f"  in_hr24:                  {df['in_hr24'].sum()}", flush=True)
    print(f"  in_cg20:                  {df['in_cg20'].sum()}", flush=True)
    print(f"  in_lodieu19:              {df['in_lodieu19'].sum()}", flush=True)
    print(f"  in_rebull16:              {df['in_rebull16'].sum()}", flush=True)
    print(f"  With Gaia DR3 ID:         {(df['gaia_dr3_source_id'] != '').sum()}", flush=True)
    print(f"  With TIC ID:              {(df['tic_id'] != '').sum()}", flush=True)
    print(f"  With Tmag:                {df['t_mag'].notna().sum()}", flush=True)
    print(f"  With K2 EPIC ID:          {(df['epic_id'] != '').sum()}", flush=True)
    print(f"  With Rebull P_rot:        {df['prot_rebull_d'].notna().sum()}", flush=True)
    print(f"  With SIMBAD main_id:      {(df['main_id'] != '').sum()}", flush=True)

    print("\n=== Verification of All Showcase Stars ===", flush=True)
    show = df[df["is_showcase"]]
    for _, r in show.iterrows():
        print(
            f"  {r['common_name']:11s} | {r['main_id']:12s} | {r['hd_id']:9s} | "
            f"EPIC={r['epic_id']:9s} | TIC={r['tic_id']:9s} | "
            f"V={r['v_mag']:5.2f} G={r['g_mag']:5.2f} T={r['t_mag']:5.2f} | "
            f"sp={r['sp_type']:10s} | W17={r['is_white2017']} P19={r['is_pope2019']}",
            flush=True,
        )
    return df


def main() -> None:
    t_start = time.time()
    cats = fetch_vizier_members()
    df = build_base_membership(cats)
    df = enrich_with_simbad_and_showcase(df)
    df = backfill_gaia_dr3_esa(df)
    df = crossmatch_tic_v82(df)
    df = crossmatch_k2_c4_epics(df)
    deduplicate_and_finalize(df)
    print(f"\nCompleted in {time.time() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
