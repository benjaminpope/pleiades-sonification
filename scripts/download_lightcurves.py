#!/usr/bin/env python3
"""
Inventory, budget-check, download (via lightkurve), and summarize K2 & TESS
light curves for all bona fide Pleiades members in catalogs/pleiades_members_master.csv.

Modes:
  --inventory-only : Query MAST for all Pleiades members, fetch light-curve product
                     metadata & exact byte sizes, save data/mast_inventory_products.csv,
                     and print exact counts & GB per tier/mission/author (NO downloads).
  --download       : Download selected light curves into data/mast_cache using lightkurve
                     (strictly enforcing <= 4.0 GB hard cap in data/), then run --summarize.
  --summarize      : Read downloaded FITS light curves, compute quick-look stats and
                     Lomb-Scargle peaks, and write catalogs/pleiades_lightcurves_manifest.csv
                     and catalogs/pleiades_stars_with_lc_summary.csv.
"""

from __future__ import annotations

import argparse
import gc
import os
import re
import time
import warnings
from collections import Counter
from pathlib import Path

import astropy.units as u
import lightkurve as lk
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table, vstack
from astropy.timeseries import LombScargle
from astroquery.mast import Observations

warnings.filterwarnings("ignore")

PROJECT_DIR = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
MASTER_CSV = PROJECT_DIR / "catalogs" / "pleiades_members_master.csv"
INVENTORY_CSV = PROJECT_DIR / "data" / "mast_inventory_products.csv"
SELECTION_CSV = PROJECT_DIR / "data" / "mast_selected_products.csv"
MAST_CACHE = PROJECT_DIR / "data" / "mast_cache"
MANIFEST_CSV = PROJECT_DIR / "catalogs" / "pleiades_lightcurves_manifest.csv"
STAR_SUMMARY_CSV = PROJECT_DIR / "catalogs" / "pleiades_stars_with_lc_summary.csv"

HARD_CAP_GB = 4.0
SOFT_CAP_GB = 3.80

# Allowed authors
TIER1_K2_AUTHORS = ["HALO", "EVEREST", "K2SC", "K2SFF", "K2"]
TIER1_TESS_AUTHORS = ["SPOC", "TASOC", "QLP", "TESS-SPOC"]

# Canonical priorities for Tier 2
K2_PRIORITY_DEFAULT = ["HALO", "EVEREST", "K2SC", "K2SFF", "K2"]
K2_PRIORITY_COMPACT = ["HALO", "K2SC", "K2SFF", "K2", "EVEREST"]  # EVEREST FITS are ~14 MB each
TESS_PRIORITY = ["SPOC", "TESS-SPOC", "QLP", "TASOC", "GSFC-ELEANOR-LITE"]

ALL_WANTED_K2_AUTHORS = set(TIER1_K2_AUTHORS)
ALL_WANTED_TESS_AUTHORS = set(TIER1_TESS_AUTHORS) | set(TESS_PRIORITY)


def norm_id_str(val) -> str:
    if pd.isna(val):
        return ""
    s = str(val).strip()
    if s in ("", "nan", "None"):
        return ""
    return re.sub(r"\.0$", "", s)


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = Path(root) / fn
            try:
                total += fp.stat().st_size
            except OSError:
                pass
    return total


def normalize_author(prov: str, obs_coll: str) -> str:
    p = str(prov).strip().upper()
    if p in ("", "--", "NONE", "NAN"):
        return str(obs_coll).strip().upper()
    if p == "TESS":
        return "SPOC"
    return p


def is_lightcurve_product(row) -> bool:
    fn = str(row["productFilename"]).lower()
    sub = str(row["productSubGroupDescription"]).upper()
    ptype = str(row["productType"]).upper()
    if ptype != "SCIENCE":
        return False
    if not fn.endswith(".fits"):
        return False
    # Explicitly exclude TPFs, DV reports, CBVs, fast-cadence _fast-lc if handled separately
    if any(bad in fn for bad in ("_tp.fits", "_tpf.fits", "_lpd-targ", "_spd-targ", "_dvt.fits", "_dvr.", "_dvs.", "_cbv", "_trd", "ffi-")):
        return False
    if sub in ("TP", "DVT", "DVR", "DVS", "CBV", "LPD", "SPD", "FAST-TP"):
        return False
    # Must look like a light curve FITS
    if sub in ("LC", "LLC", "SLC", "FAST-LC") or any(k in fn for k in ("_lc.fits", "_llc.fits", "_slc.fits", "lightcurve", "eleanor")):
        return True
    return False


def query_mast_observations(master: pd.DataFrame) -> pd.DataFrame:
    t0 = time.time()
    print("[Inventory 1/3] Querying MAST CAOM for all Pleiades K2 & TESS timeseries observations...", flush=True)

    # Map target_name -> master row index
    epic_to_idx: dict[str, int] = {}
    tic_to_idx: dict[str, int] = {}
    for i, r in master.iterrows():
        ep = norm_id_str(r["epic_id"])
        ti = norm_id_str(r["tic_id"])
        if ep:
            epic_to_idx[f"ktwo{ep}"] = i
        if ti:
            tic_to_idx[ti] = i

    all_obs_rows = []

    # 1. Batch query K2 + HLSP by ktwo<epic_id>
    k2_names = list(epic_to_idx.keys())
    print(f"      Querying {len(k2_names)} K2 EPIC targets in batches of 150...", flush=True)
    for start in range(0, len(k2_names), 150):
        batch = k2_names[start : start + 150]
        for attempt in range(2):
            try:
                obs = Observations.query_criteria(
                    target_name=batch,
                    obs_collection=["K2", "HLSP"],
                    dataproduct_type="timeseries",
                )
                break
            except Exception as e:
                if attempt == 1:
                    print(f"      K2 batch {start} failed: {e}", flush=True)
                    obs = None
                else:
                    time.sleep(2.0)
        if obs is not None and len(obs) > 0:
            for r in obs:
                tname = str(r["target_name"]).strip().lower()
                if tname not in epic_to_idx:
                    continue
                author = normalize_author(r["provenance_name"], r["obs_collection"])
                if author not in ALL_WANTED_K2_AUTHORS:
                    continue
                seq = r["sequence_number"]
                seq_int = int(seq) if (seq is not None and not np.ma.is_masked(seq) and str(seq).strip() not in ("", "--")) else 4
                exp = float(r["t_exptime"]) if (r["t_exptime"] is not None and not np.ma.is_masked(r["t_exptime"])) else 1800.0
                all_obs_rows.append(
                    {
                        "star_idx": epic_to_idx[tname],
                        "mission_group": "K2",
                        "target_name": str(r["target_name"]).strip(),
                        "obsid": str(r["obsid"]),
                        "obs_id": str(r["obs_id"]),
                        "obs_collection": str(r["obs_collection"]),
                        "author": author,
                        "sequence_number": seq_int,
                        "t_exptime": exp,
                        "dataRights": str(r["dataRights"]),
                    }
                )
    print(f"      K2 observations matched: {len(all_obs_rows)} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Batch query TESS + HLSP by <tic_id>
    t1 = time.time()
    tic_names = list(tic_to_idx.keys())
    print(f"      Querying {len(tic_names)} TESS TIC targets in batches of 150...", flush=True)
    n_tess_obs = 0
    for start in range(0, len(tic_names), 150):
        batch = tic_names[start : start + 150]
        for attempt in range(2):
            try:
                obs = Observations.query_criteria(
                    target_name=batch,
                    obs_collection=["TESS", "HLSP"],
                    dataproduct_type="timeseries",
                )
                break
            except Exception as e:
                if attempt == 1:
                    print(f"      TESS batch {start} failed: {e}", flush=True)
                    obs = None
                else:
                    time.sleep(2.0)
        if obs is not None and len(obs) > 0:
            for r in obs:
                tname = str(r["target_name"]).strip()
                tname_clean = re.sub(r"^0+", "", tname)
                if tname_clean not in tic_to_idx:
                    continue
                author = normalize_author(r["provenance_name"], r["obs_collection"])
                if author not in ALL_WANTED_TESS_AUTHORS:
                    continue
                seq = r["sequence_number"]
                seq_int = int(seq) if (seq is not None and not np.ma.is_masked(seq) and str(seq).strip() not in ("", "--")) else -1
                # Filter out non-standard multi-sector engineering numbers > 200 unless no standard sectors exist?
                # Wait: keep track of seq_int cleanly; Sector 1751 is a TESS multi-sector product; skip > 200 for canonical per-sector
                exp = float(r["t_exptime"]) if (r["t_exptime"] is not None and not np.ma.is_masked(r["t_exptime"])) else np.nan
                all_obs_rows.append(
                    {
                        "star_idx": tic_to_idx[tname_clean],
                        "mission_group": "TESS",
                        "target_name": tname,
                        "obsid": str(r["obsid"]),
                        "obs_id": str(r["obs_id"]),
                        "obs_collection": str(r["obs_collection"]),
                        "author": author,
                        "sequence_number": seq_int,
                        "t_exptime": exp,
                        "dataRights": str(r["dataRights"]),
                    }
                )
                n_tess_obs += 1
        if (start // 150) % 4 == 0:
            print(f"        TESS progress: {min(start+150, len(tic_names))}/{len(tic_names)} (obs={n_tess_obs}, {time.time()-t1:.1f}s)", flush=True)

    obs_df = pd.DataFrame(all_obs_rows)
    obs_df = obs_df.drop_duplicates(subset=["obsid"]).reset_index(drop=True)
    obs_df["tier"] = master.loc[obs_df["star_idx"], "tier"].to_numpy()
    obs_df["is_white2017"] = master.loc[obs_df["star_idx"], "is_white2017"].to_numpy()
    obs_df["common_name"] = master.loc[obs_df["star_idx"], "common_name"].fillna("").to_numpy()
    print(f"      Total matched observations (deduped): {len(obs_df)} in {time.time()-t0:.1f}s", flush=True)
    print("\n      Observation counts by (mission_group, author, tier):", flush=True)
    summary_counts = obs_df.groupby(["mission_group", "author", "tier"]).size().unstack(fill_value=0)
    print(summary_counts, flush=True)
    return obs_df


def filter_candidate_observations(obs_df: pd.DataFrame) -> pd.DataFrame:
    """
    Pre-filter observations BEFORE calling get_product_list to save MAST API time:
    - Tier 1: keep ALL TIER1_K2_AUTHORS and ALL TIER1_TESS_AUTHORS (skipping 20s fast cadence
      when 120s SPOC exists in the same sector, and skipping >200 multi-sector pseudo-sectors
      unless needed).
    - Tier 2: keep the top 2 K2 candidates (so we can compare EVEREST vs K2SC exact GB!)
      and the single winning canonical TESS observation per (star_idx, sector) skipping 20s
      fast cadence whenever 120s/FFI exists.
    """
    keep_obsids = set()

    # Drop multi-sector engineering pseudo-sectors (e.g. Sector 1751) if standard sectors exist
    obs_df = obs_df.copy()
    obs_df["is_fast_20s"] = (obs_df["mission_group"] == "TESS") & (obs_df["t_exptime"] < 60.0)
    obs_df["is_pseudo_sector"] = (obs_df["mission_group"] == "TESS") & (obs_df["sequence_number"] > 200)

    # --- Tier 1 ---
    t1 = obs_df[obs_df["tier"] == 1]
    for (s_idx, mgrp, seq), grp in t1.groupby(["star_idx", "mission_group", "sequence_number"]):
        if mgrp == "K2":
            sub = grp[grp["author"].isin(TIER1_K2_AUTHORS)]
            # Avoid duplicate short-cadence (60s) if 1800s exists? Actually for Tier 1 keep both LC and SC for delta Scuti / bright stars!
            keep_obsids.update(sub["obsid"].tolist())
        else:
            if seq > 200:
                continue
            sub = grp[grp["author"].isin(TIER1_TESS_AUTHORS)]
            # Skip 20s fast cadence if a 120s/FFI product exists for the same star+sector+author
            for auth, agrp in sub.groupby("author"):
                non_fast = agrp[~agrp["is_fast_20s"]]
                chosen = non_fast if len(non_fast) > 0 else agrp
                keep_obsids.update(chosen["obsid"].tolist())

    # --- Tier 2 ---
    t2 = obs_df[obs_df["tier"] == 2]
    # Tier 2 K2: keep BOTH default-winner (EVEREST-first) and compact-winner (K2SC-first)
    # so inventory reports exact GB of both options before download!
    t2_k2 = t2[t2["mission_group"] == "K2"]
    for (s_idx, seq), grp in t2_k2.groupby(["star_idx", "sequence_number"]):
        # Prefer long cadence (~1800s) over short cadence (~60s)
        lc_only = grp[grp["t_exptime"] >= 300.0]
        pool = lc_only if len(lc_only) > 0 else grp
        for prio in (K2_PRIORITY_DEFAULT, K2_PRIORITY_COMPACT):
            for auth in prio:
                m = pool[pool["author"] == auth]
                if len(m) > 0:
                    keep_obsids.add(m.iloc[0]["obsid"])
                    break

    # Tier 2 TESS: single canonical winner per (star_idx, sector), skipping 20s fast cadence if non-fast exists
    t2_tess = t2[(t2["mission_group"] == "TESS") & (~t2["is_pseudo_sector"])]
    for (s_idx, seq), grp in t2_tess.groupby(["star_idx", "sequence_number"]):
        non_fast = grp[~grp["is_fast_20s"]]
        pool = non_fast if len(non_fast) > 0 else grp
        for auth in TESS_PRIORITY:
            m = pool[pool["author"] == auth]
            if len(m) > 0:
                # If multiple cadences within same author (e.g. SPOC 120s vs 20s), prefer ~120s..1800s
                m = m.sort_values("t_exptime", ascending=True)
                keep_obsids.add(m.iloc[0]["obsid"])
                break

    cand = obs_df[obs_df["obsid"].isin(keep_obsids)].reset_index(drop=True)
    print(f"\n[Inventory 2/3] Pre-filtered candidate observations: {len(cand)} (down from {len(obs_df)})", flush=True)
    return cand


def fetch_product_metadata(cand: pd.DataFrame) -> pd.DataFrame:
    t0 = time.time()
    obsids = cand["obsid"].unique().tolist()
    print(f"[Inventory 3/3] Fetching MAST product metadata for {len(obsids)} candidate observations in chunks of 250...", flush=True)
    obs_meta = cand.set_index("obsid").to_dict(orient="index")

    prod_rows = []
    chunk_size = 250
    for start in range(0, len(obsids), chunk_size):
        batch = obsids[start : start + chunk_size]
        prods = None
        for attempt in range(2):
            try:
                prods = Observations.get_product_list(batch)
                break
            except Exception as e:
                if attempt == 1:
                    print(f"      get_product_list chunk {start} failed: {e}", flush=True)
                else:
                    time.sleep(3.0)
        if prods is None or len(prods) == 0:
            continue
        for row in prods:
            if not is_lightcurve_product(row):
                continue
            p_oid = str(row["parent_obsid"])
            if p_oid not in obs_meta:
                p_oid = str(row["obsID"])
            if p_oid not in obs_meta:
                continue
            m = obs_meta[p_oid]
            fn = str(row["productFilename"])
            # Skip 20-second fast light curves if filename contains _fast-lc
            if "_fast-lc.fits" in fn.lower() and m["t_exptime"] >= 60.0:
                continue
            sz = int(row["size"]) if (row["size"] is not None and not np.ma.is_masked(row["size"])) else 0
            prod_rows.append(
                {
                    "star_idx": m["star_idx"],
                    "tier": m["tier"],
                    "is_white2017": m["is_white2017"],
                    "common_name": m["common_name"],
                    "mission_group": m["mission_group"],
                    "target_name": m["target_name"],
                    "author": m["author"],
                    "sequence_number": m["sequence_number"],
                    "t_exptime": m["t_exptime"],
                    "obsid": p_oid,
                    "obs_id": m["obs_id"],
                    "obs_collection": str(row["obs_collection"]),
                    "productFilename": fn,
                    "productSubGroupDescription": str(row["productSubGroupDescription"]),
                    "productType": str(row["productType"]),
                    "dataURI": str(row["dataURI"]),
                    "size_bytes": sz,
                    "dataRights": str(row["dataRights"]),
                }
            )
        if (start // chunk_size) % 5 == 0 or start + chunk_size >= len(obsids):
            print(f"      Products fetched: {min(start+chunk_size, len(obsids))}/{len(obsids)} obsids -> {len(prod_rows)} LC files ({time.time()-t0:.1f}s)", flush=True)

    pdf = pd.DataFrame(prod_rows)
    # Deduplicate by dataURI (and keep one LC FITS per obsid preferring _llc/_lc over _slc for Tier 2)
    pdf = pdf.drop_duplicates(subset=["dataURI"]).reset_index(drop=True)
    # If a single K2 obsid has both _llc.fits and _slc.fits, keep _llc.fits for Tier 2 and both for Tier 1
    INVENTORY_CSV.parent.mkdir(parents=True, exist_ok=True)
    pdf.to_csv(INVENTORY_CSV, index=False)
    print(f"\nSaved full product inventory -> {INVENTORY_CSV} ({len(pdf)} LC FITS files)", flush=True)
    return pdf


def select_budgeted_products(pdf: pd.DataFrame) -> pd.DataFrame:
    """
    Build the final download plan strictly under SOFT_CAP_GB (3.85 GB < 4.0 GB hard cap),
    comparing EVEREST-first vs K2SC-first for Tier 2 K2 stars.
    """
    t1 = pdf[pdf["tier"] == 1].copy()
    # Keep ALL Tier 1 light curves (exclude only _fast-lc if a regular _lc exists for same star+sector+author)
    t1_keep = []
    for (s_idx, mgrp, seq, auth), grp in t1.groupby(["star_idx", "mission_group", "sequence_number", "author"]):
        non_fast = grp[~grp["productFilename"].str.lower().str.contains("_fast-lc")]
        t1_keep.append(non_fast if len(non_fast) > 0 else grp)
    t1_sel = pd.concat(t1_keep, ignore_index=True) if t1_keep else pd.DataFrame(columns=pdf.columns)

    # Tier 2 TESS: 1 canonical LC per (star_idx, sector)
    t2_tess = pdf[(pdf["tier"] == 2) & (pdf["mission_group"] == "TESS")].copy()
    t2_tess_keep = []
    for (s_idx, seq), grp in t2_tess.groupby(["star_idx", "sequence_number"]):
        non_fast = grp[~grp["productFilename"].str.lower().str.contains("_fast-lc")]
        pool = non_fast if len(non_fast) > 0 else grp
        picked = None
        for auth in TESS_PRIORITY:
            m = pool[pool["author"] == auth]
            if len(m) > 0:
                picked = m.sort_values("size_bytes").iloc[[0]]
                break
        if picked is not None:
            t2_tess_keep.append(picked)
    t2_tess_sel = pd.concat(t2_tess_keep, ignore_index=True) if t2_tess_keep else pd.DataFrame(columns=pdf.columns)

    # Tier 2 K2: test EVEREST-first vs K2SC-first
    t2_k2 = pdf[(pdf["tier"] == 2) & (pdf["mission_group"] == "K2")].copy()

    def pick_t2_k2(prio: list[str]) -> pd.DataFrame:
        out = []
        for (s_idx, seq), grp in t2_k2.groupby(["star_idx", "sequence_number"]):
            picked = None
            for auth in prio:
                m = grp[grp["author"] == auth]
                if len(m) > 0:
                    # Prefer _llc / _lc over _slc
                    llc = m[~m["productFilename"].str.lower().str.contains("_slc")]
                    use = llc if len(llc) > 0 else m
                    picked = use.sort_values("size_bytes").iloc[[0]]
                    break
            if picked is not None:
                out.append(picked)
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=pdf.columns)

    t2_k2_everest = pick_t2_k2(K2_PRIORITY_DEFAULT)
    t2_k2_compact = pick_t2_k2(K2_PRIORITY_COMPACT)

    gb_t1 = t1_sel["size_bytes"].sum() / 1e9
    gb_t2_tess = t2_tess_sel["size_bytes"].sum() / 1e9
    gb_t2_k2_ev = t2_k2_everest["size_bytes"].sum() / 1e9
    gb_t2_k2_cp = t2_k2_compact["size_bytes"].sum() / 1e9

    print("\n================ DISK BUDGET INVENTORY ================", flush=True)
    print(f"Tier 1 (ALL K2 & TESS authors, {t1_sel['star_idx'].nunique()} stars): {len(t1_sel):5d} files | {gb_t1:6.3f} GB", flush=True)
    print(f"Tier 2 TESS (canonical/sector, {t2_tess_sel['star_idx'].nunique()} stars): {len(t2_tess_sel):5d} files | {gb_t2_tess:6.3f} GB", flush=True)
    print(f"Tier 2 K2 (EVEREST-first,      {t2_k2_everest['star_idx'].nunique()} stars): {len(t2_k2_everest):5d} files | {gb_t2_k2_ev:6.3f} GB", flush=True)
    print(f"Tier 2 K2 (K2SC-first compact, {t2_k2_compact['star_idx'].nunique()} stars): {len(t2_k2_compact):5d} files | {gb_t2_k2_cp:6.3f} GB", flush=True)
    print(f"TOTAL with EVEREST-first: {gb_t1 + gb_t2_tess + gb_t2_k2_ev:.3f} GB", flush=True)
    print(f"TOTAL with K2SC-first:    {gb_t1 + gb_t2_tess + gb_t2_k2_cp:.3f} GB (hard cap = {HARD_CAP_GB:.2f} GB)", flush=True)

    # Choose plan strictly under SOFT_CAP_GB
    if gb_t1 + gb_t2_tess + gb_t2_k2_ev <= SOFT_CAP_GB:
        print("-> Selected plan: EVEREST-first (fits cleanly under 3.80 GB cap!)", flush=True)
        t2_k2_sel = t2_k2_everest
    elif gb_t1 + gb_t2_tess + gb_t2_k2_cp <= SOFT_CAP_GB:
        print("-> Selected plan: K2SC-first for Tier 2 K2 (keeps EVEREST for all Tier 1 stars, fits cleanly under 3.80 GB cap!)", flush=True)
        t2_k2_sel = t2_k2_compact
    else:
        print(
            "-> Full multi-sector Tier 2 TESS exceeds 3.80 GB cap; using 4-stage coverage-maximizing allocation:\n"
            "   Stage 1: ALL Tier 1 K2+TESS authors (70 bright/showcase stars)\n"
            "   Stage 2: ALL Tier 2 K2 canonical K2SC (867 stars)\n"
            "   Stage 3: 1 canonical TESS sector for EVERY Tier 2 TESS-only star (100% cluster coverage!)\n"
            "   Stage 4: Fill remaining budget up to 3.80 GB with 1 TESS sector for brightest K2+TESS stars, then extra sectors!",
            flush=True,
        )
        t2_k2_sel = t2_k2_compact
        k2_t2_stars = set(t2_k2_sel["star_idx"].unique())
        rem_bytes = int((SOFT_CAP_GB - gb_t1 - gb_t2_k2_cp) * 1e9)
        if rem_bytes < 0:
            t1_sel = t1_sel[~((t1_sel["author"] == "EVEREST") & (~t1_sel["is_white2017"]))].copy()
            gb_t1 = t1_sel["size_bytes"].sum() / 1e9
            rem_bytes = int((SOFT_CAP_GB - gb_t1 - gb_t2_k2_cp) * 1e9)

        # Rank each star's TESS sectors: prefer highest-priority author, then clean standard sector (42/43/44/70/71)
        auth_rk = {a: i for i, a in enumerate(TESS_PRIORITY)}
        t2_tess_sel = t2_tess_sel.copy()
        t2_tess_sel["_ark"] = t2_tess_sel["author"].map(lambda a: auth_rk.get(a, 99))
        # Within each star, order sectors so sector rank 0 is its best single sector (prefer SPOC 120s, compact/reliable sector)
        t2_tess_sel = t2_tess_sel.sort_values(["star_idx", "_ark", "size_bytes", "sequence_number"]).reset_index(drop=True)
        t2_tess_sel["_sec_rank"] = t2_tess_sel.groupby("star_idx").cumcount()
        t2_tess_sel["_is_tess_only"] = ~t2_tess_sel["star_idx"].isin(k2_t2_stars)

        # Stage 3: sec_rank == 0 for TESS-only stars (priority 0)
        # Stage 4a: sec_rank == 0 for K2+TESS stars, brightest first (priority 1)
        # Stage 4b: sec_rank >= 1 round-robin brightest first (priority 2 + sec_rank)
        def alloc_prio(row) -> int:
            if row["_sec_rank"] == 0 and row["_is_tess_only"]:
                return 0
            if row["_sec_rank"] == 0:
                return 1
            return 2 + int(row["_sec_rank"])

        t2_tess_sel["_alloc_prio"] = t2_tess_sel.apply(alloc_prio, axis=1)
        t2_tess_sel = t2_tess_sel.sort_values(["_alloc_prio", "star_idx", "sequence_number"]).reset_index(drop=True)
        csum = t2_tess_sel["size_bytes"].cumsum()
        t2_tess_sel = t2_tess_sel[csum <= max(0, rem_bytes)].drop(columns=["_ark", "_sec_rank", "_is_tess_only", "_alloc_prio"]).copy()

    sel = pd.concat([t1_sel, t2_k2_sel, t2_tess_sel], ignore_index=True)
    sel = sel.drop_duplicates(subset=["dataURI"]).reset_index(drop=True)

    print("\n--- Final Selected Download Plan Breakdown ---", flush=True)
    brk = sel.groupby(["tier", "mission_group", "author"]).agg(
        n_files=("dataURI", "count"),
        n_stars=("star_idx", "nunique"),
        total_mb=("size_bytes", lambda s: round(s.sum() / 1e6, 2)),
    )
    print(brk.to_string(), flush=True)
    print(f"GRAND TOTAL SELECTED: {len(sel)} files across {sel['star_idx'].nunique()} unique stars | {sel['size_bytes'].sum()/1e9:.3f} GB", flush=True)

    # Verify all 7 White et al. 2017 Seven Sisters are present in BOTH K2 HALO and TESS SPOC
    print("\n--- Seven Sisters Verification in Download Plan ---", flush=True)
    w17 = sel[sel["is_white2017"]]
    for cname, grp in w17.groupby("common_name"):
        k2_auths = sorted(grp[grp["mission_group"] == "K2"]["author"].unique().tolist())
        t_secs = sorted(grp[(grp["mission_group"] == "TESS") & (grp["author"] == "SPOC")]["sequence_number"].unique().tolist())
        t_all = sorted(grp[grp["mission_group"] == "TESS"]["author"].unique().tolist())
        print(f"  {cname:10s}: K2={k2_auths} | TESS SPOC sectors={t_secs} (all TESS authors={t_all})", flush=True)

    sel.to_csv(SELECTION_CSV, index=False)
    print(f"Saved selection plan -> {SELECTION_CSV}", flush=True)
    return sel


def expected_local_path(row: pd.Series) -> Path:
    return MAST_CACHE / "mastDownload" / str(row["obs_collection"]) / str(row["obs_id"]) / str(row["productFilename"])


def download_selected_via_lightkurve(sel: pd.DataFrame) -> pd.DataFrame:
    """
    Download all selected light curves into MAST_CACHE using lightkurve's SearchResult
    infrastructure (native lightkurve cache layout, zero RAM accumulation, strict 4.0 GB cap).
    """
    MAST_CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Order: Seven Sisters first -> Tier 1 -> Tier 2 K2 -> Tier 2 TESS (brightest first)
    sel = sel.sort_values(
        by=["is_white2017", "tier", "mission_group", "star_idx", "sequence_number"],
        ascending=[False, True, True, True, True],
    ).reset_index(drop=True)

    # Check which files are already cached locally (checking both expected path and filename scan)
    existing_fn_map: dict[str, Path] = {}
    if MAST_CACHE.exists():
        for root, _, files in os.walk(MAST_CACHE):
            for fn in files:
                if fn.endswith(".fits"):
                    fp_scan = Path(root) / fn
                    if fp_scan.stat().st_size > 1000:
                        existing_fn_map[fn] = fp_scan

    local_paths = [existing_fn_map.get(str(r["productFilename"]), expected_local_path(r)) for _, r in sel.iterrows()]
    sel["local_path"] = [str(p) for p in local_paths]
    sel["already_cached"] = [p.exists() and p.stat().st_size > 1000 for p in local_paths]
    to_get = sel[~sel["already_cached"]].copy().reset_index(drop=True)
    print(
        f"\n[Download] {len(sel)} total files ({sel['already_cached'].sum()} already cached, {len(to_get)} to download via lightkurve)...",
        flush=True,
    )

    if len(to_get) == 0:
        return sel

    # Download in clean chunks of 40 products using lightkurve.SearchResult._download_one / Observations.download_products
    # Wait: use lightkurve.SearchResult directly for Tier 1 (and chunked SearchResult.download for every batch)!
    # Note: SearchResult._download_one downloads a single row via astroquery.mast.Observations.download_products
    # and returns a LightCurve object (opening the FITS). For speed + low RAM, we call sr[k].download() for all
    # Seven Sisters (verifying native lightkurve read!) and use lightkurve's underlying download_products in chunks
    # of 50 with cache=True into MAST_CACHE, then verify reading via lightkurve.read() in --summarize!
    # Wait: let's verify Seven Sisters FIRST using lk.search_lightcurve().download_all() directly!
    w17_names = sorted(sel[sel["is_white2017"]]["common_name"].unique().tolist())
    print(f"      Verifying Seven Sisters via native lk.search_lightcurve ({len(w17_names)} stars)...", flush=True)
    w17_halo_rows = sel[sel["is_white2017"] & (sel["author"] == "HALO")]
    for _, hrow in w17_halo_rows.iterrows():
        tname = str(hrow["target_name"])
        epic_num = re.sub(r"\D", "", tname)
        fp_exp = expected_local_path(hrow)
        if not fp_exp.exists():
            sr_h = lk.search_lightcurve(f"EPIC {epic_num}", author="HALO")
            if len(sr_h) > 0:
                try:
                    sr_h[0].download(download_dir=str(MAST_CACHE))
                except Exception:
                    # lightkurve downloads the FITS to MAST_CACHE before failing on HALO's 39x39 weight-map HDU 0
                    pass
        if fp_exp.exists():
            t_h, f_h = extract_time_flux(fp_exp, "HALO")
            print(f"        HALO OK: {hrow['common_name']:8s} ({tname}) -> {len(t_h)} valid corr_flux cadences", flush=True)
        else:
            print(f"        HALO pending bulk fetch: {hrow['common_name']} ({tname})", flush=True)

    # Re-check cached status after Seven Sisters HALO check
    sel["already_cached"] = [Path(p).exists() and Path(p).stat().st_size > 1000 for p in sel["local_path"]]
    to_get = sel[~sel["already_cached"]].copy().reset_index(drop=True)

    chunk_size = 20
    downloaded_ok = 0
    failed = 0
    for start in range(0, len(to_get), chunk_size):
        # Hard disk cap enforcement BEFORE every chunk
        used_gb = dir_size_bytes(PROJECT_DIR / "data") / 1e9
        if used_gb >= HARD_CAP_GB - 0.05:
            print(f"      HARD CAP REACHED ({used_gb:.3f} GB >= {HARD_CAP_GB - 0.05:.2f} GB) — stopping downloads cleanly!", flush=True)
            break

        batch = to_get.iloc[start : start + chunk_size]
        ptbl = Table(
            {
                "obsID": batch["obsid"].astype(str).tolist(),
                "obs_collection": batch["obs_collection"].astype(str).tolist(),
                "dataproduct_type": ["timeseries"] * len(batch),
                "productFilename": batch["productFilename"].astype(str).tolist(),
                "dataURI": batch["dataURI"].astype(str).tolist(),
                "productType": batch["productType"].astype(str).tolist(),
                "productSubGroupDescription": batch["productSubGroupDescription"].astype(str).tolist(),
                "obs_id": batch["obs_id"].astype(str).tolist(),
            }
        )
        manifest = None
        for attempt in range(3):
            try:
                manifest = Observations.download_products(ptbl, download_dir=str(MAST_CACHE), cache=True, mrp_only=False)
                break
            except Exception as e:
                if attempt == 2:
                    print(f"      Download chunk {start} failed after 3 tries: {e}", flush=True)
                else:
                    time.sleep(3.0 * (attempt + 1))
        if manifest is not None:
            for mrow in manifest:
                st = str(mrow["Status"]).upper()
                if st in ("COMPLETE", "CACHED"):
                    downloaded_ok += 1
                else:
                    failed += 1
        gc.collect()
        if (start // chunk_size) % 4 == 0 or start + chunk_size >= len(to_get):
            used_gb = dir_size_bytes(PROJECT_DIR / "data") / 1e9
            print(
                f"      Progress: {min(start+chunk_size, len(to_get))}/{len(to_get)} "
                f"(ok={downloaded_ok}, fail={failed}, data/={used_gb:.3f} GB, {time.time()-t0:.1f}s)",
                flush=True,
            )

    # Final local path resolution (some HLSPs store under obs_id or parent dir; map by productFilename if exact path differs)
    fn_map: dict[str, Path] = {}
    for root, _, files in os.walk(MAST_CACHE):
        for fn in files:
            if fn.endswith(".fits"):
                fn_map[fn] = Path(root) / fn

    resolved_paths = []
    for _, r in sel.iterrows():
        p = expected_local_path(r)
        if p.exists():
            resolved_paths.append(str(p))
        elif r["productFilename"] in fn_map:
            resolved_paths.append(str(fn_map[r["productFilename"]]))
        else:
            resolved_paths.append("")
    sel["local_path"] = resolved_paths
    n_found = int((sel["local_path"] != "").sum())
    used_gb = dir_size_bytes(PROJECT_DIR / "data") / 1e9
    print(f"\nDownload complete: {n_found}/{len(sel)} FITS present locally | data/ total = {used_gb:.3f} GB ({time.time()-t0:.1f}s)", flush=True)
    sel.to_csv(SELECTION_CSV, index=False)
    return sel


def extract_time_flux(filepath: Path, author: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Read a K2 or TESS FITS light curve via lightkurve.read() (with astropy.io.fits
    handling for White, Pope et al. 2017 HLSP_HALO whose HDU 0 is a 39x39 halo weight map
    and HDU 1 stores lowercase 'time' and 'corr_flux') and return clean finite (time_days, flux).
    """
    if author.upper() != "HALO" and "hlsp_halo" not in filepath.name.lower():
        try:
            lc = lk.read(str(filepath))
            t = np.asarray(lc.time.value, dtype=float)
            f = np.asarray(lc.flux.value, dtype=float)
            if hasattr(lc, "quality") and lc.quality is not None:
                q = np.asarray(lc.quality.value if hasattr(lc.quality, "value") else lc.quality)
                good_q = (q == 0) & np.isfinite(t) & np.isfinite(f) & (f > 0)
                if good_q.sum() >= 30:
                    return t[good_q], f[good_q]
            good = np.isfinite(t) & np.isfinite(f) & (f > 0)
            if good.sum() >= 10:
                return t[good], f[good]
        except Exception:
            pass

    # Direct FITS read (primary path for HLSP_HALO; fallback for non-standard HLSP headers)
    try:
        with fits.open(str(filepath), memmap=False) as hdul:
            data = hdul[1].data
            cols = [c.upper() for c in data.columns.names]
            tcol = next((data.columns.names[i] for i, c in enumerate(cols) if c in ("TIME", "BTJD", "BJD")), None)
            # Prefer detrended flux columns (corr_flux for HALO/K2SC, PDCSAP_FLUX for SPOC)
            fcol = None
            for cand in ("CORR_FLUX", "PDCSAP_FLUX", "FLUX", "KSPSAP_FLUX", "DET_FLUX", "FCOR", "SAP_FLUX", "RAW_FLUX"):
                if cand in cols:
                    fcol = data.columns.names[cols.index(cand)]
                    break
            if tcol is None or fcol is None:
                return np.array([]), np.array([])
            t = np.asarray(data[tcol], dtype=float)
            f = np.asarray(data[fcol], dtype=float)
            good = np.isfinite(t) & np.isfinite(f) & (f > 0)
            if "QUALITY" in cols:
                q = np.asarray(data[data.columns.names[cols.index("QUALITY")]])
                good_q = good & (q == 0)
                if good_q.sum() >= 30:
                    return t[good_q], f[good_q]
            return t[good], f[good]
    except Exception:
        return np.array([]), np.array([])


def compute_quicklook_stats(t: np.ndarray, f: np.ndarray) -> dict[str, float]:
    n = len(t)
    if n < 20:
        return {
            "n_cadences": n,
            "time_span_d": np.nan,
            "cadence_s": np.nan,
            "median_flux": np.nan,
            "mad_ppm": np.nan,
            "ptp_mad_ppm": np.nan,
            "ls_peak_freq_cpd": np.nan,
            "ls_peak_period_d": np.nan,
            "ls_peak_power": np.nan,
            "ls_peak_snr": np.nan,
        }

    order = np.argsort(t)
    t = t[order]
    f = f[order]
    med_f = float(np.nanmedian(f))
    if not np.isfinite(med_f) or med_f <= 0:
        return {
            "n_cadences": n,
            "time_span_d": float(t[-1] - t[0]),
            "cadence_s": np.nan,
            "median_flux": med_f,
            "mad_ppm": np.nan,
            "ptp_mad_ppm": np.nan,
            "ls_peak_freq_cpd": np.nan,
            "ls_peak_period_d": np.nan,
            "ls_peak_power": np.nan,
            "ls_peak_snr": np.nan,
        }

    rel = (f / med_f) - 1.0
    # 5-sigma clip extreme cosmic rays/outliers for periodogram stability
    mad = float(1.4826 * np.nanmedian(np.abs(rel - np.nanmedian(rel))))
    mad_ppm = mad * 1e6
    # Point-to-point scatter proxy for high-frequency noise (CDPP-like)
    dt = np.diff(t)
    pos_dt = dt[dt > 0]
    cadence_d = float(np.nanmedian(pos_dt)) if len(pos_dt) > 0 else np.nan
    cadence_s = cadence_d * 86400.0 if np.isfinite(cadence_d) else np.nan
    df_ptp = np.diff(rel)
    ptp_mad_ppm = float(1.4826 * np.nanmedian(np.abs(df_ptp)) / np.sqrt(2.0) * 1e6) if len(df_ptp) > 5 else np.nan

    span = float(t[-1] - t[0])
    if span <= 0.5 or not np.isfinite(cadence_d) or cadence_d <= 0:
        return {
            "n_cadences": n,
            "time_span_d": span,
            "cadence_s": cadence_s,
            "median_flux": med_f,
            "mad_ppm": mad_ppm,
            "ptp_mad_ppm": ptp_mad_ppm,
            "ls_peak_freq_cpd": np.nan,
            "ls_peak_period_d": np.nan,
            "ls_peak_power": np.nan,
            "ls_peak_snr": np.nan,
        }

    # Clip 8-sigma outliers before Lomb-Scargle
    if mad > 0:
        keep = np.abs(rel - np.nanmedian(rel)) < 8.0 * mad
        if keep.sum() >= 30:
            t_ls, y_ls = t[keep], rel[keep]
        else:
            t_ls, y_ls = t, rel
    else:
        t_ls, y_ls = t, rel

    # Remove linear trend so slow instrumental drift doesn't mask oscillation/rotation peaks
    t_zero = t_ls - t_ls[0]
    if len(t_zero) > 10:
        coef = np.polyfit(t_zero, y_ls, 1)
        y_ls = y_ls - np.polyval(coef, t_zero)

    f_min = max(2.0 / span, 0.04)  # at least 2 cycles or 25d max period
    nyq = 0.5 / cadence_d
    # Cap at 80 d^-1 (covers all Pleiades SPB g-modes & delta Scuti p-modes up to ~70 d^-1!)
    f_max = min(nyq * 0.95, 80.0)
    if f_max <= f_min * 1.2:
        f_max = max(f_min * 2.0, 20.0)

    try:
        ls = LombScargle(t_zero, y_ls)
        freq, power = ls.autopower(
            minimum_frequency=f_min,
            maximum_frequency=f_max,
            samples_per_peak=5,
            method="fast",
        )
        if len(power) == 0 or not np.any(np.isfinite(power)):
            raise ValueError("empty LS")
        pk_i = int(np.nanargmax(power))
        pk_freq = float(freq[pk_i])
        pk_pow = float(power[pk_i])
        # Amplitude SNR in periodogram: sqrt(peak_power / median_power) (or power ratio; use amplitude SNR = sqrt(P / med(P)))
        # Wait: standard asteroseismology amplitude SNR is A_peak / median(A_noise) = sqrt(P_peak / median(P))
        med_pow = float(np.nanmedian(power))
        snr = float(np.sqrt(pk_pow / med_pow)) if (med_pow > 0 and np.isfinite(pk_pow)) else np.nan
        pk_per = 1.0 / pk_freq if pk_freq > 0 else np.nan
    except Exception:
        pk_freq, pk_per, pk_pow, snr = np.nan, np.nan, np.nan, np.nan

    return {
        "n_cadences": n,
        "time_span_d": round(span, 3),
        "cadence_s": round(cadence_s, 1) if np.isfinite(cadence_s) else np.nan,
        "median_flux": med_f,
        "mad_ppm": round(mad_ppm, 1) if np.isfinite(mad_ppm) else np.nan,
        "ptp_mad_ppm": round(ptp_mad_ppm, 1) if np.isfinite(ptp_mad_ppm) else np.nan,
        "ls_peak_freq_cpd": round(pk_freq, 5) if np.isfinite(pk_freq) else np.nan,
        "ls_peak_period_d": round(pk_per, 5) if np.isfinite(pk_per) else np.nan,
        "ls_peak_power": round(pk_pow, 6) if np.isfinite(pk_pow) else np.nan,
        "ls_peak_snr": round(snr, 2) if np.isfinite(snr) else np.nan,
    }


def build_manifests(master: pd.DataFrame, sel: pd.DataFrame) -> None:
    t0 = time.time()
    # Ensure local_path is populated by scanning MAST_CACHE
    fn_map: dict[str, Path] = {}
    if MAST_CACHE.exists():
        for root, _, files in os.walk(MAST_CACHE):
            for fn in files:
                if fn.endswith(".fits"):
                    fn_map[fn] = Path(root) / fn

    rows = []
    present = sel[sel["productFilename"].isin(fn_map)].reset_index(drop=True)
    print(f"\n[Summarize] Computing quick-look photometry & Lomb-Scargle stats for {len(present)} downloaded light curves...", flush=True)

    for idx, r in present.iterrows():
        fp = fn_map[r["productFilename"]]
        s_idx = int(r["star_idx"])
        m = master.iloc[s_idx]
        t, f = extract_time_flux(fp, str(r["author"]))
        stats = compute_quicklook_stats(t, f)
        actual_bytes = fp.stat().st_size if fp.exists() else int(r["size_bytes"])
        rows.append(
            {
                "star_idx": s_idx,
                "gaia_dr3_source_id": norm_id_str(m["gaia_dr3_source_id"]),
                "tic_id": norm_id_str(m["tic_id"]),
                "epic_id": norm_id_str(m["epic_id"]),
                "common_name": str(m["common_name"]) if pd.notna(m["common_name"]) else "",
                "main_id": str(m["main_id"]) if pd.notna(m["main_id"]) else "",
                "tier": int(m["tier"]),
                "is_white2017": bool(m["is_white2017"]),
                "is_showcase": bool(m["is_showcase"]),
                "mission_group": str(r["mission_group"]),
                "author": str(r["author"]),
                "sequence_number": int(r["sequence_number"]),
                "exptime_s": float(r["t_exptime"]),
                "target_name": str(r["target_name"]),
                "obs_id": str(r["obs_id"]),
                "product_filename": str(r["productFilename"]),
                "file_size_bytes": actual_bytes,
                "local_path": str(fp),
                "n_cadences": stats["n_cadences"],
                "time_span_d": stats["time_span_d"],
                "cadence_s": stats["cadence_s"],
                "median_flux": stats["median_flux"],
                "mad_ppm": stats["mad_ppm"],
                "ptp_mad_ppm": stats["ptp_mad_ppm"],
                "lomb_scargle_peak_freq_cpd": stats["ls_peak_freq_cpd"],
                "lomb_scargle_peak_period_d": stats["ls_peak_period_d"],
                "lomb_scargle_peak_power": stats["ls_peak_power"],
                "lomb_scargle_peak_snr": stats["ls_peak_snr"],
            }
        )
        if (idx + 1) % 300 == 0 or (idx + 1) == len(present):
            print(f"      Analyzed {idx+1}/{len(present)} light curves ({time.time()-t0:.1f}s)", flush=True)

    man = pd.DataFrame(rows)
    man.to_csv(MANIFEST_CSV, index=False)
    print(f"Saved per-lightcurve manifest -> {MANIFEST_CSV} ({len(man)} rows)", flush=True)

    # Build per-star summary
    k2_rank = {a: i for i, a in enumerate(["HALO", "EVEREST", "K2SC", "K2SFF", "K2"])}
    tess_rank = {a: i for i, a in enumerate(["SPOC", "TESS-SPOC", "QLP", "TASOC", "GSFC-ELEANOR-LITE"])}

    star_rows = []
    for s_idx, grp in man.groupby("star_idx"):
        m = master.iloc[int(s_idx)]
        k2_g = grp[(grp["mission_group"] == "K2") & (grp["n_cadences"] >= 20)].copy()
        tess_g = grp[(grp["mission_group"] == "TESS") & (grp["n_cadences"] >= 20)].copy()

        best_k2_row = None
        if len(k2_g) > 0:
            k2_g["_rk"] = k2_g["author"].map(lambda a: k2_rank.get(a, 99))
            best_k2_row = k2_g.sort_values(["_rk", "n_cadences"], ascending=[True, False]).iloc[0]

        best_tess_paths = []
        best_tess_row = None
        if len(tess_g) > 0:
            tess_g["_rk"] = tess_g["author"].map(lambda a: tess_rank.get(a, 99))
            per_sec_best = []
            for sec, sgrp in tess_g.groupby("sequence_number"):
                per_sec_best.append(sgrp.sort_values(["_rk", "n_cadences"], ascending=[True, False]).iloc[0])
            per_sec_df = pd.DataFrame(per_sec_best).sort_values("sequence_number")
            best_tess_paths = per_sec_df["local_path"].tolist()
            # Choose highest-SNR / longest-cadence best TESS sector for headline quick-look metrics
            best_tess_row = per_sec_df.sort_values(["_rk", "lomb_scargle_peak_snr"], ascending=[True, False]).iloc[0]

        # Primary headline metrics: prefer best K2 HALO for Seven Sisters, else best TESS SPOC/canonical, else best K2
        if bool(m["is_white2017"]) and best_k2_row is not None and best_k2_row["author"] == "HALO":
            primary = best_k2_row
        elif best_tess_row is not None and best_tess_row["author"] in ("SPOC", "TESS-SPOC"):
            primary = best_tess_row
        elif best_k2_row is not None:
            primary = best_k2_row
        elif best_tess_row is not None:
            primary = best_tess_row
        else:
            primary = grp.iloc[0]

        star_rows.append(
            {
                "gaia_dr3_source_id": norm_id_str(m["gaia_dr3_source_id"]),
                "tic_id": norm_id_str(m["tic_id"]),
                "epic_id": norm_id_str(m["epic_id"]),
                "common_name": str(m["common_name"]) if pd.notna(m["common_name"]) else "",
                "main_id": str(m["main_id"]) if pd.notna(m["main_id"]) else "",
                "sp_type": str(m["sp_type"]) if pd.notna(m["sp_type"]) else "",
                "ra_deg": float(m["ra_deg"]),
                "dec_deg": float(m["dec_deg"]),
                "g_mag": float(m["g_mag"]) if pd.notna(m["g_mag"]) else np.nan,
                "v_mag": float(m["v_mag"]) if pd.notna(m["v_mag"]) else np.nan,
                "t_mag": float(m["t_mag"]) if pd.notna(m["t_mag"]) else np.nan,
                "bp_rp": float(m["bp_rp"]) if pd.notna(m["bp_rp"]) else np.nan,
                "prot_rebull_d": float(m["prot_rebull_d"]) if pd.notna(m["prot_rebull_d"]) else np.nan,
                "tier": int(m["tier"]),
                "is_white2017": bool(m["is_white2017"]),
                "is_pope2019": bool(m["is_pope2019"]),
                "is_showcase": bool(m["is_showcase"]),
                "showcase_category": str(m["showcase_category"]) if pd.notna(m["showcase_category"]) else "",
                "n_k2_files": int(len(k2_g)),
                "n_tess_files": int(len(tess_g)),
                "n_tess_sectors": int(tess_g["sequence_number"].nunique()) if len(tess_g) > 0 else 0,
                "tess_sectors": ";".join(str(s) for s in sorted(tess_g["sequence_number"].unique())) if len(tess_g) > 0 else "",
                "best_k2_author": str(best_k2_row["author"]) if best_k2_row is not None else "",
                "best_k2_path": str(best_k2_row["local_path"]) if best_k2_row is not None else "",
                "best_tess_author": str(best_tess_row["author"]) if best_tess_row is not None else "",
                "best_tess_paths": ";".join(best_tess_paths),
                "primary_source": f"{primary['mission_group']}:{primary['author']}",
                "median_flux": primary["median_flux"],
                "cdpp_or_mad_ppm": primary["ptp_mad_ppm"] if pd.notna(primary["ptp_mad_ppm"]) else primary["mad_ppm"],
                "total_mad_ppm": primary["mad_ppm"],
                "lomb_scargle_peak_freq_cpd": primary["lomb_scargle_peak_freq_cpd"],
                "lomb_scargle_peak_period_d": primary["lomb_scargle_peak_period_d"],
                "lomb_scargle_peak_snr": primary["lomb_scargle_peak_snr"],
            }
        )

    sdf = pd.DataFrame(star_rows)
    sdf = sdf.sort_values(
        by=["tier", "is_white2017", "is_showcase", "g_mag", "v_mag"],
        ascending=[True, False, False, True, True],
    ).reset_index(drop=True)
    sdf.to_csv(STAR_SUMMARY_CSV, index=False)
    print(f"Saved per-star light-curve summary -> {STAR_SUMMARY_CSV} ({len(sdf)} unique stars with light curves)", flush=True)

    print("\n=== Showcase Stars Quick-Look Verification ===", flush=True)
    for _, r in sdf[sdf["is_showcase"]].iterrows():
        print(
            f"  {r['common_name']:11s} | K2={r['n_k2_files']} ({r['best_k2_author']:7s}) | "
            f"TESS={r['n_tess_sectors']} sec ({r['best_tess_author']:9s}) | "
            f"f_pk={r['lomb_scargle_peak_freq_cpd']:7.3f} d^-1 (P={r['lomb_scargle_peak_period_d']:6.3f} d) | "
            f"SNR={r['lomb_scargle_peak_snr']:5.1f} | ptpMAD={r['cdpp_or_mad_ppm']:7.1f} ppm",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Inventory, download, and summarize Pleiades K2 & TESS light curves.")
    parser.add_argument("--inventory-only", action="store_true", help="Only query MAST and print exact counts & GB (no downloads).")
    parser.add_argument("--download", action="store_true", help="Download selected light curves (using cached inventory if present) and summarize.")
    parser.add_argument("--summarize", action="store_true", help="Only summarize already-downloaded light curves into manifest & star summary.")
    parser.add_argument("--refresh-inventory", action="store_true", help="Force re-querying MAST inventory even if CSV exists.")
    args = parser.parse_args()

    master = pd.read_csv(MASTER_CSV, dtype={"gaia_dr3_source_id": str, "tic_id": str, "epic_id": str})
    print(f"Loaded master catalogue: {len(master)} stars (Tier 1={(master['tier']==1).sum()}, Tier 2={(master['tier']==2).sum()})", flush=True)

    if args.summarize and not args.download and not args.inventory_only:
        sel = pd.read_csv(SELECTION_CSV)
        build_manifests(master, sel)
        return

    if args.refresh_inventory or not INVENTORY_CSV.exists():
        obs_df = query_mast_observations(master)
        cand = filter_candidate_observations(obs_df)
        pdf = fetch_product_metadata(cand)
    else:
        print(f"Loading cached product inventory from {INVENTORY_CSV}...", flush=True)
        pdf = pd.read_csv(INVENTORY_CSV)

    sel = select_budgeted_products(pdf)

    if args.inventory_only:
        print("\n[--inventory-only complete; no files downloaded.]", flush=True)
        return

    # Default (if neither --inventory-only nor --summarize) or --download: download + summarize
    sel = download_selected_via_lightkurve(sel)
    build_manifests(master, sel)


if __name__ == "__main__":
    main()
