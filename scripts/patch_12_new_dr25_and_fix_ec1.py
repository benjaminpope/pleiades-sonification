#!/usr/bin/env python3
"""
Download DR25 LLC FITS for the 12 additional bright K2 Pleiades stars in the 100-star UKS 18
sample, detrend them with modernized JAX `k2sc` v2.0, re-detrend `HD 23642` (`EPIC 211082420`)
with half-period `1.230567 d` eclipse masking (`Fix E-C1`), and re-anchor `f_pos` on `K2_BAD_QUALITY`
across all 136 `.npz` archives in `data/k2sc_v2_patches/` (`Fix E-m2`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time

K2SC_SRC = Path("/Users/benpope/code/k2sc/src")
if str(K2SC_SRC) not in sys.path:
    sys.path.insert(0, str(K2SC_SRC))

import k2sc
k2sc.configure_single_thread_env()

import numpy as np
import pandas as pd

PROJ = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
if str(PROJ / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJ / "scripts"))

from run_k2sc_v2_batch import detrend_array, load_dr25_llc  # includes _fast_static_predict patch!
from stage_dr25_and_select_targets import download_one_dr25

NEW_12_EPICS = [
    211072160, 211057320, 211112974, 211049322, 211081593, 211032994,
    211045933, 211103863, 211111496, 211054027, 211066263, 211046494,
]
K2_BAD_QUALITY = (1 << 20) | (1 << 19) | 32768 | 4096 | 64 | 32 | 8 | 4 | 2 | 1
K2SC_BAD_MFLAGS = 4 | 8 | 16 | 32


def main() -> None:
    t0 = time.perf_counter()
    plan_path = PROJ / "data" / "k2sc_v2_target_plan.json"
    plan = json.loads(plan_path.read_text())
    inv = pd.read_csv(PROJ / "data" / "mast_inventory_products.csv")
    dr25_inv = inv[(inv["obs_collection"] == "K2") & (inv["productFilename"].str.endswith("_llc.fits", na=False))]
    uri_by_epic = {}
    for _, ir in dr25_inv.iterrows():
        tn = str(ir["target_name"]).replace("ktwo", "").strip()
        if tn.isdigit():
            uri_by_epic[int(tn)] = str(ir["dataURI"])

    dr25_dir = PROJ / "data" / "mast_cache" / "mastDownload" / "K2"
    dl_jobs = []
    for ep in NEW_12_EPICS:
        cand_p = dr25_dir / f"ktwo{ep}-c04_lc" / f"ktwo{ep}-c04_llc.fits"
        if cand_p.exists() and cand_p.stat().st_size > 50_000:
            plan["dr25_llc_paths"][str(ep)] = str(cand_p)
        else:
            ep_s = f"{ep:09d}"
            uri = uri_by_epic.get(
                ep,
                f"mast:K2/url/missions/k2/lightcurves/c4/{ep_s[:4]}00000/{ep_s[4:6]}000/ktwo{ep}-c04_llc.fits",
            )
            dl_jobs.append((ep, uri))

    if dl_jobs:
        print(f"Downloading {len(dl_jobs)} DR25 LLC FITS files from MAST...", flush=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            for fut in as_completed([pool.submit(download_one_dr25, ep, u) for ep, u in dl_jobs]):
                ep, p_str, ok = fut.result()
                assert ok, f"Failed to download DR25 LLC FITS for EPIC {ep}"
                plan["dr25_llc_paths"][str(ep)] = p_str

    plan["k2sc_v2_run_epics"] = sorted(set(plan["k2sc_v2_run_epics"]) | set(NEW_12_EPICS))
    plan_path.write_text(json.dumps(plan, indent=2))
    print(f"DR25 paths ready for {len(plan['dr25_llc_paths'])} stars.", flush=True)

    # Detrend the 12 new stars + re-detrend HD 23642 (EPIC 211082420, Fix E-C1)
    out_dir = PROJ / "data" / "k2sc_v2_patches"
    targets_to_run = [211082420] + NEW_12_EPICS
    for idx, ep in enumerate(targets_to_run, start=1):
        rec = load_dr25_llc(plan["dr25_llc_paths"][str(ep)])
        kw = dict(
            x=rec["x"], y=rec["y"], quality=rec["quality"],
            campaign=4, splits=[2240.0, 2273.0],
            roll_pca=True, optimizer="auto", seed=0, quiet=True,
        )
        if ep == 211082420:
            kw.update(p_mask_center=2231.124, p_mask_period=1.230567, p_mask_duration=0.25)
        ts = time.perf_counter()
        res = detrend_array(rec["time"], rec["sap_flux"], **kw)
        raw = rec["sap_flux"]
        trp = np.asarray(res.tr_position, dtype=np.float64)
        trt = np.asarray(res.tr_time, dtype=np.float64)
        mf = np.asarray(res.mflags, dtype=np.uint8)
        good = np.isfinite(raw) & np.isfinite(trp) & ((rec["quality"] & K2_BAD_QUALITY) == 0) & ((mf & K2SC_BAD_MFLAGS) == 0)
        unanch = raw - trp
        f_pos = unanch + float(np.median(raw[good]) - np.median(unanch[good]))
        np.savez_compressed(
            out_dir / f"k2sc_v2_{ep}.npz",
            epic=np.int64(ep), module=np.int32(rec["module"]), output=np.int32(rec["output"]),
            channel=np.int32(rec["channel"]), cadenceno=rec["cadenceno"], time=rec["time"],
            raw_flux=raw, raw_err=rec["sap_err"], tr_position=trp, tr_time=trt,
            f_pos=f_pos, mflags=mf, quality=rec["quality"],
            cdpp_r=np.float64(res.cdpp_r), cdpp_t=np.float64(res.cdpp_t), cdpp_c=np.float64(res.cdpp_c),
        )
        print(f"  [{idx:2d}/{len(targets_to_run)}] EPIC {ep}: {time.perf_counter()-ts:.2f}s | CDPP {res.cdpp_r:.1f}->{res.cdpp_c:.1f} ppm", flush=True)

    # Re-anchor `f_pos` across ALL existing `.npz` files on `K2_BAD_QUALITY` (Fix E-m2) & verify HD 23642 E-C1!
    npz_files = sorted(out_dir.glob("k2sc_v2_*.npz"))
    max_dc_err = 0.0
    for p_npz in npz_files:
        with np.load(p_npz) as z:
            d = {k: z[k] for k in z.files}
        raw = np.asarray(d["raw_flux"], dtype=np.float64)
        trp = np.asarray(d["tr_position"], dtype=np.float64)
        qual = np.asarray(d["quality"], dtype=np.int64)
        mf = np.asarray(d["mflags"], dtype=np.int64)
        good = np.isfinite(raw) & np.isfinite(trp) & ((qual & K2_BAD_QUALITY) == 0) & ((mf & K2SC_BAD_MFLAGS) == 0)
        assert good.sum() > 200, f"Too few good cadences on {p_npz.name}: {good.sum()}"
        unanch = raw - trp
        f_pos = unanch + float(np.median(raw[good]) - np.median(unanch[good]))
        dc_err = abs(float(np.median(f_pos[good]) - np.median(raw[good]))) / float(np.median(raw[good]))
        max_dc_err = max(max_dc_err, dc_err)
        d["f_pos"] = f_pos
        np.savez_compressed(p_npz, **d)

    # Check HD 23642 primary (ph=0.5) M_OUTLIER_D count == 0!
    with np.load(out_dir / "k2sc_v2_211082420.npz") as zh:
        th = zh["time"]; mfh = zh["mflags"]; qh = zh["quality"]
        okh = np.isfinite(th) & ((qh & K2_BAD_QUALITY) == 0)
        ph = ((th[okh] - 2231.124) % 2.461134) / 2.461134
        m_pri = np.abs(ph - 0.5) < 0.04
        n_outd_pri = int(((mfh[okh][m_pri] & 16) != 0).sum())
        n_per_pri = int(((mfh[okh][m_pri] & 64) != 0).sum())

    print(
        f"Re-anchored all {len(npz_files)} `.npz` files in {time.perf_counter()-t0:.1f}s total: "
        f"max DC err = {max_dc_err:.3e} | HD 23642 ph=0.5 M_PERIODIC={n_per_pri}/{int(m_pri.sum())}, M_OUTLIER_D={n_outd_pri}"
    )


if __name__ == "__main__":
    main()
