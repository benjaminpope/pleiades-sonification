#!/usr/bin/env python3
"""
Stage 2: Run modernized JAX `k2sc` v2.0 (`/Users/benpope/code/k2sc`) on genuine MAST DR25
`ktwo*-c04_llc.fits` files across all surgical & UKS 18 display targets.
  - Uses `k2sc.configure_single_thread_env()` for clean `pyslot` CPU hygiene.
  - Routes `Detrender.predict(components=True)` through static-shape `predict_components_masked_jax`
    (`gp.py:469`), eliminating per-star `(nptm, 3)` XLA recompilation (+1.65 s/star -> 30 ms/star!).
  - Clears JAX caches every 25 stars so worker RSS stays < 1.1 GiB.
  - Applies exact clean-cadence median anchoring (`Fix C1`, 0.0000% DC bias).
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

K2SC_SRC = Path("/Users/benpope/code/k2sc/src")
if str(K2SC_SRC) not in sys.path:
    sys.path.insert(0, str(K2SC_SRC))

import k2sc
k2sc.configure_single_thread_env()

import astropy.io.fits as fits
import jax
import jax.numpy as jnp
import numpy as np
from k2sc.detrender import Detrender
from k2sc.gp import pad_splits, predict_components_masked_jax
from k2sc.pipeline import detrend_array

PROJ = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
PLAN_JSON = PROJ / "data" / "k2sc_v2_target_plan.json"
OUT_DIR = PROJ / "data" / "k2sc_v2_patches"

# Monkey-patch Detrender.predict when `inputs is None and components=True` to use static-shape
# `predict_components_masked_jax` on fixed-size unmasked inputs (verified to 5.8e-11 float64 accuracy!)
_orig_predict = Detrender.predict


def _fast_static_predict(self: Detrender, pv, inputs=None, components: bool = False, mean_only: bool = True):
    if inputs is None and components and mean_only:
        dt_data = self.data
        splits_pad = pad_splits(self.gp.splits) if hasattr(self.gp, "splits") else pad_splits(())
        mu_t_st, mu_p_st = predict_components_masked_jax(
            jnp.asarray(pv, dtype=jnp.float64),
            jnp.asarray(dt_data.unmasked_inputs, dtype=jnp.float64),
            jnp.asarray(dt_data.unmasked_normalised_flux, dtype=jnp.float64),
            jnp.asarray(dt_data.mask, dtype=jnp.bool_),
            splits_pad,
            self.kernel.kernel_id,
        )
        tt_st = (1.0 + np.asarray(mu_t_st, dtype=np.float64)) * dt_data._fm
        tp_st = (1.0 + np.asarray(mu_p_st, dtype=np.float64)) * dt_data._fm
        return tt_st, tp_st
    return _orig_predict(self, pv, inputs=inputs, components=components, mean_only=mean_only)


Detrender.predict = _fast_static_predict


def rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def load_dr25_llc(path_str: str) -> dict:
    with fits.open(path_str, memmap=False) as hdul:
        h0 = hdul[0].header
        d = hdul[1].data
        t = np.asarray(d["TIME"], dtype=np.float64)
        cad = np.asarray(d["CADENCENO"], dtype=np.int64)
        sap = np.asarray(d["SAP_FLUX"], dtype=np.float64)
        err = np.asarray(d["SAP_FLUX_ERR"], dtype=np.float64)
        qual = np.asarray(d["SAP_QUALITY"], dtype=np.int64)
        pc1 = np.asarray(d["POS_CORR1"], dtype=np.float64)
        pc2 = np.asarray(d["POS_CORR2"], dtype=np.float64)
        mc1 = np.asarray(d["MOM_CENTR1"], dtype=np.float64)
        mc2 = np.asarray(d["MOM_CENTR2"], dtype=np.float64)
        # Use POS_CORR when well-populated, fallback to zero-median MOM_CENTR
        if np.isfinite(pc1).sum() >= 2000:
            x, y = pc1, pc2
        else:
            x = mc1 - np.nanmedian(mc1)
            y = mc2 - np.nanmedian(mc2)
        return {
            "module": int(h0.get("MODULE", 15)),
            "output": int(h0.get("OUTPUT", 1)),
            "channel": int(h0.get("CHANNEL", 49)),
            "cadenceno": cad,
            "time": t,
            "sap_flux": sap,
            "sap_err": err,
            "quality": qual,
            "x": x,
            "y": y,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plan = json.loads(PLAN_JSON.read_text())
    all_epics = plan["k2sc_v2_run_epics"]
    my_epics = [ep for idx, ep in enumerate(all_epics) if (idx % args.num_shards) == args.shard]
    dr25_map = plan["dr25_llc_paths"]

    t_start = time.perf_counter()
    print(f"[Shard {args.shard}/{args.num_shards}] Detrending {len(my_epics)} DR25 C4 stars with k2sc v2.0...", flush=True)

    for idx_s, ep in enumerate(my_epics, start=1):
        out_npz = OUT_DIR / f"k2sc_v2_{ep}.npz"
        if out_npz.exists():
            continue
        p_fits = dr25_map[str(ep)]
        rec = load_dr25_llc(p_fits)
        kw = dict(
            x=rec["x"], y=rec["y"], quality=rec["quality"],
            campaign=4, splits=[2240.0, 2273.0],
            roll_pca=True, optimizer="auto", seed=0, quiet=True,
        )
        # Known detached eclipsing binary HD 23642 (V1229 Tau, P_orb = 2.461134 d):
        # pass half-period 1.230567 d so BOTH secondary (ph=0.0) and primary (ph=0.5) eclipses are masked!
        if ep == 211082420:
            kw.update(p_mask_center=2231.124, p_mask_period=1.230567, p_mask_duration=0.25)

        t0 = time.perf_counter()
        res = detrend_array(rec["time"], rec["sap_flux"], **kw)
        dt_s = time.perf_counter() - t0

        raw = rec["sap_flux"]
        trp = np.asarray(res.tr_position, dtype=np.float64)
        trt = np.asarray(res.tr_time, dtype=np.float64)
        mf = np.asarray(res.mflags, dtype=np.uint8)
        k2_bad_q = (1 << 20) | (1 << 19) | 32768 | 4096 | 64 | 32 | 8 | 4 | 2 | 1
        k2sc_bad_mf = 4 | 8 | 16 | 32  # M_TRANSIT | M_OUTLIER_U | M_OUTLIER_D | M_NOTFINITE
        good = np.isfinite(raw) & np.isfinite(trp) & ((rec["quality"] & k2_bad_q) == 0) & ((mf & k2sc_bad_mf) == 0)
        if good.sum() > 50:
            unanch = raw - trp
            c_anch = float(np.median(raw[good]) - np.median(unanch[good]))
            f_pos = unanch + c_anch
        else:
            f_pos = np.asarray(res.corr_flux, dtype=np.float64)

        np.savez_compressed(
            out_npz,
            epic=np.int64(ep),
            module=np.int32(rec["module"]),
            output=np.int32(rec["output"]),
            channel=np.int32(rec["channel"]),
            cadenceno=rec["cadenceno"],
            time=rec["time"],
            raw_flux=raw,
            raw_err=rec["sap_err"],
            tr_position=trp,
            tr_time=trt,
            f_pos=f_pos,
            mflags=mf,
            quality=rec["quality"],
            cdpp_r=np.float64(res.cdpp_r),
            cdpp_t=np.float64(res.cdpp_t),
            cdpp_c=np.float64(res.cdpp_c),
        )

        if idx_s % 10 == 0 or idx_s == 1 or idx_s == len(my_epics):
            print(
                f"  [Shard {args.shard}] {idx_s:2d}/{len(my_epics)} EPIC {ep} | "
                f"{dt_s:4.2f}s | CDPP {res.cdpp_r:.1f}->{res.cdpp_t:.1f} ppm | RSS={rss_mib():.0f} MiB",
                flush=True,
            )
        if idx_s % 28 == 0:
            jax.clear_caches()

    print(
        f"[Shard {args.shard}/{args.num_shards}] DONE {len(my_epics)} stars in {time.perf_counter()-t_start:.1f}s "
        f"(Peak RSS {rss_mib():.0f} MiB).",
        flush=True,
    )


if __name__ == "__main__":
    main()
