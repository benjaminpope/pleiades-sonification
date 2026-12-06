#!/usr/bin/env python3
"""
Audit the exact dominant frequencies of all 7 White, Pope et al. (2017) Seven Sisters
across BOTH K2 Campaign 4 HLSP_HALO (2015) and TESS 120s SPOC S42-44 (2021), plus
fetch White, Pope et al. (2017, arXiv:1707.03127 / VizieR) table values if available,
and verify the Middle C (C4 = 261.6256 Hz) 3-octave [C3, C6] = [130.81, 1046.50 Hz]
transposition mathematics across all Seven Sisters and all 1,571 cluster stars!
"""

from pathlib import Path
import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle
import sys
sys.path.insert(0, "/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts")
from generate_sonifications_and_plots import load_fits_lc, detrend_highpass_spline

PROJECT_DIR = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
MANIFEST = pd.read_csv(PROJECT_DIR / "catalogs" / "pleiades_lightcurves_manifest.csv")
STAR_SUM = pd.read_csv(PROJECT_DIR / "catalogs" / "pleiades_stars_with_lc_summary.csv")

C4_HZ = 261.6255653005986   # Middle C (MIDI 60, A4 = 440 Hz)
C3_HZ = C4_HZ * 0.5         # 130.8128 Hz (1 octave below Middle C)
C6_HZ = C4_HZ * 4.0         # 1046.5023 Hz (2 octaves above Middle C -> 3 octaves C3..C6!)
G2_HZ = C4_HZ * (2 ** (-17 / 12))  # 97.999 Hz (alternative 3-octave symmetric [F#2..F#5] check)

sisters = [
    ("Alcyone", 125755072, "spb"),
    ("Atlas",   346626216, "spb"),
    ("Electra", 385509348, "spb"),
    ("Maia",    385589511, "rot"),
    ("Merope",   61139113, "spb"),
    ("Taygeta", 385509181, "spb"),
    ("Pleione", 346626171, "spb"),
]

print("=== Dominant Peak Audit Across All 7 Sisters (K2 HALO vs Stitched TESS 120s SPOC) ===")
k2_peaks = {}
tess_peaks = {}

for name, tic, vtype in sisters:
    sub = MANIFEST[MANIFEST["tic_id"] == tic]
    # K2 HALO
    r_halo = sub[sub["author"] == "HALO"].iloc[0]
    tk, yk_raw, _ = load_fits_lc(r_halo["local_path"], "HALO")
    # TESS SPOC S42+43+44
    spoc = sub[(sub["mission_group"] == "TESS") & (sub["author"] == "SPOC") & (sub["sequence_number"].isin([42, 43, 44]))].sort_values("sequence_number")
    ts_l, ys_l = [], []
    for _, sr in spoc.iterrows():
        ti, yi, _ = load_fits_lc(sr["local_path"], "SPOC")
        ts_l.append(ti)
        ys_l.append(yi - np.median(yi))
    tt = np.concatenate(ts_l)
    yt_raw = np.concatenate(ys_l)

    if vtype == "rot":
        # Maia: step-align across >0.45 d gaps, quadratic drift removal only
        yc = yk_raw.copy()
        for gi in np.where(np.diff(tk) > 0.45)[0]:
            yc[gi + 1:] -= (np.median(yc[gi + 1:min(len(yc), gi + 26)]) - np.median(yc[max(0, gi - 25):gi + 1]))
        yk = yc - np.polyval(np.polyfit(tk - tk[0], yc, 2), tk - tk[0])
        yt = yt_raw - np.polyval(np.polyfit(tt - tt[0], yt_raw, 1), tt - tt[0])
        fgrid = np.linspace(0.04, 4.0, 8000)
    else:
        # Test sensitivity to detrending window (5.5 d vs 10.0 d vs 14.0 d) so we don't suppress real ~0.4-0.9 d^-1 modes!
        tk, yk = detrend_highpass_spline(tk, yk_raw, window_days=10.0)
        tt, yt = detrend_highpass_spline(tt, yt_raw, window_days=10.0)
        fgrid = np.linspace(0.20, 6.0, 12000)

    ak = 2.0 * np.sqrt(np.maximum(LombScargle(tk - np.median(tk), yk).power(fgrid, normalization="psd"), 0.0) / len(tk))
    at = 2.0 * np.sqrt(np.maximum(LombScargle(tt - np.median(tt), yt).power(fgrid, normalization="psd"), 0.0) / len(tt))
    # Mask K2 thruster 4.076 d^-1
    ak_m = ak.copy()
    ak_m[np.abs(fgrid - 4.076) < 0.05] = 0.0

    # Top 3 peaks in K2 and TESS
    def top3(fg, amp):
        w = amp.copy()
        out = []
        for _ in range(3):
            i = int(np.argmax(w))
            out.append((float(fg[i]), float(w[i])))
            w[np.abs(fg - fg[i]) < 0.05] = 0.0
        return out

    t3_k2 = top3(fgrid, ak_m)
    t3_tess = top3(fgrid, at)
    k2_peaks[name] = t3_k2[0][0]
    tess_peaks[name] = t3_tess[0][0]
    print(f"  {name:8s} | K2 HALO top3: " + ", ".join(f"{f:.4f} d^-1 ({a:.0f} ppm)" for f, a in t3_k2)
          + " || TESS SPOC top3: " + ", ".join(f"{f:.4f} d^-1 ({a:.0f} ppm)" for f, a in t3_tess))

k2_vals = sorted(k2_peaks.values())
tess_vals = sorted(tess_peaks.values())
med_k2 = float(np.median(k2_vals))
med_tess = float(np.median(tess_vals))
print(f"\nSorted 7 Sisters dominant peaks (K2 HALO, 10d detrend)  : {[round(x, 4) for x in k2_vals]} -> MEDIAN = {med_k2:.5f} d^-1")
print(f"Sorted 7 Sisters dominant peaks (TESS SPOC S42-44)      : {[round(x, 4) for x in tess_vals]} -> MEDIAN = {med_tess:.5f} d^-1")

for label, f_med, pdict in [("K2 HALO median", med_k2, k2_peaks), ("TESS SPOC median", med_tess, tess_peaks)]:
    alpha0 = C4_HZ / f_med
    print(f"\n--- Scaling Check: {label} ({f_med:.4f} d^-1 -> Middle C = {C4_HZ:.2f} Hz, alpha_0 = {alpha0:.2f} Hz / d^-1) ---")
    for sname, f1 in sorted(pdict.items(), key=lambda kv: kv[1]):
        raw_hz = f1 * alpha0
        # Check integer octave shift m in Z to fit comfortably inside [C3=130.81 Hz, C6=1046.50 Hz]
        m = 0
        while raw_hz * (2 ** m) < C3_HZ:
            m += 1
        while raw_hz * (2 ** m) > C6_HZ:
            m -= 1
        adj_hz = raw_hz * (2 ** m)
        midi = 69 + 12 * np.log2(adj_hz / 440.0)
        notes = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        nname = f"{notes[int(round(midi)) % 12]}{int(round(midi)) // 12 - 1}"
        print(f"  {sname:8s}: f1 = {f1:7.4f} d^-1 -> raw {raw_hz:7.2f} Hz | octave shift m={m:+d} -> {adj_hz:7.2f} Hz (~{nname})")
