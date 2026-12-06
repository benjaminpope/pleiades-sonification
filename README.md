# Pleiades (Messier 45) K2 & TESS Sonification & Interactive Touchscreen Project

Built for Ben Pope (Macquarie University / AAO-MQ Outreach).

- **Live GitHub Pages Exhibit**: https://benjaminpope.github.io/pleiades-sonification/
- **Offline Single-File Export (Dropbox)**: `dist/pleiades_sounds_standalone.html` (generated via `scripts/package_export_and_pages.py`)

## Quick Start — Launch Locally or Rebuild Static Exports

Run via `pyslot` (no 120 s wall-time cap) and open `http://127.0.0.1:8765/app/index.html` in Safari or Chrome:

```bash
/Users/benpope/.gemini/config/bin/pyslot /Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/.venv/bin/python /Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/serve_kiosk.py
```

## Key Features & Calibrations

- **Universal $2^{25}\,f$ Cosmic Octave Scale & $\mathbf{4/4}$ Seven Sisters Progression**: Scales every star's physical SI oscillation frequency $f_{\mathrm{Hz}}$ by the single universal power of two $2^{25} = 33{,}554{,}432\times$ ($388.3615\,\mathrm{Hz}\,\mathrm{d}\cdot f$), preserving every star's true 12-TET musical note in space (`f = ... / d → Note X octaves below Middle C`), maximizing Seven Sisters power ($78.2\%$) inside $[\mathrm{C}_3, \mathrm{C}_6]$, keeping rapid $\delta$ Scuti pulsators like `HD 23409` ($f = 32.31\,/\,\mathrm{d} \to \mathrm{G}$ 20 octaves below Middle C) $15.8\times$ higher than `Merope` ($f = 2.049\,/\,\mathrm{d} \to \mathrm{G}$ 24 octaves below Middle C), and rendering the 4-bar $\mathbf{4/4}$ Seven Sisters chord progression from faintest `Pleione` to brightest `Alcyone` (6 minims + 1 final semibreve) on an engraved Grand Staff (`figures/seven_sisters_4_4_score_and_periodograms.png`).

- **Sawtooth-Free `K2SC` v2.0 + 913-Star Ensemble CBV Calibration**: Separates 6-hour K2 roll-thruster sawtooth in 2D $(x, y)$ centroid space using `HLSP_HALO` (White, Pope et al. 2017), modernized JAX `k2sc` v2.0 on MAST DR25 `ktwo*-c04_llc.fits` across all 136 surgical & display targets, and clean-median-anchored `HLSP_K2SC` across the remaining cluster stars, then learns a 3,470-row, 26-channel smooth Campaign 4 ensemble CBV bank (`data/k2sc_c04_pleiades_cbvs.fits`) across all **913** Campaign 4 Pleiades K2 stars and applies `lightkurve`'s regularized `CBVCorrector` with $N_{\mathrm{indep}}$-calibrated Empirical-Bayes priors across the full 70.82-day campaign (`Time [d from 8 Feb 2015]`; $92.3\%$ exact $1:1$ / $95.9\%$ with harmonics Rebull et al. 2016a rotation-period recovery across 754 C4 stars).

- **Streamlined 100-Star Non-EB Macquarie Heritage `UKS 18` Touchscreen**: Locked to **David Malin's 1983 AAO / UK Schmidt Telescope `UKS 18`** three-colour glass-plate composite ($1.84^\circ \times 1.47^\circ$, $0.17\,\mathrm{px} = 1.14''$ WCS, `4:4:4` chroma-conditioned) with the **100 brightest non-eclipsing-binary Pleiades member stars** (`G = 2.77–12.30`, 83 `K2SC`+CBV + 17 bright TESS-only, median nearest-neighbour spacing $40.0\,\mathrm{px}$) in **Sky Blue (`#60A5FA`)** circles, a compact **Top-Left Corner** HiDPI popup connected by a dashed Sky Blue leader line, astrophysical variability classifications (`SPB star`, `Be / SPB star`, `HgMn star`, `δ Scuti star`, `γ Doradus star`, `Solar-type rotator`, `Spotted K dwarf`), exact observation-dated light curves (`Time [d from {date}]`), and sinusoidal **Amplitude $A(f)$ [ppm]** spectra on a shared logarithmic frequency axis ($f \in [0.05, 60]\,/\,\mathrm{d}$).

## Directory Layout

- `app/index.html` — Streamlined 100-star local interactive touchscreen kiosk web app playing all 45 non-EB studio `.m4a` clips + live 3-octave WebAudio waveform synthesis across all 100 cluster members in `UKS 18`.
- `audio/` — 44 studio 24-bit `.wav` and `.m4a` renders across 11 non-EB showcase stars (`Alcyone`, `Atlas`, `Electra`, `Maia`, `Merope`, `Taygeta`, `Pleione`, `V650 Tau`, `V624 Tau`, `V1210 Tau`, `EPIC 211063000`) and 4 faithful waveform engines + `seven_sisters_progression.m4a` (faintest-to-brightest progression ending on a full 7-Sister Tutti chord), indexed in `sonification_examples_index.json`.
- `catalogs/` — `pleiades_members_master.csv` (1,722 Gaia DR3 / TIC v8.2 members), `pleiades_lightcurves_manifest.csv` (3,057 FITS light curves), `uks018_79stars_cbv_metrics.csv`, and `touchscreen_stars.json` (100 non-EB `UKS 18` stars).
- `data/` — `k2sc_c04_pleiades_cbvs.fits` (3,470-row, 26-channel MAST-compliant Campaign 4 sawtooth-free CBVs), `k2sc_cbv_calibrated_100.npz` & `k2sc_cbv_calibrated_79.npz`, `k2sc_v2_patches/` (136 fresh DR25 `k2sc` v2.0 runs), and `mast_cache/`.
- `images/` — David Malin AAO/UKST `malin_uks018_srgb_conditioned.jpg` (`UKS 18`), NASA/ESA Hubble `opo0420a`, aligned WISE `PIA13121`, `malin_uks018_wcs.json`, and `refined_display_wcs.json`.
- `figures/` — `uks018_100star_clean_kiosk_preview.png`, `cbv_multistar_gallery_uks18.png`, `cbv_focal_plane_modules_audit.png`, `k2sc_cbv_verification.png`, `tool_comparison_spectrograms.png`, `malin_uks018_grain_audit.png`, and astrometric WCS verifications.
- `reports/` — `k2sc_cbv_execution_adversarial_audit.md`, `k2sc_ensemble_cbv_plan.md`, `k2sc_cbv_adversarial_review.md`, `david_malin_uks018_audit.md`, and `sonification_literature_and_tools.md`.
- `scripts/` — `build_100star_clean_kiosk.py`, `build_cbv_examples_gallery.py`, `build_and_apply_ensemble_cbvs.py`, `adversarial_audit_cbv_execution.py`, `run_k2sc_v2_batch.py`, and `serve_kiosk.py`.
