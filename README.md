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

- **Universal $2^{25}\,f$ Cosmic Octave Scale & 6-Sister SPB Progression**: Scales every pulsator's physical SI oscillation frequency $f_{\mathrm{Hz}}$ by the single universal power of two $2^{25} = 33{,}554{,}432\times$ ($388.3615\,\mathrm{Hz}\,\mathrm{d}\cdot f$), preserving every star's true 12-TET musical note in space (`f = ... / d → Note X octaves below Middle C`), keeping rapid $\delta$ Scuti pulsators like `HD 23409` ($f = 32.31\,/\,\mathrm{d} \to \mathrm{G}$ 20 octaves below Middle C) $15.8\times$ higher than `Merope` ($f = 2.049\,/\,\mathrm{d} \to \mathrm{G}$ 24 octaves below Middle C), and rendering the 4-bar $\mathbf{4/4}$ Seven Sisters Progression across the **6 pulsating SPB Sisters** from faintest `Pleione` to brightest `Alcyone` (6 minims across Bars 1–3 + sustained Bar 4 Tutti semibreve chord of all 6 pulsating Sisters; `figures/seven_sisters_4_4_score_and_periodograms.png`).

- **Asteroseismic-Only Macquarie Heritage `UKS 18` Touchscreen (`34` Pulsators + Silent HgMn `Maia`)**: Locked to **David Malin's 1983 AAO / UK Schmidt Telescope `UKS 18`** three-colour glass-plate composite ($1.84^\circ \times 1.47^\circ$, $0.17\,\mathrm{px} = 1.14''$ WCS, `4:4:4` chroma-conditioned). All eclipsing binaries and starspot rotational modulators are stripped from audio so only the **34 verified asteroseismic pulsators** inside `UKS 18` (`11` SPB / Be / $r$-mode stars, `18` Bedding et al. 2023 $\delta$ Scuti stars in 120-s TESS SPOC, and `5` multi-mode $\gamma$ Doradus stars) produce sound. **Maia (`20 Tau`, `B7III` HgMn star)** is included as a silent exception showing her 10-day `K2SC`+CBV light curve alongside the Hertzsprung SONG `Mn II 475.6 nm` equivalent-width time series and $10.34 \pm 0.08\,\mathrm{d}$ MCMC sinusoid extracted from Figure 9 of White, Pope et al. (2017, MNRAS 471, 2882), with a placeholder for Dr Tim White's accompanying HgMn commentary.

## Directory Layout

- `app/index.html` — Streamlined 35-star (`34` verified pulsators + silent `Maia`) local interactive touchscreen kiosk web app.
- `audio/` — Studio 24-bit `.wav` and `.m4a` renders across the 9 asteroseismic showcase stars (`Alcyone`, `Atlas`, `Electra`, `Merope`, `Taygeta`, `Pleione`, `V650 Tau`, `V624 Tau`, `V1210 Tau`) + `seven_sisters_progression.m4a` (6 pulsating SPB Sisters progression ending on a 6-Sister Tutti chord), indexed in `sonification_examples_index.json` (all rotational spot audio stripped).
- `catalogs/` — `pleiades_members_master.csv` (1,722 Gaia DR3 / TIC v8.2 members), `pleiades_lightcurves_manifest.csv` (3,057 FITS light curves), `uks018_79stars_cbv_metrics.csv`, and `touchscreen_stars.json` (34 verified `UKS 18` pulsators + silent `Maia`).
- `data/` — `k2sc_c04_pleiades_cbvs.fits` (3,470-row, 26-channel MAST-compliant Campaign 4 sawtooth-free CBVs), `k2sc_cbv_calibrated_100.npz` & `k2sc_cbv_calibrated_79.npz`, `k2sc_v2_patches/` (136 fresh DR25 `k2sc` v2.0 runs), and `mast_cache/`.
- `images/` — David Malin AAO/UKST `malin_uks018_srgb_conditioned.jpg` (`UKS 18`), NASA/ESA Hubble `opo0420a`, aligned WISE `PIA13121`, `malin_uks018_wcs.json`, and `refined_display_wcs.json`.
- `figures/` — `uks018_100star_clean_kiosk_preview.png`, `cbv_multistar_gallery_uks18.png`, `cbv_focal_plane_modules_audit.png`, `k2sc_cbv_verification.png`, `tool_comparison_spectrograms.png`, `malin_uks018_grain_audit.png`, and astrometric WCS verifications.
- `reports/` — `k2sc_cbv_execution_adversarial_audit.md`, `k2sc_ensemble_cbv_plan.md`, `k2sc_cbv_adversarial_review.md`, `david_malin_uks018_audit.md`, and `sonification_literature_and_tools.md`.
- `scripts/` — `build_100star_clean_kiosk.py`, `build_cbv_examples_gallery.py`, `build_and_apply_ensemble_cbvs.py`, `adversarial_audit_cbv_execution.py`, `run_k2sc_v2_batch.py`, and `serve_kiosk.py`.
