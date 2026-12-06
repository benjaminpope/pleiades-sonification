# Public Astronomical Imagery of the Pleiades (Messier 45) for an Interactive Touchscreen Sonification Display

This report audits, downloads, and astrometrically verifies high-resolution public images of the Pleiades open star cluster (Messier 45, the Seven Sisters) across NASA, ESA, ESO, NSF NOIRLab, and Australian public astronomy archives. Every downloaded file has been inspected both programmatically—checking pixel dimensions, dynamic range, embedded XMP/EXIF Astronomy Visualization Metadata (AVM), and World Coordinate System (WCS) projections—and visually to confirm framing, orientation, compression quality, and freedom from press-release annotations.

All downloaded images (7 files, 19.81 MB total—well within the 200 MB disk budget) live in [`images/`](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/), indexed by [`image_manifest.json`](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/image_manifest.json) and reproduced via [`fetch_pleiades_images.py`](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/fetch_pleiades_images.py).

## 1. Executive Recommendation

For an interactive public touchscreen at Macquarie University that maps Gaia, K2, and TESS stars onto an immediately recognizable, cleanly licensed backdrop of the Seven Sisters, three downloaded assets form a cohesive, zero-restriction display stack.

- **Primary optical backdrop (default view): NASA / ESA Hubble & Palomar DSS2 (`opo0420a` / `STScI-2004-20`, [`nasa_esa_hubble_dss2_opo0420a.jpg`](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/nasa_esa_hubble_dss2_opo0420a.jpg)).**

  This $4877 \times 3515\text{ px}$ landscape portrait ($1.37^\circ \times 0.99^\circ$ field of view, Public Domain) is the single most recognizable optical image of the Pleiades worldwide. It frames all seven bright sisters from White, Pope et al. (2017) in standard sky orientation (North up, East left) with comfortable dark-sky breathing room ($\ge 11.2\%$ horizontal margin and $\ge 18.2\%$ vertical margin) for touchscreen controls. Because the NASA JPEG omits an embedded AVM block, we solved a 6-parameter TAN WCS directly from the Seven Sisters centroids (isotropic $1.009''/\mathrm{px}$ plate scale; $\mathrm{RMS} = 7.93''$, or $7.86\text{ px}$ across saturated bright-star cores).

- **Wide-halo optical backdrop with turnkey embedded WCS: NSF NOIRLab / Gemini DSS (`gemini0707b`, [`noirlab_dss_gemini0707b.jpg`](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/noirlab_dss_gemini0707b.jpg)).**

  Released under CC BY 4.0 at $4000 \times 4000\text{ px}$ ($9.14\text{ MB}$), this unannotated Digitized Sky Survey $B/R/I$ mosaic embeds a full ICRS J2000 AVM TAN header directly inside its JPEG XMP packet. Its $2.75^\circ \times 2.75^\circ$ field covers all seven bright stars with $\ge 19.0\%$ edge margin plus hundreds of fainter Gaia, K2, and TESS halo members, making it the ideal canvas for a "zoom out to full cluster" mode or for bootstrapping pixel-exact star overlays without external plate-solving.

- **Multi-wavelength infrared cross-fade layer: NASA / JPL-Caltech / UCLA WISE (`PIA13121`, [`nasa_wise_pia13121.jpg`](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/nasa_wise_pia13121.jpg)).**

  At $4007 \times 3061\text{ px}$ ($3.05^\circ \times 2.33^\circ$, Public Domain), WISE renders the cluster's warm interstellar dust cloud in vivid emerald, gold, and crimson ($3.4$, $4.6$, $12$, and $22\,\mu\mathrm{m}$), covering all seven sisters with $\ge 33.3\%$ edge margin. **Crucial implementation catch:** native `PIA13121` carries AVM `Rotation = 180.0°` (South up, East right). Rotating the raster by $180^\circ$—or better, reprojecting via its exact SIN WCS onto the optical TAN grid—aligns the optical and mid-infrared views star-for-star for an interactive wavelength slider.

- **Australian institutional highlight (internal Macquarie pathway): AAO / UKST David Malin `UKS 18`.**

  David Malin's iconic three-colour UK Schmidt Telescope photograph of the Pleiades from Siding Spring Observatory, NSW, is catalogued as **`UKS 18`** (not `UKS 012`, which is NGC 6357 in Scorpius). The AAO-MQ Data Central image portal (`images.datacentral.org.au/malin/UKS/018`) returned "Site Maintenance" during our automated audit, and Malin's historical AAO plates carry institutional AAO/ROE/Malin copyright rather than CC BY 4.0. Because Macquarie University is home to AAO-MQ, Ben can request a clean high-resolution archival master and internal educational exhibition clearance directly from AAO-MQ / David Malin as an Australian-heritage toggle alongside the public-domain primary layer.

The diagram below illustrates how the recommended layers register onto a shared North-up, East-left tangent plane beneath the interactive Gaia/K2/TESS star catalogue.

```mermaid
flowchart LR
    subgraph Sources["Verified Public Image Layers"]
        OPT1["NASA/ESA DSS2 opo0420a\n4877x3515 px | 1.37 x 0.99 deg\nPublic Domain | Fitted TAN WCS"]
        OPT2["NOIRLab/Gemini gemini0707b\n4000x4000 px | 2.75 x 2.75 deg\nCC BY 4.0 | Embedded AVM TAN"]
        IR1["NASA WISE PIA13121\n4007x3061 px | 3.05 x 2.33 deg\nPublic Domain | AVM SIN (Rot 180 deg)"]
        INSET["Optional Detail Insets\nNOIRLab WIYN noao-m45 (Core CCD)\nSpitzer PIA09263 (Core IR)\nHubble opo0036a (IC 349 Merope)"]
    end

    subgraph Align["Astrometric Registration (ICRS J2000)"]
        REPROJ["WCS Reprojection & Orientation Fix\nRotate WISE 180 deg / Reproject SIN -> TAN\nCommon North-Up, East-Left Frame"]
    end

    subgraph UI["Interactive Touchscreen Canvas"]
        BLEND["Optical <-> Mid-IR Cross-Fade Slider\n& Core / Wide-Halo Zoom Toggle"]
        STARS["White, Pope et al. (2017) Seven Sisters\n+ Gaia / K2 / TESS Sonification Markers"]
        FOOTER["Persistent Attribution Bar\n(NASA/ESA, NOIRLab, JPL-Caltech/UCLA)"]
    end

    OPT1 -->|"Default 1.37 deg view"| REPROJ
    OPT2 -->|"Wide 2.75 deg halo view"| REPROJ
    IR1 -->|"180 deg flip + SIN->TAN warp"| REPROJ
    REPROJ -->|"Co-aligned RGB rasters"| BLEND
    INSET -->|"Modal zoom pop-ups"| UI
    STARS -->|"WCS world2pix projection"| BLEND
    BLEND --> FOOTER
```

*Figure 1 (schematic): Recommended multi-wavelength image architecture for the Pleiades sonification touchscreen, isolating WCS reprojection so optical and mid-infrared layers align cleanly beneath interactive star markers.*

## 2. Master Technical & Curatorial Comparison

Every downloaded candidate (top seven rows) and three notable non-downloaded reference releases (bottom three rows) are compared below. Astrometric verification uses the exact ICRS J2000 positions of the Seven Sisters from White, Pope et al. (2017), spanning $\Delta\mathrm{RA}\cos\delta = 0.984^\circ$ ($59.0'$) from Electra to Pleione and $\Delta\mathrm{Dec} = 0.519^\circ$ ($31.1'$) from Merope to Taygeta.

| Asset / ID | Agency & Facility | Licence | Dimensions (px) & Size | WCS Metadata | Native Orientation | Field of View | Covers All 7 Sisters? | Min Edge Margin | Recommended Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [`nasa_esa_hubble_dss2_opo0420a.jpg`](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/nasa_esa_hubble_dss2_opo0420a.jpg) (`opo0420a`) | NASA / ESA / STScI (Palomar DSS2) | Public Domain / CC BY 4.0 | $4877 \times 3515$ ($1.99\text{ MB}$) | Fitted TAN WCS ($\mathrm{RMS}=7.9''$) | North up ($-0.7^\circ$) | $1.37^\circ \times 0.99^\circ$ | **Yes** | $15.6\%$ short-side ($11.2\%$ width) | **Primary optical backdrop** |
| [`noirlab_dss_gemini0707b.jpg`](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/noirlab_dss_gemini0707b.jpg) (`gemini0707b`) | NSF NOIRLab / Gemini (DSS $B/R/I$) | CC BY 4.0 | $4000 \times 4000$ ($9.14\text{ MB}$) | **Embedded XMP AVM** (TAN) | North up ($-0.2^\circ$) | $2.75^\circ \times 2.75^\circ$ | **Yes** | $19.0\%$ | **Wide-halo optical / turnkey WCS** |
| [`nasa_wise_pia13121.jpg`](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/nasa_wise_pia13121.jpg) (`PIA13121`) | NASA / JPL-Caltech / UCLA (WISE) | Public Domain | $4007 \times 3061$ ($1.59\text{ MB}$) | AstroPix AVM (SIN) | **South up ($180.0^\circ$)** | $3.05^\circ \times 2.33^\circ$ | **Yes** | $33.3\%$ | **Mid-IR toggle (rotate $180^\circ$)** |
| [`noirlab_wiyn_noao_m45.jpg`](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/noirlab_wiyn_noao_m45.jpg) (`noao-m45`) | NSF NOIRLab / KPNO (WIYN 0.9-m CCD) | CC BY 4.0 | $4000 \times 2920$ ($2.94\text{ MB}$) | **Embedded XMP AVM** (TAN) | **North right ($-90.7^\circ$)** | $1.14^\circ \times 0.84^\circ$ | **No** (crops Atlas & Pleione) | $-28.1\%$ | Core optical detail inset only |
| [`nasa_spitzer_pia09263.jpg`](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/nasa_spitzer_pia09263.jpg) (`PIA09263` / `ssc2007-07a1`) | NASA / JPL-Caltech (Spitzer IRAC+MIPS) | Public Domain | $2855 \times 2855$ ($0.74\text{ MB}$) | AstroPix AVM (TAN) | **North left-down ($+101.8^\circ$)** | $0.97^\circ \times 0.97^\circ$ | **No** (Pleione off bottom) | $-0.9\%$ | Core IR filament inset only |
| [`eso_brunier_b11.jpg`](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/eso_brunier_b11.jpg) (`b11`) | ESO / S. Brunier (AU Strategic Partner) | CC BY 4.0 | $1574 \times 1377$ ($0.66\text{ MB}$) | None | Wide skyscape | $>10^\circ$ (cluster $\sim 150\text{ px}$) | Yes (tiny) | N/A | Not recommended (too zoomed out) |
| [`eso_ukidss_poss_eso0626b.jpg`](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/eso_ukidss_poss_eso0626b.jpg) (`eso0626b`) | ESO / UKIDSS & POSS Schmidt | CC BY 4.0 | $2444 \times 1821$ ($2.75\text{ MB}$) | None | North up (collage) | Annotated figure | Yes (with boxes) | N/A | Not recommended (overlay callouts) |
| *AAO / David Malin `UKS 18`* *(not downloaded)* | AAO-MQ / UKST, Siding Spring, NSW | Institutional Copyright (AAO/ROE/Malin) | Archival master via AAO-MQ | None publicly | North up | Wide-field Schmidt plate | Yes | Generous | Request internally via AAO-MQ |
| *Hubble WFPC2 `opo0036a`* *(not downloaded)* | NASA / ESA Hubble (IC 349 near Merope) | Public Domain / CC BY 4.0 | $645 \times 724$ | Embedded AVM (TAN) | North $-12.9^\circ$ | $0.49' \times 0.55'$ | **No** (single nebula) | N/A | Merope close-up pop-up inset |
| *ROSAT PSPC X-ray* *(not downloaded)* | MPE / NASA HEASARC (ROSAT) | Public Domain | $\sim 512 \times 512$ | FITS archive | North up | $\sim 1.8^\circ$ | Yes | Modest | Optional translucent X-ray overlay |

## 3. Astrometric & Visual Verification

To avoid trusting catalogue descriptions or visual guesswork, [`fetch_pleiades_images.py`](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/fetch_pleiades_images.py) parses embedded XMP packets for AVM WCS keywords, projects all seven White, Pope et al. (2017) coordinates onto pixel space via `astropy.wcs`, tests both bottom-up FITS and top-down image $y$-axis conventions against local bright-star peak luminance, and renders a 4-panel verification mosaic.

![Seven Sisters WCS coverage verification across the four primary optical and infrared candidates](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/wcs_coverage_verification.png)

*Figure 2: Astrometric verification generated by [`fetch_pleiades_images.py`](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/fetch_pleiades_images.py) ([`wcs_coverage_verification.png`](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/wcs_coverage_verification.png)). Yellow circles mark WCS-projected positions of the Seven Sisters; dashed cyan rectangles mark an $8\%$ touchscreen UI safe margin. Panels 1–3 confirm bullseye astrometric alignment and generous framing for `opo0420a`, `gemini0707b`, and WISE `PIA13121` (rotated $180^\circ$ to North up); Panel 4 confirms that `noao-m45` crops Atlas and Pleione off the top edge.*

Three quantitative findings from this inspection directly shape our recommendations:

- **FITS bottom-up convention confirmed across every AVM dataset.** In `gemini0707b`, `noao-m45`, `PIA13121`, and `PIA09263`, mapping 1-based FITS $y$ to 0-based top-down image rows via $y_{\mathrm{img}} = H - y_{\mathrm{FITS}}$ yields mean local stellar peak luminance of $248.6$–$255.0 / 255$ across the in-frame sisters, versus $133.6$–$236.8$ under top-down $y$. Any frontend JavaScript/WebGL overlay consuming `avm_wcs` from [`image_manifest.json`](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/image_manifest.json) must preserve this bottom-up $y$-flip.

- **Exact crop failure on `noao-m45` and `PIA09263`.** Although `noao-m45` looks superficially wide enough ($1.14^\circ \times 0.84^\circ$), its $-90.7^\circ$ rotation aligns Right Ascension along the *shorter* $0.84^\circ$ ($50.1'$) vertical axis, which is narrower than the $59.0'$ East–West span of the Seven Sisters. As a result, Atlas lands at $y = -805.6\text{ px}$ and Pleione at $y = -820.0\text{ px}$—completely off the top of the $4000 \times 2920\text{ px}$ frame. Similarly, Spitzer `PIA09263` ($0.97^\circ \times 0.97^\circ$, rotated $+101.8^\circ$) places Pleione just outside its bottom rim ($y = 2880.0\text{ px}$ vs height $2855\text{ px}$) and squeezes Electra and Atlas within $0.9\%$–$1.4\%$ of the border.

- **Compression headroom on `opo0420a`.** NASA Science's $4877 \times 3515\text{ px}$ JPEG rendition ([`nasa_esa_hubble_dss2_opo0420a.jpg`](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/nasa_esa_hubble_dss2_opo0420a.jpg)) is $1.99\text{ MB}$ with zero black clipping (`black_clipped_frac = 0.0`) and clean dynamic range (`luma_median = 42.3`, `luma_p99 = 163.8`). If 1:1 inspection on a physical 4K display ever reveals subtle JPEG blockiness in the faintest Merope tendrils, the official NASA Science archive hosts the lossless $49.06\text{ MB}$ archival TIFF (`STScI-01EVVEYWX1TA3MGBK5F6EFQVGQ.tif`) at the same URL, which can be re-encoded to a high-quality PNG or Q95 JPEG on demand.

## 4. Source-by-Source Audit Across Priority Agencies

### 4.1 Public Australian Sources (AAO-MQ, Siding Spring, ANU, CSIRO, ICRAR)

Because this installation represents Macquarie University—institutional home of Australian Astronomical Optics (AAO-MQ)—establishing the exact status of Australian public imagery of the Pleiades was a first-order priority.

- **AAO / UK Schmidt Telescope (Siding Spring Observatory, NSW) — David Malin's `UKS 18`.** David Malin's celebrated true-colour photographic synthesis of Messier 45 was constructed from red, green, and blue glass plates exposed by Malcolm Hartley in October and December 1983 on the 1.2-metre UK Schmidt Telescope (UKST) at Siding Spring Observatory, Coonabarabran. Two archival facts are worth flagging explicitly: first, its official catalogue ID is **`UKS 18`** (the frequently cited `UKS 012` is instead the emission/reflection nebula NGC 6357 in Scorpius); second, the AAO-MQ Data Central Malin gallery (`https://images.datacentral.org.au/malin/UKS/018`, linked directly from `davidmalin.com`) returned a **"Site Maintenance"** page (and HTTP 404 on image subpaths) throughout our audit. Furthermore, NOIRLab's public archive hosts Malin's Orion Nebula plate (`M42-AAO-Malin-Optical`), but does *not* host `UKS 18`. Crucially, historical AAO/David Malin plates are protected by institutional copyright (Australian Astronomical Observatory / Royal Observatory Edinburgh / David Malin) rather than CC BY 4.0; while non-commercial academic display is generally accommodated with credit, we intentionally avoided scraping unauthorized third-party copies. Given Ben's affiliation at Macquarie University, requesting the archival master directly from AAO-MQ Data Central or Dr. Malin is straightforward and would make a prized Australian-heritage layer.

- **Why southern Australian optical and radio surveys do not provide an M45 backdrop.** Messier 45 sits in the northern celestial hemisphere at $\mathrm{Dec} = +24.1^\circ$. ANU's 1.3-metre SkyMapper Southern Sky Survey at Siding Spring Observatory covers $\mathrm{Dec} < +2^\circ$, leaving the Pleiades well outside its northern declination limit. Australian radio facilities such as CSIRO's ASKAP (RACS at 888 MHz) and ICRAR's MWA (GLEAM) can reach $+24^\circ$ at lower elevation, but young B-type Pleiades stars and dust reflection nebulae are faint in radio continuum and do not yield an optical-style outreach cluster map.

- **Australia's ESO Strategic Partnership.** Australia is an official Strategic Partner of the European Southern Observatory (ESO), meaning ESO's CC BY 4.0 outreach archive (audited below) is directly aligned with Australian astronomy branding, even though ESO's northern-sky Pleiades holdings are limited.

### 4.2 NASA & ESA/Hubble

- **Wide-field optical composite (`opo0420a` / `STScI-2004-20`, downloaded).** Released in June 2004 to accompany the Hubble Fine Guidance Sensor parallax measurement of the Pleiades (~440 light-years; Soderblom et al. 2005), this composite was built from Digitized Sky Survey 2 blue and red photographic plates taken with the Palomar Observatory 48-inch Samuel Oschin Schmidt Telescope. Note that `heic0414`—sometimes conflated with the 2004 Pleiades release—is actually ESA/Hubble's Cat's Eye Nebula (NGC 6543) release; the official ESA/Hubble Pleiades wide-field ID is `opo0420a` ($3000 \times 2400\text{ px}$ on `esahubble.org`, $4877 \times 3515\text{ px}$ on `science.nasa.gov`).

- **Why native Hubble Space Telescope pointings cannot serve as cluster maps.** Hubble's imaging cameras span only a few arcminutes—tiny compared to the $\sim 1.5^\circ$ Pleiades cluster. For example, ESA/Hubble's famous `opo0036a` (*Ghostly Reflections in the Pleiades*, WFPC2) images Barnard's Merope Nebula (IC 349) across just $0.49' \times 0.55'$ ($645 \times 724\text{ px}$). It is an evocative pop-up inset when a visitor taps Merope, not a full-cluster canvas.

- **ESA Gaia and XMM-Newton.** ESA's Gaia mission underpins the astrometric membership and 3D kinematics of the cluster (`cosmos.esa.int/web/gaia/`), while XMM-Newton has mapped coronal X-ray emission in young Pleiades dwarfs; however, neither agency hosts a dedicated, high-resolution, unannotated multi-colour outreach portrait of M45 comparable to `opo0420a` or `gemini0707b`.

### 4.3 NSF NOIRLab (KPNO & Gemini Observatory)

NOIRLab's CC BY 4.0 archive turned out to be the richest source of **embedded AVM WCS** Pleiades imagery, with five distinct entries audited via AstroPix and `noirlab.edu`:

- **`gemini0707b` (downloaded — strongly recommended secondary optical layer).** Produced by Inseok Song from DSS $B$, $R$, and $I$ plates for a 2007 Gemini Observatory release on colliding planet embryos around HD 23514, the `publicationjpg` file is completely unannotated ($4000 \times 4000\text{ px}$, $9.14\text{ MB}$), oriented North up / East left (`Rotation = -0.20°`), and carries a verified embedded AVM TAN header spanning $2.75^\circ \times 2.75^\circ$.

- **`noao-m45` (downloaded — inset only).** T. A. Rector and R. Cool's WIYN 0.9-metre Mosaic I $B/V/I$ CCD image ($4000 \times 2920\text{ px}$ publication JPEG from a $9700 \times 7080\text{ px}$ master) delivers far cleaner modern CCD star profiles than Schmidt plates, with zero circular Palomar reflection haloes and razor-sharp blue dust filaments. Unfortunately, as Figure 2 proves, its $-90.7^\circ$ rotation and $68.7' \times 50.1'$ field crop Atlas and Pleione completely off-frame.

- **Other NOIRLab entries (inspected via AVM, not downloaded).** Both `noao-02461` (KPNO 4-m Mayall archival plate, $55.8' \times 44.9'$, centred at $\mathrm{RA} = 56.45^\circ$) and `noao0315a` (WIYN 0.9-m, $57.5' \times 45.4'$, centred at $\mathrm{RA} = 56.38^\circ$) miss Atlas and Pleione on the eastern side, while `noao-m45denton` (Kitt Peak Visitor Center, $2.18^\circ \times 1.47^\circ$) is too low-resolution ($1438 \times 968\text{ px}$) for a large touchscreen.

### 4.4 European Southern Observatory (ESO)

Because ESO's Chilean observatories (Paranal, La Silla, Chajnantor) sit at $\sim -24^\circ$ to $-29^\circ$ latitude, northern Messier 45 culminates low in the northern sky, so ESO's CC BY 4.0 archive features M45 mainly in observatory nightscapes rather than deep-sky mosaics. We downloaded and visually inspected ESO's two most cluster-focused releases:

- **`b11` (*The Pleiades*, ESO/S. Brunier, downloaded).** Despite its title, visual inspection shows an ultra-wide $>10^\circ$ starfield at $1574 \times 1377\text{ px}$ in which the entire Pleiades cluster occupies roughly $150 \times 150\text{ px}$ in the upper-right quadrant—unusable as an interactive cluster map.

- **`eso0626b` (*Brown Dwarf Candidates in the Pleiades Cluster*, ESO/UKIDSS & POSS, downloaded).** A clean optical POSS cluster view occupies the left panel, but white borders, three zoom insets, and callout leader lines are baked into the image (`saturated_pixel_frac = 12.4%` from the white margin).

- **`pleiades-ch17-bardon-cc` (*California Nebula and the Pleiades*, Zdeněk Bardon/ESO, audited only).** Covers $22.0^\circ \times 14.1^\circ$ ($1320' \times 848'$), rotated $75.3^\circ$—wonderful for wide Taurus constellation context, not a cluster backdrop.

### 4.5 NASA Multi-Wavelength Infrared & High-Energy Archives (WISE, Spitzer, ROSAT)

Our audit caught two catalogue-ID mismatches worth recording cleanly so future scripts never fetch the wrong object: `PIA13126` is WISE's Rosette Nebula (not the Pleiades), `PIA09260` is a Mars Exploration Rover *Spirit* dust devil, and `ssc2007-02a` is a gas-giant artist concept. The true NASA Pleiades infrared releases are:

- **WISE `PIA13121` / `WISE2010-025` (*Seven Sisters Get WISE*, downloaded — recommended IR toggle).** At $4007 \times 3061\text{ px}$ ($3.05^\circ \times 2.33^\circ$, Public Domain), this four-band mid-infrared mosaic ($3.4$, $4.6$, $12$, and $22\,\mu\mathrm{m}$) reveals the warm dust cloud sweeping through the cluster with dramatic contrast against the blue optical reflection nebula. Remember to apply a **$180^\circ$ rotation** (or SIN-to-TAN WCS warp) to bring it into North-up, East-left alignment.

- **Spitzer `PIA09263` / `ssc2007-07a1` (*The Seven Sisters Pose for Spitzer*, downloaded — core IR inset).** Combining IRAC ($4.5$, $8.0\,\mu\mathrm{m}$) and MIPS ($24\,\mu\mathrm{m}$) across $2855 \times 2855\text{ px}$ ($0.97^\circ \times 0.97^\circ$, Public Domain), Spitzer resolves Tennyson's "fireflies tangled in a silver braid" at $1.22''/\mathrm{px}$—twice WISE's angular resolution—but its $0.97^\circ$ square rotated $+101.8^\circ$ just clips Pleione ($y = 2880\text{ px}$). Its four-band IRAC sibling `PIA09262` / `ssc2007-07b1` (*Pink Pleiades*) shares the identical footprint.

- **ROSAT PSPC X-ray (optional future overlay).** NASA/MPE's public-domain ROSAT PSPC X-ray image of the Pleiades ($\sim 512 \times 512\text{ px}$) illustrates how rapidly rotating, magnetically active young K/M dwarfs outshine the hot B-type Seven Sisters in coronal X-rays. It is far too coarse for a standalone backdrop, but could work well as an optional translucent false-colour layer in a future "Magnetic Activity / X-ray" mode.

## 5. Attribution Strings & Licence Compliance Checklist

All three recommended touchscreen layers carry clear, irrevocable public-use permissions requiring zero commercial or non-commercial royalty negotiations. Place the following verbatim credits in the touchscreen footer or information drawer depending on the active layer:

- **Primary Optical (`opo0420a`):** `Image credit: NASA, ESA, AURA/Caltech, Palomar Observatory (Public Domain / CC BY 4.0).`

- **Wide-Halo Optical (`gemini0707b`):** `Image credit: Inseok Song / Digitized Sky Survey / NSF NOIRLab / Gemini Observatory (CC BY 4.0).`

- **Mid-Infrared Toggle (`PIA13121`):** `Image credit: NASA / JPL-Caltech / UCLA (WISE; Public Domain).`

- **Optional Core Insets (if enabled):**
  - WIYN 0.9-m (`noao-m45`): `NOIRLab / NSF / AURA / T. A. Rector (University of Alaska Anchorage), R. Cool (University of Arizona) and WIYN (CC BY 4.0).`
  - Spitzer (`PIA09263`): `NASA / JPL-Caltech / J. Stauffer (SSC/Caltech) (Public Domain).`
  - AAO / UKST (`UKS 18`, pending internal Macquarie / AAO-MQ clearance): `© Anglo-Australian Observatory / Royal Observatory Edinburgh; photograph by David Malin from UK Schmidt Telescope plates.`
