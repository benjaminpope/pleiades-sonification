# David Malin AAO / UKST Pleiades (`UKS 18` & `UKS 18a`) Provenance & WCS Audit

## 1. Executive Summary

We exhaustively searched institutional archives, mirrors, and Internet Archive Wayback Machine snapshots to recover the cleanest, highest-resolution publicly accessible copies of David Malin's iconic 1983 UK Schmidt Telescope (UKST) three-colour photograph of the Pleiades (`UKS 18`, Messier 45) and its wide-field companion (`UKS 18a`).

Although the live legacy endpoint `images.datacentral.org.au/malin/UKS/018` currently returns HTTP 404, the Internet Archive preserved the official March 2019 Data Central AAO Image Archive pages and direct `?img` JPEG payloads for both `UKS 18` and `UKS 18a` at `1000 × 800` px—substantially higher resolution and cleaner dynamic range than every other public mirror found online (classic `aao.gov.au`, NASA APOD, SEDS Messier, and the FETTU web preview).

We verified both images visually, converted the embedded Adobe RGB (1998) ICC profile of `UKS 18` to standard sRGB with zero spatial resampling, solved sub-pixel 6-parameter gnomonic (`TAN`) WCS models against unsaturated Gaia DR3 Pleiades members, and confirmed that all seven White, Pope et al. (2017) Seven Sisters sit well inside the frame with generous margins and sub-fifth-pixel astrometric accuracy.

### Deliverable Files

- [malin_uks018_north_up_east_left.jpg](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/malin_uks018_north_up_east_left.jpg) — Primary `1000 × 800` px sRGB display copy of `UKS 18`, verified North-up and East-left (`PA = +0.787°`, zero resampling blur).

- [malin_uks018_datacentral_1000x800.jpg](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/malin_uks018_datacentral_1000x800.jpg) — Untouched archival `1000 × 800` px JPEG of `UKS 18` (268.6 KB, `sha256` prefix `618b38cecae1`, Adobe RGB 1998 ICC profile and verbatim AAO plate header comment intact).

- [malin_uks018a_datacentral_1000x800.jpg](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/malin_uks018a_datacentral_1000x800.jpg) — Untouched archival `1000 × 800` px wide-field companion `UKS 18a` (330.8 KB, `sha256` prefix `094ca260865f`, `199.5' × 159.6'` FOV).

- [malin_uks018_wcs.json](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/malin_uks018_wcs.json) — Exact `TAN` WCS parameters (compatible with the touchscreen frontend's pure-JS gnomonic projection and [refined_display_wcs.json](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/refined_display_wcs.json)) for `UKS 18` (sRGB and raw) and `UKS 18a`, plus pixel coordinates of all seven Sisters and full provenance metadata.

- [malin_uks018_wcs_verification.png](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/malin_uks018_wcs_verification.png) — Five-panel astrometric verification diagnostic figure showing the Seven Sisters, 98 unsaturated Gaia DR3 reference stars, magnified residual quiver field, $\Delta X/\Delta Y$ scatter, radial error histogram, and four `25 × 25` px zoomed star crosshairs.

- [find_david_malin_pleiades.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/find_david_malin_pleiades.py) — Reproducible acquisition, colour-management, blind WCS bootstrap, sub-pixel least-squares refinement, and diagnostic plotting script.

---

## 2. Exhaustive Archive Reconnaissance

We queried the Internet Archive Wayback Machine (both CDX index and dated `id_` snapshots across 2008–2019), NASA APOD (`apod.nasa.gov` and `assets.science.nasa.gov`), the SEDS Messier Database (`messier.seds.org`), the IYA2009 *From Earth to the Universe* (FETTU) exhibition archive (`fromearthtotheuniverse.org`), Wikimedia Commons API, Royal Observatory Edinburgh (`roe.ac.uk`), `davidmalin.com`, `pleiade.org`, and Swinburne COSMOS.

| Rank | Source & Archive | Catalogue ID | Dimensions (px) | Size | Cleanliness & Notes | Provenance URL |
| ---: | :--- | :--- | :---: | ---: | :--- | :--- |
| **1** | **Data Central AAO Image Archive (Wayback, Mar 2019)** | **`UKS 18`** | **`1000 × 800`** | **268.6 KB** | **Selected primary.** Unclipped star cores, Adobe RGB 1998 ICC profile, verbatim plate comment, subtle translucent AAO logo in lower-right corner (well clear of all Sisters). | `https://web.archive.org/web/20190323195138id_/https://images.datacentral.org.au/malin/UKS/018?img` |
| **2** | **Data Central AAO Image Archive (Wayback, Mar 2019)** | **`UKS 18a`** | **`1000 × 800`** | **330.8 KB** | **Selected wide-field companion.** Wider `3.32° × 2.66°` crop of the same UKST plate set with subtle lower-right AAO logo. | `https://web.archive.org/web/2id_/https://images.datacentral.org.au/malin/UKS/018a?img` |
| 3 | Classic AAO Website (Wayback, 2012) | `UKS 18` | `600 × 480` | 83.3 KB | Lower resolution; bold white `© Australian Astronomical Observatory` text strip baked across lower-right edge. | `https://web.archive.org/web/20120101id_/http://www.aao.gov.au/images/image/uks018.jpg` |
| 4 | Classic AAO Website (Wayback, 2012) | `UKS 18a` | `600 × 480` | 106.5 KB | Lower-resolution wide-field scan with baked-in white copyright text. | `https://web.archive.org/web/20120101id_/http://www.aao.gov.au/images/image/uks018a.jpg` |
| 5 | NASA APOD (2002 Dec 1) | `UKS 18` | `600 × 444` | 74.9 KB | Slightly cropped vertically relative to `UKS 18`; older web JPEG compression. | `https://assets.science.nasa.gov/content/dam/science/cds/apod/apod/2002/december/pleiades_aao_big.jpg` |
| 6 | SEDS Messier Database (HTTP) | `UKS 18` | `567 × 468` | 75.2 KB | Clipped white stellar cores and two-line black copyright banner baked along the bottom edge. | `http://www.messier.seds.org/Jpg/m45.jpg` |
| 7 | FETTU Exhibition Preview (Wayback) | `UKS 18` | `500 × 375` | 80.2 KB | Clean unwatermarked crop, but low resolution; the linked 86.4 MB master `Zipper/Pleiades.zip` returns HTTP 401 (restricted to registered IYA2009 exhibition organizers). | `https://web.archive.org/web/2id_/http://www.fromearthtotheuniverse.org/cap_DMI/pleiades.jpg` |
| 8 | Classic AAO (2008) & SEDS Wide | `UKS 18` / `18a` | `410 × 330` | 39–47 KB | Legacy web thumbnail resolution. | `http://www.messier.seds.org/Pics/More/m45w_uks.jpg` |
| 9 | NASA APOD (1996 Sep 3 & 1998 Oct 25) | `UKS 18` | `340 × 272` | 66.2 KB | 8-bit GIF, tiny resolution. | `https://assets.science.nasa.gov/content/dam/science/cds/apod/apod/1998/october/pleiades_uks.gif` |
| — | Wikimedia Commons / ROE / Swinburne COSMOS | — | — | — | Not hosted publicly on Wikimedia Commons (non-free AAO copyright); legacy `roe.ac.uk` and `astronomy.swin.edu.au` paths retired. | — |

---

## 3. Photographic Provenance & Colour Management

The archival JPEG comment and Dublin Core metadata extracted from `https://web.archive.org/web/20190318122222id_/https://images.datacentral.org.au/malin/UKS/018` confirm the exact photographic history of `UKS 18`:

- **Telescope & Observatory**: 1.2-metre UK Schmidt Telescope (UKST), Siding Spring Observatory, New South Wales, Australia (jointly operated by the Royal Observatory, Edinburgh and the Anglo-Australian Observatory).

- **Glass Photographic Plates & Filters**: Three monochrome glass plates exposed in **October 1983 (Green/V)** and **December 1983 (Blue, Red)**—specifically **`B8960`** (`IIa-O` emulsion / `GG 385` filter, 30 min), **`V8826`** (`IIa-D` / `GG 495`, 30 min), and **`R8935`** (`098-04` / `RG 630`, 40 min)—combined by David Malin using his three-colour additive darkroom process on **17 August 1984**.

- **Colour Profile Correction**: The raw Data Central JPEG carries an embedded **Adobe RGB (1998)** ICC profile (exported from Adobe Photoshop CS5 from slice `uks018_85`). Unmanaged browsers or canvas contexts that assume sRGB would render Adobe RGB slightly desaturated. Using `PIL.ImageCms`, we converted `malin_uks018_datacentral_1000x800.jpg` cleanly to standard **sRGB** (saved as [malin_uks018_north_up_east_left.jpg](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/malin_uks018_north_up_east_left.jpg) at JPEG quality 95, `4:4:4` chroma subsampling) without altering pixel geometry.

---

## 4. Astrometric `TAN` WCS Solution & Verification

Both `UKS 18` and `UKS 18a` were solved blindly from scratch using [pleiades_members_master.csv](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/catalogs/pleiades_members_master.csv) via a two-stage pipeline:

1. **Blind Pair-Matching Bootstrap**: Detecting the 28 brightest stellar cores in the image (masking the bottom-right AAO emblem) and matching pairwise vectors against the 18 brightest catalogued Pleiades stars across both parities. This matched **16/16** brightest stars on `UKS 18` and **15/16** on `UKS 18a`, immediately establishing astronomical parity ($\det(\mathrm{CD}) < 0$, East-left and North-up).

2. **Two-Pass Sub-Pixel `TAN` Refinement**: Measuring local background-subtracted `5 × 5` px centroids on isolated, unsaturated Gaia DR3 Pleiades members ($7.5 \le G \le 13.8$, excluding stars within 42 px of saturated $G < 6$ halation rings and crowded pairs within 6 px), then fitting the 6-parameter gnomonic WCS (`CRVAL1`, `CRVAL2`, `CD1_1`, `CD1_2`, `CD2_1`, `CD2_2`) with Huber (`soft_l1`) outlier rejection followed by linear least squares.

Because `UKS 18` is already oriented North-up and East-left to within **`+0.787°`**, keeping the native pixel grid avoids interpolation blur while the `CD` matrix captures the exact plate roll to sub-millidegree precision.

### WCS Accuracy Summary

| Metric | `UKS 18` (sRGB Display) | `UKS 18` (Archival Raw) | `UKS 18a` (Wide Field) |
| :--- | :---: | :---: | :---: |
| Pixel dimensions | `1000 × 800` | `1000 × 800` | `1000 × 800` |
| Tangent point (`CRVAL`, deg) | `(56.75069, 24.14949)` | `(56.75070, 24.14948)` | `(56.82665, 24.13224)` |
| Reference pixel (`CRPIX`, 1-based) | `(500.5, 400.5)` | `(500.5, 400.5)` | `(500.5, 400.5)` |
| Mean pixel scale ($\mathrm{arcsec\,px}^{-1}$) | `6.611` | `6.611` | `11.969` |
| Field of view (arcmin) | `110.1' × 88.2'` | `110.1' × 88.2'` | `199.5' × 159.6'` |
| Orientation (`PA` of image up) | `+0.787°` (N-up, E-left) | `+0.787°` (N-up, E-left) | `+0.625°` (N-up, E-left) |
| Unsaturated Gaia DR3 inliers ($N$) | 98 | 98 | 137 |
| Radial RMS residual | **0.172 px (`1.14"`)** | **0.160 px (`1.06"`)** | **0.250 px (`2.99"`)** |
| Median radial residual | **0.121 px (`0.80"`)** | **0.114 px (`0.76"`)** | **0.147 px (`1.76"`)** |
| Max inlier residual | 0.613 px | 0.592 px | 0.956 px |
| Pure-JS TAN vs `astropy.wcs.WCS` max diff | $1.21 \times 10^{-11}\,\mathrm{px}$ | $1.85 \times 10^{-11}\,\mathrm{px}$ | $8.12 \times 10^{-12}\,\mathrm{px}$ |

*Proper-motion epoch note*: The UKST glass plates were exposed at mean epoch $\approx 1983.9$, roughly 32.1 years before Gaia DR3 (J2016.0). Over 32.1 years, the Pleiades' shared bulk proper motion ($\mu_{\alpha^*} \approx +20.0\,\mathrm{mas\,yr}^{-1}$, $\mu_\delta \approx -45.5\,\mathrm{mas\,yr}^{-1}$) amounts to $\approx 1.59''$ ($\approx 0.24\,\mathrm{px}$ on `UKS 18`). Because all Pleiades members move together, fitting `CRVAL` directly against [pleiades_members_master.csv](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/catalogs/pleiades_members_master.csv) absorbs the uniform cluster proper motion into the tangent point, ensuring that Gaia-catalogue star overlays in the touchscreen app land on the exact 1983 plate centroids to `0.17 px` RMS.

### Seven Sisters Framing Verification (`UKS 18`)

All seven White, Pope et al. (2017) Seven Sisters lie comfortably inside the `1000 × 800` px frame with at least `227.8 px` (`25.1'`) clearance from every edge and complete separation from the lower-right AAO emblem (`x > 800`, `y > 690`):

| Star | RA (deg) | Dec (deg) | `UKS 18` `(x, y)` (px) | Edge Margin (px) | Inside Frame |
| :--- | ---: | ---: | :---: | ---: | :---: |
| **Alcyone** ($\eta$ Tau) | 56.871250 | +24.104944 | `(439.2, 422.8)` | 377.2 | Yes |
| **Atlas** (27 Tau) | 57.290667 | +24.053222 | `(230.1, 447.3)` | 230.1 | Yes |
| **Electra** (17 Tau) | 56.219000 | +24.113139 | `(763.7, 422.7)` | 236.3 | Yes |
| **Maia** (20 Tau) | 56.456796 | +24.367541 | `(647.0, 282.9)` | 282.9 | Yes |
| **Merope** (23 Tau) | 56.581608 | +23.948359 | `(582.2, 510.1)` | 289.8 | Yes |
| **Taygeta** (q Tau) | 56.302167 | +24.467083 | `(724.3, 229.7)` | 229.7 | Yes |
| **Pleione** (28 Tau) | 57.296833 | +24.136500 | `(227.8, 402.0)` | 227.8 | Yes |

The diagnostic verification figure ([malin_uks018_wcs_verification.png](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/images/malin_uks018_wcs_verification.png)) confirms isotropic, random sub-quarter-pixel residuals with no unmodelled optical distortion across the full field.

---

## 5. Copyright, Attribution & Upgrading to the Internal AAO-MQ Master Scan

- **Required Credit Line**: `© Australian Astronomical Observatory (AAO) / Royal Observatory, Edinburgh. Three-colour photograph from UK Schmidt Telescope plates by David Malin (UKS 18).`

- **Usage Guidance**: Unlike NASA/ESA Hubble or WISE press imagery, David Malin's AAO plates are **not** public-domain or Creative Commons works; they remain copyright of the Australian Astronomical Observatory (now Australian Astronomical Optics, Macquarie University) and David Malin. Non-commercial Macquarie University / AAO-MQ educational outreach and institutional exhibition use should carry the full credit above and obtain routine internal clearance from AAO-MQ / David Malin Images before public installation.

- **Path to Full 4K / Print-Resolution Master Scan Inside Macquarie University**: Inspecting the archived Data Central HTML control panel revealed that the `1000 × 800` px preview was generated at the archive's default `imScale = 10.0%` setting from the underlying Photoshop master scan (`uks018_85`). Because Data Central and Australian Astronomical Optics are hosted at **Macquarie University**, Ben's team can request the full-resolution uncompressed `uks018` master scan directly from AAO-MQ / Data Central colleagues for the final 4K kiosk display—and re-running [find_david_malin_pleiades.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/find_david_malin_pleiades.py) on that master file will automatically produce a drop-in sub-pixel `TAN` WCS in seconds.
