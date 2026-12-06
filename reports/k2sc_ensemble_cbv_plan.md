# Adversarially Audited Plan: Sawtooth-Free `K2SC` Ensemble CBVs & `lightkurve` Calibration for Campaign 4 Pleiades Photometry

This plan synthesizes the architecture and prototype benchmark by a first **Gemini 4 Carbon** agent ([verify_k2sc_cbv_prototype.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/verify_k2sc_cbv_prototype.py)) together with an independent stress-test audit by a second **Gemini 4 Carbon** referee ([adversarial_audit_k2sc_cbv.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/adversarial_audit_k2sc_cbv.py); full referee report at [k2sc_cbv_adversarial_review.md](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/reports/k2sc_cbv_adversarial_review.md)). Every FITS column identity, matrix equation, `lightkurve` 2.6.0 class contract, failure-mode fix, and [k2sc](file:///Users/benpope/code/k2sc) v2.0 runtime number below has been verified numerically in `pyquick`.

---

## 1. How Many K2 Pleiades Stars Fall Inside David Malin's `UKS 18` FOV?

Projecting all 1,722 bona fide Pleiades members ([pleiades_members_master.csv](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/catalogs/pleiades_members_master.csv)) through our $0.17\,\mathrm{px}$-RMS `TAN` WCS onto David Malin's $1000 \times 800\,\mathrm{px}$ `UKS 18` frame ($110.1' \times 88.2' = 1.84^\circ \times 1.47^\circ$) gives **503 total cluster members** (**479** with a $\ge 14\,\mathrm{px}$ edge buffer; 7 fall over the lower-right AAO reticle emblem):

- **Pleiades members in `UKS 18` with K2 light curves**: **389 stars** (**374** inside the $\ge 14\,\mathrm{px}$ safe margin)—comprising all **7** White, Pope et al. (2017) `HLSP_HALO` Sisters plus **382** `HLSP_K2SC` targets (183 have *both* K2 and TESS; 206 have K2 only).

- **Members in `UKS 18` with TESS-only light curves**: **76 stars** (missed a K2 C4 target mask, bringing K2 $\cup$ TESS to **465 stars**; 38 faint members have neither). *(For comparison, Malin's wide-field `UKS 18a`, $199.5' \times 159.6'$, frames 930 members, 640 with K2.)*

> [!TIP]
> **Recommended Touchscreen Inclusion Tier (`G <= 15.5`, $N = 181$ K2 stars)**: All 913 K2 C4 stars should be included when **learning** the focal-plane CBVs, but on the `UKS 18` visual display, stars fainter than $G \approx 15.5$ (late-M dwarfs with $B \sim 18\text{–}22$) fall below the contrast floor of Malin's 1983 RGB glass-plate print—so Sky Blue circles appear to float on blank sky while close pairs ($< 12\,\mathrm{px}$) jump $4\times$:

| Candidate `UKS 18` Touchscreen Selection Cut | K2 Stars Included | Median Nearest-Neighbour Spacing ($1000\times 800\,\mathrm{px}$) | Crowded Pairs ($< 12\,\mathrm{px}$) | Visual & Sonification Ergonomics |
| :--- | :---: | :---: | :---: | :--- |
| **Bright B/A/F/G/early-K (`G <= 12.0`)** | 93 | $40.7\,\mathrm{px}$ | 4 | Zero crowding; misses K/M fast rotators. |
| **Prominent Plate Stars (`G <= 14.0`)** | 137 | $37.3\,\mathrm{px}$ | 13 | Every circle frames a bright stellar core; very clean walk-up overview. |
| **Recommended Default: Visible Cores (`G <= 15.5`)** | **181** | **$27.8\,\mathrm{px}$** | **24** | **Sweet spot**: reaches early-M dwarfs still visible on `UKS 18`; **181 / 181 ($100\%$)** have either a Rebull et al. (2016a) $P_{\mathrm{rot}}$ or $\mathrm{SNR} \ge 10$ variability. |
| **All Rebull-Periodic K2 Members** | 318 | $20.7\,\mathrm{px}$ | 70 | Best if paired with pinch-to-zoom (`G <= 15` at $1\times$, faint M dwarfs at $2\text{–}3\times$ zoom). |
| **All In-FOV K2 Members (`G <= 20.1`)** | 389 (374 padded) | $18.7\,\mathrm{px}$ | 102 | Complete K2 sample, but ~200 faint M dwarfs sit on visually empty plate background. |

*(Note: among the 76 TESS-only members in `UKS 18`, 19 bright stars have $G \le 12.0$—including several A/F $\delta$ Scuti pulsators—so `181 K2 (G <= 15.5) + 19 bright TESS (G <= 12)` gives a crisp **200-star** visible sample.)*

---

## 2. FITS Audit & Six Bugs Caught by the Adversarial Carbon Review

Combining the Architect's archive audit with the Adversarial Reviewer's stress tests established exact FITS column semantics and caught **six subtle failure modes** before production execution:

1. **MAST `HLSP_K2SC` v2 `flux` already subtracted `trtime` + Flyer DC Bias (`CRITICAL C1`)**: In `main_mastify` ([cli.py](file:///Users/benpope/code/k2sc/src/cli.py#L1054-L1063)), MAST `HLSP_K2SC` v2 wrote whitened residuals `flux = raw - trposi + nanmean(trposi) - trtime + nanmean(trtime)` into *both* `PDC` (HDU 1) and `SAP` (HDU 2), collapsing Rebull $P_{\mathrm{rot}}$ recovery to $14.7\%$. However, forming naive `flux + trtime - nanmean(trtime)` leaves `+nanmean(trposi)` evaluated over **unmasked coarse-point flyers**, shifting clean-cadence `median(F_pos)` by $> 1\%$ on **247 / 913 stars** (inflating $\Delta F/F$ amplitudes by $+70.7\%$ on `EPIC 211069628`!). **Hardened rule**: reconstruct $F_{\mathrm{raw}} = \texttt{flux} + \texttt{trtime} - \operatorname{nanmean}(\texttt{trtime}) + \texttt{trposi} - \operatorname{nanmean}(\texttt{trposi})$ on HDU 2 (`SAP`) and anchor strictly on clean cadences `good = isfinite(F_raw) & (quality == 0) & ((mflags & 28) == 0)`:

   $$F_{\mathrm{pos}} = (F_{\mathrm{raw}} - \texttt{trposi}) + \Big(\operatorname{med}\!\big(F_{\mathrm{raw}}[\texttt{good}]\big) - \operatorname{med}\!\big((F_{\mathrm{raw}} - \texttt{trposi})[\texttt{good}]\big)\Big),$$

   which drives clean-cadence DC bias across all 912 valid stars to **`0.0000%`**. By contrast, in White, Pope et al. (2017) `HLSP_HALO` v1 (`200007767`–`200007773`), HDU 1 `corr_flux` already equals position-only detrended flux (`tr_time` retained, $4.085\,\mathrm{d}^{-1}$ sawtooth down to $7\text{–}23\,\mathrm{ppm}$).

2. **`flux_err` $2.6 \times 10^9\times$ Precision Skew & Placebo Prior (`CRITICAL C2`)**: `HLSP_HALO` stores `flux_err` at $2.9\text{–}11.8\%$ of total flux ($157\text{–}822\times$ empirical point-to-point scatter!), whereas `HLSP_K2SC` `error` is pure Poisson noise ($0.016\text{–}0.41\times$ empirical scatter), AND unit-$L_2$-norm CBVs require a $\sqrt{T_{\mathrm{valid}}} \approx 57.4$ prior factor. Without both fixes, `RegressionCorrector` weights $\Sigma_y^{-1}$ skew by $2.6 \times 10^9\times$ and reduce MAP regularization to unregularized OLS ($k_{\mathrm{eff}} = 14.99 / 15$). **Hardened rule**: set `lc.flux_err` to $\hat{\sigma}_{\mathrm{eff}} = \bar{F}\sqrt{\sigma_{\mathrm{ptp}}^2 + \sigma_{\mathrm{red}}^2}$ and scale CBV prior widths as $\sigma_{\beta,k} = \bar{F}\,\hat{\sigma}_{\mathrm{ramp},1}\sqrt{T_{\mathrm{valid}}}\,(S_k / S_1)$, while calling `correct_regressioncorrector` directly (bypassing `CBVCorrector._set_prior_width`, which wrongly shrinks the DC `Constant` toward zero, and bypassing `over_fitting_metric`, which false-alarms on bright spotted stars).

3. **Silent `KeplerCotrendingBasisVectors.from_hdu` 0-Row Trap (`CRITICAL C3`)**: In [cbvcorrector.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/.venv/lib/python3.12/site-packages/lightkurve/correctors/cbvcorrector.py#L1468-L1484), `from_hdu()` hardcodes `TIME_MJD` and `GAPFLAG` inside a bare `try ... except:` that silently returns an empty 0-row table if columns are named `TIME` and `GAP`! **Hardened rule**: write `'CAMPAIGN': 4` in `PRIMARY` and populate all 26 active `MODOUT_<m>_<o>` HDUs with exact `CADENCENO`, `TIME_MJD = t_bkjd + 54832.5`, `GAPFLAG`, and `VECTOR_1..6` (verified `len == 3424` on round-trip load), plus a `CBV_PRIORS` extension storing $S_{m,o,k}$.

4. **Archival `K2SC` Split Steps (`BKJD 2240, 2273`), Semi-Flagged Kinks & `HALO` Edge Hooks (`MAJOR M2`)**: Across the 912 archival `HLSP_K2SC` files, spatial GP split boundaries at `SPLITS = [2240.0, 2273.0]` leave unanchored jumps (90th-pct $|\Delta\texttt{trposi}| = 48{,}860\,\mathrm{ppm}$ at $2240.0$), and `valid_cad >= 50` admits semi-flagged Argabrightening cadences like `BKJD 2287.56` ($-3{,}346\,\mathrm{ppm}$ kink). **Hardened rule**: require `valid_cad >= 450` (`GAPFLAG = True` otherwise) and augment the smooth dictionary $\Phi_{\mathrm{phys}}^{\star}$ with zero-mean split-step indicators $\mathbb{I}(t > 2240.0)$ and $\mathbb{I}(t > 2273.0)$, a fast $\tau = 0.25\,\mathrm{d}$ exponential alongside $\{0.6, 1.5, 3.8, 9.0\}\,\mathrm{d}$, and boundary cubic B-spline knots at Days $2.5$ and $67.5$.

5. **Pre-Projection Quiet-Reference Filtering & Finite Woodbury Priors on Slow Rotators (`MAJOR M1 & M3`)**: All 7 Sisters sit on **Module 15** alongside **621 `K2SC` cluster stars ($68\%$)**, while the remaining stars span 7 other CCD modules where the thermal ramp flips sign ($+4{,}154\,\mathrm{ppm}$ on Module 9 vs $-1{,}510\,\mathrm{ppm}$ on Module 19) and even flips DVA tilt sign across Module 15's four channels (`-546` to `+376 ppm` across Channels 49–52). Pre-filtering reference candidates on **raw** `mad_ppm < 4,500` *before* subspace projection cuts Module-9 slow-rotator collinearity $\mathrm{VIF}$ from $33.7$ down to **$4.4$**, while scanning the Stage-1 quotient-space periodogram down to $0.018\,\mathrm{d}^{-1}$ and placing a **projection-deattenuated finite Gaussian prior $\Sigma_\theta$** (rather than $\sigma_\theta = \infty$) on `dm_ast` cuts 20–28 d systematic distortion by $2.0\text{–}2.4\times$.

6. **K2 DR6 vs DR25 Non-Equivalence (`MAJOR M5`)**: Archival 2016 `HLSP_K2SC` v2 was reduced from **2015 K2 DR6**, which differs from modern **DR25 (`DATA_REL = 33`)** `ktwo*-c04_llc.fits` (`+52.7%` median flux shift and $36{,}634\,\mathrm{ppm}$ RMS difference on eclipsing binary `HD 23642`!). Any fresh `k2sc` v2.0 runs must therefore take **DR25 `ktwo*-c04_llc.fits`** as input rather than reconstructed DR6 arrays.

---

## 3. Reconciled Architecture & Proof-of-Concept Benchmark

```mermaid
flowchart LR
    subgraph Ingest["1. Sawtooth-Clean Input Layer"]
        DR25["Fresh k2sc v2.0 on DR25 LLC<br/>79 high-sawtooth / EB stars<br/>(or full 382 UKS 18 / 913 C4 refresh)"]
        K2SC["Archival HLSP_K2SC v2 ('SAP')<br/>Clean-median anchored F_pos<br/>(0.0000% DC bias, N = 3,424)"]
        HALO["White+2017 HLSP_HALO v1<br/>7 Seven Sisters corr_flux<br/>(exact 3,294-cadence subset)"]
    end

    subgraph Extract["2. Hardened Ensemble CBV Bank"]
        SEL["Pre-Filter Raw MAD < 4,500 ppm<br/>+ Stumpe |r_ij| >= 70th pct<br/>& valid_cad >= 450 gate"]
        DICT["Subspace Phi_phys* (D = 19)<br/>5 Exponentials (0.25..9 d) +<br/>Boundary B-Splines + Split Steps"]
        EMPCA["Huber-IRLS EMPCA (Bailey 2012)<br/>26-Channel Hierarchical FITS<br/>(4 Mod + 2 Chan on Mod 15)"]
    end

    subgraph Apply["3. Finite Woodbury MAP in lightkurve"]
        LOAD["KeplerCotrendingBasisVectors<br/>from_hdu(TIME_MJD, GAPFLAG)<br/>+ Empirical sigma_eff weights"]
        S1["Stage 1 Quotient-Space Scan<br/>[0.018, 4.8] d⁻¹ -> f_star<br/>De-attenuated finite Sigma_theta"]
        S2["Stage 2 RegressionCorrector<br/>Joint [dm_cbv, dm_ast, Constant]<br/>Subtract ONLY SingleScale trend"]
    end

    DR25 -->|"trposi removed"| SEL
    K2SC -->|"unpatched stars"| SEL
    SEL -->|"weighted X_{i,t}"| DICT
    DICT -->|"projects"| EMPCA
    EMPCA -->|"k2sc_c04_cbvs.fits"| LOAD
    DR25 -->|"KeplerLightCurve"| S1
    K2SC -->|"KeplerLightCurve"| S1
    HALO -->|"KeplerLightCurve"| S1
    LOAD -->|"exact CADENCENO align"| S1
    S1 -->|"builds DesignMatrixCollection"| S2
```

*Figure 1: Reconciled two-stage calibration pipeline combining per-star `K2SC` $(x, y)$ sawtooth GP removal, 26-channel smooth + split-step Huber-IRLS EMPCA CBV extraction, and finite-prior Woodbury MAP cotrending in `lightkurve` 2.6.0.*

![Six-panel proof-of-concept benchmark on Campaign 4 Pleiades HLSP_K2SC and HLSP_HALO light curves](/Users/benpope/.gemini/antigravity/brain/428c3ea8-a1dd-4181-909a-64e1146cbb0f/k2sc_cbv_verification.png)

*Figure 2: Initial Campaign 4 verification benchmark ([verify_k2sc_cbv_prototype.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/verify_k2sc_cbv_prototype.py)): (a–b) extracted `K2SC` smooth CBVs suppress $4.085\,\mathrm{d}^{-1}$ thruster sawtooth by $200\text{–}800\times$ vs raw `SAP` CBVs and drive SPB-band ($0.4\text{–}2.1\,\mathrm{d}^{-1}$) PSD below $10^{-8}\,\mathrm{d}$; (c–d) Taygeta's $3.2\%$ ($32{,}000\,\mathrm{ppm}$) thermal/DVA sweep is flattened across the full 70.8 d campaign from Day $0.00$, recovering White, Pope et al. (2017)'s $0.638\,\mathrm{d}^{-1}$ anchor ($151.7\,\mathrm{ppm}$ vs published $147\,\mathrm{ppm}$) without $1/f$ ramp leakage; (e–f) joint astrophysical + CBV MAP preserves Maia's $10.29\,\mathrm{d}$ chemical spot ($1{,}370\,\mathrm{ppm}$ vs published $1{,}300\,\mathrm{ppm}$) across all 7 rotation cycles. Adding Fix M2's boundary knots at Days $2.5$ and $67.5$ removes the residual end-of-campaign hook visible at Days $68\text{–}70.8$ in Panel (c).*

---

## 4. Measured Computational Scoping with Modernized `k2sc` v2.0

Both Carbon agents benchmarked your modernized JAX + `tinygp` [k2sc](file:///Users/benpope/code/k2sc) v2.0 (`v2-dev` commit `40ee3f9`, Python 3.13.9, single-thread CPU via `k2sc.configure_single_thread_env()`) across multi-star Campaign 4 sequences with varying unmasked cadence counts `nptm` (`2,762` to `3,293`):

- **Why `k2sc` v2.0 is so fast**: `Detrender.optimize` subsamples a **fixed** $N_{\mathrm{tr}} = 700$ training set (`opt_cache = 2`), so after a one-time $+8.4\,\mathrm{s}$ cold XLA compile on Star 1, warm hyperparameter optimization (`256` Sobol/harmonic multi-starts + top-5 analytic-Cholesky `L-BFGS-B` polish) takes only **`2.3 s/star` (`BasicKernel`) to `4.9–6.5 s/star` (`QuasiPeriodicKernel`)**!

- **Eliminating the $+1.65\,\mathrm{s}/\text{star}$ `predict()` XLA recompilation tax (`Fix M4`)**: `Detrender.predict` currently slices dynamic `(nptm, 3)` arrays per star, triggering a $+1.65\,\mathrm{s}$ XLA recompile and growing worker RSS to $1.14\text{–}1.18\,\mathrm{GiB}$. Routing component prediction through the static-shape `predict_components_masked_jax` helper **already implemented in [gp.py](file:///Users/benpope/code/k2sc/src/gp.py#L469)** locks `static_pred_cache = 2` (matching dynamic `float64` output to $3.4 \times 10^{-16}\text{–}5.8 \times 10^{-11}$ in **`25–58 ms/star`**!) and caps worker RSS safely around **`~1.1 GiB`** ($4.5\times$ below `pyslot`'s $5\,\mathrm{GB}/\text{slot}$ limit; calling `jax.clear_caches()` every 25 stars prevents any long-run drift).

| Pipeline Option / Stage | Stars | DR25 Download Needed | Per-Star Time (1 CPU Thread, Warm) | Wall Time (1 `pyslot` Slot) | Wall Time (3 `pyslot` Slots) | Peak RSS / Worker |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Option A: Surgical `k2sc` v2.0 Patch** (`HD 23642` w/ `transit_mask` + all **79** stars with $4.085\,\mathrm{d}^{-1}$ $\mathrm{SNR} > 5$ or `CDPPT >= 0.92 * CDPPR`) | **79** | $\sim 24\,\mathrm{MB}$ (63 DR25 LLC FITS; 16 already local) | **`~4.5 s`** (w/ static `predict`) | **`~6.2 min`** | **`~2.2 min`** | $1.1\,\mathrm{GiB}$ |
| **Option B: Full `UKS 18` In-FOV DR25 `k2sc` v2.0 Refresh** (every K2 star in Malin's FOV on clean DR25 `SAP_FLUX`, zero `2240/2273` legacy DR6 split artefacts!) | **382** | $\sim 130\,\mathrm{MB}$ (343 DR25 LLC FITS) | **`~4.5 s`** | **`~29 min`** | **`~10 min`** | $1.1\,\mathrm{GiB}$ |
| **Option C: Complete 913-Star C4 Cluster DR25 `k2sc` v2.0 Refresh** (replaces all 2016 DR6 `HLSP_K2SC` files uniformly) | **913** | $\sim 330\,\mathrm{MB}$ (867 DR25 LLC FITS) | **`~4.5 s`** | **`~69 min`** | **`~24 min`** | $1.1\,\mathrm{GiB}$ |
| **Stage 2: 26-Channel Hierarchical CBV Bank Extraction** (`k2sc_c04_pleiades_cbvs.fits`) | **913** | $0\,\mathrm{MB}$ | $6.5\,\mathrm{ms}$ | **`~6 s`** (`pyquick`) | — | $0.3\,\mathrm{GiB}$ |
| **Stage 3: Finite-Woodbury `lightkurve.CBVCorrector` Pass** (all K2 + 7 `HLSP_HALO` Sisters) | **920** | $0\,\mathrm{MB}$ | $24\,\mathrm{ms}$ | **`~22 s`** (`pyquick`) | — | $0.35\,\mathrm{GiB}$ |

> [!NOTE]
> **Notice the payoff of Option B or Option C**: Because your new JAX `k2sc` v2.0 runs at ~4.5 s/star with static masked prediction, refreshing **all 382 `UKS 18` K2 stars takes ~10 minutes** (or **all 913 Pleiades C4 EPICs in ~24 minutes**) across 3 local `pyslot` workers on fresh **DR25** `ktwo*-c04_llc.fits`—eliminating all 2016 DR6-vs-DR25 discrepancies and legacy `trposi` split jumps in one clean sweep without touching OzSTAR!

---

## 5. Proposed Execution Steps (Ready on Your Go-Ahead)

1. **Confirm Scope (`Option A: 79 surgical stars` vs `Option B: 382 UKS 18 stars` vs `Option C: all 913 C4 stars`) & Touchscreen Magnitude Cut (`G <= 15.5`, 181 K2 stars recommended)**: Download the small ~380 KB MAST DR25 `ktwo*-c04_llc.fits` light curves for the chosen tier (`24–330 MB`).

2. **Run `k2sc` v2.0 Batch Locally via `pyslot`**: Run `/Users/benpope/code/k2sc/.venv/bin/python` using static `predict_components_masked_jax` (with `transit_mask` on `HD 23642` and known EBs), saving clean position-only $F_{\mathrm{pos}}$ tables (`raw - tr_position + median(tr_position[good])`, full stellar variability intact).

3. **Build `data/k2sc_c04_pleiades_cbvs.fits` (`~6 s` in `pyquick`)**: Extract the 26-channel hierarchical $\Phi_{\mathrm{phys}}^{\star}$ Huber-IRLS EMPCA CBV bank (`TIME_MJD`, `GAPFLAG`, `CBV_PRIORS`) from raw-`MAD`-filtered reference stars.

4. **Apply Finite-Woodbury `CBVCorrector` & Refresh Touchscreen / Audio Assets (`~30 s` in `pyquick`)**: Cotrend all 7 `HLSP_HALO` Sisters and the in-FOV K2 Pleiades sample from Day $0.00$ across the full $70.88\,\mathrm{d}$ baseline (zero Gaussian/Butterworth bandpass hacks), then regenerate the popup light curves, $10\times$ Rayleigh-oversampled power spectra, and 3-octave waveform audio.
