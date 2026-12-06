# Adversarial Referee Report: Sawtooth-Free Ensemble CBV Plan & Prototype (`K2` Campaign 4 Pleiades)

**Reviewer:** Gemini 4 Carbon Independent Referee (`gemini-4-carbon-high`)  
**Audited Artefacts:** [k2sc_ensemble_cbv_plan.md](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/reports/k2sc_ensemble_cbv_plan.md), [verify_k2sc_cbv_prototype.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/verify_k2sc_cbv_prototype.py), [k2sc_cbv_verification.png](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/figures/k2sc_cbv_verification.png), [/Users/benpope/code/k2sc](file:///Users/benpope/code/k2sc), and `lightkurve` 2.6.0 ([cbvcorrector.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/.venv/lib/python3.12/site-packages/lightkurve/correctors/cbvcorrector.py))  
**Verification Suite:** [adversarial_audit_k2sc_cbv.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/adversarial_audit_k2sc_cbv.py) (executed in `pyquick` across both `.venv` environments)

---

## Executive Verdict & Severity-Ranked Defect Summary

The overall two-tier physical architecture in [k2sc_ensemble_cbv_plan.md](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/reports/k2sc_ensemble_cbv_plan.md)—separating single-star 2D $(x, y)$ roll-sawtooth Gaussian Process detrending (`K2SC` / `halophot`) from focal-plane smooth thermal/DVA cotrending—is sound and well motivated. Three core empirical claims hold up cleanly under independent verification: all 913 `HLSP_K2SC` v2 files share an identical 3,424-row integer `cadence` grid (`[103744..107213]`) containing $100\%$ of the 3,294 `HLSP_HALO` cadences with zero timestamp skew; archival MAST `HLSP_K2SC` v2 `flux` indeed subtracts `trtime` (`main_mastify` in [cli.py](file:///Users/benpope/code/k2sc/src/cli.py#L1057-L1063)); and `0` Campaign 4 Pleiades EPICs in our master or MAST catalogues lack local `HLSP_K2SC` v2 files (`0` local TPFs exist on disk).

However, stress-testing the mathematical formulation, FITS reconstructions, `lightkurve` serialization contract, and `k2sc` v2.0 JAX execution path in [adversarial_audit_k2sc_cbv.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/adversarial_audit_k2sc_cbv.py) uncovered **three `CRITICAL` bugs, five `MAJOR` mathematical/empirical defects, and two `MINOR` scoping/accounting errors** that must be corrected before running production calibration.

| ID | Severity | Component / Section | Defect Summary | Measured Impact in `pyquick` |
|---|---|---|---|---|
| **C1** | **CRITICAL** | Sec. 1 & 4.1 (`F_pos` rule) | Unmasked `nanmean(trposi)` flyer bias in $F_{\mathrm{pos}} = \texttt{flux} + \texttt{trtime} - \operatorname{nanmean}(\texttt{trtime})$ corrupts the clean-cadence median flux $\bar{F}$ | Shifts $\bar{F}$ (and scales all $\Delta F / F$ amplitudes!) by $> 1\%$ on **247 / 913 stars** ($-41.4\%$ to $+56.9\%$; $+70.7\%$ amplitude inflation on `EPIC 211069628`) |
| **C2** | **CRITICAL** | Sec. 4.3 (`flux_err` & `prior_sigma`) | `HLSP_HALO` `flux_err` is $157\text{–}822\times$ too large ($2.9\text{–}11.8\%$ of flux!) while `prior_sigma` omits $1/\sqrt{T_{\mathrm{valid}}}$ and unmodelled red noise | $2.62 \times 10^9\times$ data-precision skew between `HALO` and `K2SC`; Bayesian CBV prior collapses to **$99.9\%$ unregularized OLS** ($k_{\mathrm{eff}} = 14.99 / 15$) |
| **C3** | **CRITICAL** | Sec. 6.3 Step 2 (`from_hdu` FITS) | `KeplerCotrendingBasisVectors.from_hdu` hardcodes `TIME_MJD` (UTC) and `GAPFLAG` inside a bare `except:` | Serializing `TIME` (BKJD) and `GAP` from `build_kepler_cbv_object` **silently swallows `KeyError` and returns a 0-row `None` CBV table** |
| **M1** | **MAJOR** | Sec. 4.1–4.3 (Collinearity & Stage 1) | Spot-contaminated reference selection inflates Module-9 VIF to $33.7$ ($r_{\mathrm{can}} = 0.985$ at $P = 22.75\,\mathrm{d}$); Stage 1 cuts off at $0.045\,\mathrm{d}^{-1}$ ($22.2\,\mathrm{d}$) and ignores projection attenuation | Systematic error jumps from $14.8\,\mathrm{ppm}$ ($10.3\,\mathrm{d}$) to **$132.0\,\mathrm{ppm}$ ($22.8\,\mathrm{d}$) and $408.8\,\mathrm{ppm}$ ($28.0\,\mathrm{d}$)**; raw-LS Stage 1 leaks $224\text{–}287\,\mathrm{ppm}$ RMS of ramp |
| **M2** | **MAJOR** | Sec. 4.1–4.2 (`Phi_phys` & `valid_cad`) | `valid_cad >= 50` ($5.5\%$ of stars) admits semi-flagged thruster/Argabrightening cadences; cubic B-splines smooth over `K2SC` split jumps at `BKJD = 2240, 2273` and fast ($< 0.5\,\mathrm{d}$) `HALO` edge hooks | Leaves a **$-3{,}346\,\mathrm{ppm}$ ensemble kink** at $\mathrm{BKJD}\ 2287.56$, $48{,}860\,\mathrm{ppm}$ 90th-pct `trposi` split steps, and $\pm 660\text{–}1{,}430\,\mathrm{ppm}$ 12 h edge misfits on `HALO` Sisters |
| **M3** | **MAJOR** | Sec. 3.2 & 4.1 (Ref selection & channels) | Correlating `Q_phys`-projected curves with `mad_ppm < 25,000` admits heavy spotted rotators into $N_{\mathrm{ref}}$, masking strong Module-15 intra-module channel divergence (`Ch 49..52`) | $89.4\%$ and $93.2\%$ of broadband CBV 3–4 variance sits *outside* $Q_{\mathrm{phys}}$; spot leakage blows up per-channel `HALO` Electra RMS ($217 \to 1{,}125\,\mathrm{ppm}$) |
| **M4** | **MAJOR** | Sec. 6.2 (`k2sc` JAX compute) | `Detrender.predict` calls dynamic-shape `SplitGP.compute` on `(nptm, 3)` twice per star instead of the existing static `predict_components_masked_jax` | Recompiles $O(N^3)$ Cholesky **1–2× per star** (`+1.65 s/star` compile tax); RSS hits **$1{,}136\,\mathrm{MiB}$ by Star 4** ($> 981\,\mathrm{MiB}$ claim) and risks 5 GB `pyslot` OOM at 913 stars |
| **M5** | **MAJOR** | Sec. 6.1 (`N=33` filter & DR6 vs DR25) | `CDPPT >= 0.98 * CDPPR` misses high-amplitude partial sawtooth failures; archival `HLSP_K2SC` v2 is **2015 DR6**, *not* bit-for-bit MAST **DR25 (`DATA_REL = 33`)** | Misses **26 stars** with $4.085\,\mathrm{d}^{-1}$ $\mathrm{SNR} > 5$ (up to $20{,}983\,\mathrm{ppm}$, $\mathrm{SNR} = 69.3$; **79 stars** need re-detrending); `HD 23642` DR6 vs DR25 `SAP` differs by **$+52.7\%$** ($36{,}634\,\mathrm{ppm}$ RMS!) |
| **m1** | **MINOR** | Sec. 4.3 vs 5 (Hyperparameter drift) | `apply_joint_cbv_corrector` defaults (`n_cbvs=5, prior_scale=2.0`) differ from synthetic sweep (`6, 5.0, H=1`), Sisters (`6, 3.0, H=2`), and `EPIC 211014116` (`4, 2.0`) | Unspecified production configuration; must lock a single deterministic specification across all benchmarks and batch runs |
| **m2** | **MINOR** | Sec. 6.1 (Target count & `AP_WARN`) | Plan sums `1` (`med_flux <= 0`) + `32` (`CDPPT >= 0.98 * CDPPR`) = `33`, double-counting `EPIC 211073598`; `AP_WARN = True` on all `913 / 913` v0.9 headers | Filter yields **32 unique stars** (not 33); downstream scripts must never filter on archival `AP_WARN` |

---

## 1. Attack Vector 3 (`CRITICAL` C1 & C2): `F_pos` DC-Baseline Corruption, `flux_err` Skew, & the Placebo Prior

Figure 1 contrasts how the prototype's `F_pos` reconstruction and raw `flux_err` weighting distort fractional amplitudes and disable regularization against the verified exact formulation.

```mermaid
flowchart LR
    subgraph Broken["Prototype Path (verify_k2sc_cbv_prototype.py)"]
        P1["HLSP_K2SC SAP flux<br/>raw - trposi + nanmean(trposi) - trtime + nanmean(trtime)"]
        P2["Add trtime - nanmean(trtime)<br/>Leaves unmasked nanmean(trposi) flyer offset!"]
        P3["Raw FITS flux_err<br/>HALO: 8.5% of flux (822x ptp)<br/>K2SC: photon-only (0.05x ptp)"]
        P4["Placebo Prior sigma_k = 3 F_med (S_k/S_1)<br/>O(10^-9) penalty -> k_eff = 14.99 / 15 OLS!"]
    end

    subgraph Verified["Verified Fix (adversarial_audit_k2sc_cbv.py)"]
        F1["Exact Raw Reconstruction<br/>F_raw = flux + (trposi - nanmean) + (trtime - nanmean)"]
        F2["In-Mask Median Anchor<br/>med(F_pos[good]) == med(F_raw[good]) to 0.0000%"]
        F3["Empirical Cadence Noise sigma_eff<br/>1.4826 MAD(diff y)/sqrt(2) + unmodelled red floor"]
        F4["Calibrated Ensemble Prior<br/>sigma_beta,k = F_med * RMS_i(a_{i,k}) * sqrt(T)"]
    end

    P1 -->|"thruster flyers in nanmean"| P2
    P2 -->|"-41% to +57% med_flux bias"| P4
    P3 -->|"2.62e9x weight skew"| P4
    F1 -->|"strips trposi on good mask"| F2
    F2 -->|"exact fractional Delta F / F"| F4
    F3 -->|"homogeneous W across HALO & K2SC"| F4
```

*Figure 1: Origin and remediation of the two `CRITICAL` algebraic scaling bugs in `HLSP_K2SC` / `HLSP_HALO` ingestion and MAP weighting.*

### 1.1 Unmasked `nanmean(trposi)` Flyer Bias in `F_pos` (`CRITICAL` C1)

In [cli.py](file:///Users/benpope/code/k2sc/src/cli.py#L1057-L1063), `k2mastify` writes `flux_hlsp = raw - trposi + nanmean(trposi) - trtime + nanmean(trtime)`. When `load_k2sc_sap_kepler_lc` ([verify_k2sc_cbv_prototype.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/verify_k2sc_cbv_prototype.py#L103)) forms $F_{\mathrm{pos}}^{\mathrm{proto}} = \texttt{flux\_hlsp} + \texttt{trtime} - \operatorname{nanmean}(\texttt{trtime})$, the `trtime` terms cancel identically, leaving $F_{\mathrm{pos}}^{\mathrm{proto}} = \texttt{raw} - \texttt{trposi} + \operatorname{nanmean}(\texttt{trposi})$. Crucially, `nanmean(trposi)` averages `trposi` over **all 3,424 cadences**, including coarse-pointing and thruster-firing excursions (`quality != 0`) where $(x, y)$ jumped by several pixels and the 2016 `k2SC v0.9` spatial kernel extrapolated extreme flyers.

Because every downstream fractional light curve and Lomb–Scargle amplitude divides by $\operatorname{med}(F_{\mathrm{pos}}[\text{good}])$, any constant offset $\Delta c = \operatorname{nanmean}(\texttt{trposi}) - \operatorname{med}(\texttt{trposi}[\text{good}])$ corrupts the fractional scale factor $\Delta F / \bar{F}$ across the entire star. Auditing all 913 `HLSP_K2SC` `SAP` files in `pyquick` proves that `trtime` is finite whenever `flux` is finite (`0` all-NaN failures), but unmasked `nanmean(trposi)` shifts the clean-cadence median flux by **$> 1\%$ on 247 of 913 stars ($27.1\%$)** and **$> 5\%$ on 33 stars**, spanning **$-41.4\%$ to $+56.9\%$**. On bright cluster star `EPIC 211069628` ($\operatorname{med}(F_{\mathrm{raw}}) = 357{,}915\,\mathrm{e^-\,s^{-1}}$), $\operatorname{med}(F_{\mathrm{pos}}^{\mathrm{proto}})$ drops to $209{,}678\,\mathrm{e^-\,s^{-1}}$, **artificially inflating every pulsation, spot, and ramp amplitude on that star by $1.707\times$ ($+70.7\%$)**! Reconstructing $F_{\mathrm{raw}}$ first and anchoring the clean-cadence median directly,

$$F_{\mathrm{raw}} = \texttt{flux} + \big(\texttt{trposi} - \operatorname{nanmean}(\texttt{trposi})\big) + \big(\texttt{trtime} - \operatorname{nanmean}(\texttt{trtime})\big), \qquad F_{\mathrm{pos}}^{\mathrm{exact}} = (F_{\mathrm{raw}} - \texttt{trposi}) + \Big(\operatorname{med}_{\mathrm{good}}(F_{\mathrm{raw}}) - \operatorname{med}_{\mathrm{good}}(F_{\mathrm{raw}} - \texttt{trposi})\Big),$$

reduces the maximum clean-cadence DC baseline error across all 912 positive-flux stars from **$56.9\%$ to $0.0000\%$** (`float64` machine precision).

### 1.2 `HLSP_HALO` `flux_err` Corruption ($822\times$) & Placebo Bayesian Priors (`CRITICAL` C2)

In `lightkurve`'s [regressioncorrector.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/.venv/lib/python3.12/site-packages/lightkurve/correctors/regressioncorrector.py#L166-L180), the MAP normal matrix is $X^\top \Sigma_y^{-1} X + \operatorname{diag}(\sigma_{\mathrm{prior}}^{-2})$, where $\Sigma_y = \operatorname{diag}(\texttt{flux\_err}^2)$. Inspecting the FITS `flux_err` columns across all 7 `HLSP_HALO` files and all 912 `HLSP_K2SC` files reveals a massive cross-pipeline unit inconsistency combined with a missing $\sqrt{T_{\mathrm{valid}}}$ normalization in `dm_cbv.prior_sigma`:

| Dataset / Target | Median Flux ($\mathrm{e^-\,s^{-1}}$) | FITS `flux_err / flux` ($\mathrm{ppm}$) | Empirical Point-to-Point $\sigma_{\mathrm{ptp}}$ ($\mathrm{ppm}$) | Ratio `flux_err` / $\sigma_{\mathrm{ptp}}$ | Prototype Prior-to-Data Precision Ratio $\lambda_6 / (X^\top W X)_{66}$ | Resulting $k_{\mathrm{eff}} / k_{\mathrm{cols}}$ |
|---|---:|---:|---:|---:|---:|---|
| **`HLSP_HALO` Alcyone** | $6{,}976.8$ | $28{,}844$ ($2.88\%$) | $62.2$ | **$463.5\times$** | $2.9 \times 10^{-3}$ | $14.99 / 15$ |
| **`HLSP_HALO` Electra** | $3{,}818.5$ | $43{,}153$ ($4.32\%$) | $56.5$ | **$764.3\times$** | $6.5 \times 10^{-3}$ | $10.97 / 11$ |
| **`HLSP_HALO` Taygeta** | $2{,}102.0$ | $85{,}439$ ($8.54\%$) | $103.9$ | **$822.1\times$** | $2.5 \times 10^{-2}$ | $14.90 / 15$ |
| **`HLSP_HALO` Pleione** | $1{,}138.8$ | $118{,}410$ ($11.84\%$) | $318.5$ | **$371.8\times$** | $4.9 \times 10^{-2}$ | $14.83 / 15$ |
| **`HLSP_K2SC` Bright (5th pct)** | $\sim 5 \times 10^6$ | $9\text{–}35$ | $180\text{–}900$ | **$0.016\times$** | **$< 10^{-8}$** | **$15.0000 / 15$** |
| **`HLSP_K2SC` Median (50th pct)** | $\sim 8 \times 10^4$ | $380$ | $930$ | **$0.409\times$** | **$\sim 5 \times 10^{-7}$** | **$15.0000 / 15$** |

Two critical failures are immediately visible in this table:

1. **Corrupted `HLSP_HALO` `flux_err` vs photon-only `HLSP_K2SC` `error`**: In archival `HLSP_HALO` v1, `corr_flux` is normalized by total-variation pixel weights ($\sum_p w_p = 1$, giving $\bar{F} \approx 1{,}139\text{–}6{,}977$), whereas `flux_err` (`135–201`) was not scaled consistently—making `flux_err / corr_flux` equal to **$2.9\%\text{–}11.8\%$ ($157\text{–}822\times$ larger than true $\sigma_{\mathrm{ptp}}$)**! Meanwhile, `HLSP_K2SC` `error` stores pure Poisson/readout uncertainty ($0.016\text{–}0.409\times$ empirical $\sigma_{\mathrm{ptp}}$ on variable stars). Across the two loaders, `flux_err / ptp` jumps by **$51{,}219\times$**, skewing data precision $\Sigma_y^{-1}$ by **$2.62 \times 10^9\times$** and rendering the raw $\chi^2 / \nu_{\mathrm{eff}}$ diagnostic proposed in Section 4.3 of the plan meaningless ($\chi^2 / \nu_{\mathrm{eff}} \approx 2 \times 10^{-5}$ on Taygeta vs $> 10^3$ on spotted `K2SC` stars).

2. **Placebo `prior_sigma` ($k_{\mathrm{eff}} = 14.99 / 15$)**: Each orthonormal CBV column satisfies $\|\mathbf{v}_k\|_2 = 1$ (per-cadence RMS $1 / \sqrt{T_{\mathrm{valid}}} = 0.0174$), so $(X_{\mathrm{CBV}}^\top W X_{\mathrm{CBV}})_{kk} \approx \sigma_y^{-2} = (\sigma_{\mathrm{rel}} \bar{F})^{-2}$. Setting $\sigma_{\beta,k} = \gamma \bar{F} (S_k / S_1)$ with $\gamma = 3.0$ places a 1-$\sigma$ prior on mode 1 equivalent to a **$3.0 / \sqrt{3291} = 5.23\%$ RMS ($\sim 18\%$ peak-to-peak!) thermal ramp**, yielding a dimensionless ridge ratio $\lambda_k / (X^\top W X)_{kk} = \sigma_{\mathrm{rel}}^2 / [\gamma (S_k / S_1)]^2 \sim 10^{-9}\text{–}10^{-6}$ across all 912 `K2SC` stars. Even on the Seven Sisters (Table 5 of the plan), $k_{\mathrm{eff}} = 14.83\text{–}14.99$ out of $15$ columns ($10.95\text{–}10.97$ out of $11$ on Electra and Merope)—proving that the "eigenvalue-scaled Bayesian prior" did virtually zero regularization anywhere in the cluster.

> [!IMPORTANT]
> **Verified Fix for C1 & C2**: Always construct `F_pos` with the exact clean-cadence median anchor above, replace raw FITS `flux_err` inside the regression weights with the star's empirical noise floor $\hat{\sigma}_{\mathrm{eff}} = \bar{F}\sqrt{\sigma_{\mathrm{ptp}}^2 + \sigma_{\mathrm{red,resid}}^2}$ (preserving original photon errors separately if needed for metadata), and set $\sigma_{\beta,k} = \bar{F}\,\hat{\sigma}_{\mathrm{ramp},1}\sqrt{T_{\mathrm{valid}}}\,(S_k / S_1)$ where $\hat{\sigma}_{\mathrm{ramp},1}$ is the empirical Day $0\to 10$ ramp scale ($\sim 2.5 \times 10^{-3}$ for `K2SC` `SAP`, scaled up for saturated `HALO` apertures).

---

## 2. Attack Vector 1 (`MAJOR` M1): Collinearity, Stage-1 Quotient Blindness, & $\sigma_\theta = \infty$ Variance Inflation

The prototype's synthetic injection-recovery sweep (Panel f of Figure 2 in the plan; [verify_k2sc_cbv_prototype.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/verify_k2sc_cbv_prototype.py#L649-L679)) reported $99.0\text{–}100.4\%$ recovery only because it tested an idealized edge case: a strictly stationary noiseless cosine superposed on a ramp lying $100.0\%$ inside $\operatorname{span}(V_{\mathrm{m15,1..6}})$ with $18\,\mathrm{ppm}$ white noise on richly populated Module 15 ($N_{\mathrm{ref}} = 178$), stopping at $P_{\mathrm{max}} = 17.2\,\mathrm{d}$ ($f = 0.058\,\mathrm{d}^{-1}$).

Testing all 8 modules across realistic slow Pleiades rotators $P_{\mathrm{rot}} \in \{8.0, 10.29, 14.0, 20.0, 22.75, 28.0\}\,\mathrm{d}$ with realistic quasi-periodic spot evolution ($\pm 30\%$ amplitude modulation over $58\,\mathrm{d}$), a $2\times$ harmonic, $-8{,}000\,\mathrm{ppm}$ thermal settling ramp, and $220\,\mathrm{ppm}$ noise exposes three distinct failure modes:

1. **Raw-periodogram Stage 1 leaks massive thermal ramps**: If `dm_ast` frequencies are chosen from the raw ramp-contaminated periodogram (without CBV orthogonalization), low-frequency $1/f$ ramp power pins `f_pk` to the $0.045\,\mathrm{d}^{-1}$ boundary and protects the thermal ramp inside `dm_ast` ($\sigma_\theta = \infty$), leaving **$224\text{–}287\,\mathrm{ppm}$ RMS ($825\text{–}1{,}744\,\mathrm{ppm}$ peak-to-peak)** of unsubtracted thermal drift in the light curve.

2. **Spot-contaminated CBVs create severe collinearity ($\mathrm{VIF} = 33.7$) on intermediate modules**: Because the prototype allows reference stars with `mad_ppm < 25,000` (`2.5%` spot modulation!), slow starspot ripples leak into intermediate-module CBVs. On Module 9 (45 Pleiades stars) and Module 14 (80 stars), the canonical correlation between $X_{\mathrm{CBV}}$ ($K = 6$) and a 2-harmonic rotator reaches **$r_{\mathrm{can}} = 0.9850$ ($\mathrm{VIF} = (1 - r_{\mathrm{can}}^2)^{-1} = 33.7$) at $P_{\mathrm{rot}} = 22.75\,\mathrm{d}$** and **$r_{\mathrm{can}} = 0.9686$ ($\mathrm{VIF} = 16.2$) at $P_{\mathrm{rot}} = 24.75\,\mathrm{d}$** (and $r_{\mathrm{can}} = 0.9999$ against the full $D = 15$ $\Phi_{\mathrm{phys}}$ dictionary for $P \ge 25\,\mathrm{d}$). Even when the exact true stellar frequency is known *a priori*, unpenalized $\sigma_\theta = \infty$ amplifies noise and quasi-periodic spot sidebands along the collinear direction by $\sqrt{\mathrm{VIF}} \approx 5.8\times$, inflating pure systematic trend distortion $\mathrm{RMS}(\hat{\mathbf{r}}_{\mathrm{CBV}} - \mathbf{r}_{\mathrm{true}})$ from $13.0\,\mathrm{ppm}$ ($P = 8\,\mathrm{d}$) to **$68.9\,\mathrm{ppm}$ ($P = 22.75\,\mathrm{d}$)**.

3. **Stage-1 boundary clamping ($0.045\,\mathrm{d}^{-1}$) and quotient-space attenuation blindness**: In [verify_k2sc_cbv_prototype.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/verify_k2sc_cbv_prototype.py#L386), `f_grid = np.linspace(0.045, 4.8, 8000)` truncates at $P = 22.2\,\mathrm{d}$. For a $28\,\mathrm{d}$ rotator ($f = 0.0357\,\mathrm{d}^{-1}$), residual power clamps onto the wrong boundary frequency $f_{\mathrm{pk}} = 0.0450\,\mathrm{d}^{-1}$, and equipping that wrong frequency with $\sigma_\theta = \infty$ blows up systematic distortion to **$408.8\,\mathrm{ppm}$**! Furthermore, running standard Lomb–Scargle on $\mathbf{r}_1 = (I - P_{\mathrm{CBV}})\mathbf{y}$ ignores the geometric attenuation $\|(I - P_{\mathrm{CBV}})\mathbf{u}_f\|_2^2 \propto (1 - r_{\mathrm{can}}^2)$, causing Stage 1 to go blind to moderate-SNR slow rotators.

Replacing naive orthogonalized Lomb–Scargle with a **regularized quotient-space profile-likelihood scan** down to $0.022\,\mathrm{d}^{-1}$ ($P = 45\,\mathrm{d}$) on $\tilde{U}_f = (I - Q_0 Q_0^\top)[\cos(2\pi f\mathbf{t}),\, \sin(2\pi f\mathbf{t})]$,

$$\Delta\chi^2_{\mathrm{quot}}(f) = \frac{1}{\hat{\sigma}_y^2}\,\mathbf{r}_1^\top \tilde{U}_f \Big(\tilde{U}_f^\top \tilde{U}_f + (\hat{\sigma}_y / \sigma_{\theta,0})^2 I_2\Big)^{-1} \tilde{U}_f^\top \mathbf{r}_1,$$

paired with quiet-star reference selection (cutting Module-9 $\mathrm{VIF}$ from $33.7$ down to **$4.4$**) and **finite Woodbury Gaussian priors on both $\boldsymbol{\beta}$ and $\boldsymbol{\theta}$** ([Woodbury matrix identity](https://en.wikipedia.org/wiki/Woodbury_matrix_identity), ensuring bounded marginal variance when $r_{\mathrm{can}} \to 1$), outperforms the prototype across the entire slow-rotator band:

| True Stellar Period $P_{\mathrm{rot}}$ ($\mathrm{d}$) | Raw-LS Stage 1 ($\sigma_\theta = \infty$) Trend Error ($\mathrm{ppm}$) | Prototype Stage 1+2 ($\sigma_\theta = \infty$) Trend Error ($\mathrm{ppm}$) | Known-$f$ Unpenalized ($\sigma_\theta = \infty$, $\mathrm{VIF} = 33.7$) Floor ($\mathrm{ppm}$) | **Verified Fix: Quiet-Ref Bank + Quotient-Profile Stage 1 + Finite Woodbury MAP** ($\mathrm{ppm}$) |
|---:|---:|---:|---:|---:|
| **$8.00$** | $256.6$ | $19.3$ | $13.0$ | **$12.5$** |
| **$10.29$** *(Maia)* | $77.6$ | $14.8$ | $14.5$ | **$14.8$** |
| **$14.00$** | $135.3$ | $36.1$ | $32.4$ | **$35.9$** |
| **$20.00$** | $287.4$ | $112.3$ | $64.6$ | **$61.7$** |
| **$22.75$** *(Mod-9 VIF peak)* | $224.0$ | $132.0$ | $68.9$ | **$73.8$** |
| **$28.00$** *(Slow M/K rotator)* | $269.4$ | **$408.8$** | $67.1$ | **$171.1$** |

---

## 3. Attack Vector 2 (`CRITICAL` C3 & `MAJOR` M2, M3): Smooth Subspace Kinks, Split Steps, Channel Gradients, & `from_hdu` Trap

### 3.1 Semi-Flagged Thruster Kinks (`valid_cad >= 50`), `K2SC` Split Steps, & Saturated `HALO` Edge Misfits (`MAJOR` M2)

Auditing the ensemble residuals across Module 15 and all seven `HLSP_HALO` Sisters reveals three localized systematic structures that the prototype's 8-segment ($\Delta\tau = 8.85\,\mathrm{d}$) cubic B-spline + $\tau \ge 0.6\,\mathrm{d}$ dictionary smooths across:

- **Loose `valid_cad >= 50` gate admits semi-flagged thruster/Argabrightening cadences**: Requiring only $50 / 913$ valid stars ($5.5\%$; [verify_k2sc_cbv_prototype.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/verify_k2sc_cbv_prototype.py#L574)) keeps cadences where $> 65\text{–}90\%$ of the cluster was flagged bad—such as $\mathrm{BKJD}\ 2287.562$ ($\Delta t = 58.74\,\mathrm{d}$, only $18 / 178$ Module-15 reference stars unflagged), producing a **$-3{,}345.9\,\mathrm{ppm}$** spike in the ensemble median residual. Raising the gate to `valid_cad >= 450` ($\approx 50\%$ cluster coverage) cleanly marks those degraded cadences `GAP = True`.

- **Archival `K2SC` spatial split discontinuities at `BKJD = 2240.0` and `2273.0`**: Every archival `HLSP_K2SC` v2 header specifies `SPLITS = '[ 2240.  2273.]'` ($\Delta t = 11.20\,\mathrm{d}$ and $44.20\,\mathrm{d}$). Because `K2SC` fits independent 2D $(x, y)$ GPs on the three segments without continuity constraints across split boundaries, `trposi` exhibits sharp step jumps across $2240.0$ and $2273.0$ (90th-percentile $|\Delta\texttt{trposi}| = \mathbf{48{,}860\,\mathrm{ppm}}$ at $2240.0$ and **$7{,}870\,\mathrm{ppm}$** at $2273.0$, originally compensated by `trtime`!). Adding `trtime` back into $F_{\mathrm{pos}}$ exposes residual split steps that $C^2$ cubic B-splines cannot fit. Augmenting $\Phi_{\mathrm{phys}}$ with two zero-mean Heaviside step basis vectors $\mathbb{I}(t > 2240.0)$ and $\mathbb{I}(t > 2273.0)$ plus a faster post-slew thermal mode ($\tau = 0.25\,\mathrm{d}$) lowers the ensemble-median residual RMS across the 31 quietest Module-15 stars ($\sigma_{\mathrm{ptp}} < 250\,\mathrm{ppm}$) from $93.2$ to **$89.7\,\mathrm{ppm}$** (cutting $> 100\,\mathrm{ppm}$ excursion cadences from $698$ to $620$) without injecting high-frequency SPB noise.

- **Saturated `HLSP_HALO` bleed-column vs unsaturated `K2SC` `SAP` edge divergence**: Visual inspection of Panels (c) and (e) of [k2sc_cbv_verification.png](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/figures/k2sc_cbv_verification.png) at Days $0\text{–}3$ and Days $67\text{–}70.8$ reveals sharp edge hooks on Taygeta and Maia. Measuring 12-hour smoothed (`median_filter(25)`) non-astrophysical residuals on all 7 `HLSP_HALO` Sisters confirms localized edge misfits of **$-659 / +393\,\mathrm{ppm}$ on Taygeta**, **$-913 / -230\,\mathrm{ppm}$ (Days 67–71) on Atlas**, **$-1{,}358 / +380\,\mathrm{ppm}$ (Days 0–3) on Merope**, and **$-1{,}077 / +865\,\mathrm{ppm}$ (Days 0–3) on Pleione**. Physically, $39 \times 39$ TV-weighted saturated bleed columns experience a $10\text{–}45\times$ larger thermal ramp ($27{,}000\,\mathrm{ppm}$ vs $\sim 600\,\mathrm{ppm}$ in quiet `SAP` masks) with steeper Day $0\text{–}2$ focus relaxation and Day $68\text{–}71$ DVA edge gradients; adding the fast $\tau = 0.25\,\mathrm{d}$ exponential and a 2-knot boundary-refined B-spline (e.g. extra knots at Days $2.5$ and $67.5$) directly addresses these boundary hooks without discarding Day $0.00$ cadences.

### 3.2 Spot-Contaminated Reference Selection vs Module-15 Output-Channel Gradients (`MAJOR` M3)

The plan claims (Section 4.2, line 111) that $Q_{\mathrm{phys}}$ captures "$91.0\%$ of the top-4 broadband EMPCA variance". In fact, checking each vector individually on Module 15 shows that while broadband vectors 1–2 lie $98.7\%$ and $91.0\%$ inside $Q_{\mathrm{phys}}$, **$89.4\%$, $93.2\%$, $62.4\%$, and $72.1\%$ of broadband EMPCA vectors 3, 4, 5, and 6 sit *outside* $Q_{\mathrm{phys}}$**! The root cause is lines 582–600 of [verify_k2sc_cbv_prototype.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/verify_k2sc_cbv_prototype.py#L582-L600): `cand` admits stars with `mad_ppm < 25,000` ($2.5\%$ variability!) and computes pairwise correlations $|r_{ij}|$ **after** projecting every star onto smooth $Q_{\mathrm{phys}}$, which strips $0.5\text{–}6\,\mathrm{d}$ starspot modulation during selection and then feeds the un-smoothed spotted light curves into `huber_irls_empca`!

Across truly quiet Module-15 stars ($\sigma_{\mathrm{ptp}} < 400\,\mathrm{ppm}$, $\operatorname{MAD} < 3{,}500\,\mathrm{ppm}$), the four readout channels of Module 15 exhibit genuine opposite-sign DVA tilts over Days $10\to 70$: **$-546\,\mathrm{ppm}$ on Ch 49 (`15.1`: Atlas, Pleione)**, **$-52\,\mathrm{ppm}$ on Ch 50 (`15.2`)**, **$+290\,\mathrm{ppm}$ on Ch 51 (`15.3`: Electra)**, and **$+376\,\mathrm{ppm}$ on Ch 52 (`15.4`: Alcyone, Maia, Merope, Taygeta)** (and $+5{,}832\,\mathrm{ppm}$ across all 60 `cand` stars on Ch 52!). However, when we tested naive per-channel 6-mode CBVs using the prototype's spot-contaminated `cand` pool ($N_{\mathrm{ref}} = 32\text{–}60$ per channel) + unregularized `prior_sigma`, starspot leakage into trailing channel modes **degraded** `HALO` Electra from $217.4$ to **$1{,}124.8\,\mathrm{ppm}$** and Taygeta from $362.6$ to **$901.0\,\mathrm{ppm}$**! Conversely, Leave-One-Star-Out cross-validation on pooled Module 15 ($6{,}874.7\,\mathrm{ppm}$ in-sample vs $6{,}878.4\,\mathrm{ppm}$ LOO) and hierarchical 4G+2L on Module 9 ($2{,}334.4\,\mathrm{ppm}$ in-sample vs $2{,}395.7\,\mathrm{ppm}$ LOO, vs $2{,}408.2\,\mathrm{ppm}$ Global-6) shows minimal LOO overfitting once $Q_{\mathrm{phys}}$ is enforced. **Recommended architecture**: tighten `cand` pre-filtering to `mad_ppm < 4,500` (on `X_pos_exact` *before* $Q_{\mathrm{phys}}$ projection!) and represent Module-15 channels **hierarchically (`4 Module-15 modes + 2 orthogonalized local channel modes`)** with calibrated finite $\sigma_{\beta,k}$ priors so channel-level DVA tilts are captured without small-$N$ spot overfitting.

### 3.3 Silent 0-Row Failure in `KeplerCotrendingBasisVectors.from_hdu` (`CRITICAL` C3)

Step 2 of the plan (Section 6.3, line 203) proposes saving `data/k2sc_c04_pleiades_cbvs.fits` with `MODOUT_<m>_<o>` extensions loadable via `KeplerCotrendingBasisVectors`. Inspecting [cbvcorrector.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/.venv/lib/python3.12/site-packages/lightkurve/correctors/cbvcorrector.py#L1445-L1486) and testing `from_hdu` directly in `pyquick` uncovered a lethal `lightkurve` trap:

1. `from_hdu` checks `'CAMPAIGN' in hdu['PRIMARY'].header`, looks up `MODOUT_{module}_{output}` (so hardcoding `output=1` as in [verify_k2sc_cbv_prototype.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/verify_k2sc_cbv_prototype.py#L319) fails for Outputs 2, 3, and 4!), and then executes `dataTbl['TIME_MJD']` (`format='mjd', scale='utc'`) and `dataTbl['GAP'] = dataTbl['GAPFLAG']` **inside a bare `try: ... except:` block**!
2. If you write `build_kepler_cbv_object`'s table (`TIME` in BKJD + `GAP`) to FITS and call `KeplerCotrendingBasisVectors.from_hdu(hdul, module=15, output=4)`, `from_hdu` raises `KeyError: 'TIME_MJD'`, **catches and silences it**, and returns an empty `KeplerCotrendingBasisVectors` (`len == 0`)!
3. **Verified Fix**: Write `'CAMPAIGN': 4` in `PRIMARY`, write all 26 active `MODOUT_<m>_<o>` extensions (plus a companion `CBV_PRIORS` table storing singular values $S_{m,o,1..6}$), convert BKJD timestamps to `TIME_MJD = t_bkjd + 2454833.0 - 2400000.5` (`54832.5 + t_bkjd`), and name the gap column `GAPFLAG` (verified in `pyquick`: `len(cbv_loaded_good) == 3424`).

---

## 4. Attack Vector 4 (`MAJOR` M4 & M5, `MINOR` m2): `k2sc` v2.0 JAX Recompilation, DR6-vs-DR25 Divergence, & Sawtooth Scope

Figure 2 illustrates the exact JAX compilation split inside `/Users/benpope/code/k2sc` (`v2-dev`) discovered by our sequential multi-star benchmark.

```mermaid
flowchart TD
    subgraph StaticOpt["Static-Shape Training Path (Compiles Once per kernel_id)"]
        O1["DtData.create_training_set()<br/>nrandom=400 + 6x50 = Fixed N_tr = 700"]
        O2["_jit_map_neglnposterior_precomputed<br/>& _jit_val_and_grad_precomputed"]
        O3["opt_cache = 2 across all stars!<br/>(1 BasicKernel + 1 QuasiPeriodicKernel)"]
    end

    subgraph DynPred["Dynamic-Shape Predict Leak (detrender.py:369 -> gp.py:529)"]
        D1["Pass 1: _initial_outlier_and_period_pass<br/>masked_inputs shape (n_q0, 3) e.g. (2827, 3)"]
        D2["Pass 2: _fit_single_aperture_valid<br/>masked_inputs shape (nptm, 3) e.g. (3293, 3)"]
        D3["_jit_build_gp + _jit_solve_tril_alpha + _jit_cross_and_components<br/>Recompiles 3300x3300 Cholesky 1-2x EVERY STAR (+1.65 s/star, RSS -> 1.18+ GiB)!"]
    end

    subgraph FixPred["1-Call Static Fix Already in Codebase (gp.py:469)"]
        S1["predict_components_masked_jax(pv, X_full, y_full, mask, ...)<br/>Static shape (3424, 3) via _BlockMaskedKernel"]
        S2["static_pred_cache = 2 total!<br/>Matches dynamic predict to 3.4e-16..5.8e-11, 0s recompile!"]
    end

    O1 -->|"static (700, 3)"| O2 -->|"zero per-star recompile"| O3
    D1 -->|"new shape"| D3
    D2 -->|"new outlier count"| D3
    D3 -.->|"replace with"| S1 -->|"constant N=3424"| S2
```

*Figure 2: Exact JAX compilation audit of `/Users/benpope/code/k2sc`: hyperparameter optimization uses a static $N_{\mathrm{tr}} = 700$ grid, whereas `Detrender.predict` dynamically slices `(nptm, 3)` instead of calling `predict_components_masked_jax`.*

### 4.1 Sequential `k2sc` v2.0 Recompilation & RSS Benchmark (`MAJOR` M4)

Running 5 real Campaign 4 Pleiades stars sequentially in a **single** `/Users/benpope/code/k2sc/.venv/bin/python` worker via `pyquick` (`adversarial_audit_k2sc_cbv.py --jax-audit`) reveals a subtle two-part result that corrects Table 6.2 of the plan:

| Sequential Step | Star (`EPIC`) | Unmasked `nptm` | `N_tr` | Selected Kernel | Wall Time ($\mathrm{s}$) | Warm `predict` ($\mathrm{ms}$) | Peak RSS ($\mathrm{MiB}$) | `opt_grad` JIT Cache | `_jit_build_gp` Dyn Cache | `predict_masked` Static Cache | Static vs Dyn Max Rel Diff |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | `211082420` *(HD 23642)* | $2{,}762$ | $700$ | `QuasiPeriodic` | $10.86$ | $58.6$ | $832.4$ | $1$ | **$2$** | $1$ | $3.36 \times 10^{-16}$ |
| **2** | `211044267` *(V650 Tau)* | $3{,}293$ | $700$ | `BasicKernel` | $3.94$ | $24.5$ | **$1{,}087.4$** | $2$ | **$4$** | $2$ | $1.88 \times 10^{-16}$ |
| **3** | `211088007` *(V624 Tau)* | $3{,}258$ | $700$ | `QuasiPeriodic` | $6.53$ | $35.9$ | $1{,}087.4$ | $2$ | **$6$** | $2$ | $7.58 \times 10^{-15}$ |
| **4** | `211014116` *(HD 25201B)* | $3{,}292$ | $700$ | `QuasiPeriodic` | $4.89$ | $32.1$ | **$1{,}136.2$** | $2$ | **$7$** | $2$ | $4.53 \times 10^{-16}$ |
| **5** | `211072836` *(V647 Tau)* | $3{,}193$ | $700$ | `QuasiPeriodic` | $5.41$ | $32.5$ | $1{,}136.2$ | $2$ | **$8$** | $2$ | $5.84 \times 10^{-11}$ |
| **Warm Re-run** | `211044267` *(same shape)* | $3{,}293$ | $700$ | `BasicKernel` | **$2.29$** | $24.5$ | $1{,}136.2$ | $2$ | **$8$** | $2$ | — |

- **What `k2sc` v2.0 gets right**: Because `DtData.create_training_set` ([dtdata.py](file:///Users/benpope/code/k2sc/src/dtdata.py#L46-L224)) draws a constant $N_{\mathrm{tr}} = 400 + 6 \times 50 = 700$ training subset whenever a star has $\ge 700$ clean cadences, the optimizer's Cholesky objective (`_jit_val_and_grad_precomputed`) compiles **only once per kernel family** (`opt_cache = 2`), and true per-star runtime on Apple Silicon (`3.9–6.5 s`, warm `2.3–5.0 s`) is actually **$2.5\times$ faster** than the $15.2\,\mathrm{s}$ quoted in Table 6.2!

- **Where `Detrender.predict` leaks compilations and RAM**: Both `_initial_outlier_and_period_pass` ([pipeline.py](file:///Users/benpope/code/k2sc/src/pipeline.py#L476)) and `_fit_single_aperture_valid` ([pipeline.py](file:///Users/benpope/code/k2sc/src/pipeline.py#L648)) call `Detrender.predict` ([detrender.py](file:///Users/benpope/code/k2sc/src/detrender.py#L369)), which feeds `self.data.masked_inputs` of star- and outlier-specific shape `(nptm, 3)` into `@jax.jit`-compiled `_jit_build_gp`, `_jit_solve_tril_alpha`, and `_jit_cross_and_components`. That triggers **1–2 fresh $3300 \times 3300$ `float64` Cholesky XLA compilations on nearly every star**, adding **`+1.65 s/star` ($42\%$ overhead on `BasicKernel`)** and pushing worker RSS past the plan's $981.3\,\mathrm{MiB}$ figure on **Star 2** (`1,087.4 MiB`, reaching `1,182.9 MiB` by Star 5 in our 6-star test). Across a 300–913 star single-worker batch, retaining hundreds of distinct `(nptm, 3)` XLA executables risks breaching `pyslot`'s 5 GB `RLIMIT_AS` ceiling. Routing `Detrender.predict` through `predict_components_masked_jax` (already implemented in [gp.py](file:///Users/benpope/code/k2sc/src/gp.py#L469-L525)!) locks the shape to `(3424, 3)` (`static_pred_cache = 2` forever) while matching dynamic `predict` to $3.4 \times 10^{-16}\text{–}5.8 \times 10^{-11}$, or—without touching `/Users/benpope/code/k2sc`—calling `jax.clear_caches()` every 25 stars caps worker RSS safely below $1.3\,\mathrm{GiB}$.

### 4.2 Audit of the "Only 33 Stars" Filter & DR6-vs-DR25 `SAP_FLUX` Non-Equivalence (`MAJOR` M5 & `MINOR` m2)

1. **Off-by-one count & `AP_WARN` header bug (`MINOR` m2)**: Across all 913 `HLSP_K2SC` files, `EPIC 211073598` satisfies *both* `med_flux <= 0` (`-1,183.6 e-/s`) and `CDPPT >= 0.98 * CDPPR`, so the plan's filter selects **32 unique stars**, not 33. In addition, archival `k2SC v0.9` wrote `AP_WARN = True` in **`913 / 913` ($100\%$)** of Campaign 4 FITS headers, so `AP_WARN` must never be used as a quality mask.

2. **Ratio filter `CDPPT >= 0.98 * CDPPR` misses severe partial sawtooth failures (`MAJOR` M5a)**: Whenever 2016 `k2SC v0.9` removed 5%–50% of a massive roll sawtooth, `CDPPT / CDPPR < 0.98` passes the plan's filter even though thousands of ppm of 6-hour thruster sawtooth remain! Outside the 32 flagged stars, **26 stars** still exhibit narrowband $[4.05, 4.12]\,\mathrm{d}^{-1}$ peaks with $\mathrm{SNR} > 5.0$, and **478 stars** retain $> 100\,\mathrm{ppm}$ of high-pass flux directly coupled to piecewise quadratic $(x, y)$ roll motion. For example, `EPIC 210947895` (`CDPPR = 2,933`, `CDPPT = 2,336`, ratio $0.797 < 0.98$) passes the plan's filter with a **$20{,}983\,\mathrm{ppm}$ ($\mathrm{SNR} = 69.3$) peak at $4.08\,\mathrm{d}^{-1}$** ($1{,}449\,\mathrm{ppm}$ phase-locked to $(x, y)$), and `EPIC 211015877` (`CDPPT / CDPPR = 0.9695`) misses the `0.98` cutoff by `0.01` while carrying **$2{,}251\,\mathrm{ppm}$** of $(x, y)$-coupled sawtooth! Replacing the arbitrary `0.98` threshold with a physical selector—`med_raw <= 0 | (CDPPT >= 0.92 * CDPPR) | (saw_xy_amp > 150 ppm & r2_xy > 0.05) | (saw_snr > 5 & r2_xy > 0.03)`—identifies **79 stars** ($\sim 8\,\mathrm{min}$ in 1 `pyslot` worker, or $\sim 3\,\mathrm{min}$ across 3 workers).

3. **Archival `HLSP_K2SC` v2 is 2015 K2 DR6, *not* bit-for-bit MAST DR25 `SAP_FLUX` (`MAJOR` M5b)**: Comparing reconstructed `raw_sap` from `HLSP_K2SC` v2 (`DATE = 2016-07-06`, pre-reprocessing K2 DR6) against our 46 local MAST `ktwo*-c04_llc.fits` files (`DATA_REL = 33`, K2 Global Reprocessing DR25) proves they are **not** bit-for-bit identical: normalized light curves differ by a median of **$243.5\,\mathrm{ppm}$** (90th percentile **$7{,}844.5\,\mathrm{ppm}$**), and on the flagship eclipsing binary **HD 23642 (`EPIC 211082420`)**, DR25 updated the photometric aperture and sky background, shifting median `SAP_FLUX` by **$+52.7\%$** ($22.20 \times 10^6\,\mathrm{e^-\,s^{-1}}$ in 2016 DR6 vs $14.54 \times 10^6\,\mathrm{e^-\,s^{-1}}$ in DR25; **$36{,}634\,\mathrm{ppm}$ normalized RMS difference**)! Furthermore, `HLSP_K2SC` `(x, y)` stores zero-referenced drift coordinates rather than CCD column/row `MOM_CENTR1/2` ($321\text{–}1{,}094\,\mathrm{pix}$ offset). Whenever a local DR25 `ktwo*-c04_llc.fits` file is present (46 Tier-1 stars, *especially* `HD 23642`), `k2sc` v2.0 should detrend the **DR25 `ktwo*-c04_llc.fits` (`SAP_FLUX`, `POS_CORR1`, `POS_CORR2`)** directly rather than reconstructing 2015 DR6 flux from `HLSP_K2SC` v2.

---

## 5. Required Upgrades Before Production Execution

To reconcile these findings cleanly into the final pipeline, the coordinator should enforce seven concrete modifications (all verified in [adversarial_audit_k2sc_cbv.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/adversarial_audit_k2sc_cbv.py)):

1. **Exact Clean-Cadence Median Anchor (`C1`)**: Replace `f_pos = flux + trtime - nanmean(trtime)` with $F_{\mathrm{pos}}^{\mathrm{exact}} = (F_{\mathrm{raw}} - \texttt{trposi}) + [\operatorname{med}_{\mathrm{good}}(F_{\mathrm{raw}}) - \operatorname{med}_{\mathrm{good}}(F_{\mathrm{raw}} - \texttt{trposi})]$ so $\operatorname{med}_{\mathrm{good}}(F_{\mathrm{pos}}^{\mathrm{exact}}) \equiv \operatorname{med}_{\mathrm{good}}(F_{\mathrm{raw}})$ to $0.0000\%$ on all 912 stars.

2. **Empirical Cadence Noise & Properly Scaled Priors (`C2`, `m1`)**: Replace corrupted `HLSP_HALO` `flux_err` ($822\times$ too high) and photon-only `HLSP_K2SC` `error` in `RegressionCorrector` weights with $\hat{\sigma}_{\mathrm{eff}} = \bar{F}\sqrt{\sigma_{\mathrm{ptp}}^2 + \sigma_{\mathrm{red}}^2}$, scale `dm_cbv.prior_sigma` by $\bar{F}\,\hat{\sigma}_{\mathrm{ramp},1}\sqrt{T_{\mathrm{valid}}}\,(S_k / S_1)$ (adapting $\hat{\sigma}_{\mathrm{ramp},1}$ to each target's initial ramp amplitude so saturated `HALO` ramps are not over-shrunk and quiet `SAP` stars are genuinely regularized), and lock a single production hyperparameter tuple (`n_cbvs=6`).

3. **MAST-Compliant `from_hdu` FITS Schema (`C3`)**: Write `'CAMPAIGN': 4` in `PRIMARY`, write all 26 active `MODOUT_<m>_<o>` HDUs (never hardcoding `output=1`), store `TIME_MJD = t_bkjd + 54832.5` (UTC/MJD) and `GAPFLAG` so `KeplerCotrendingBasisVectors.from_hdu` loads all 3,424 rows cleanly, and store singular-value prior weights in an accompanying `CBV_PRIORS` HDU.

4. **Quiet Pre-Selection + Quotient-Space Profile Stage 1 + Finite Woodbury $\Sigma_\theta$ (`M1`, `M3`)**: Pre-filter reference candidates on raw `mad_ppm < 4,500` *before* $Q_{\mathrm{phys}}$ projection (cutting Module-9 $\mathrm{VIF}$ from $33.7$ to $4.4$), extend Stage-1 frequency search down to $0.020\,\mathrm{d}^{-1}$ ($P = 50\,\mathrm{d}$) using the regularized quotient-space profile statistic $\Delta\chi^2_{\mathrm{quot}}(f)$, and place a finite empirical-Bayes Gaussian prior $\Sigma_\theta$ (`~1.5 * A_hat`) on `dm_ast` instead of $\sigma_\theta = \infty$.

5. **Coverage Gate `valid_cad >= 450` + Split-Step & Fast-Thermal Basis (`M2`, `M3`)**: Raise the valid-cadence threshold from $50$ ($5.5\%$) to $450$ ($\sim 50\%$, eliminating the $-3{,}346\,\mathrm{ppm}$ semi-flagged thruster kink at $\mathrm{BKJD}\ 2287.56$), augment $\Phi_{\mathrm{phys}}$ with zero-mean split steps $\mathbb{I}(t > 2240.0)$, $\mathbb{I}(t > 2273.0)$, a fast $\tau = 0.25\,\mathrm{d}$ thermal mode, and boundary knots at Days $2.5$ and $67.5$, and use a `4 Module-15 + 2 Channel` hierarchical basis across Channels 49–52.

6. **Physical 79-Star Re-Detrend Selector & DR25 Input Preference (`M5`, `m2`)**: Expand the surgical `k2sc` v2.0 re-detrend list from the 32 `CDPPT >= 0.98 * CDPPR` targets to the **79 targets** failing the physical $(x, y)$-coupled sawtooth + `CDPPT >= 0.92 * CDPPR` audit, and prefer local DR25 `ktwo*-c04_llc.fits` inputs (`DATA_REL = 33`) over 2015 DR6 `HLSP_K2SC` reconstructions whenever available (mandatory for `HD 23642`!).

7. **Bounded JAX Cache / Static Masked Predict in `k2sc` Worker (`M4`)**: Route `Detrender.predict` through `predict_components_masked_jax` (`static_pred_cache = 2`, saving $+1.65\,\mathrm{s/star}$) or call `jax.clear_caches()` every 25 stars in the `pyslot` batch loop so multi-star worker RSS never drifts above $1.3\,\mathrm{GiB}$.
