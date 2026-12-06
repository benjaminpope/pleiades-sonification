# Post-Execution Adversarial Referee Audit: `K2` Campaign 4 `K2SC` + Ensemble CBV Production Pipeline

**Independent Referee:** Gemini 4 Carbon (`gemini-4-carbon-high`)  
**Audited Production Scripts:** [stage_dr25_and_select_targets.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/stage_dr25_and_select_targets.py), [run_k2sc_v2_batch.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/run_k2sc_v2_batch.py), [build_and_apply_ensemble_cbvs.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/build_and_apply_ensemble_cbvs.py), and [update_kiosk_79stars_from_cbv.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/update_kiosk_79stars_from_cbv.py)  
**Audited Production Artefacts on Disk:** [k2sc_c04_pleiades_cbvs.fits](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/data/k2sc_c04_pleiades_cbvs.fits), [k2sc_cbv_calibrated_79.npz](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/data/k2sc_cbv_calibrated_79.npz), `data/k2sc_v2_patches/*.npz` (124 runs), [uks018_79stars_cbv_metrics.csv](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/catalogs/uks018_79stars_cbv_metrics.csv), [touchscreen_stars.json](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/catalogs/touchscreen_stars.json), [sonification_examples_index.json](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/audio/sonification_examples_index.json), and [index.html](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/app/index.html)  
**Reproducible Audit Suite:** [adversarial_audit_cbv_execution.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/adversarial_audit_cbv_execution.py) (verified in `pyquick`, strictly read-only)

---

## Executive Verdict & Severity-Ranked Findings

Cross-examining the executed production code and binary outputs on disk against the promises in [k2sc_cbv_adversarial_review.md](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/reports/k2sc_cbv_adversarial_review.md) and [k2sc_ensemble_cbv_plan.md](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/reports/k2sc_ensemble_cbv_plan.md) establishes a sharp split between genuine scientific gains and silent implementation regressions. On the positive side, clean-median $F_{\mathrm{pos}}$ anchoring (`Fix C1`) achieved $0.000000\%$ DC bias across all 913 stars, all 124 fresh DR25 `k2sc` v2.0 runs reduced combined 6.5-hour noise (`cdpp_c < cdpp_r` on $124 / 124$ stars), all 6+ display stars with high $4.00\text{–}4.16\,\mathrm{d}^{-1}$ power reflect genuine astrophysical harmonics rather than thruster sawtooth, and Rebull et al. (2016a) rotation-period recovery across all 754 periodic Campaign 4 cluster members jumped from $7.8\%$ ($59 / 754$) in archival whitened `HLSP_K2SC` to **$93.0\%$ ($701 / 754$) on the fundamental** and **$98.3\%$ ($741 / 754$) including harmonics**.

However, forensic testing in [adversarial_audit_cbv_execution.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/adversarial_audit_cbv_execution.py) uncovered **two `CRITICAL` defects**, **three `MAJOR` mathematical/implementation regressions** (including several places where docstrings and figure legends claim fixes from the prior referee report that were omitted from the executed code), and **two `MINOR` scoping/bookkeeping issues**. Most notably, the flagship eclipsing binary **HD 23642 (`V1229 Tau`, `EPIC 211082420`) had all 29 of its deep primary eclipses decapitated** by an unmasked half-period bug paired with `M_OUTLIER_D` deletion, and [k2sc_c04_pleiades_cbvs.fits](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/data/k2sc_c04_pleiades_cbvs.fits) breaks three standard `lightkurve` workflows (`cbv.interpolate`, `lk.read` + `CBVCorrector`, and unmasked `GAPFLAG` calls).

| ID | Severity | Component / Artefact | Forensic Finding | Verified Impact in `pyquick` |
|---|---|---|---|---|
| **E-C1** | **CRITICAL** | [run_k2sc_v2_batch.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/run_k2sc_v2_batch.py#L131) & [build_and_apply_ensemble_cbvs.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/build_and_apply_ensemble_cbvs.py#L124) | `p_mask_period=2.4611` masked only secondary eclipses ($\phi = 0$) of `HD 23642`; `k2sc` flagged all 29 primary-eclipse bottoms ($\phi = 0.5$) as `M_OUTLIER_D (16)`, which `bad_q` deleted | Median primary eclipse depth collapsed **$-33{,}880 \to -13{,}312\,\mathrm{ppm}$** in `cal_npz`; popup `min(lc_y)` truncated from **$-42{,}594$ to $-16{,}329\,\mathrm{ppm}$** (15 bottom points deleted!) |
| **E-C2** | **CRITICAL** | [k2sc_c04_pleiades_cbvs.fits](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/data/k2sc_c04_pleiades_cbvs.fits) (`TIME_MJD`, `GAPFLAG`, DR6 grid) | (a) `cbv.interpolate(lc)` sees MJD vs BKJD ($54{,}832.5\,\mathrm{d}$ offset) and zeroes all CBVs (`+67.43 s` `UTC`-vs-`TDB` skew after reformatting); (b) 3,424-row DR6 grid misses **46 cadences** present in $124 / 124$ DR25 LLC files, while `lk.read` + `CBVCorrector` raises `IndexError`; (c) `np.interp` fills `GAPFLAG` rows, breaking `to_designmatrix()` | `interpolate()` returns **`0.000e+00`**; `lk.read()` crashes (`3282` vs `3281`); unmasked `CBVCorrector` injects **$211.7\,\mathrm{ppm}$ RMS ($2{,}671\,\mathrm{ppm}$ ptp)** bias on quiet `EPIC 211097388` |
| **E-M1** | **MAJOR** | [build_and_apply_ensemble_cbvs.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/build_and_apply_ensemble_cbvs.py#L513-L520) (`Fix C2` regression) | Dead-code `450 ppm` clip floor overridden by `0.70 * sigma_ramp1_frac = 3,558.9 ppm`, Huber-inflated $S_6/S_1 = 0.1441$, and diagonal white-noise $T = 3{,}292$ treatment of autocorrelated red stellar noise ($N_{\mathrm{indep}} \approx 16.8$) | `k_eff_cbv` median is **$5.996 / 6$** ($54 / 79 \ge 5.99$; `6.000` on $209\,\mathrm{ppm}$ quiet star!); 10-day block-CV RMSE jumps **$+60.2\%$ at $K = 6$** ($169.7 \to 271.9\,\mathrm{ppm}$); red-noise MC error **$385.1$ vs $232.3\,\mathrm{ppm}$** |
| **E-M2** | **MAJOR** | [build_and_apply_ensemble_cbvs.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/build_and_apply_ensemble_cbvs.py#L192-L219) & `#L528-L560` (`Fix M1/M2` regression) | Executed code omitted promised $\tau = 0.25\,\mathrm{d}$ mode, Days $2.5 / 67.5$ boundary knots, and `< 0.062 d^-1` Stage-1 scan; linear `221`-bin median SNR missed SPB fundamentals and omitted quotient de-attenuation in `pls` | Leaves **$3{,}785\,\mathrm{ppm}$ Day 0–12 dip on Taygeta** ($2{,}210\text{–}5{,}461\,\mathrm{ppm}$ across all 6 SPB Sisters) + **$408\,\mathrm{ppm}$ spurious $0.10\,\mathrm{d}^{-1}$ peak**; Taygeta Stage 1 picked `1.35385`, Electra `""`, Maia shifted $+3.5\%$ (`9.94 d`) |
| **E-M3** | **MAJOR** | [build_and_apply_ensemble_cbvs.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/build_and_apply_ensemble_cbvs.py#L857-L892) (`Fix M3` & circularity) | Filtered post-$Q_{\mathrm{phys}}$ `mad_stell_ppm < 8,000` instead of raw `mad_ppm < 4,500`, admitting $114 / 152$ high-MAD stars (up to $61{,}952\,\mathrm{ppm}$) and **$31 / 79$ display stars** into $N_{\mathrm{ref}}$ | Exact LOO EMPCA reveals **$+30.0\%$ ($+325\,\mathrm{ppm}$, $610\,\mathrm{ppm}$ pointwise)** self-subtraction on `EPIC 211089323` ($\sin\theta_{\max} = 0.251$) and **$+17.8\%$ ($+501\,\mathrm{ppm}$, $867\,\mathrm{ppm}$ pointwise)** on `EPIC 211066615` (`+89%..+130%` on Mods 9 & 14) |
| **E-m1** | **MINOR** | [build_and_apply_ensemble_cbvs.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/build_and_apply_ensemble_cbvs.py#L64) & `#L389` (`Fix M2/M3` drift) | `MODOUT_m_1..4` are bit-identical (`0.0` diff, omitting promised `4+2` channel basis); split steps at `2240, 2273` omitted; `K2_BAD_QUALITY` omitted `PossThruster` & Argabrightening | Residual quiet-star channel tilts of $-12.8$ to $-61.2\,\mathrm{ppm}$; $1{,}385\text{–}1{,}797\,\mathrm{ppm}$ median `N_ref` split steps smoothed over; `cad 106620` leaked a **$-700.4\,\mathrm{ppm}$ spike on Pleione** |
| **E-m2** | **MINOR** | [stage_dr25_and_select_targets.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/stage_dr25_and_select_targets.py#L180-L196) & [run_k2sc_v2_batch.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/run_k2sc_v2_batch.py#L141) | "79 display stars" conflates 79 full-C4 surgical targets with a padded 79-star FOV subset; `.npz` `z["f_pos"]` anchored on `quality == 0` instead of `K2_BAD_QUALITY` | Display 79 = **7 `HALO` + 27 surgical ($G \le 15$) + 45 non-surgical fill-ins** (9 in-FOV surgical stars dropped); `40 / 124` `.npz` `z["f_pos"]` have DC offset up to $-0.92\%$ (re-anchored cleanly downstream) |
| **V-1** | **VERIFIED** | `data/k2sc_v2_patches/*.npz` (124 DR25 runs) | Forensic $(x, y)$ roll-coupling and harmonic audit across all 124 `k2sc` v2.0 runs and all 7 display stars with `saw_4p08_after_ppm > 450 ppm` | **`0 / 124` stars have `cdpp_c > cdpp_r`**; $(x, y)$ sawtooth cut by $35\text{–}413\times$; all high $4.00\text{–}4.16\,\mathrm{d}^{-1}$ peaks are genuine stellar harmonics ($5 f_{\mathrm{rot}}, 3 f_{\mathrm{rot}}, 10 f_{\mathrm{orb}}$) |
| **V-2** | **VERIFIED** | Downstream JSON, Audio & Rebull et al. (2016a) $P_{\mathrm{rot}}$ | End-to-end audit of `NaN`/`Inf` hygiene, $\delta$ Scuti TESS routing, 44 WAV/M4A renders, and cluster-wide rotation recovery | **`0` `NaN`/`Inf`** across 477 NPZ arrays & 79 JSON stars; $11 / 11$ $\delta$ Scuti are genuine A2–A9 pulsators ($22.6\text{–}41.5\,\mathrm{d}^{-1}$); Rebull $P_{\mathrm{rot}}$ recovery reaches **$93.0\%$ ($1\times$) / $98.3\%$ (w/ harmonics)** across 754 C4 stars |

---

## 1. Attack Vector 1: Promise vs Reality Audit (`E-M1`, `E-M2`, `E-m1`)

Figure 1 maps every discrepancy between the promised post-referee specification in the module docstrings of [build_and_apply_ensemble_cbvs.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/build_and_apply_ensemble_cbvs.py#L7-L20) and the code that actually executed in production.

```mermaid
flowchart TD
    subgraph Promised["Promised Referee Specification (Plan & Script Docstrings)"]
        P1["Pre-projection quiet gate: raw mad_ppm < 4,500<br/>+ valid_cad >= 450 & full K2 quality mask"]
        P2["Augmented Phi_phys* (D = 19): tau = 0.25..9.0 d<br/>+ Days 2.5 & 67.5 knots + 2240/2273 split steps"]
        P3["Module 15 Hierarchical Basis:<br/>4 Module-15 modes + 2 local Channel modes"]
        P4["Calibrated Finite-Woodbury MAP:<br/>De-attenuated Stage 1 [0.020, 4.8] d⁻¹ + genuine shrinkage"]
    end

    subgraph Executed["Actual Executed Code (build_and_apply_ensemble_cbvs.py)"]
        X1["Post-Q_phys mad_stell_ppm < 8,000 (114/152 raw MAD >= 4,500!)<br/>+ omitted PossThruster & Argabrightening bits"]
        X2["Uniform 8-seg B-spline + tau = (0.35, 0.9, 2.8, 8.5) (D = 14)<br/>ZERO boundary knots & ZERO split steps!"]
        X3["V_use, S_use = V_m, S_m on line 389:<br/>Bit-identical vectors across Outputs 1..4 on ALL 8 modules!"]
        X4["0.70 * sigma_ramp1_frac = 3,559 ppm floor + T = 3,292 white-noise weight<br/>+ un-deattenuated Stage 1 truncated at 0.062 d⁻¹ (P <= 16.1 d)"]
    end

    P1 -.->|"regressed at lines 64, 869"| X1
    P2 -.->|"regressed at lines 194-219"| X2
    P3 -.->|"regressed at line 389"| X3
    P4 -.->|"regressed at lines 514, 530"| X4
    X2 -->|"leaves unmodelled bleed dip"| D1["3,785 ppm Day 0-12 dip on Taygeta<br/>+ 408 ppm spurious 0.10 d⁻¹ peak"]
    X4 -->|"rho_6 ~ 1.4e-3"| D2["k_eff_cbv = 5.996 / 6 OLS collapse<br/>+60.2% 10d block-CV jump at K = 6"]
```

*Figure 1: Traceability audit comparing promised referee fixes in the [build_and_apply_ensemble_cbvs.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/build_and_apply_ensemble_cbvs.py) docstring against the executed code paths and their measured empirical consequences.*

### 1.1 Algebraic Origin of the `k_eff_cbv = 5.996 / 6` OLS Collapse & Trailing-Mode Overfitting (`MAJOR E-M1`)

Across all 79 display stars in [uks018_79stars_cbv_metrics.csv](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/catalogs/uks018_79stars_cbv_metrics.csv), `k_eff_cbv` spans $5.649$ to $6.000$ with a **median of $5.996$ out of $6$** ($76 / 79$ stars have $k_{\mathrm{eff,CBV}} \ge 5.90$, $54 / 79$ exceed $5.99$, and $22 / 79$ round to $6.000$). Even on ultra-quiet solar-type cluster star `EPIC 211097388` (`rms_before = 209.2 ppm`, `sigma_eff = 130.9 ppm`), `k_eff_cbv` equals $6.000$. Reconstructing the exact normal matrix $X^{\mathsf{T}} W X$ and prior precision $\Lambda_0 = \operatorname{diag}(\sigma_{\beta,k}^{-2})$ on lines 513–520 of [build_and_apply_ensemble_cbvs.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/build_and_apply_ensemble_cbvs.py#L513-L520) reveals that each orthonormal column $\|\mathbf{v}_k\|_2 = 1$ yields a dimensionless ridge ratio

$$\rho_k \equiv \frac{\lambda_k}{(X_{\mathrm{CBV}}^{\mathsf{T}} W X_{\mathrm{CBV}})_{kk}} \approx \frac{\hat{\sigma}_{\mathrm{eff,frac}}^2}{T_{\mathrm{norm}}\,\sigma_{\mathrm{ramp},1}^2\,(S_k / S_1)^2},$$

which collapsed to $\rho_1 \in [1.14 \times 10^{-7},\, 2.83 \times 10^{-3}]$ (median $2.92 \times 10^{-5}$) and $\rho_6 \in [5.48 \times 10^{-6},\, 1.31 \times 10^{-1}]$ (median **$1.37 \times 10^{-3}$**) due to three compounding errors:

1. **Dead-code `450 ppm` prior floor overridden by contaminated `sigma_ramp1_frac`**: Because `cand` admitted spotted/peculiar stars up to `raw mad_ppm = 61,952 ppm`, Module 15's ensemble `sigma_ramp1_frac` in `CBV_PRIORS` inflated to **$5{,}084.1\,\mathrm{ppm}$** ($14{,}855\text{–}18{,}686\,\mathrm{ppm}$ on Modules 9, 10, 14, and 19!). Line 514 evaluates `np.clip(max(0.70 * ch_info["sigma_ramp1_frac"], ...), 0.00045, 0.065)`, locking a hard minimum of **$0.70 \times 5{,}084.1 = 3{,}558.9\,\mathrm{ppm}$** on **43 of the 79 display stars** ($17.0\times$ larger than `EPIC 211097388`'s entire light-curve RMS!) and making the `0.00045` ($450\,\mathrm{ppm}$) lower clip bound completely unreachable dead code.

2. **Huber-normalized singular values $S_k / S_1$ overstate trailing physical amplitudes**: Inside `huber_irls_empca` ([build_and_apply_ensemble_cbvs.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/build_and_apply_ensemble_cbvs.py#L237)), dividing every star by its MAD (`Xn = X0 / scales[:, None]`) flattens the singular spectrum so $S_6 / S_1 = 52.00 / 360.85 = 0.1441$ (assigning mode 6 at least $3{,}558.9 \times 0.1441 = 512.8\,\mathrm{ppm}$ of prior RMS!). Across the 9 quietest Module-15 display stars (`rms_before < 900 ppm`, `sigma_eff < 250 ppm`), the actual physical projection RMS of modes $k = 1..6$ is **$[242.3,\, 381.9,\, 59.2,\, 96.9,\, 20.2,\, 19.6]\,\mathrm{ppm}$** ($a_6 / a_1 = 0.0809$, or $19.6\,\mathrm{ppm}$ on mode 6—**$26.2\times$ smaller** than the floor imposed by line 520!).

3. **Diagonal white-noise $T_{\mathrm{norm}} = 3{,}292$ fallacy on autocorrelated red stellar variability**: Setting diagonal cadence weights $W = \hat{\sigma}_{\mathrm{eff}}^{-2} I_T$ with $\hat{\sigma}_{\mathrm{eff}} = \sqrt{\sigma_{\mathrm{ptp}}^2 + \sigma_{\mathrm{red}}^2}$ treats correlated $0.5\text{–}5\,\mathrm{d}$ rotational/pulsational variability as $3{,}292$ independent draws. For an $\mathrm{AR}(1)$ red process with coherence timescale $\tau_{\mathrm{corr}} = 2.0\,\mathrm{d}$ ($\Delta t = 29.4\,\mathrm{min}$), the effective independent sample size is $N_{\mathrm{indep}} = T(1 - \phi)/(1 + \phi) = \mathbf{16.8}$, meaning diagonal $X^{\mathsf{T}} W X$ overstates data precision along smooth CBVs by **$T / N_{\mathrm{indep}} = 196\times$**!

| Cross-Validation / Overfitting Benchmark | $K = 2$ | $K = 3$ | $K = 4$ | $K = 5$ | $K = 6$ (Prod OLS-6) | $N_{\mathrm{indep}}$-Calibrated EB ($K = 6$) |
|---|---:|---:|---:|---:|---:|---:|
| **Quiet Display Stars ($N = 9$) Odd/Even Cadence CV RMSE ($\mathrm{ppm}$)** | $180.13$ | $166.37$ | $130.27$ | $128.23$ | $128.05$ | — |
| **Quiet Display Stars ($N = 9$) 7-Block ($\sim 10\,\mathrm{d}$) Contiguous CV RMSE ($\mathrm{ppm}$)** | $258.27$ | $238.77$ | $193.49$ | **$169.72$** | **$271.90$ ($+60.2\%$)** | — |
| **Correlated Red-Noise ($\tau = 2\,\mathrm{d}, 800\,\mathrm{ppm}$) + Quiet-Ramp MC Trend Error ($\mathrm{ppm}$)** | — | — | $342.8$ | — | **$385.1$** | **$232.3$ ($-39.7\%$)** |

Notice why odd/even cadence CV (`128.05 ppm` at $K = 6$) is a deceptive diagnostic for $C^2$ cubic B-splines: adjacent 29.4-minute cadences evaluate the exact same local spline polynomial, so odd/even CV measures only point-to-point white noise ($\sqrt{6 / 3292}\,\sigma_{\mathrm{ptp}} \approx 3.8\,\mathrm{ppm}$). Under **7-fold contiguous ($\sim 10.1\,\mathrm{d}$) block cross-validation**, out-of-sample error reaches its minimum at $K = 5$ ($169.72\,\mathrm{ppm}$) and **blows up by $+60.2\%$ to $271.90\,\mathrm{ppm}$ at $K = 6$**, while in correlated red-noise Monte Carlo, replacing unregularized `OLS-6` with an $N_{\mathrm{indep}}$-calibrated Empirical-Bayes shrinkage prior cuts systematic trend distortion from **$385.1$ to $232.3\,\mathrm{ppm}$** (`-39.7%`).

### 1.2 Unmodelled `HALO` Saturated Bleed-Column Dip (`3,785 ppm` on Taygeta) & Broken Stage-1 Detector (`MAJOR E-M2`)

Although lines 14–18 of [build_and_apply_ensemble_cbvs.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/build_and_apply_ensemble_cbvs.py#L14-L18) and the legend of Panel (c) on line 1149 (`"Hardened Mod 15.4 CBV trend (boundary-knotted)"`) claim that $\Phi_{\mathrm{phys}}^{\star}$ includes $\tau = 0.25\,\mathrm{d}$, boundary knots at Days $2.5$ and $67.5$, split steps at `2240.0, 2273.0`, and a Stage-1 scan down to $0.020\,\mathrm{d}^{-1}$, `build_augmented_physical_basis` ([build_and_apply_ensemble_cbvs.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/build_and_apply_ensemble_cbvs.py#L192-L219)) actually ran uniform 8-segment B-splines with $\tau = (0.35, 0.9, 2.8, 8.5)\,\mathrm{d}$ ($D = 14$, **zero boundary knots, zero split steps**) and truncated Stage 1 at $0.062\,\mathrm{d}^{-1}$ ($P \le 16.13\,\mathrm{d}$). Even more fundamentally, all 6 EMPCA basis vectors on Module 15 are learned exclusively from **unsaturated `K2SC` `SAP` masks** (`epic > 210000000`), which do not experience the steep Day $0\text{–}12$ nonlinear focus/bleed-column relaxation of $39 \times 39$ total-variation `HLSP_HALO` apertures on $V = 2.9\text{–}5.1$ B-type stars.

| `HLSP_HALO` Sister (`EPIC`) | Module.Out | Pre-Whitened 24 h Smoothed Residual Day $0\text{–}12$ Range ($\mathrm{ppm}$) | Day $0\text{–}12$ Peak-to-Peak Misfits ($\mathrm{ppm}$) | Day $67\text{–}70.8$ Smoothed Edge Hook ($\mathrm{ppm}$) | Stage-1 `detected_freqs_cpd` | Published White et al. (2017) $f_1$ ($\mathrm{d}^{-1}$) |
|---|---:|---|---:|---|---:|---:|
| **Alcyone** (`200007767`) | `15.4` | $[-1{,}572.7,\, +1{,}247.4]$ | **$2{,}820.1$** | $[-186.4,\, +899.8]$ | `0.44110` | $0.4360$ |
| **Atlas** (`200007768`) | `15.1` | $[-1{,}202.2,\, +1{,}027.0]$ | **$2{,}229.2$** | $[-486.6,\, +607.0]$ | `1.34073;0.41194` | $0.4119$ |
| **Electra** (`200007769`) | `15.3` | $[-1{,}223.7,\, +986.5]$ | **$2{,}210.2$** | $[-237.3,\, +722.8]$ | **`""` *(empty)* ** | $0.9031$ |
| **Merope** (`200007770`) | `15.4` | $[-1{,}665.3,\, +1{,}580.5]$ | **$3{,}245.8$** | $[+295.6,\, +672.4]$ | `2.04789` | $2.0487$ |
| **Maia** (`200007771`) | `15.4` | $[-354.0,\, +131.4]$ | $485.5$ | $[-259.0,\, +9.9]$ | **`0.10064` *($9.94\,\mathrm{d}$)* ** | $0.0972$ *($10.29\,\mathrm{d}$)* |
| **Taygeta** (`200007772`) | `15.4` | **$[-1{,}963.4,\, +1{,}821.8]$** | **$3{,}785.2$** | $[+385.6,\, +750.6]$ | **`1.35385`** | **$0.6384$ *(Middle C)* ** |
| **Pleione** (`200007773`) | `15.1` | **$[-2{,}577.1,\, +2{,}884.0]$** | **$5{,}461.1$** | $[+75.7,\, +1{,}175.2]$ | `1.76065;1.73295` | $1.7605$ |

Tracing Stage 1 (`lines 533–556`) on **Taygeta**, **Electra**, and **Maia** exposes three distinct algorithmic bugs:

- **Spurious $408\,\mathrm{ppm}$ low-frequency hump on Taygeta**: In Taygeta's CBV-orthogonalized residual `r1_frac` (and in `cal_npz["ycor_200007772"]`), the unmodelled $3{,}785\,\mathrm{ppm}$ Day $0\text{–}12$ bleed-column dip creates a **$407.9\,\mathrm{ppm}$ Fourier peak at $f = 0.1014\,\mathrm{d}^{-1}$** ($3.06\times$ larger than Taygeta's true $0.6384\,\mathrm{d}^{-1}$ Middle-C SPB anchor at $133.4\,\mathrm{ppm}$!; on Electra, the Day $0\text{–}12$ dip creates a $268.3\,\mathrm{ppm}$ peak at $0.1006\,\mathrm{d}^{-1}$, $6.1\times$ larger than its $43.7\,\mathrm{ppm}$ SPB mode!).

- **Why Taygeta picked `1.35385` and Electra picked `""`**: Despite the comment on line 537 claiming a *"proportional log-frequency annulus `[0.65*f, 1.45*f]`"*, line 540 ran a fixed linear `median_filter(amp_spec, size=221)` ($\pm 0.080\,\mathrm{d}^{-1}$) and gated on **amplitude ratio** `snr_prof = amp_spec / bg_prof >= 4.8` (equivalent to power $\mathrm{SNR} \ge 23.0$!). Inside dense SPB $g$-mode groups, neighbouring modes plus the $1/f$ bleed-dip tail elevate `bg_prof`: on Taygeta at $0.6384\,\mathrm{d}^{-1}$, $133.4 / 34.6 = 3.86 < 4.8$ (rejected), whereas an isolated minor mode at $1.35385\,\mathrm{d}^{-1}$ over a quiet continuum ($96.0 / 15.5 = 6.18$) won `argmax(snr_prof)`. On Electra, $43.7 / 16.1 = 2.72 < 4.8$ and global $\max(\texttt{snr\_prof}) = 3.60 < 4.8$, returning an empty list.

- **Why Maia's chemical spot shifted $+3.5\%$ ($0.0972 \to 0.10064\,\mathrm{d}^{-1}$)**: Line 534 evaluated naive `LombScargle` on the CBV-projected residual `rw_frac` *before* applying quotient-space de-attenuation (which lines 551–557 applied *only after* `cand_f` was already chosen!). Because $(1 - r_{\mathrm{can}}^2(f))$ falls steeply below $0.12\,\mathrm{d}^{-1}$ while `bg_prof` rises toward low frequencies, `snr_prof` skewed Maia's protected frequency from $10.29\,\mathrm{d}$ to $9.94\,\mathrm{d}$.

### 1.3 Quality Mask Omissions (`cad 106620`), Pooled Module-15 Channels, & Split Steps (`MINOR E-m1`)

1. **Why `valid_cad >= 200` and `>= 450` both gave $3{,}292$ cadences and re-admitted `BKJD 2287.562` (`cad 106620`)**: Replacing `quality == 0` with `K2_BAD_QUALITY = (1 << 20) | 1 | 2 | 4 | 8 | 32` ([build_and_apply_ensemble_cbvs.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/build_and_apply_ensemble_cbvs.py#L64)) properly rescued saturated DR25 B/A stars, **but** omitted `PossThruster` (`1 << 19 = 524288`, which fired on $100\%$ of stars at Day $0.00$, `BKJD 2228.8002`, injecting a $+130.0\,\mathrm{ppm}$ first-cadence jump), `NoFinePoint` (`32768`), and `Argabrightening` (`64 | 4096`). Consequently, at `BKJD 2287.56201` (`cad 106620`), unflagged stars rose to $529 / 913$ (`valid_cad = True` under both `200` and `450`!). On $76 / 79$ display stars, per-star `quality & 4` (`CoarsePoint`) or `mflags` rejected `cad 106620`, but on **`Pleione` (`200007773`)** it survived into `cal_npz` as a **$-700.4\,\mathrm{ppm}$ single-cadence glitch**.

2. **Bit-identical Module-15 outputs (`0.0` channel differentiation) & omitted `2240 / 2273` split steps**: Line 389 set `V_use, S_use = V_m, S_m` for every output $1..4$, yielding `max |MODOUT_m_1 - MODOUT_m_{2,3,4}| == 0.0` across all 8 modules in [k2sc_c04_pleiades_cbvs.fits](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/data/k2sc_c04_pleiades_cbvs.fits). Across the 37 truly quiet Module-15 stars, the 6 pooled modes absorb $\sim 90\%$ of raw DVA tilts ($+123\text{ to }+664\,\mathrm{ppm} \to -12.8\text{ to }-61.2\,\mathrm{ppm}$ residual tilt; `4+2` hierarchical lowers Ch 50 median RMS from $378.3$ to $360.6\,\mathrm{ppm}$). Meanwhile, both the 789 archival DR6 `HLSP_K2SC` stars (114 in $N_{\mathrm{ref}}$; median step $3{,}099 / 3{,}261\,\mathrm{ppm}$ at `2240 / 2273`) and the 124 fresh DR25 `k2sc` v2.0 runs (`splits=[2240, 2273]`, 38 in $N_{\mathrm{ref}}$; median step $2{,}689 / 2{,}713\,\mathrm{ppm}$) carry segment-boundary `trposi` steps ($N_{\mathrm{ref}}$ median $1{,}797 / 1{,}385\,\mathrm{ppm}$) that $C^2$ splines smooth across because Heaviside step indicators were left out of `Q_phys`.

---

## 2. Attack Vector 2: Self-Cotrending Circularity & Reference Contamination (`MAJOR E-M3`)

Replacing the promised pre-projection `raw mad_ppm < 4,500` filter with post-$Q_{\mathrm{phys}}$ `mad_stell_ppm < 8,000` admitted **$114 / 152$ ($75.0\%$) reference stars with `raw mad_ppm >= 4,500`** (up to $61{,}952\,\mathrm{ppm}$) and placed **31 of the 79 display stars ($43.1\%$ of the 72 non-`HALO` display stars)** directly inside the Module-15 reference pool ($N_{\mathrm{ref,m15}} = 99$) used to learn `V_15`.

Running **exact Leave-One-Star-Out (LOO) Huber-IRLS EMPCA** across all 31 in-pool display stars (recomputing `V_loo` from the remaining 98 stars and comparing post-CBV residuals $\mathbf{r}_{\mathrm{in}}$ vs $\mathbf{r}_{\mathrm{LOO}}$) proves that while median circularity bias across quiet stars is small (`+4.64 ppm`, $+0.71\%$), trailing EMPCA modes 5–6 (`S_5 = 57.34, S_6 = 52.00`) suffer **severe single-star self-subtraction** on high-amplitude reference members:

| Display Star in $N_{\mathrm{ref}}$ | Identity (`SpT`, $G$) | In-Sample Post-CBV RMS ($\mathrm{ppm}$) | Exact LOO Post-CBV RMS ($\mathrm{ppm}$) | Circularity Self-Subtraction $\Delta\mathrm{RMS}$ | Pointwise $\operatorname{std}(\mathbf{y}_{\mathrm{in}} - \mathbf{y}_{\mathrm{LOO}})$ ($\mathrm{ppm}$) | Subspace Rotation $\sin\theta_{\max}(V_{\mathrm{in}}, V_{\mathrm{LOO}})$ |
|---|---|---:|---:|---:|---:|---:|
| **`EPIC 211089323`** | `HD 23246` (`A8V`, $8.12$) | $1{,}080.9$ | **$1{,}405.5$** | **$+324.6\,\mathrm{ppm}$ ($+30.03\%$)** | **$610.4$** | **$0.2508$ ($14.5^\circ$)** |
| **`EPIC 211066615`** | `HD 23361` (`A3V`, $8.02$) | $2{,}820.7$ | **$3{,}321.5$** | **$+500.8\,\mathrm{ppm}$ ($+17.75\%$)** | **$866.9$** | **$0.2224$ ($12.8^\circ$)** |
| **`EPIC 211101694`** | `HD 23628` (`A4V`, $7.63$) | $1{,}632.2$ | $1{,}698.7$ | $+66.6\,\mathrm{ppm}$ ($+4.08\%$) | $157.9$ | $0.0396$ ($2.3^\circ$) |
| **`EPIC 211054014`** | K/M Rotator ($13.4$) | $3{,}893.8$ | $3{,}931.9$ | $+38.1\,\mathrm{ppm}$ ($+0.98\%$) | $185.0$ | $0.1153$ ($6.6^\circ$) |
| **Median across all 31 stars** | Module 15 ($N_{\mathrm{ref}} = 99$) | — | — | **$+4.64\,\mathrm{ppm}$ ($+0.18\%$)** | **$27.6$** | $0.019$ ($1.1^\circ$) |

*(On small outer modules where `hier-4G+2M` extracts 2 local modes from $N_{\mathrm{ref}} = 10\text{–}11$ stars, LOO circularity inflation reaches up to **$+88.6\%$ on Module 9** and **$+129.9\%$ on Module 14**.)*

---

## 3. Attack Vector 3: Forensic Audit of All 124 DR25 `k2sc` v2.0 Runs (`VERIFIED V-1`, `MINOR E-m2`)

Auditing all 124 `.npz` archives in `data/k2sc_v2_patches/` confirms that modernized JAX `k2sc` v2.0 performed cleanly on genuine DR25 `SAP_FLUX` and `POS_CORR1/2` ($0 / 124$ stars needed `MOM_CENTR` fallback):

- **Zero `CDPP` degradation (`124 / 124` clean)**: Combined detrended `cdpp_c` improved over raw `cdpp_r` on **$124 / 124$ ($100\%$) of stars**. On the 8 ultra-high-amplitude fast rotators where position-only `cdpp_t / cdpp_r` sits in $[1.0011,\, 1.0381]$ (max $+3.81\%$ on `EPIC 211025708`), `cdpp_c` is $15\text{–}74\times$ smaller than `cdpp_t` (`45–1,198 ppm` vs `1,216–24,205 ppm`), proving `cdpp_t` is dominated by steep 6.5-hour rotational spot slopes rather than position-GP noise injection.

- **All 7 display stars with `saw_4p08_after_ppm > 450 ppm` are genuine stellar/eclipse harmonics (`VERIFIED V-1`)**: Projecting high-pass flux onto piecewise-quadratic $(x, y)$ roll motion across the three C4 roll segments proves `k2sc` v2.0 suppressed $(x, y)$-coupled $4.085\,\mathrm{d}^{-1}$ sawtooth by **$35\text{–}413\times$**, and every apparent peak in $[4.00, 4.16]\,\mathrm{d}^{-1}$ is a physical stellar frequency or exact harmonic:

| Star (`EPIC`) | Rebull $P_{\mathrm{rot}}$ ($\mathrm{d}$) | Peak in $[4.00, 4.16]\,\mathrm{d}^{-1}$ | Peak Amplitude ($\mathrm{ppm}$) | $(x, y)$-Coupled $4.085\,\mathrm{d}^{-1}$ Before $\to$ After ($\mathrm{ppm}$) | Post-`k2sc` $R^2_{xy}$ | Physical Identification |
|---|---:|---:|---:|---|---:|---|
| **`211117626`** | $1.2481$ ($f = 0.8012$) | **$4.0060$** | $4{,}785.6$ | $2{,}117.5 \to \mathbf{59.3}$ ($35.7\times$) | $0.0188$ | Exact **$5 f_{\mathrm{rot}} = 4.0060\,\mathrm{d}^{-1}$** ($5.3\%$ spotted star) |
| **`211110500`** | $0.7364$ ($f = 1.3579$) | **$4.0730$** | $2{,}515.6$ | $1{,}858.6 \to 741.2$ *(beat)* | $0.0754$ | Exact **$3 f_{\mathrm{rot}} = 4.0737\,\mathrm{d}^{-1}$** ($2.9\%$ spotted star) |
| **`211083408`** | $0.3976$ ($f_1 = 2.515$) | **$4.0245$** | $1{,}368.8$ | $35{,}270.2 \to \mathbf{738.1}$ ($47.8\times$) | $0.0196$ | Ultra-fast M-dwarf binary companion ($P_2 = 0.2485\,\mathrm{d}$) |
| **`211082420`** | $P_{\mathrm{orb}} = 2.46113$ | **$4.0630$** | $1{,}186.3$ | $3{,}811.1 \to \mathbf{331.6}$ ($11.5\times$) | $0.0355$ | Exact **$10 f_{\mathrm{orb}} = 4.0632\,\mathrm{d}^{-1}$** (`HD 23642` eclipses) |
| **`211078009`** | — ($f_1 = 4.8572$) | **$4.0401$** | $788.6$ | $92{,}328.1 \to \mathbf{223.7}$ (**$412.7\times$**) | $0.0182$ | Ultra-fast rotator ($P_1 = 0.2059\,\mathrm{d}$, $P_2 = 0.2475\,\mathrm{d}$) |
| **`211096368`** | $1.4758$ ($f = 0.6776$) | **$4.1279$** | $692.4$ | $29{,}535.8 \to 563.1$ ($52.5\times$) | $0.1527$ | $6 f_{\mathrm{rot}}$ / spot sideband + $\sim 563\,\mathrm{ppm}$ residual sawtooth |
| **`211063000`** | $0.5503$ ($f = 1.8172$) | **$4.1155$** | $496.2$ | $1{,}353.2 \to 770.9$ *(spot beat)* | $0.0587$ | $6.0\%$ active K dwarf ($P_2 = 0.243\,\mathrm{d}$ / flare continuum) |

- **Minor `.npz` `z["f_pos"]` anchor bug (`MINOR E-m2`)**: Line 141 of [run_k2sc_v2_batch.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/run_k2sc_v2_batch.py#L141) anchored `z["f_pos"]` on `rec["quality"] == 0` rather than `K2_BAD_QUALITY`, causing 2 saturated stars (`EPIC 211082490` with `n_q0 = 20` and `EPIC 211116936` with `n_q0 = 27`) to fall back to unanchored `res.corr_flux` and leaving $> 0.01\%$ DC offsets on $40 / 124$ `.npz` `f_pos` arrays (up to $-0.92\%$ on `EPIC 211076042`). Because [build_and_apply_ensemble_cbvs.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/build_and_apply_ensemble_cbvs.py#L117-L120) ignored `z["f_pos"]` and re-anchored `raw_flux - tr_position` directly on `K2_BAD_QUALITY`, zero DC error propagated downstream.

---

## 4. Attack Vector 4: FITS Interoperability, `UTC` vs `TDB`, & `GAPFLAG` Traps (`CRITICAL E-C2`)

```mermaid
flowchart LR
    subgraph FITS["k2sc_c04_pleiades_cbvs.fits (34 HDUs, 3,424 DR6 Rows)"]
        H1["TIME_MJD = t_bkjd + 54832.5<br/>Loaded by from_hdu as format='mjd', scale='utc'"]
        H2["3,424 DR6 CADENCENO Grid<br/>Misses 46 cadences in 124/124 DR25 LLCs!"]
        H3["132 GAPFLAG == True Rows<br/>Filled via np.interp with non-zero floats"]
    end

    H1 -->|"cbv.interpolate(lc) directly"| B1["54,832.5 d MJD-vs-BKJD mismatch<br/>Silently zeroes ALL 6 CBV vectors!"]
    H1 -->|"cbv.time.format = 'bkjd'"| B2["UTC vs TDB scale mismatch<br/>+67.432 s timestamp shift!"]
    H2 -->|"lk.read(dr25) + CBVCorrector"| B3["MaskedQuantity len 3282 vs 3281<br/>Raises IndexError crash!"]
    H3 -->|"to_designmatrix() ignores GAP"| B4["Unmasked fit absorbs thruster flyers<br/>211.7 ppm RMS (2,671 ppm ptp) bias!"]
```

*Figure 2: Three `lightkurve` 2.6.0 interoperability failures discovered when loading [k2sc_c04_pleiades_cbvs.fits](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/data/k2sc_c04_pleiades_cbvs.fits) outside the custom wrapper in [build_and_apply_ensemble_cbvs.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/build_and_apply_ensemble_cbvs.py).*

Testing [k2sc_c04_pleiades_cbvs.fits](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/data/k2sc_c04_pleiades_cbvs.fits) (`34` HDUs: `PRIMARY`, `32` `MODOUT` tables—`26` active cluster channels plus `6` zero-star channels—and `CBV_PRIORS`) against standard `lightkurve` 2.6.0 workflows exposes three `CRITICAL` interoperability traps:

1. **Silent all-zero failure in `cbv.interpolate(lc)` & `+67.432 s` `UTC`-vs-`TDB` shift**: While `cbv.align(lc)` matches integer `CADENCENO` (`0` time skew), `from_hdu` ([cbvcorrector.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/.venv/lib/python3.12/site-packages/lightkurve/correctors/cbvcorrector.py#L1471)) constructs `Time(TIME_MJD, format='mjd', scale='utc')` (`~57061.3`). Calling `cbv.interpolate(lc, extrapolate=False)` on a `KeplerLightCurve` (`lc.time.value ~ 2228.8` BKJD) treats $100\%$ of cadences as out-of-bounds by $54{,}832.5\,\mathrm{d}$ and **silently sets `VECTOR_1..6` to `0.000000e+00`**! Even after setting `cbv.time.format = 'bkjd'` (as `CBVCorrector.__init__` does), `cbv.time` retains `scale='utc'` while `lc.time` has `scale='tdb'`, shifting every CBV timestamp by **`+67.432 s`** (`+67.24` to `+67.53 s` from `TDB - UTC`; moreover, true spacecraft `MJD_UTC` differs from `BJD_TDB + 54832.5` by `TIMECORR` = $-108.5\text{ to }+445.7\,\mathrm{s}$, median $+192.9\,\mathrm{s}$ barycentric Rømer delay).

2. **`46` missing DR25 cadences & `lk.read()` `IndexError` crash**: All **$124 / 124$ ($100\%$)** modern MAST DR25 `ktwo*-c04_llc.fits` files contain **3,470 cadences**, including **46 cadences inside `[103837..107197]`** ($39$ with finite `TIME`, $3$ with finite `SAP_FLUX`) absent from the 2015 DR6 `HLSP_K2SC` 3,424-row grid! When `cbv.align(lc)` encounters any of those 3 finite-flux DR25 cadences, it appends `VECTOR_1..6 = NaN` (`cbvcorrector.py:1269`), poisoning unmasked `np.linalg.solve` with all-`NaN` weights; and passing `lc = lk.read(dr25_fits)` (`MaskedQuantity` of length `3282` with 1 masked row) to `cbv.align(lc)` + `CBVCorrector(lc, do_not_load_cbvs=True)` (`len(cc.lc) = 3281`) immediately crashes with `IndexError: boolean index did not match indexed array along axis 0; size of axis is 3282 vs 3281`.

3. **Orthonormality & unmasked `GAPFLAG` leakage**: On `~GAPFLAG` ($3{,}292$ rows), `VECTOR_1..6` are orthonormal to machine precision ($\|V_{\sim\mathrm{GAP}}^{\mathsf{T}} V_{\sim\mathrm{GAP}} - I_6\|_F = 6.29 \times 10^{-15}$), whereas linear `np.interp` fill on the 132 `GAPFLAG == True` rows degrades full-table orthonormality to $9.72 \times 10^{-2}$. Because `CotrendingBasisVectors.to_designmatrix()` **ignores `GAP` (`GAPFLAG`)**, calling `CBVCorrector.correct_gaussian_prior` on `lc.remove_nans()` without manually passing `~cbv.gap_indicators & (quality == 0)` fits CBVs to thruster flyers and injects **$211.7\,\mathrm{ppm}$ RMS ($2{,}671.2\,\mathrm{ppm}$ peak-to-peak)** of systematic error on quiet `EPIC 211097388`.

---

## 5. Attack Vector 5: Downstream Propagation & the `HD 23642` Eclipse Autopsy (`CRITICAL E-C1`, `MINOR E-m2`, `VERIFIED V-2`)

```mermaid
flowchart LR
    S1["run_k2sc_v2_batch.py:131<br/>p_mask_center=2231.12 (ph=0.0 sec)<br/>p_mask_period=2.4611 (misses ph=0.5!)"]
    S2["k2sc v2.0 Outlier Clipper<br/>Flags 89 primary-eclipse bottoms<br/>at ph in [0.482, 0.541] as M_OUTLIER_D (16)"]
    S3["build_and_apply_ensemble_cbvs.py:124,480<br/>Maps mflags & 28 -> quality bit 1<<24<br/>clean_mask = ~bad_q DELETES all 89 bottoms!"]
    S4["touchscreen_stars.json & app/index.html<br/>15 bottom pts missing in 5.58 d popup!<br/>min(lc_y) = -16,329 ppm vs -42,594 ppm true!"]

    S1 -->|"29 primary eclipses unmasked"| S2
    S2 -->|"mflags = 16 / 17"| S3
    S3 -->|"primary min -33,880 -> -13,312 ppm"| S4
```

*Figure 3: Exact four-stage propagation chain that decapitated all 29 primary eclipses of detached eclipsing binary `HD 23642` (`V1229 Tau`, `EPIC 211082420`) across the calibrated archive and touchscreen kiosk.*

### 5.1 Decapitation of `HD 23642` Primary Eclipses (`CRITICAL E-C1`)

Forensic inspection of `HD 23642` (`V1229 Tau`, `EPIC 211082420`, $P_{\mathrm{orb}} = 2.461134\,\mathrm{d}$) across `k2sc_v2_211082420.npz`, [k2sc_cbv_calibrated_79.npz](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/data/k2sc_cbv_calibrated_79.npz), and [touchscreen_stars.json](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/catalogs/touchscreen_stars.json) exposed a severe data-corruption chain:

- **Half-orbit mask bug in Stage 2**: On line 131 of [run_k2sc_v2_batch.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/run_k2sc_v2_batch.py#L131), `p_mask_center=2231.12, p_mask_period=2.4611, p_mask_duration=0.22` masked **only orbital phase $\phi = 0.0$** (`M_PERIODIC = 64` on $256 / 256$ secondary-eclipse cadences), leaving **all 29 deeper primary eclipses at $\phi = 0.5$ ($t_0 + 1.23057\,\mathrm{d}$)** unmasked (`0 / 270` marked `M_PERIODIC`)! `k2sc` v2.0 therefore flagged **89 primary-eclipse bottom cadences** ($100\%$ inside $\phi \in [0.482, 0.541]$) with `M_OUTLIER_D = 16`.

- **Accidental deletion in Stage 4**: Line 60 of [build_and_apply_ensemble_cbvs.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/build_and_apply_ensemble_cbvs.py#L60) defined `K2SC_BAD_MFLAGS = 28` (mis-labelling bit `4` as `M_NOTFINITE` when `core.py` defines `M_TRANSIT = 4, M_OUTLIER_D = 16, M_NOTFINITE = 32`), encoded `(mf & 28) != 0` into `quality` bit `1 << 24` on line 124, and applied `clean_mask = (~bad_q)` on line 480. Thus, even though line 482 skipped the `7.5 * rmad` outlier cut for `ep == 211082420`, **`bad_q` had already excised every primary-eclipse minimum**!

- **Measured damage in `cal_npz` and `touchscreen_stars.json`**: Across all 29 orbits in `k2sc_cbv_calibrated_79.npz`, median per-orbit primary minimum collapsed from **$-33{,}879.7\,\mathrm{ppm}$** to **$-13{,}312.0\,\mathrm{ppm}$** (inverting the physical depth ratio so primary eclipses appear *shallower* than the $-14{,}308.1\,\mathrm{ppm}$ secondary eclipses!). Inside the $5.58\,\mathrm{d}$ kiosk popup window (`[2261.439, 2267.039]`), **15 eclipse-bottom cadences were deleted**, truncating `min(lc_y)` from **$-42{,}593.8\,\mathrm{ppm}$** down to **$-16{,}329.3\,\mathrm{ppm}$** (`0` points below $-20{,}000\,\mathrm{ppm}$, leaving hollow bifurcated stumps around $0.10\text{–}0.12\,\mathrm{d}$ gaps at every primary minimum).

### 5.2 Composition of the 79 Display Stars (`MINOR E-m2`) & Verified Downstream Assets (`VERIFIED V-2`)

- **Clarifying the "79 stars" conflation**: While `c4_surgical_epics` contains **79 stars** across the entire K2 Campaign 4 field, only **36** of those fall inside the safe `UKS 18` FOV and **27** satisfy $G \le 15.0$. [stage_dr25_and_select_targets.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/stage_dr25_and_select_targets.py#L180-L196) assembled `uks018_display_79_epics` from **`7` `HLSP_HALO` Sisters + `27` in-FOV surgical stars ($G \le 15.0$) + `45` bright non-surgical K2 members** (`G <= 13.73` fill-ins), dropping 9 faint ($G > 15.0$) surgical stars in the safe FOV. Describing the kiosk sample as *"the 79 surgical Pleiades member stars in the FOV"* is therefore inaccurate; it is a curated 79-star bright/showcase + surgical subset (and unioning $79 + 72 - 27$ explains why exactly **124** DR25 `k2sc` v2.0 runs were executed).

- **Verified integrity, $\delta$ Scuti routing, audio, & Rebull et al. (2016a) $P_{\mathrm{rot}}$ recovery**:
  - **Zero `NaN`/`Inf` defects**: All 477 arrays in `k2sc_cbv_calibrated_79.npz`, all 79 star records (`lc_t, lc_y, spec_f, spec_p, modes`) in `touchscreen_stars.json`, [index.html](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/app/index.html) ($1{,}292.7\,\mathrm{KB}$), and all $44 / 44$ WAV + $44 / 44$ M4A renders are $100\%$ finite and populated.
  - **All 11 $\delta$ Scuti stars verified**: Every star routed to 120-second TESS SPOC (`mission_tag = "K2+TESS SPOC"`) is a genuine bright A2–A9 $\delta$ Scuti pulsator ($G = 7.35\text{–}8.54$, $f_{\mathrm{dom}} = 22.65\text{–}41.47\,\mathrm{d}^{-1}$: `HD 23489, HD 23628, V650 Tau, HD 23409, HD 23361, HD 23863, HD 23246, V624 Tau, V647 Tau, V534 Tau, HD 23325`).
  - **Cluster-wide Rebull et al. (2016a) benchmark**: Across all **754 periodic C4 Pleiades members**, exact $1\times$ fundamental period recovery improves from **$7.8\%$ ($59 / 754$)** in whitened archival `HLSP_K2SC` to **$72.9\%$ ($550 / 754$)** in $F_{\mathrm{pos}}$ and **$93.0\%$ ($701 / 754$)** after Ensemble CBV cotrending (**$98.3\%$ = $741 / 754$** including $2\times / 0.5\times$ harmonics or secondary spot peaks; $43 / 48 = 89.6\%$ exact $1\times$ and $47 / 48 = 97.9\%$ in `touchscreen_stars.json` across the 48 FGKM display rotators).

---

## 6. Surgical Remediation Checklist

> [!IMPORTANT]
> Apply the five surgical fixes below before declaring the Campaign 4 calibration and kiosk bundle archival-grade:
>
> 1. **Restore `HD 23642` Primary Eclipses (`E-C1`)**: Re-run `EPIC 211082420` in [run_k2sc_v2_batch.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/run_k2sc_v2_batch.py#L131) with `p_mask_center=2231.124, p_mask_period=1.230567, p_mask_duration=0.25` (masking *both* $\phi = 0$ and $\phi = 0.5$ eclipses during GP training and outlier clipping; also anchor `z["f_pos"]` on `K2_BAD_QUALITY` across all 124 `.npz` files), and in [build_and_apply_ensemble_cbvs.py](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/build_and_apply_ensemble_cbvs.py#L60) fix `K2SC_BAD_MFLAGS` bit definitions (`M_NOTFINITE = 32`) while excluding `M_OUTLIER_D (16)` from `bad_q` on known EBs.
>
> 2. **Harden `k2sc_c04_pleiades_cbvs.fits` Interoperability (`E-C2`)**: Expand the master `CADENCENO` table from the 3,424-row DR6 grid to the complete **3,470-row DR25 Campaign 4 cadence grid**, compute `TIME_MJD = Time(t_bkjd, format="bkjd", scale="tdb").utc.mjd` (eliminating the `+67.432 s` `UTC`-vs-`TDB` shift when `cbv.time.format = 'bkjd'`), and fill `GAPFLAG == True` rows with `0.0` while masking `cbv_aligned.gap_indicators` by default.
>
> 3. **Calibrate Empirical-Bayes CBV Shrinkage & Exclude Display Stars or Use LOO (`E-M1`, `E-M3`)**: Enforce pre-projection `raw mad_ppm < 4,500` on `cand`, remove the `0.70 * ch_info["sigma_ramp1_frac"]` floor in `sigma_ramp1`, replace Huber $S_k / S_1$ with physical quiet-star mode RMS $\hat{\sigma}_{a,k} = [242, 382, 59, 97, 20, 20]\,\mathrm{ppm}$, inflate effective projection variance by $T / N_{\mathrm{indep}}$ when $\sigma_{\mathrm{red}} > \sigma_{\mathrm{ptp}}$, and evaluate LOO CBVs for any target star in $N_{\mathrm{ref}}$.
>
> 4. **Model `HLSP_HALO` Saturated Bleed Relaxation & De-Attenuate Stage 1 (`E-M2`)**: Augment `HLSP_HALO` cotrending with fast post-slew exponentials ($\tau = 0.25, 0.8\,\mathrm{d}$) + Days $2.5$ and $67.5$ boundary B-spline knots (orthogonalized against White et al. 2017 SPB modes so Taygeta's $3{,}785\,\mathrm{ppm}$ Day $0\text{–}12$ dip and $408\,\mathrm{ppm}$ $0.10\,\mathrm{d}^{-1}$ artefact vanish), and select Stage-1 frequencies down to $0.020\,\mathrm{d}^{-1}$ using the de-attenuated quotient-space $\Delta\chi^2_{\mathrm{quot}}(f)$ profile statistic.
>
> 5. **Restore Split Steps, `PossThruster` / `Argabrightening` Masking, & Accurate Display Wording (`E-m1`, `E-m2`)**: Add `(1 << 19) | 64 | 4096 | 32768` to `K2_BAD_QUALITY` (removing Pleione's $-700.4\,\mathrm{ppm}$ `cad 106620` spike and the Day $0.00$ jump), include $\mathbb{I}(t > 2240.0)$ and $\mathbb{I}(t > 2273.0)$ + `4+2` channel modes on Module 15, and describe the 79-star display accurately (or expand to the plan's recommended 181-star $G \le 15.5$ visible K2 tier).
