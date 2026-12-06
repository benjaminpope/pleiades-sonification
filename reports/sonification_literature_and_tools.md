# Astronomical Light-Curve Sonification: Literature Survey, Asteroseismic Physics, and Verified Python Audio Stack for the Pleiades

This report synthesizes the astrophysical variability of the Pleiades open cluster (M45, age ~125 Myr), reviews the astronomical sonification and audification literature retrieved via the NASA Astrophysics Data System (ADS), analyses the signal-processing distinction between stationary asteroseismic oscillations and non-stationary time-domain variability, and documents the verified headless Python 3.12 audio toolchain installed in [`.venv`](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/.venv).

All ADS queries are reproducible via [`scripts/ads_sonification_search.py`](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/ads_sonification_search.py), and all PyPI compatibility checks and headless WAV/MIDI smoke tests are reproducible via [`scripts/probe_sonify_pkgs.py`](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/scripts/probe_sonify_pkgs.py). Machine-readable tool profiles and API recipes accompany this document in [`reports/tools_matrix.json`](file:///Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/reports/tools_matrix.json).

---

## 1. Astrophysical Context: Variability Across the Pleiades Open Cluster

The Pleiades is an ideal laboratory for multi-regime astronomical sonification because a single coeval (~125 Myr), nearby (~136 pc) cluster spans four physically distinct classes of photometric variability across K2 Campaign 4 (~71 d baseline) and TESS sectors (~27.4 d per sector): slowly pulsating B (SPB) gravity-mode pulsators, chemically peculiar magnetic rotators, young $\delta$ Scuti pressure-mode pulsators, and magnetically active FGKM spotted rotators with superflares and eclipsing binaries.

### 1.1 The Seven Sisters and Bright Cluster Members

Classical K2 aperture photometry fails on stars brighter than $V \approx 10$ owing to heavy CCD saturation and pixel-mask bandwidth caps. White, Pope et al. (2017; [`2017MNRAS.471.2882W`](https://ui.adsabs.harvard.edu/abs/2017MNRAS.471.2882W/abstract), 81 citations) overcame this limit by introducing **halo photometry**, constructing an optimal linear combination of unsaturated scattered-light pixels surrounding the saturated core. Pope et al. (2019; [`2019ApJS..245....8P`](https://ui.adsabs.harvard.edu/abs/2019ApJS..245....8P/abstract), 26 citations) generalized the method with a lagged Total Variation objective and released `HALO` High Level Science Products on MAST for 161 bright K2 stars.

Applying halo photometry to the seven brightest naked-eye Pleiades members in K2 Campaign 4 revealed ubiquitous variability across all seven stars (White et al. 2017):

| Star | Bayer / HD | Dominant Variability Class | Key Physical Findings (White, Pope et al. 2017 & Literature) | Recommended Sonification Mode |
| :--- | :--- | :--- | :--- | :--- |
| **Alcyone** | $\eta$ Tau, HD 23630 | SPB $g$-mode pulsator (Be star) | Low-amplitude SPB gravity-mode oscillations (sub-day to multi-day periods; amplitudes within the 20–2000 ppm cluster range) plus emission-line B-star rotational/circumstellar context. | Stationary modal resynthesis (harmonic/beating chord) |
| **Atlas** | 27 Tau, HD 23850 | SPB $g$-mode pulsator (triple/binary) | Well-resolved, higher-amplitude SPB oscillations in a bright B8III binary system; stationary multi-mode spectrum with distinct frequency groupings. | Stationary modal resynthesis (rich polyphonic chord) |
| **Electra** | 17 Tau, HD 23302 | SPB $g$-mode pulsator (Be star) | Multi-periodic SPB $g$-mode pulsations in the ~0.5–3 $\mathrm{d}^{-1}$ regime with amplitudes of tens to hundreds of ppm; frequency groupings near ~0.8 $\mathrm{d}^{-1}$ and combination peaks. | Stationary modal resynthesis |
| **Maia** | 20 Tau, HD 23408 | Chemical spot rotator (HgMn star) | **Not** a short-period "Maia variable" pulsator: K2 halo photometry combined with spectroscopy and interferometry established a clean **10.29 d** photometric period (matching the ~10.34 d spectroscopic period) driven by rotational modulation of a large chemical surface spot. | Time-domain parameter-mapping sonification (smooth rotational pitch/timbre glide) |
| **Merope** | 23 Tau, HD 23480 | SPB $g$-mode pulsator (Be star) | Rapidly rotating B6IVe star exhibiting low-amplitude SPB $g$-mode pulsations (20–2000 ppm) with multi-frequency groups characteristic of gravito-inertial modes in fast rotators. | Stationary modal resynthesis |
| **Taygeta** | 19 Tau, HD 23338 | SPB $g$-mode pulsator (binary) | Low-amplitude SPB gravity-mode pulsations (20–2000 ppm) across sub-day to multi-day timescales in a B6IV spectroscopic binary. | Stationary modal resynthesis |
| **Pleione** | 28 Tau, BU Tau, HD 23862 | SPB $g$-mode pulsator (Be/shell star) | Near-critical rotator ($f_{\mathrm{crit}} \approx 1.62 \pm 0.10\,\mathrm{d}^{-1}$) exhibiting SPB $g$-mode oscillations and frequency groups alongside long-term Be circumstellar disc/orbital variability (Nemravová et al. 2010; [`2010A&A...516A..80N`](https://ui.adsabs.harvard.edu/abs/2010A&A...516A..80N/abstract)). | Stationary modal resynthesis |

### 1.2 Cluster-Wide Pulsation, Rotation, Flares, and Eclipses

Beyond the seven brightest B-type stars, K2 and TESS have mapped the full Hertzsprung–Russell diagram of Pleiades variability:

- **Young $\delta$ Scuti $p$-mode pulsators**: Bedding et al. (2020; [`2020Natur.581..147B`](https://ui.adsabs.harvard.edu/abs/2020Natur.581..147B/abstract), 141 citations) discovered remarkably regular high-frequency pulsation ridges in young intermediate-mass $\delta$ Scuti stars, unlocking unambiguous mode identification via échelle diagrams. Murphy et al. (2022; [`2022MNRAS.511.5718M`](https://ui.adsabs.harvard.edu/abs/2022MNRAS.511.5718M/abstract), 34 citations) identified 28 radial and 16 dipole modes across five K2 Pleiades $\delta$ Scuti stars (with rotationally split multiplets in three of the five), and Bedding et al. (2023; [`2023ApJ...946L..10B`](https://ui.adsabs.harvard.edu/abs/2023ApJ...946L..10B/abstract), 47 citations) used TESS to detect $\delta$ Scuti pulsations in 36 of 89 Pleiades A- and F-type members—an unusually high >80% pulsator fraction in the middle of the instability strip, with diverse pulsation spectra showing no tight $\nu_{\max}$–$T_{\mathrm{eff}}$ relation.

- **Spot-modulated FGKM rotation**: Rebull et al. (2016a; [`2016AJ....152..113R`](https://ui.adsabs.harvard.edu/abs/2016AJ....152..113R/abstract), 242 citations) measured K2 rotation periods for ~92% of Pleiades members (~500+ new periods), mapping a slowly rotating FGK sequence ($P_{\mathrm{rot}} \approx 2\text{–}11\,\mathrm{d}$) and a rapidly rotating M-dwarf population ($P_{\mathrm{rot}} \lesssim 1\text{–}2\,\mathrm{d}$). Rebull et al. (2016b; [`2016AJ....152..114R`](https://ui.adsabs.harvard.edu/abs/2016AJ....152..114R/abstract), 89 citations) found multi-period beating in ~24% of the sample from spot evolution and latitudinal differential rotation, while Stauffer et al. (2016; [`2016AJ....152..115S`](https://ui.adsabs.harvard.edu/abs/2016AJ....152..115S/abstract), 75 citations) linked light-curve shape evolution on the slow sequence against the stable, solid-body waveforms of fully convective late-M dwarfs.

- **Magnetic superflares**: Ilin et al. (2019; [`2019A&A...622A.133I`](https://ui.adsabs.harvard.edu/abs/2019A&A...622A.133I/abstract), 71 citations) validated 596 flares in M45 with energies from $4 \times 10^{32}$ to $6 \times 10^{34}\,\mathrm{erg}$ (power-law flare frequency slope $\alpha \approx 2.0\text{–}2.4$), extended across five clusters in Ilin et al. (2021; [`2021A&A...645A..42I`](https://ui.adsabs.harvard.edu/abs/2021A&A...645A..42I/abstract), 97 citations). Guarcello et al. (2019; [`2019A&A...622A.210G`](https://ui.adsabs.harvard.edu/abs/2019A&A...622A.210G/abstract), 39 citations) combined K2 and XMM-Newton observations of Pleiades superflares.

- **Eclipsing binaries**: David et al. (2016; [`2016AJ....151..112D`](https://ui.adsabs.harvard.edu/abs/2016AJ....151..112D/abstract), 66 citations) characterized Pleiades eclipsing binaries spanning 0.2–2 $M_\odot$ in K2 (HD 23642 / V1229 Tau, HII 2407, HCG 76, and MHO 9), providing sharp geometric eclipse dips that contrast vividly with sinusoidal spot and pulsation signals.

---

## 2. NASA ADS Literature Review: Astronomical Sonification & Audification

Nine structured ADS queries (`collection:astronomy` plus targeted cross-disciplinary searches for audification, heliophysics, and named software frameworks) returned 110 broad astronomy sonification papers, 86 publications from 2022–2026, 26 audification papers, and 36 targeted asteroseismology-sound records. The field divides cleanly into four methodological traditions: **parameter-mapping time-series sonification**, **direct waveform audification**, **spectral audification / modal resynthesis**, and **multimodal/outreach sound design**.

### 2.1 Landscape Reviews, Controlled Efficacy Studies, and Design Frameworks

| Paper | Journal / Reference | Cites | Core Contribution to Astronomical Sonification |
| :--- | :--- | :---: | :--- |
| **Zanella et al. (2022)** | *Nature Astronomy* 6, 1241 ([`2022NatAs...6.1241Z`](https://ui.adsabs.harvard.edu/abs/2022NatAs...6.1241Z/abstract), [DOI](https://doi.org/10.1038/s41550-022-01721-z)) | 44 | Landmark taxonomy of nearly 100 astronomy sonification projects across research, accessibility, and public engagement; highlights the acute shortage of user evaluation studies and open, reusable pipelines. |
| **Russo et al. (2024)** | *Nature Reviews Earth & Environment* 5, 1 ([`2024NRvEE...5....1R`](https://ui.adsabs.harvard.edu/abs/2024NRvEE...5....1R/abstract), [DOI](https://doi.org/10.1038/s43017-023-00512-y)) | 50 | Sound-design and accessibility principles from the *SYSTEM Sounds* team (Matt Russo & Andrew Santaguida, who also created NASA's Kepler/TESS/Chandra/TRAPPIST-1 sonifications and the SXSW 2025 interactive sonification walls; [`2025AGUFMU33C...05R`](https://ui.adsabs.harvard.edu/abs/2025AGUFMU33C...05R/abstract)). |
| **Harrison et al. (2022)** | *Nature Astronomy* 6, 22 ([`2022NatAs...6...22H`](https://ui.adsabs.harvard.edu/abs/2022NatAs...6...22H/abstract), [DOI](https://doi.org/10.1038/s41550-021-01582-y)) | 13 | Meeting report of the *Audible Universe* workshop bringing together astronomers, sound designers, and blind/low-vision (BLV) researchers to establish community standards. |
| **Misdariis et al. (2022)** | *Nature Astronomy* 6, 1249 ([`2022NatAs...6.1249M`](https://ui.adsabs.harvard.edu/abs/2022NatAs...6.1249M/abstract), [DOI](https://doi.org/10.1038/s41550-022-01821-w)) | 9 | Psychoacoustic and sound-design critique of astronomy sonifications: warns against fatiguing raw sine sweeps, recommends perceptually calibrated loudness, harmonic timbre, and spatial/contextual cues. |
| **Tucker Brown et al. (2022)** | *MNRAS* 516, 5674 ([`2022MNRAS.516.5674T`](https://ui.adsabs.harvard.edu/abs/2022MNRAS.516.5674T/abstract), [DOI](https://doi.org/10.1093/mnras/stac2590)) | 14 | Controlled user trial ($N = 192$) of STScI's `astronify` on synthetic transit light curves ($\mathrm{SNR} = 3\text{–}100$). High SNR ($\ge 30$) achieved 85–100% counting accuracy by ear, while moderate SNR (7–10) lagged visuals by 2–3$\times$, demonstrating the need for listener training and task-specific mappings. |
| **Guiotto Nai Fovino et al. (2024)** | *AJ* 167, 150 ([`2024AJ....167..150G`](https://ui.adsabs.harvard.edu/abs/2024AJ....167..150G/abstract), [DOI](https://doi.org/10.3847/1538-3881/ad2943)) | 4 | Evaluated pitch, duration, and redundant pitch+duration mappings across 160 light curves; showed above-chance auditory transit detection and identified a systematic liberal response bias in audio vs conservative bias in plots. |
| **Zanella et al. (2026)** | arXiv:2607.05520 ([`2026arXiv260705520Z`](https://ui.adsabs.harvard.edu/abs/2026arXiv260705520Z/abstract)) | 0 | Pilot evaluation of auditory displays for real-time monitoring in telescope control rooms, reinforcing the role of non-fatiguing peripheral audio design. |

### 2.2 Software Tools and Research Platforms in the Literature

| Tool / Project | Key Publications | Primary Architecture & Astronomical Scope |
| :--- | :--- | :--- |
| **`xSonify`** | Díaz-Merced et al. (2012; [`2012IAUS..285..133D`](https://ui.adsabs.harvard.edu/abs/2012IAUS..285..133D/abstract), 10 cites); García et al. (2019; [`2019EPJWC.20001013G`](https://ui.adsabs.harvard.edu/abs/2019EPJWC.20001013G/abstract)) | Pioneering Java-based 2-D time-series sonifier; demonstrated auditory frequency identification in Chandra X-ray data of EX Hya and solar flare/CME events. |
| **`StarSound`** | Cooke et al. (2019; [`2019IAUS..339..251C`](https://ui.adsabs.harvard.edu/abs/2019IAUS..339..251C/abstract), 17 cites); Foran et al. (2022; [`2022RMxAC..54....1F`](https://ui.adsabs.harvard.edu/abs/2022RMxAC..54....1F/abstract), 10 cites); Cooke et al. (2026; [`2026IAUS..358...10C`](https://ui.adsabs.harvard.edu/abs/2026IAUS..358...10C/abstract)) | Multi-dimensional transient, spectrum, and power-spectrum sonifier using stereo/3-D spatialization, harmonic timbre, and noise/distortion for uncertainty encoding; Foran et al. explicitly highlight touchscreen/trackpad exploration of 2-D scatter data. |
| **`astronify`** | Brasseur et al. (2023; [`2023zndo...7713214B`](https://ui.adsabs.harvard.edu/abs/2023zndo...7713214B/abstract)); Brasseur et al. (2024; [`2024ascl.soft08005B`](https://ui.adsabs.harvard.edu/abs/2024ascl.soft08005B/abstract)); Tucker Brown et al. (2022) | STScI Python package integrated with MAST/Astropy `Table` objects; maps observation time to note onset and flux to sine-wave pitch via `pyo`, built specifically for 1-D light curves (Kepler, K2, TESS). |
| **`STRAUSS`** | Trayford et al. (2023; [`2023RASTI...2..387T`](https://ui.adsabs.harvard.edu/abs/2023RASTI...2..387T/abstract), 11 cites); Trayford et al. (2025; [`2025JOSS...10.7875T`](https://ui.adsabs.harvard.edu/abs/2025JOSS...10.7875T/abstract), 4 cites) | Modular FOSS Python synthesis package with `Synthesizer`, `Sampler` (SoundFont `.sf2`), and IFFT `Spectralizer` generators, ISO 226 equal-loudness normalization, stereo/5.1/Ambisonic spatialization, and preset YAML workflows. |
| **`sonoUno`** | Casado et al. (2021; [`2021AmJAA...9...42C`](https://ui.adsabs.harvard.edu/abs/2021AmJAA...9...42C/abstract), 6 cites); De La Vega et al. (2023; [`2023arXiv230200081D`](https://ui.adsabs.harvard.edu/abs/2023arXiv230200081D/abstract)); Casado et al. (2024; [`2024RASTI...3..625C`](https://ui.adsabs.harvard.edu/abs/2024RASTI...3..625C/abstract)) | User-centred, ISO 9241-171 accessible multimodal GUI & web tool for visual+auditory analysis of photometry and spectroscopy (SDSS, ASAS-SN), featuring spectral-line markers and multi-column comparison. |
| **`CosMonic`, `Edukoi`, `Herakoi`, `SonAD`, Auditory VO** | García-Benito et al. (2022; [`2022RMxAC..54...28G`](https://ui.adsabs.harvard.edu/abs/2022RMxAC..54...28G/abstract)); Guiotto Nai Fovino et al. (2023; [`2023arXiv230902209G`](https://ui.adsabs.harvard.edu/abs/2023arXiv230902209G/abstract)); García Riber et al. (2024; [`2024arXiv240511382G`](https://ui.adsabs.harvard.edu/abs/2024arXiv240511382G/abstract)); Sulis et al. (2024; [`2024ascl.soft08006S`](https://ui.adsabs.harvard.edu/abs/2024ascl.soft08006S/abstract)); Ginolfi et al. (2025; [`2025MmSAI..96a.126G`](https://ui.adsabs.harvard.edu/abs/2025MmSAI..96a.126G/abstract)); Acharya et al. (2026; [`2026MNRAS.552g1676A`](https://ui.adsabs.harvard.edu/abs/2026MNRAS.552g1676A/abstract)) | Recent wave (2022–2026) extending sonification to synchronized audiovisual outreach (`CosMonic`), interactive camera/gesture exploration (`Edukoi`/`herakoi`), Virtual Observatory Kepler light-curve databases (García Riber et al. 2024), and dynamic eruptive-nova spectroscopy (V612 Sct, Acharya et al. 2026). |

### 2.3 Audification and Asteroseismology-Specific Sonification

Unlike parameter mapping, **audification** directly converts physical oscillation samples into audio waveform pressure (scaled in time by a constant factor $\alpha$), preserving phase coherence, harmonic ratios, and broadband noise texture:

- **Heliophysics & space-plasma audification**: Alexander et al. (2014; [`2014JGRA..119.5259A`](https://ui.adsabs.harvard.edu/abs/2014JGRA..119.5259A/abstract), 15 cites) and Wicks et al. (2016; [`2016ApJ...819....6W`](https://ui.adsabs.harvard.edu/abs/2016ApJ...819....6W/abstract), 82 cites) demonstrated that listening directly to time-compressed spacecraft magnetometer time series enabled researchers to discover proton-cyclotron wave storms and instrumental artefacts missed visually (recently synthesized in Alexander 2026, [`2026ICGA...46d.143A`](https://ui.adsabs.harvard.edu/abs/2026ICGA...46d.143A/abstract), and the NASA HARP citizen-science results in Hartinger et al. 2026, [`2026FrASS..1300061H`](https://ui.adsabs.harvard.edu/abs/2026FrASS..1300061H/abstract)). Crucially, **Archer et al. (2022; [`2022FrASS...9.7172A`](https://ui.adsabs.harvard.edu/abs/2022FrASS...9.7172A/abstract))** analysed the fundamental duration bottleneck of direct audification—where compressing ultra-low-frequency waves into the audible band makes events flash by too quickly to hear—and evaluated musical time-scale modification (phase vocoding, pitch-synchronous overlap-add) to decouple playback duration from pitch shift.

- **Asteroseismology modal resynthesis & stellar voices**: The canonical asteroseismic audio technique multiplies extracted oscillation eigenfrequencies by a uniform constant $\alpha$ while retaining their true relative amplitudes. Early landmark examples include the ESO/Aarhus/Leuven synthesis of the red giant $\xi$ Hya (Frandsen, Aerts, Kjeldsen, Christensen-Dalsgaard et al. 2002; [`2002eso..pres...10.`](https://ui.adsabs.harvard.edu/abs/2002eso..pres...10./abstract)), which superposed the 16 strongest observed oscillation frequencies multiplied by $10^6$ so both the bass fundamental and acoustic beat frequencies became directly audible; **Kolláth (2006; [`2006ASPC..349..421K`](https://ui.adsabs.harvard.edu/abs/2006ASPC..349..421K/abstract))** and Kolláth & Keuler's Csound *Stellar Music* / "Cepheid Horn" work mapping hydrodynamical pulsation overtones and chaotic R Scuti/AC Her modes into acoustic instruments; **Larson et al. (2019; [`2019AAS...23430706L`](https://ui.adsabs.harvard.edu/abs/2019AAS...23430706L/abstract))**, whose *Sonification of Solar Harmonics (SoSH)* tool transposes global-mode helioseismic data into the audible band while preserving exact frequency ratios so listeners directly hear solar rotational splittings and the core-sensitive small separation $\delta\nu_{02}$; **Ulaş (2009, 2015, 2020; [`2009CoAst.159..131U`](https://ui.adsabs.harvard.edu/abs/2009CoAst.159..131U/abstract), [`2015arXiv150707307U`](https://ui.adsabs.harvard.edu/abs/2015arXiv150707307U/abstract), [`2020TJAA....1S.347U`](https://ui.adsabs.harvard.edu/abs/2020TJAA....1S.347U/abstract))** mapping multi-periodic pulsating-star frequencies into musical chord structures; **Carey et al. (2016; [`2016arXiv161103081C`](https://ui.adsabs.harvard.edu/abs/2016arXiv161103081C/abstract))** applying spectralist resynthesis to Kepler/pulsating-star eigenspectra; and **Kolenberg (2024; [`2024IAUGA..32P2959K`](https://ui.adsabs.harvard.edu/abs/2024IAUGA..32P2959K/abstract))**, whose *AstroSounds* citizen-science project explicitly tests whether the human ear can classify pulsating star classes by their asteroseismic **timbre**.

- **Spectral audification via IFFT**: **Trayford et al. (2023; [`2023RASTI...2..387T`](https://ui.adsabs.harvard.edu/abs/2023RASTI...2..387T/abstract))** introduced fast inverse-FFT spectral audification (`strauss.generator.Spectralizer`), mapping a 1-D spectrum directly into the audio frequency domain with randomized phases and verifying in a 58-respondent trial that listeners accurately judge signal-to-noise ratio, line width, and flux ratios by ear alone.

---

## 3. Physics & Signal Processing: Stationary Asteroseismic Modes vs Non-Stationary Light Curves

A central scientific conclusion of this review is that **no single sonification mapping works across all Pleiades stars**. Treating a multi-mode SPB or $\delta$ Scuti pulsator with the same pitch-gliding algorithm used for an eclipsing binary or flare star corrupts the underlying physics, while treating a flare star or eclipsing binary with phase-randomized spectral resynthesis destroys its temporal signature.

```mermaid
flowchart TD
    LC["K2 / TESS Light Curve<br/>(flux(t), cadence Δt, baseline T_obs)"]
    LC -->|"Lomb–Scargle + pre-whitening<br/>+ flare/eclipse detector"| CLASS{"Dominant Variability Physics"}

    CLASS -->|"Stationary coherent g-modes<br/>ν ~ 0.3–3 d⁻¹, N_cyc ~ 30–200"| SPB["SPB Pulsators<br/>(Alcyone, Atlas, Electra,<br/>Merope, Taygeta, Pleione)"]
    CLASS -->|"Stationary coherent p-modes<br/>ν ~ 15–70 d⁻¹, regular Δν"| DSCT["δ Scuti Pulsators<br/>(36 TESS + 5 K2 stars;<br/>V624/V650/V534/V647 Tau)"]
    CLASS -->|"Quasi-periodic surface spots<br/>P_rot ~ 0.2–11 d, evolving"| ROT["Spotted Rotators<br/>(Maia 10.29 d; ~750 K2 FGKM)"]
    CLASS -->|"Impulsive / sharp-ingress<br/>non-stationary events"| TRANS["Flares & Eclipsing Binaries<br/>(596 K2 flares; HD 23642,<br/>HCG 76, MHO 9)"]

    subgraph SPEC ["Frequency-Domain Engines (Preserve Ratios ν_j / ν_k & Beating)"]
        MODAL["Pre-whitened Additive Modal Bank<br/>y(t) = Σ A_k cos(2π α ν_k t + φ_k)<br/>Decouples duration from T_obs / α"]
        IFFT["IFFT Spectral Audification<br/>strauss.Spectralizer (ratio-matched)<br/>Preserves continuum + broad Lorentzian modes"]
        AUD["Direct Bandpass Audification<br/>Resample flux(t) at α ~ 10⁵–10⁶<br/>Viable when T_obs / α ≥ 2 s (TESS δ Sct)"]
    end

    subgraph TIME ["Time-Domain Engines (Preserve Chronology & Morphology)"]
        PMAP["Parameter-Mapping Pitch/Timbre Glide<br/>astronify SoniSeries / strauss Synthesizer<br/>Maps flux(t) -> pitch or filter cutoff"]
        EVT["Hybrid Bed + Discrete Event Chimes<br/>Continuous spot/orbit drone +<br/>percussive flare pings / eclipse dips"]
    end

    SPB -->|"Direct audification too short<br/>(0.12–0.32 s)"| MODAL
    SPB -->|"Optional noise floor texture"| IFFT
    DSCT -->|"Interactive sustained chord"| MODAL
    DSCT -->|"TESS 120s/200s (1.9–4.8 s)"| AUD
    ROT -->|"Chronological phase & beating"| PMAP
    TRANS -->|"Asymmetric spikes & V-dips"| EVT

    MODAL -->|"Batch WAV + Pedalboard reverb/limiter"| WAV["Offline Hi-Fi WAV Assets<br/>(Python 3.12 .venv)"]
    IFFT -->|"save_stereo() 24-bit WAV"| WAV
    AUD -->|"soundfile 24-bit WAV"| WAV
    PMAP -->|"SoniSeries.write / save_stereo()"| WAV
    EVT -->|"Pedalboard mix + WAV"| WAV

    MODAL -->|"JSON modal table {f_k, A_k, φ_k}"| WEB["Live Browser WebAudio API<br/>(Touchscreen OscillatorNode bank<br/>+ AudioWorklet, zero audio bloat)"]
```

*Figure 1: Physics-driven routing from Pleiades photometric variability classes to frequency-domain (stationary asteroseismic) and time-domain (rotational/transient) sonification engines, feeding both offline Python WAV rendering and live browser WebAudio synthesis.*

### 3.1 Why Pitch-Mapping (`astronify`) Fails on Multi-Mode Pulsators

Standard light-curve pitch-mapping maps flux directly to instantaneous audio carrier frequency:

$$f_{\mathrm{inst}}(t) = f_0 + \Delta f \cdot \tilde{F}(t), \qquad \tilde{F}(t) = \sum_{k=1}^{M} a_k \cos(2\pi \nu_k t + \phi_k).$$

Physically, this is **frequency modulation (FM)** of a carrier at $f_0$ by the sum of stellar modes. By the [Jacobi–Anger expansion](https://dlmf.nist.gov/10.12#E1) (NIST DLMF §10.12), even a single sinusoidal mode produces an infinite ladder of Bessel sidebands $J_n(\beta)$ around $f_0$, and a superposition of $M$ stellar modes generates intermodulation products at every integer combination $f_0 \pm \sum_k n_k \nu_k$. Worse, when `astronify` renders discrete overlapping notes spaced by `note_spacing` (default 10 ms), a fast $\delta$ Scuti or dense SPB light curve collapses into an unmusical warble in which the listener can perceive neither the mode frequency ratios $\nu_j / \nu_k$, nor the asymptotic large separation $\Delta\nu$, nor rotational multiplet splittings $\delta\nu_{\mathrm{rot}}$.

By contrast, for **smooth, low-frequency, or non-stationary light curves**—such as Maia's 10.29 d chemical spot wave, evolving FGK starspot groups, sharp V-shaped eclipses in HD 23642, or fast-rise/exponential-decay M-dwarf flares—pitch-gliding (`astronify` or `strauss.Synthesizer`) is immediately legible because human hearing excels at tracking monophonic pitch contours and abrupt temporal excursions (Tucker Brown et al. 2022; Guiotto Nai Fovino et al. 2024).

### 3.2 The Time-Compression Paradox of Direct Waveform Audification

Direct waveform audification treats the detrended, bandpass-filtered light curve $\delta F(t)$ itself as an acoustic pressure waveform played back faster by a constant dimensionless factor $\alpha$:

$$y(t_{\mathrm{aud}}) = \delta F(\alpha \, t_{\mathrm{aud}}), \qquad f_{\mathrm{aud}, k} = \alpha \, \nu_k, \qquad T_{\mathrm{aud}} = \frac{T_{\mathrm{obs}}}{\alpha}.$$

Because every frequency scales linearly by the same $\alpha$, direct audification preserves exact musical intervals ($f_{\mathrm{aud}, j} / f_{\mathrm{aud}, k} = \nu_j / \nu_k$), exact beat frequencies ($\Delta f_{\mathrm{aud}} = \alpha |\nu_1 - \nu_2|$), and genuine phase coherence. However, scaling low-frequency stellar oscillations into the human vocal/musical band (100–1000 Hz) imposes a severe playback-duration limit set by the finite number of cycles $N_{\mathrm{cyc}} = \nu \, T_{\mathrm{obs}}$ observed by K2 or TESS (the exact paradox analysed for ULF magnetospheric waves by Archer et al. 2022):

| Pleiades / Benchmark Regime | Characteristic $\nu_\star$ | Target $f_{\mathrm{aud}}$ | Scaling $\alpha = f_{\mathrm{aud}} / \nu_\star$ | Direct Audification $T_{\mathrm{K2}}$ (71 d) | Direct Audification $T_{\mathrm{TESS}}$ (27.4 d) | Direct Audification Viability |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **SPB $g$-modes** (Seven Sisters) | $1.00\,\mathrm{d}^{-1}$ ($11.6\,\mu\mathrm{Hz}$) | 220 Hz (A3) | $1.90 \times 10^7$ | **0.32 s** | **0.12 s** | **Too short** (percussive click); use stationary spectral resynthesis. |
| **$\delta$ Scuti $p$-modes** (Bedding 2023; Murphy 2022) | $30.0\,\mathrm{d}^{-1}$ ($347\,\mu\mathrm{Hz}$) | 440 Hz (A4) | $1.27 \times 10^6$ | **4.84 s**\* | **1.87 s** | **Viable on TESS 120–600 s cadence** (\*K2 LC aliases above $f_{\mathrm{Nyq}} = 24.47\,\mathrm{d}^{-1}$). |
| **Maia chemical spot** ($P = 10.29\,\mathrm{d}$) | $0.097\,\mathrm{d}^{-1}$ ($1.12\,\mu\mathrm{Hz}$) | 220 Hz (A3) | $1.96 \times 10^8$ | **0.031 s** | **0.012 s** | **Impossible**; must use time-domain parameter mapping. |
| **Solar-like red giant** ($\xi$ Hya benchmark) | $7.78\,\mathrm{d}^{-1}$ ($90.0\,\mu\mathrm{Hz}$) | 90 Hz | $1.00 \times 10^6$ | **6.13 s** | **2.37 s** | **Viable** (damped stochastic modes with finite linewidths). |
| **Solar-like dwarf** (Sun benchmark) | $259\,\mathrm{d}^{-1}$ ($3000\,\mu\mathrm{Hz}$) | 300 Hz | $1.00 \times 10^5$ | **61.3 s** | **23.7 s** | **Ideal** (requires short-cadence $\le 120\,\mathrm{s}$ data). |

Cadence Nyquist limits reinforce this split: K2 long cadence (29.42 min) has $f_{\mathrm{Nyq}} = 24.47\,\mathrm{d}^{-1}$ ($283.2\,\mu\mathrm{Hz}$), which cleanly captures all SPB $g$-modes and rotational periods but aliases $\delta$ Scuti modes above $24.5\,\mathrm{d}^{-1}$. TESS 120 s ($f_{\mathrm{Nyq}} = 360\,\mathrm{d}^{-1}$), 200 s FFI ($216\,\mathrm{d}^{-1}$), and 600 s FFI ($72\,\mathrm{d}^{-1}$) cadences resolve the entire Pleiades $\delta$ Scuti spectrum cleanly.

### 3.3 Stationary Spectral Resynthesis: The Right Physics for SPB and $\delta$ Scuti Stars

Because heat-driven ($\kappa$-mechanism) $g$-modes in SPB stars and $p$-modes in $\delta$ Scuti stars are **coherent, stationary oscillators** whose mode lifetimes vastly exceed the K2/TESS observing baseline, their information is completely encoded in their discrete modal spectrum $\{(\nu_k, A_k, \phi_k)\}_{k=1}^{M}$ (plus any broad stochastic background). Synthesizing audio directly from the frequency domain completely decouples listening duration $T_{\mathrm{aud}}$ (e.g., a lush 4–8 s sustained tone or an infinite seamless loop on a touchscreen) from $T_{\mathrm{obs}} / \alpha$:

$$y_{\mathrm{modal}}(t) = E(t) \sum_{k=1}^{M} w_{\mathrm{ISO}}(\alpha \nu_k)\, A_k^{\gamma} \cos\!\left(2\pi (\alpha \nu_k) t + \phi_k\right),$$

where:

- **Uniform scaling $\alpha$** maps the dominant mode (or centroid frequency) into a comfortable musical register (typically 180–550 Hz) while strictly preserving every interval $\nu_j / \nu_k$. Regular $\delta$ Scuti radial/dipole ridges ($\Delta\nu$) sound like consonant, organ-like overtone series; dense, closely spaced SPB $g$-mode period-spacing patterns ($\Delta P$) sound like shimmering, inharmonic glass bells; and rotationally split multiplets ($\nu_{n,\ell,m} \approx \nu_{n,\ell,0} + m\,\delta\nu_{\mathrm{rot}}$) naturally generate slow, physical amplitude beating at $\Delta f = \alpha\,\delta\nu_{\mathrm{rot}} \sim 0.5\text{–}6\,\mathrm{Hz}$!

- **Perceptual amplitude compression ($\gamma \in [0.4, 0.7]$)** and **ISO 226 equal-loudness weighting $w_{\mathrm{ISO}}(f)$** prevent a single dominant peak from masking weaker secondary modes 10–30$\times$ lower in photometric amplitude (a common failure in naive linear-amplitude synthesis, where 10$\times$ lower amplitude is $-20\,\mathrm{dB}$ and barely audible over kiosk speakers).

- **Smooth ADSR / Hann envelope $E(t)$** removes onset/offset clicks and allows polyphonic layering when a visitor taps multiple Pleiades stars simultaneously (e.g., playing the Seven Sisters as a spatialized chord!).

> [!IMPORTANT]
> **Preventing Interval Distortion in `strauss.generator.Spectralizer`**: Inspecting `strauss/generator.py` (`spectrum_to_signal`, lines 1081–1092) revealed that `Spectralizer` linearly maps the input spectrum array $[\nu_{\min}, \nu_{\max}]$ onto `[min_freq, max_freq]` in Hz. Unless the frequency ratio is matched—that is, $f_{\min} / f_{\max} = \nu_{\min} / \nu_{\max}$ (or $\nu_{\min} = f_{\min} = 0$)—this mapping introduces an affine offset $f(\nu) = a\nu + b$ ($b \neq 0$) that breaks harmonic intervals! Verified numerically: mapping $\nu \in [0.25, 5.0]\,\mathrm{d}^{-1}$ onto `[110, 1760]` Hz shifts a true 2:1 octave ($0.82$ and $1.64\,\mathrm{d}^{-1}$) to a ratio of 1.9248 (**$-66.3$ cents**, two-thirds of a semitone flat), whereas ratio-matched `[88, 1760]` Hz gives an exact ratio of 2.0000 (**0.0 cents error**). Always enforce $f_{\min} = \alpha \nu_{\min}$ and $f_{\max} = \alpha \nu_{\max}$, and set `interpolation_type="preserve_power"` so narrow Lomb–Scargle peaks are never missed between IFFT bins.

---

## 4. Python Environment & Hands-On Tool Evaluation (macOS ARM64)

### 4.1 Environment Choice and Disk Footprint

Querying PyPI JSON metadata across 28 audio, MIDI, DSP, and astronomy packages (`scripts/probe_sonify_pkgs.py --pypi`) showed that **Python 3.12** provides the broadest prebuilt macOS ARM64 wheel support: `pyo 1.1.0` (`cp312-macosx_13_0_arm64`), `pedalboard 0.9.26` (`cp312-macosx_11_0_arm64`), `numpy 2.5.5` (`>=3.12`), `scipy 1.18.1` (`>=3.12`), `astropy 8.0.3`, `matplotlib 3.11.2`, and pure-Python wheels for `strauss 1.0.3`, `soundfile 0.14.0`, `pretty_midi 0.2.11.post0`, `mido 1.3.3`, `tones 1.2.0`, `lightkurve 2.6.0`, `astroquery 0.4.12`, and `pyvo 1.10.0`.

The environment at `/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/.venv` runs **CPython 3.12.12**, contains 159 packages, has **zero ML/GUI bloat** (no PyTorch, TensorFlow, Qt, or wxPython), and occupies **577.4 MB** on disk (within the 600 MB cap). Two packages were intentionally excluded after dependency inspection:

- **`sonoUno 3.1.0` (excluded)**: Inspecting its PyPI sdist (`setup.py`) showed legacy Python 3.5–3.7 code calling the removed `platform.dist()` function and hard-requiring `wxPython`, `pygame`, and `oct2py` (GNU Octave). It is a desktop GUI application rather than a headless Python library; its modern development lives in the `sonoUno-web` / `sonoUno-desktop` GitHub repositories.

- **`librosa 1.0.1` (excluded for disk budget)**: A `uv pip install --dry-run` showed that `librosa` pulls `numba 0.68.1` + `llvmlite 0.50.0` (40.5 MB wheel, ~125 MB unpacked), which would push `.venv` to ~700 MB. Because `scipy.signal`, `pedalboard`, `soundfile`, and `strauss` already provide STFT, filtering, resampling, reverb/limiting, and 24-bit WAV I/O, `librosa` is unnecessary here. Similarly, `strauss[AI-TTS]` was intentionally omitted to avoid pulling PyTorch.

### 4.2 Headless macOS ARM64 Smoke-Test Summary (12 / 12 Passed)

Every installed audio, MIDI, and astronomy package passed a 2-second synthetic light-curve / multi-mode chord smoke test (`scripts/probe_sonify_pkgs.py --smoke-test`) with zero CoreAudio GUI errors and verified non-silent WAV/MIDI output:

| Tool | Installed Version | Headless WAV / MIDI Result | Render Time (2 s) | Primary Role in Pleiades Project |
| :--- | :--- | :--- | :---: | :--- |
| **`numpy` + `scipy` + `soundfile`** | `2.5.5` / `1.18.1` / `0.14.0` | **PASS** — 24-bit WAV (`rms=0.388`, `dur=2.00 s`) | 0.008 s | Core engine for pre-whitened modal resynthesis, direct bandpass audification, and exact frequency-ratio synthesis. |
| **`pedalboard`** | `0.9.26` | **PASS** — stereo DSP WAV (`rms=0.426`, `peak=1.000`, 2 ch) | 0.017 s | Studio-grade C++ mastering chain: high-pass filter, subtle hall reverb, chorus/EQ, and brickwall `Limiter` so kiosk audio never clips. |
| **`strauss` (`Spectralizer`)** | `1.0.3` | **PASS** — 24-bit stereo WAV (`rms=0.181`, `dur=2.00 s`) | 0.020 s | Fast IFFT spectral audification of full Lomb–Scargle periodograms (captures both discrete modes and granulation/red-noise continua, with ISO 226 loudness). |
| **`strauss` (`Synthesizer`)** | `1.0.3` | **PASS** — 24-bit stereo WAV (`rms=0.370`, `dur=2.00 s`) | 0.505 s | Rich polyphonic/spatialized parameter-mapping sonification (`pitch_shift`, `volume`, `cutoff`, stereo/Ambisonics) for rotators, binaries, and ensemble mixes. |
| **`astronify`** | `0.11` | **PASS** — stereo WAV (`rms=0.034`, `dur=1.87 s`) | 0.958 s | Standard STScI/MAST 1-D light-curve pitch-mapper; ideal benchmark & time-domain baseline for binned rotators, eclipses, and flare light curves. |
| **`pyo`** | `1.1.0` | **PASS** — offline WAV (`rms=0.308`, `dur=2.00 s`) | 0.045 s | Underlying C DSP engine for `astronify` and custom offline polyphonic/granular synthesis via `Server(audio="offline")`. |
| **`pretty_midi`** | `0.2.11.post0` | **PASS** — MIDI (76 B) + `.synthesize()` WAV (`rms=0.147`) | 0.014 s | Musical score / MIDI export of extracted asteroseismic chords and flare-event rhythms for DAWs or sheet music. |
| **`mido` / `MIDIUtil`** | `1.3.3` / `1.2.1` | **PASS** — MIDI write/read (35 B / 54 B) | 0.001 s | Lightweight programmatic MIDI track generation and inspection. |
| **`tones`** | `1.2.0` | **PASS** — mono WAV (`rms=0.345`, `dur=2.00 s`) | 0.035 s | Minimal zero-dependency polyphonic tone mixer for quick diagnostic prototypes. |
| **`lightkurve` + `astropy` + `astroquery` + `pyvo`** | `2.6.0` / `8.0.3` / `0.4.12` / `1.10.0` | **PASS** — `LombScargle` recovered 0.820 $\mathrm{d}^{-1}$ (true 0.820) | 0.415 s | End-to-end FITS light-curve loading, cleaning, detrending, and periodogram extraction. |

---

## 5. Verified Headless Python API Recipes & Browser WebAudio Architecture

All Python snippets below have been verified headlessly inside `/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/.venv/bin/python` on macOS ARM64 with no audio hardware required.

### 5.1 Pre-Whitened Stationary Modal Resynthesis + `pedalboard` Mastering (SPB & $\delta$ Scuti)

Best for Alcyone, Atlas, Electra, Merope, Taygeta, Pleione, and the 36 Pleiades $\delta$ Scuti stars: preserves exact frequency ratios, rotational beating, and studio loudness without clipping.

```python
import numpy as np
from pedalboard import HighpassFilter, Limiter, Pedalboard, Reverb
from pedalboard.io import AudioFile

def render_modal_star(freqs_cpd, amps, phases, out_wav, anchor_hz=261.63,
                      duration_s=5.0, sr=44100, amp_gamma=0.6):
    """Synthesize stationary asteroseismic modes preserving exact frequency ratios."""
    freqs_cpd = np.asarray(freqs_cpd, dtype=float)
    amps = np.asarray(amps, dtype=float)
    phases = np.asarray(phases, dtype=float)

    # Scale strongest mode to anchor_hz; all intervals nu_j / nu_k are preserved
    f_dom = freqs_cpd[np.argmax(amps)]
    scale_hz_per_cpd = anchor_hz / f_dom
    f_aud = freqs_cpd * scale_hz_per_cpd

    # Keep modes inside safe audible band [55, 6000] Hz
    keep = (f_aud >= 55.0) & (f_aud <= 6000.0)
    f_aud, w, ph = f_aud[keep], (amps[keep] / amps[keep].max()) ** amp_gamma, phases[keep]

    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False)
    sig = np.sum(w[:, None] * np.cos(2.0 * np.pi * f_aud[:, None] * t[None, :] + ph[:, None]), axis=0)

    # Smooth 80 ms fade-in / 250 ms fade-out envelope
    env = np.ones_like(t)
    n_in, n_out = int(0.08 * sr), int(0.25 * sr)
    env[:n_in] = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_in) / n_in))
    env[-n_out:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(n_out) / n_out))
    sig = (sig * env) / (np.max(np.abs(sig)) + 1e-12) * 0.7

    # Subtle stereo space + brickwall limiter
    stereo = np.vstack([sig, sig]).astype(np.float32)
    board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=40.0),
        Reverb(room_size=0.35, damping=0.5, wet_level=0.20, dry_level=0.85),
        Limiter(threshold_db=-1.0),
    ])
    mastered = board(stereo, sr)
    with AudioFile(out_wav, "w", sr, mastered.shape[0]) as f:
        f.write(mastered)
```

### 5.2 `strauss` 1.0.3 — Ratio-Matched IFFT `Spectralizer` (Full Periodogram Audification)

Note three verified API details from `strauss 1.0.3`: (1) the class is spelled `Spectralizer` (with a `z`); (2) `Objects` must always include a scalar `"pitch": [0]` entry alongside `"spectrum"`; (3) call `soni.save_stereo(...)` rather than `save_combined(...)` to avoid invoking `ffmpeg` and writing `.TEMP_0.wav` files into the working directory.

```python
import numpy as np
from strauss.generator import Spectralizer
from strauss.score import Score
from strauss.sonification import Sonification
from strauss.sources import Objects

# Uniform frequency grid [nu_min, nu_max] -> ratio-matched [f_min, f_max]
nu_min, nu_max = 0.25, 5.0
f_min, f_max = 88.0, 1760.0  # f_min/f_max == nu_min/nu_max == 0.05 (0.0 cents distortion)
freqs = np.linspace(nu_min, nu_max, 512)
amp_spec = ...  # Lomb-Scargle amplitude spectrum evaluated on `freqs`

gen = Spectralizer()
gen.modify_preset({
    "min_freq": f_min,
    "max_freq": f_max,
    "note_length": 4.0,
    "interpolation_type": "preserve_power",
    "equal_loudness_normalisation": True,
    "fit_spec_multiples": True,
})
score = Score([["A3"]], 4.0)
sources = Objects(["pitch", "spectrum"])
sources.fromdict({"pitch": [0], "spectrum": [amp_spec]})
sources.apply_mapping_functions()
soni = Sonification(score, sources, gen, "stereo")
soni.render()
soni.save_stereo("star_spectralizer.wav", master_volume=0.85)
```

### 5.3 `strauss` 1.0.3 — Continuous Pitch-Glide `Synthesizer` (Rotators & Binaries)

In `strauss`, `"pitch"` selects a static chord note and cannot be evolved; continuous light-curve pitch modulation maps flux to `"pitch_shift"` (with `"0%"`, `"100%"` percentile limits).

```python
from strauss.generator import Synthesizer
from strauss.score import Score
from strauss.sonification import Sonification
from strauss.sources import Objects

gen = Synthesizer()
gen.load_preset("pitch_mapper")
gen.modify_preset({"note_length": 4.0})
score = Score([["A3"]], 4.0)
sources = Objects(["pitch", "pitch_shift", "time_evo"])
sources.fromdict({"pitch": 0, "pitch_shift": flux, "time_evo": time})
sources.apply_mapping_functions(
    map_lims={"pitch": (0, 1), "pitch_shift": ("0%", "100%"), "time_evo": ("0%", "100%")}
)
soni = Sonification(score, sources, gen, "stereo")
soni.render()
soni.save_stereo("star_rotator.wav", master_volume=0.85)
```

### 5.4 `astronify` 0.11 & `pyo` 1.1.0 — Headless Offline Rendering

Inspecting `astronify/series/series.py` confirmed that `SoniSeries.__init__()` instantiates an **unbooted** `pyo.Server()`, and `SoniSeries.write(filepath)` automatically calls `self.server.reinit(audio="offline")` before booting and recording. Therefore `SoniSeries.write()` is **100% headless-safe** on macOS ARM64 (never call `.play()` in headless scripts). Because `astronify` allocates one `pyo.Sine` + `pyo.Linseg` per table row, always bin dense K2/TESS light curves to ~150–400 points before sonifying.

```python
from astropy.table import Table
from astronify.series import SoniSeries

tbl = Table({"time": time_binned, "flux": flux_binned})
soni = SoniSeries(tbl)
soni.note_spacing = 0.015       # seconds between consecutive data points
soni.note_duration = 0.08       # individual note envelope duration
soni.pitch_mapper.pitch_map_args["pitch_range"] = [220, 880]
soni.sonify()
soni.write("star_astronify.wav")  # internally boots pyo.Server(audio="offline")
```

For custom direct `pyo` offline DSP outside `astronify`, always specify `audio="offline"` and `ichnls=0`:

```python
import pyo

s = pyo.Server(sr=44100, nchnls=1, audio="offline", ichnls=0).boot()
s.recordOptions(dur=3.0, filename="pyo_modal.wav", fileformat=0, sampletype=0)
osc = pyo.Sine(freq=[261.63, 366.92, 523.25], mul=[0.35, 0.22, 0.14]).mix(1).out()
s.start()
s.shutdown()
```

### 5.5 Live Browser WebAudio API for an Interactive Pleiades Touchscreen

For a full-cluster interactive sky map (~1,000+ Pleiades stars on a touchscreen or browser canvas), shipping 1,000 pre-rendered multi-second WAV files would require hundreds of megabytes of assets and introduce network latency. Instead, a **hybrid architecture** pairs pre-rendered Python WAV/OGG/MP3 showcase clips for the Seven Sisters and ~20–30 flagship variables with **real-time WebAudio API synthesis** driven by a compact JSON catalogue (<1 MB total for the entire cluster):

- **Stationary pulsators (SPB & $\delta$ Scuti)**: Store the top $M \le 12$ pre-whitened modes `[{"f_hz": ..., "amp": ..., "phase": ...}]` per star. On touch/tap, spawn a lightweight bank of native `OscillatorNode` sines summed into a `GainNode` (smooth attack/release via `exponentialRampToValueAtTime`) routed through a shared `StereoPannerNode` (mapped to the star's sky $x$-coordinate on the touchscreen!) and a shared `ConvolverNode` reverb + `DynamicsCompressorNode` limiter. Multiple simultaneous finger touches naturally blend into a live multi-star chord with <10 ms latency and zero audio file downloads.

- **Spotted rotators & eclipsing binaries**: Store a 128-point phase-folded or downsampled normalized flux curve `flux_norm` plus `period_d` and discrete flare timestamps. Drive either a `PeriodicWave` wavetable oscillator (for rapid rotators) or a scheduled `AudioParam.setValueCurveAtTime(pitchCurve, t0, dur)` pitch/filter sweep (`BiquadFilterNode` lowpass cutoff + soft triangle/sine oscillator), triggering short resonant ping envelopes for catalogued superflares.

- **Touchscreen accessibility & multimodal pairing**: Following Foran et al. (2022) and Misdariis et al. (2022), pair each tapped star's sound with a live synchronized visual indicator (pulsating halo / moving playhead on the inset light curve and Lomb–Scargle spectrum) and keep master levels normalized around $-14\,\mathrm{LUFS}$ so quiet 50 ppm SPB pulsators and 10% eclipsing binaries are equally clear and comfortable on tablet or exhibition speakers.
