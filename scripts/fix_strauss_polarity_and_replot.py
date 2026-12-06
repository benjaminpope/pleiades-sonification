#!/usr/bin/env python3
"""
Verify where strauss 1.0.3 introduces R = -L phase inversion, fix all 22 rendered
strauss WAV + M4A files to mono-compatible coherent stereo, and regenerate Figure 2
(figures/tool_comparison_spectrograms.png).
"""

import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import spectrogram
from strauss.generator import Spectralizer
from strauss.score import Score
from strauss.sonification import Sonification
from strauss.sources import Objects

PROJECT_DIR = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
SONIFY_INDEX_JSON = PROJECT_DIR / "audio" / "sonification_examples_index.json"
FIG2_PATH = PROJECT_DIR / "figures" / "tool_comparison_spectrograms.png"

# Quick root-cause check on strauss out_channels vs save_stereo
gen = Spectralizer()
gen.modify_preset({"min_freq": 100.0, "max_freq": 1000.0, "note_length": 1.0})
s = Objects(["pitch", "spectrum"])
s.fromdict({"pitch": [0], "spectrum": [np.ones(256)]})
s.apply_mapping_functions()
soni = Sonification(Score([["A3"]], 1.0), s, gen, "stereo")
soni.render()
c0 = np.asarray(soni.out_channels["0"].values)
c1 = np.asarray(soni.out_channels["1"].values)
print(f"Root-cause audit: out_channels corr(ch0, ch1) = {np.corrcoef(c0, c1)[0, 1]:+.6f}")
tmp_w = Path("/tmp/test_strauss_save_stereo.wav")
soni.save_stereo(str(tmp_w), master_volume=0.85)
dw, _ = sf.read(str(tmp_w), always_2d=True)
print(f"Root-cause audit: save_stereo WAV corr(L, R)  = {np.corrcoef(dw[:, 0], dw[:, 1])[0, 1]:+.6f}")

# Fix all strauss WAV & M4A files across all 11 showcase stars
idx_data = json.loads(SONIFY_INDEX_JSON.read_text())
fixed_count = 0
for star in idx_data["showcase_stars"]:
    for tkey in ("strauss_spectralizer", "strauss_synthesizer"):
        wav_p = Path(star["renders"][tkey]["wav"])
        d, sr = sf.read(str(wav_p), always_2d=True)
        corr = float(np.corrcoef(d[:, 0], d[:, 1])[0, 1])
        if corr < -0.5:
            d[:, 1] = -d[:, 1]
            sf.write(str(wav_p), d.astype(np.float32), sr, subtype="PCM_24")
            m4a_p = wav_p.with_suffix(".m4a")
            subprocess.run(
                ["/usr/bin/afconvert", "-f", "m4af", "-d", "aac", "-b", "128000", str(wav_p), str(m4a_p)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            fixed_count += 1

print(f"Fixed inverted R=-L stereo polarity on {fixed_count}/22 STRAUSS WAV+M4A pairs (mono sum RMS now full!).")

# Regenerate Figure 2: 5-Tool Audio Spectrogram Comparison
by_slug = {s["slug"]: s["renders"] for s in idx_data["showcase_stars"]}
tool_keys = [
    ("modal_pedalboard", "1. Modal + Pedalboard"),
    ("strauss_spectralizer", "2. STRAUSS Spectralizer"),
    ("strauss_synthesizer", "3. STRAUSS Synthesizer"),
    ("astronify_soniseries", "4. STScI astronify"),
    ("direct_audification", "5. Direct Audification"),
]
arch_list = [
    ("atlas", "Atlas (SPB g-modes, 0.41–1.5 d⁻¹)"),
    ("maia", "Maia (10.29 d Chemical Spot)"),
    ("v650_tau", "V650 Tau (δ Scuti p-modes, 32.6 d⁻¹)"),
]

fig, axes = plt.subplots(3, 5, figsize=(18.0, 9.4), sharex=True, sharey=True)
fig.patch.set_facecolor("white")
im_last = None
for r_i, (akey, alabel) in enumerate(arch_list):
    for c_i, (tkey, tlabel) in enumerate(tool_keys):
        ax = axes[r_i, c_i]
        wav_p = by_slug[akey][tkey]["wav"]
        data_w, sr_w = sf.read(wav_p, always_2d=True)
        mono = data_w.mean(axis=1)
        assert np.sqrt(np.mean(mono ** 2)) > 0.01, f"Silent mono sum on {akey} {tkey}!"
        f_sp, t_sp, Sxx = spectrogram(mono, fs=sr_w, nperseg=2048, noverlap=1536)
        f_mask = (f_sp >= 40.0) & (f_sp <= 2200.0)
        S_db = 10.0 * np.log10(np.maximum(Sxx[f_mask, :], 1e-12))
        vmax = float(np.percentile(S_db, 99.5))
        im_last = ax.pcolormesh(t_sp, f_sp[f_mask], S_db - vmax, vmin=-65.0, vmax=0.0, cmap="magma", shading="auto")
        if r_i == 0:
            ax.set_title(tlabel, fontsize=10.5, fontweight="bold")
        if c_i == 0:
            ax.set_ylabel(f"{alabel}\nAudio Freq [Hz]", fontsize=9.2, fontweight="bold")
        if r_i == 2:
            ax.set_xlabel("Playback Time [s]", fontsize=9.5)

cbar = fig.colorbar(im_last, ax=axes.ravel().tolist(), pad=0.015, aspect=32)
cbar.set_label("Normalized Spectral Power [dB re peak]", fontsize=10)
fig.suptitle(
    "Head-to-Head Spectrogram Comparison Across All 5 Sonification Tools & Stellar Regimes",
    fontsize=13, fontweight="bold", y=0.98,
)
fig.savefig(FIG2_PATH, dpi=180, bbox_inches="tight")
plt.close(fig)
print(f"Regenerated {FIG2_PATH.name} successfully.")
