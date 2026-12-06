#!/usr/bin/env python3
"""PyPI metadata probe and headless macOS ARM64 audio/WAV smoke tests.

Usage:
  python probe_sonify_pkgs.py --pypi             # Query PyPI JSON for wheel/dep compatibility
  python probe_sonify_pkgs.py --smoke-test       # Run 2s headless WAV/MIDI smoke tests in .venv
  python probe_sonify_pkgs.py --inspect-sonouno  # Inspect sonoUno 3.1.0 sdist deps without installing
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import tarfile
import time
import traceback
import wave
from pathlib import Path
from typing import Any

import requests

PACKAGES = [
    "astronify",
    "pyo",
    "strauss",
    "sonouno",
    "soundfile",
    "pedalboard",
    "pretty_midi",
    "mido",
    "MIDIUtil",
    "tones",
    "librosa",
    "pydub",
    "soxr",
    "numba",
    "llvmlite",
    "audioread",
    "cffi",
    "python-rtmidi",
    "scikit-learn",
    "numpy",
    "scipy",
    "astropy",
    "lightkurve",
    "astroquery",
    "pyvo",
    "matplotlib",
    "pandas",
    "Pillow",
]

HEAVY_FLAGS = ("torch", "tensorflow", "jax", "opencv", "qt", "pyside", "pyqt", "wxpython", "vtk")
PYPI_OUT = Path("/tmp/pypi_probe_results.json")
SMOKE_OUT = Path("/tmp/smoke_test_results.json")
SMOKE_DIR = Path("/tmp/sonify_smoke")
VENV_DIR = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification/.venv")


def inspect_pkg(session: requests.Session, name: str) -> dict[str, Any]:
    url = f"https://pypi.org/pypi/{name}/json"
    r = session.get(url, timeout=30)
    if r.status_code != 200:
        return {"name": name, "error": f"HTTP {r.status_code}"}
    data = r.json()
    info = data["info"]
    version = info["version"]
    urls = data.get("urls", [])

    def has_wheel(py_tag: str) -> list[dict[str, Any]]:
        matches = []
        for u in urls:
            fn = u["filename"]
            if not fn.endswith(".whl"):
                continue
            if "py3-none-any" in fn or "py2.py3-none-any" in fn:
                matches.append({"file": fn, "size_mb": round(u["size"] / 1e6, 2), "kind": "pure"})
            elif ("arm64" in fn or "universal2" in fn) and ("macosx" in fn):
                if py_tag in fn or "abi3" in fn:
                    matches.append({"file": fn, "size_mb": round(u["size"] / 1e6, 2), "kind": "mac_arm64"})
        return matches

    cp311 = has_wheel("cp311")
    cp312 = has_wheel("cp312")
    sdist = [u["filename"] for u in urls if u["packagetype"] == "sdist"]
    req_dist = info.get("requires_dist") or []
    base_deps = [d for d in req_dist if "; extra ==" not in d and "extra ==" not in d]
    flagged = [d for d in base_deps if any(h in d.lower() for h in HEAVY_FLAGS)]

    return {
        "name": name,
        "version": version,
        "requires_python": info.get("requires_python"),
        "summary": info.get("summary"),
        "cp311_wheels": cp311,
        "cp312_wheels": cp312,
        "has_sdist": bool(sdist),
        "base_deps": base_deps,
        "flagged_heavy_deps": flagged,
    }


def run_pypi_probe() -> None:
    session = requests.Session()
    results = []
    print(f"{'Package':<16} {'Version':<12} {'PyReq':<14} {'cp311':<10} {'cp312':<10} {'MB(312)':<8} {'Flags'}")
    print("-" * 92)
    for pkg in PACKAGES:
        info = inspect_pkg(session, pkg)
        results.append(info)
        if "error" in info:
            print(f"{pkg:<16} ERROR: {info['error']}")
            continue
        w311 = info["cp311_wheels"][0]["kind"] if info["cp311_wheels"] else "NONE"
        w312 = info["cp312_wheels"][0]["kind"] if info["cp312_wheels"] else "NONE"
        mb = info["cp312_wheels"][0]["size_mb"] if info["cp312_wheels"] else (
            info["cp311_wheels"][0]["size_mb"] if info["cp311_wheels"] else 0.0
        )
        flags = ", ".join(info["flagged_heavy_deps"]) if info["flagged_heavy_deps"] else "-"
        req_py = (info["requires_python"] or "")[:13]
        print(f"{pkg:<16} {info['version']:<12} {req_py:<14} {w311:<10} {w312:<10} {mb:<8.2f} {flags}")

    PYPI_OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full metadata to {PYPI_OUT}")


def inspect_sonouno_sdist() -> None:
    r = requests.get("https://pypi.org/pypi/sonouno/json", timeout=30)
    r.raise_for_status()
    data = r.json()
    sdist_url = None
    for u in data["urls"]:
        if u["packagetype"] == "sdist":
            sdist_url = u["url"]
            break
    if not sdist_url:
        print("No sdist found for sonouno")
        return
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    tgz = SMOKE_DIR / "sonouno_sdist.tar.gz"
    resp = requests.get(sdist_url, timeout=60)
    resp.raise_for_status()
    tgz.write_bytes(resp.content)
    print(f"Downloaded {sdist_url} ({len(resp.content) / 1e3:.1f} KB)")
    with tarfile.open(tgz, "r:gz") as tf:
        names = tf.getnames()
        print(f"Archive members ({len(names)} total): {names[:25]}")
        for target in names:
            if target.endswith(("setup.py", "setup.cfg", "pyproject.toml", "requirements.txt", "PKG-INFO")):
                f = tf.extractfile(target)
                if f:
                    text = f.read().decode("utf-8", errors="replace")
                    print(f"\n--- {target} ---")
                    print(text[:2000])


def wav_metrics(path: Path) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    data, sr = sf.read(str(path), always_2d=True)
    rms = float(np.sqrt(np.mean(data**2)))
    peak = float(np.max(np.abs(data)))
    dur = float(data.shape[0] / sr)
    return {
        "file": str(path),
        "bytes": path.stat().st_size,
        "samplerate": int(sr),
        "channels": int(data.shape[1]),
        "duration_s": round(dur, 4),
        "rms": round(rms, 6),
        "peak": round(peak, 6),
        "non_silent": rms > 1e-5,
    }


def dir_size_mb(root: Path) -> float:
    total = 0
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            fp = os.path.join(dirpath, fn)
            if not os.path.islink(fp):
                try:
                    total += os.path.getsize(fp)
                except OSError:
                    pass
    return round(total / (1024 * 1024), 2)


def run_smoke_tests() -> None:
    import numpy as np
    import scipy
    from scipy.io import wavfile

    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "venv_size_mb": dir_size_mb(VENV_DIR) if VENV_DIR.exists() else None,
        "tests": {},
    }
    print(f".venv total size: {report['venv_size_mb']} MB")

    sr = 44100
    dur = 2.0
    t_audio = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
    # Synthetic 3-mode SPB/delta-Scuti-like light curve (100 points)
    t_lc = np.linspace(0.0, 20.0, 120)
    flux_lc = (
        1.0
        + 0.0020 * np.sin(2 * np.pi * 0.82 * t_lc)
        + 0.0012 * np.sin(2 * np.pi * 1.15 * t_lc + 0.7)
        + 0.0007 * np.sin(2 * np.pi * 1.64 * t_lc + 1.9)
    )
    # Synthetic 3-mode audio chord (scaled by 261.63 / 0.82 -> ~262, 367, 523 Hz)
    scale = 261.63 / 0.82
    audio_chord = (
        0.45 * np.sin(2 * np.pi * (0.82 * scale) * t_audio)
        + 0.27 * np.sin(2 * np.pi * (1.15 * scale) * t_audio)
        + 0.16 * np.sin(2 * np.pi * (1.64 * scale) * t_audio)
    ).astype(np.float32)

    def record(name: str, fn):
        t0 = time.perf_counter()
        try:
            res = fn()
            dt = round(time.perf_counter() - t0, 3)
            report["tests"][name] = {"status": "PASS", "elapsed_s": dt, **res}
            print(f"[PASS] {name:<18} ({dt:.3f}s) -> {res.get('summary', '')}")
        except Exception as exc:
            dt = round(time.perf_counter() - t0, 3)
            report["tests"][name] = {
                "status": "FAIL",
                "elapsed_s": dt,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            print(f"[FAIL] {name:<18} ({dt:.3f}s) -> {type(exc).__name__}: {exc}")

    # 1. soundfile + scipy.io.wavfile
    def test_soundfile():
        import soundfile as sf

        p = SMOKE_DIR / "test_soundfile.wav"
        sf.write(str(p), audio_chord, sr, subtype="PCM_24")
        m = wav_metrics(p)
        return {"version": sf.__version__, "metrics": m, "summary": f"24-bit WAV rms={m['rms']} dur={m['duration_s']}s"}

    record("soundfile", test_soundfile)

    def test_scipy_wav():
        p = SMOKE_DIR / "test_scipy.wav"
        pcm16 = np.int16(np.clip(audio_chord, -1.0, 1.0) * 32767)
        wavfile.write(str(p), sr, pcm16)
        m = wav_metrics(p)
        return {"version": scipy.__version__, "metrics": m, "summary": f"16-bit WAV rms={m['rms']} dur={m['duration_s']}s"}

    record("scipy_wavfile", test_scipy_wav)

    # 2. pedalboard
    def test_pedalboard():
        import pedalboard
        from pedalboard import HighpassFilter, Limiter, Pedalboard, Reverb
        from pedalboard.io import AudioFile

        board = Pedalboard([
            HighpassFilter(cutoff_frequency_hz=40.0),
            Reverb(room_size=0.35, damping=0.5, wet_level=0.22, dry_level=0.85),
            Limiter(threshold_db=-1.0),
        ])
        stereo = np.vstack([audio_chord, audio_chord])  # shape (2, N)
        processed = board(stereo, sr)
        p = SMOKE_DIR / "test_pedalboard.wav"
        with AudioFile(str(p), "w", sr, processed.shape[0]) as f:
            f.write(processed)
        m = wav_metrics(p)
        return {
            "version": pedalboard.__version__,
            "metrics": m,
            "summary": f"stereo DSP+WAV rms={m['rms']} peak={m['peak']} ch={m['channels']}",
        }

    record("pedalboard", test_pedalboard)

    # 3. pyo offline Server
    def test_pyo_offline():
        import pyo

        p = SMOKE_DIR / "test_pyo_offline.wav"
        s = pyo.Server(sr=sr, nchnls=1, audio="offline", ichnls=0).boot()
        s.recordOptions(dur=dur, filename=str(p), fileformat=0, sampletype=0)
        osc = pyo.Sine(freq=[261.63, 366.92, 523.25], mul=[0.35, 0.22, 0.14]).mix(1).out()
        s.start()
        s.shutdown()
        m = wav_metrics(p)
        return {"version": pyo.getVersion(), "metrics": m, "summary": f"offline WAV rms={m['rms']} dur={m['duration_s']}s"}

    record("pyo_offline", test_pyo_offline)

    # 4. astronify (inspecting how SoniSeries uses pyo and testing headless write)
    def test_astronify():
        import astronify
        from astronify.series import SoniSeries
        from astropy.table import Table

        # Inspect SoniSeries.write source to document headless behaviour
        write_src = inspect.getsource(SoniSeries.write)
        init_src = inspect.getsource(SoniSeries.__init__)
        tbl = Table({"time": t_lc, "flux": flux_lc})
        soni = SoniSeries(tbl)
        soni.note_spacing = 0.015
        soni.note_duration = 0.08
        soni.pitch_mapper.pitch_map_args["pitch_range"] = [220, 880]
        soni.sonify()
        p = SMOKE_DIR / "test_astronify.wav"
        soni.write(str(p))
        m = wav_metrics(p)
        return {
            "version": getattr(astronify, "__version__", "0.11"),
            "metrics": m,
            "write_uses_offline": "offline" in write_src,
            "init_snippet": init_src[:500],
            "write_snippet": write_src[:800],
            "summary": f"SoniSeries.write rms={m['rms']} dur={m['duration_s']}s offline_in_write={'offline' in write_src}",
        }

    record("astronify", test_astronify)

    # 5. strauss (Synthesizer + Spectralizer)
    def test_strauss_synth():
        import importlib.metadata
        from strauss.generator import Synthesizer
        from strauss.score import Score
        from strauss.sonification import Sonification
        from strauss.sources import Objects

        gen = Synthesizer()
        gen.load_preset("pitch_mapper")
        gen.modify_preset({"note_length": dur})
        score = Score([["A3"]], dur)
        data = {"pitch": 0, "pitch_shift": flux_lc, "time_evo": t_lc}
        lims = {"pitch": (0, 1), "pitch_shift": ("0%", "100%"), "time_evo": ("0%", "100%")}
        sources = Objects(["pitch", "pitch_shift", "time_evo"])
        sources.fromdict(data)
        sources.apply_mapping_functions(map_lims=lims)
        soni = Sonification(score, sources, gen, "stereo")
        soni.render()
        p = SMOKE_DIR / "test_strauss_synth.wav"
        soni.save_stereo(str(p), master_volume=0.8)
        m = wav_metrics(p)
        ver = importlib.metadata.version("strauss")
        return {"version": ver, "metrics": m, "summary": f"Synthesizer WAV rms={m['rms']} dur={m['duration_s']}s"}

    record("strauss_synth", test_strauss_synth)

    def test_strauss_spectralizer():
        import importlib.metadata
        from strauss.generator import Spectralizer
        from strauss.score import Score
        from strauss.sonification import Sonification
        from strauss.sources import Objects

        # Uniform grid from nu_min=0.25 to nu_max=5.0 c/d so ratio-matched
        # [min_freq, max_freq] = [88, 1760] Hz preserves exact mode ratios!
        freqs = np.linspace(0.25, 5.0, 512)
        spectrum = (
            1.0 * np.exp(-0.5 * ((freqs - 0.82) / 0.03) ** 2)
            + 0.65 * np.exp(-0.5 * ((freqs - 1.15) / 0.03) ** 2)
            + 0.40 * np.exp(-0.5 * ((freqs - 1.64) / 0.03) ** 2)
            + 0.01
        )
        gen = Spectralizer()
        gen.modify_preset({
            "min_freq": 88.0,
            "max_freq": 1760.0,
            "note_length": dur,
            "interpolation_type": "preserve_power",
            "equal_loudness_normalisation": True,
            "fit_spec_multiples": True,
        })
        score = Score([["A3"]], dur)
        sources = Objects(["pitch", "spectrum"])
        sources.fromdict({"pitch": [0], "spectrum": [spectrum]})
        sources.apply_mapping_functions()
        soni = Sonification(score, sources, gen, "stereo")
        soni.render()
        p = SMOKE_DIR / "test_strauss_spectralizer.wav"
        soni.save_stereo(str(p), master_volume=0.8)
        m = wav_metrics(p)
        ver = importlib.metadata.version("strauss")
        return {"version": ver, "metrics": m, "summary": f"Spectralizer IFFT WAV rms={m['rms']} dur={m['duration_s']}s"}

    record("strauss_spec", test_strauss_spectralizer)

    # 6. pretty_midi
    def test_pretty_midi():
        import pretty_midi
        import soundfile as sf

        pm = pretty_midi.PrettyMIDI()
        inst = pretty_midi.Instrument(program=0)
        for pitch, vel in [(60, 100), (66, 80), (72, 70)]:
            inst.notes.append(pretty_midi.Note(velocity=vel, pitch=pitch, start=0.0, end=dur))
        pm.instruments.append(inst)
        mid_path = SMOKE_DIR / "test_pretty_midi.mid"
        pm.write(str(mid_path))
        wav_data = pm.synthesize(fs=sr)
        wav_path = SMOKE_DIR / "test_pretty_midi.wav"
        sf.write(str(wav_path), wav_data / (np.max(np.abs(wav_data)) + 1e-9) * 0.8, sr)
        m = wav_metrics(wav_path)
        return {
            "version": pretty_midi.__version__,
            "midi_bytes": mid_path.stat().st_size,
            "metrics": m,
            "summary": f"MIDI({mid_path.stat().st_size}B)+synth WAV rms={m['rms']}",
        }

    record("pretty_midi", test_pretty_midi)

    # 7. mido + MIDIUtil
    def test_mido():
        import importlib.metadata
        import mido

        mid = mido.MidiFile()
        track = mido.MidiTrack()
        mid.tracks.append(track)
        track.append(mido.Message("note_on", note=60, velocity=90, time=0))
        track.append(mido.Message("note_off", note=60, velocity=0, time=960))
        p = SMOKE_DIR / "test_mido.mid"
        mid.save(str(p))
        loaded = mido.MidiFile(str(p))
        return {"version": importlib.metadata.version("mido"), "midi_bytes": p.stat().st_size, "n_tracks": len(loaded.tracks), "summary": f"MIDI write/read {p.stat().st_size}B"}

    record("mido", test_mido)

    def test_midiutil():
        import midiutil
        from midiutil import MIDIFile

        mf = MIDIFile(1)
        mf.addTempo(0, 0, 120)
        mf.addNote(0, 0, 60, 0, 2, 100)
        p = SMOKE_DIR / "test_midiutil.mid"
        with open(p, "wb") as f:
            mf.writeFile(f)
        return {"version": getattr(midiutil, "__version__", "1.2.1"), "midi_bytes": p.stat().st_size, "summary": f"MIDI write {p.stat().st_size}B"}

    record("MIDIUtil", test_midiutil)

    # 8. tones
    def test_tones():
        import tones
        from tones import SINE_WAVE
        from tones.mixer import Mixer

        mixer = Mixer(sr, 0.5)
        mixer.create_track(0, SINE_WAVE, attack=0.05, decay=0.1)
        mixer.add_tone(0, frequency=261.63, duration=dur)
        p = SMOKE_DIR / "test_tones.wav"
        mixer.write_wav(str(p))
        m = wav_metrics(p)
        return {"version": getattr(tones, "__version__", "1.2.0"), "metrics": m, "summary": f"Mixer WAV rms={m['rms']} dur={m['duration_s']}s"}

    record("tones", test_tones)

    # 9. lightkurve + astropy LombScargle + matplotlib + PIL
    def test_astro_stack():
        import astropy
        import astroquery
        import lightkurve as lk
        import matplotlib
        import pandas
        import PIL
        import pyvo
        from astropy.timeseries import LombScargle

        matplotlib.use("Agg")
        lc = lk.LightCurve(time=t_lc, flux=flux_lc)
        freq, power = LombScargle(t_lc, flux_lc).autopower(minimum_frequency=0.1, maximum_frequency=5.0)
        peak_f = float(freq[np.argmax(power)])
        return {
            "versions": {
                "lightkurve": lk.__version__,
                "astropy": astropy.__version__,
                "astroquery": astroquery.__version__,
                "pyvo": pyvo.__version__,
                "matplotlib": matplotlib.__version__,
                "pandas": pandas.__version__,
                "Pillow": PIL.__version__,
            },
            "peak_freq_cpd": round(peak_f, 4),
            "summary": f"lightkurve {lk.__version__}, LS peak={peak_f:.3f} c/d (true 0.820)",
        }

    record("astro_stack", test_astro_stack)

    SMOKE_OUT.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved smoke test report to {SMOKE_OUT}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pypi", action="store_true", help="Run PyPI wheel & dependency probe")
    parser.add_argument("--smoke-test", action="store_true", help="Run headless WAV/MIDI smoke tests")
    parser.add_argument("--inspect-sonouno", action="store_true", help="Inspect sonoUno sdist metadata")
    args = parser.parse_args()
    if not (args.pypi or args.smoke_test or args.inspect_sonouno):
        args.pypi = True
    if args.pypi:
        run_pypi_probe()
    if args.inspect_sonouno:
        inspect_sonouno_sdist()
    if args.smoke_test:
        run_smoke_tests()


if __name__ == "__main__":
    main()
