#!/usr/bin/env python3
"""
Update the `Seven Sisters Progression` (audio, 5-bar Grand Staff score, local kiosk,
side-pane prototype, Dropbox standalone `.html`, and GitHub Pages `docs/` bundle) so that:
  1. Button & UI label is relabelled `Seven Sisters Progression` (stripping `4/4` from UI button).
  2. Progression steps from faintest to brightest (`1. Pleione -> 2. Taygeta -> 3. Merope ->
     4. Maia -> 5. Electra -> 6. Atlas -> 7. Alcyone`) and **ends on a final sustained Tutti
     semibreve chord of ALL SEVEN SISTERS together** (Bar 5, with fermata), lighting up all
     seven Sisters simultaneously on the David Malin `UKS 18` sky map!
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from astropy.timeseries import LombScargle
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from pedalboard import HighpassFilter, Limiter, LowpassFilter, Pedalboard, Reverb
from pedalboard.io import AudioFile

PROJECT_DIR = Path("/Users/benpope/.gemini/antigravity/scratch/pleiades-sonification")
ARTIFACT_DIR = Path("/Users/benpope/.gemini/antigravity/brain/428c3ea8-a1dd-4181-909a-64e1146cbb0f")
sys.path.insert(0, str(PROJECT_DIR / "scripts"))

from build_universal_2pow25_sonification_and_score import (
    ALPHA_UNIV_HZ_PER_CPD,
    C3_HZ,
    C6_HZ,
    CAL_79_NPZ,
    FIG_DIR,
    SHARED_F_MAX_CPD,
    SHARED_F_MIN_CPD,
    SISTERS_FAINT_TO_BRIGHT,
    SONIFY_INDEX_JSON,
    TOUCH_JSON,
    UNIFORM_LC_DAYS,
    cosmic_pitch_info,
    draw_hollow_notehead,
    format_bjd_date,
)

AUDIO_DIR = PROJECT_DIR / "audio"
SR_STUDIO = 48000
BEAT_SEC = 1.0  # 60 BPM: 1 beat = 1.0 s -> Bars 1-3 (12s), Bar 4 Alcyone (4s), Bar 5 All 7 Sisters (5.5s + tail)


def synthesize_seven_sisters_progression_with_tutti(indiv_chords: list[dict]) -> tuple[Path, Path, dict]:
    """
    Render studio 48 kHz stereo progression:
      - Bars 1–3 (`t = 0..12 s`): 6 two-beat minim chords (`Pleione -> Taygeta -> Merope -> Maia -> Electra -> Atlas`)
      - Bar 4    (`t = 12..16 s`): `7. Alcyone` four-beat semibreve chord
      - Bar 5    (`t = 16..22.2 s`): `8. All Seven Sisters` final sustained Tutti semibreve chord (+ fermata),
                 combining all 7 Sisters simultaneously at each star's true East–West stereo sky pan!
    """
    total_dur_s = 22.4
    n_tot = int(round(total_dur_s * SR_STUDIO))
    left_bus = np.zeros(n_tot, dtype=np.float64)
    right_bus = np.zeros(n_tot, dtype=np.float64)
    t_arr = np.arange(n_tot, dtype=np.float64) / SR_STUDIO

    # 1. Render individual chords 1..7 (Bars 1..4, t = 0..16 s)
    beat_cursor = 0.0
    for ch in indiv_chords:
        t_on = beat_cursor * BEAT_SEC
        beats = float(ch["beats"])
        hold_s = beats * BEAT_SEC
        rel_s = 0.35 if ch["note_value"] == "semibreve" else 0.22
        i0 = int(round(t_on * SR_STUDIO))
        i1 = min(n_tot, int(round((t_on + hold_s + rel_s) * SR_STUDIO)))
        seg_t = t_arr[i0:i1] - t_on

        # Smooth cosine attack (65 ms) + gentle sustain + cosine release
        att_s = 0.065
        env = np.ones_like(seg_t)
        m_att = seg_t < att_s
        env[m_att] = 0.5 * (1.0 - np.cos(np.pi * seg_t[m_att] / att_s))
        m_rel = seg_t > hold_s
        env[m_rel] = 0.5 * (1.0 + np.cos(np.pi * np.clip((seg_t[m_rel] - hold_s) / rel_s, 0.0, 1.0)))
        env *= np.exp(-0.10 * seg_t / max(hold_s, 1.0))

        notes = ch["notes"]
        max_a = max(float(n["amp_ppm"]) for n in notes)
        sig = np.zeros_like(seg_t)
        for n in notes:
            fh = float(n["freq_hz"])
            phi = float(n.get("phase_rad", 0.0))
            w = (float(n["amp_ppm"]) / max_a) ** 0.55
            if fh > 1200.0:
                w *= 0.62  # Keep G6 shimmer silky
            sig += w * np.cos(2.0 * np.pi * fh * seg_t + phi)
            if fh < 50.0:
                # Subtle warm octave overtone for contrabass Maia D1 (37.8 Hz) on laptop speakers
                sig += 0.28 * w * np.cos(2.0 * np.pi * (2.0 * fh) * seg_t + phi)

        rms = np.sqrt(np.mean(sig ** 2)) + 1e-9
        level = 0.23 if ch["note_value"] == "semibreve" else 0.205
        sig = (sig / rms) * level * env

        pan = float(np.clip(ch.get("pan", 0.0), -0.75, 0.75))
        theta_pan = 0.25 * np.pi * (pan + 1.0)
        left_bus[i0:i1] += sig * np.cos(theta_pan)
        right_bus[i0:i1] += sig * np.sin(theta_pan)
        beat_cursor += beats

    # 2. Render Bar 5 (`t = 16.0 s`): Grand Final Tutti Semibreve Chord of ALL SEVEN SISTERS!
    t_tutti_on = beat_cursor * BEAT_SEC  # 16.0 s
    tutti_hold_s = 4.6                   # 4-beat semibreve + fermata sustain
    tutti_rel_s = 1.6                    # Lush natural fade into hall tail
    j0 = int(round(t_tutti_on * SR_STUDIO))
    j1 = min(n_tot, int(round((t_tutti_on + tutti_hold_s + tutti_rel_s) * SR_STUDIO)))
    seg_tutti = t_arr[j0:j1] - t_tutti_on

    att_tutti = 0.24  # Glorious 240 ms orchestral bloom
    env_t = np.ones_like(seg_tutti)
    m_at = seg_tutti < att_tutti
    env_t[m_at] = 0.5 * (1.0 - np.cos(np.pi * seg_tutti[m_at] / att_tutti))
    m_rl = seg_tutti > tutti_hold_s
    env_t[m_rl] = 0.5 * (1.0 + np.cos(np.pi * np.clip((seg_tutti[m_rl] - tutti_hold_s) / tutti_rel_s, 0.0, 1.0)))
    env_t *= np.exp(-0.06 * seg_tutti / tutti_hold_s)

    tutti_L = np.zeros_like(seg_tutti)
    tutti_R = np.zeros_like(seg_tutti)
    tutti_notes_dedup = {}

    for ch in indiv_chords:
        notes = ch["notes"]
        max_a = max(float(n["amp_ppm"]) for n in notes)
        s_voice = np.zeros_like(seg_tutti)
        for n in notes:
            fh = float(n["freq_hz"])
            phi = float(n.get("phase_rad", 0.0))
            w = (float(n["amp_ppm"]) / max_a) ** 0.55
            if fh > 1200.0:
                w *= 0.48
            s_voice += w * np.cos(2.0 * np.pi * fh * seg_tutti + phi)
            if fh < 50.0:
                s_voice += 0.28 * w * np.cos(2.0 * np.pi * (2.0 * fh) * seg_tutti + phi)

            # Collect representative notes per MIDI pitch for score engraving & WebAudio fallback
            midi_k = int(n["midi"])
            if midi_k not in tutti_notes_dedup or float(n["amp_ppm"]) > float(tutti_notes_dedup[midi_k]["amp_ppm"]):
                n_copy = dict(n)
                n_copy["sister"] = ch["name"]
                n_copy["pan"] = ch["pan"]
                tutti_notes_dedup[midi_k] = n_copy

        s_voice /= (np.sqrt(np.mean(s_voice ** 2)) + 1e-9)
        pan = float(np.clip(ch.get("pan", 0.0), -0.75, 0.75))
        theta_pan = 0.25 * np.pi * (pan + 1.0)
        tutti_L += s_voice * np.cos(theta_pan)
        tutti_R += s_voice * np.sin(theta_pan)

    rms_tutti = np.sqrt(0.5 * np.mean(tutti_L ** 2 + tutti_R ** 2)) + 1e-9
    gain_tutti = (0.265 / rms_tutti) * env_t
    left_bus[j0:j1] += tutti_L * gain_tutti
    right_bus[j0:j1] += tutti_R * gain_tutti

    stereo = np.vstack([left_bus, right_bus]).astype(np.float32)
    board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=26.0),
        LowpassFilter(cutoff_frequency_hz=16500.0),
        Reverb(room_size=0.62, damping=0.46, wet_level=0.22, dry_level=0.84, width=0.92),
        Limiter(threshold_db=-1.0, release_ms=80.0),
    ])
    mastered = board(stereo, SR_STUDIO)
    pk = float(np.max(np.abs(mastered)))
    if pk > 0:
        mastered = mastered * (0.89 / pk)

    wav_main = AUDIO_DIR / "seven_sisters_progression.wav"
    m4a_main = AUDIO_DIR / "seven_sisters_progression.m4a"
    with AudioFile(str(wav_main), "w", SR_STUDIO, num_channels=2) as af:
        af.write(mastered)

    subprocess.run(
        ["afconvert", "-f", "m4af", "-d", "aac", "-b", "256000", str(wav_main), str(m4a_main)],
        check=True,
    )
    # Keep legacy filename synced as well so all existing references get the updated Tutti ending
    shutil.copy2(wav_main, AUDIO_DIR / "seven_sisters_4_4_chord_progression.wav")
    shutil.copy2(m4a_main, AUDIO_DIR / "seven_sisters_4_4_chord_progression.m4a")

    tutti_notes_sorted = [tutti_notes_dedup[k] for k in sorted(tutti_notes_dedup.keys())]
    tutti_chord_entry = {
        "order": 8,
        "name": "All Seven Sisters",
        "is_tutti": True,
        "epic_id": None,
        "v_mag": 1.60,
        "sp_type": "B6–B8",
        "bar": 5,
        "beat_start": 1,
        "beats": 6,
        "note_value": "semibreve",
        "pan": 0.0,
        "notes": tutti_notes_sorted,
    }
    return wav_main, m4a_main, tutti_chord_entry


def engrave_5bar_grand_staff_and_spectra(chord_specs_8: list[dict], cal_npz: np.lib.npyio.NpzFile) -> Path:
    """Engrave 5-bar Grand Staff (`1. Pleione .. 7. Alcyone -> 8. All Seven Sisters` Tutti semibreve + fermata)."""
    fig = plt.figure(figsize=(17.6, 14.5), facecolor="#f8fafc")
    gs = fig.add_gridspec(3, 4, height_ratios=[1.26, 1.0, 1.0], hspace=0.40, wspace=0.26, left=0.048, right=0.982, top=0.925, bottom=0.055)

    ax_sc = fig.add_subplot(gs[0, :])
    ax_sc.set_facecolor("#fffdf9")
    for sp in ax_sc.spines.values():
        sp.set_color("#cbd5e1"); sp.set_linewidth(1.1)

    TREB_OFFSET = 3.5
    BASS_OFFSET = -2.5
    y_treb = lambda s: TREB_OFFSET + 0.5 * s
    y_bass = lambda s: BASS_OFFSET + 0.5 * s

    x_left, x_right = 0.55, 19.65
    treb_lines_y = [y_treb(s) for s in (2, 4, 6, 8, 10)]
    bass_lines_y = [y_bass(s) for s in (-10, -8, -6, -4, -2)]
    for yl in treb_lines_y + bass_lines_y:
        ax_sc.plot([x_left, x_right], [yl, yl], color="#334155", lw=1.05, zorder=3)

    y_bot_sys, y_top_sys = bass_lines_y[0], treb_lines_y[-1]
    ax_sc.plot([x_left, x_left], [y_bot_sys, y_top_sys], color="#0f172a", lw=1.8, zorder=5)
    y_mid_sys = 0.5 * (y_bot_sys + y_top_sys)
    brace_t = np.linspace(y_bot_sys, y_top_sys, 200)
    brace_x = x_left - 0.16 - 0.14 * np.exp(-((brace_t - y_mid_sys) / 1.1) ** 2) + 0.06 * np.cos(np.pi * (brace_t - y_bot_sys) / (y_top_sys - y_bot_sys)) ** 2
    ax_sc.plot(brace_x, brace_t, color="#0f172a", lw=2.2, zorder=5)

    ax_sc.text(x_left + 0.36, treb_lines_y[1] - 0.35, "\U0001D11E", fontfamily="Apple Symbols", fontsize=43, color="#0f172a", ha="center", va="center", zorder=8)
    ax_sc.text(x_left + 0.36, bass_lines_y[3] - 0.15, "\U0001D122", fontfamily="Apple Symbols", fontsize=34, color="#0f172a", ha="center", va="center", zorder=8)

    for y_ts_c in (treb_lines_y[2], bass_lines_y[2]):
        ax_sc.text(x_left + 0.98, y_ts_c + 1.0, "4", fontsize=17, fontweight="bold", fontfamily="DejaVu Serif", color="#0f172a", ha="center", va="center", zorder=8)
        ax_sc.text(x_left + 0.98, y_ts_c - 1.0, "4", fontsize=17, fontweight="bold", fontfamily="DejaVu Serif", color="#0f172a", ha="center", va="center", zorder=8)

    ax_sc.text(
        x_left + 0.15, y_top_sys + 6.95,
        "Andante sostenuto (♩ = 60 BPM)  ·  Universal Cosmic Scale "
        + r"$f_{\mathrm{audio}} = 2^{25}\,f$ (+25 exact octaves above physical Hz)",
        fontsize=10.5, fontweight="bold", fontfamily="DejaVu Sans", color="#0f172a",
    )

    bar_x = [1.95, 5.90, 9.85, 13.80, 16.65, x_right]
    for bx in bar_x[1:-1]:
        ax_sc.plot([bx, bx], [y_bot_sys, y_top_sys], color="#1e293b", lw=1.25, zorder=5)
    ax_sc.plot([x_right - 0.15, x_right - 0.15], [y_bot_sys, y_top_sys], color="#0f172a", lw=1.2, zorder=6)
    ax_sc.plot([x_right, x_right], [y_bot_sys, y_top_sys], color="#0f172a", lw=3.4, zorder=6)
    for b_idx in range(5):
        ax_sc.text(bar_x[b_idx] + 0.08, y_top_sys + 0.55, f"Bar {b_idx + 1}", fontsize=8.2, color="#64748b", style="italic")

    chord_x_positions = [
        bar_x[0] + 0.98, bar_x[0] + 2.92,
        bar_x[1] + 0.98, bar_x[1] + 2.92,
        bar_x[2] + 0.98, bar_x[2] + 2.92,
        bar_x[3] + 1.42,
        bar_x[4] + 1.50,
    ]

    for ch, cx in zip(chord_specs_8, chord_x_positions):
        is_semi = ch["note_value"] == "semibreve"
        is_tutti = bool(ch.get("is_tutti", False))
        sname = ch["name"]
        use_8vb_bass = (sname == "Maia") or is_tutti

        # For the dense Bar 5 Tutti chord, engrave representative distinct diatonic steps cleanly
        treb_notes, bass_notes = [], []
        seen_staff_steps = set()
        for n_it in ch["notes"]:
            st = int(n_it["step_c4"])
            if is_tutti and st > 12:
                continue  # Keep G6 harmonic implied so Bar 5 staff stays compact
            st_mapped = (st + 7) if (st < -11 and use_8vb_bass) else st
            key_st = ("T" if st >= 0 else "B", st_mapped)
            if is_tutti and key_st in seen_staff_steps:
                continue
            seen_staff_steps.add(key_st)
            if st >= 0:
                treb_notes.append((st, bool(n_it["is_sharp"]), n_it["note_symbol"]))
            else:
                bass_notes.append((st_mapped, bool(n_it["is_sharp"]), n_it["note_symbol"]))

        note_col = "#991b1b" if is_tutti else "#0f172a"
        for staff_notes, y_fn, line_steps in [
            (treb_notes, y_treb, (2, 4, 6, 8, 10)),
            (bass_notes, y_bass, (-10, -8, -6, -4, -2)),
        ]:
            if not staff_notes:
                continue
            staff_notes.sort(key=lambda z: z[0])
            stem_up = (np.mean([z[0] for z in staff_notes]) < line_steps[2])
            x_offsets = [0.0] * len(staff_notes)
            for idx_n in range(1, len(staff_notes)):
                if staff_notes[idx_n][0] - staff_notes[idx_n - 1][0] == 1 and x_offsets[idx_n - 1] == 0.0:
                    x_offsets[idx_n] = 0.27 if (stem_up or is_semi) else -0.27

            ys_drawn = []
            for (st_d, is_sh, _), x_off in zip(staff_notes, x_offsets):
                yn = y_fn(st_d)
                xn = cx + x_off
                ys_drawn.append(yn)
                draw_hollow_notehead(ax_sc, xn, yn, is_semibreve=is_semi, color=note_col)
                if st_d > line_steps[-1] + 1:
                    for ls in range(line_steps[-1] + 2, st_d + 1, 2):
                        ax_sc.plot([xn - 0.24, xn + 0.24], [y_fn(ls), y_fn(ls)], color="#334155", lw=1.05, zorder=9)
                elif st_d < line_steps[0] - 1:
                    for ls in range(line_steps[0] - 2, st_d - 1, -2):
                        ax_sc.plot([xn - 0.24, xn + 0.24], [y_fn(ls), y_fn(ls)], color="#334155", lw=1.05, zorder=9)
                if is_sh:
                    sh_x = (cx - 0.34) if x_off >= 0 else (xn - 0.30)
                    ax_sc.text(sh_x, yn - 0.03, "♯", fontfamily="DejaVu Sans", fontsize=11.8, fontweight="bold", color="#b91c1c", ha="center", va="center", zorder=14)

            if not is_semi:
                x_stem = (cx + 0.125) if stem_up else (cx - 0.125)
                y0_s = min(ys_drawn) if stem_up else (min(ys_drawn) - 2.85)
                y1_s = (max(ys_drawn) + 2.85) if stem_up else max(ys_drawn)
                ax_sc.plot([x_stem, x_stem], [y0_s, y1_s], color="#0f172a", lw=1.35, zorder=11)

        if sname == "Maia":
            ax_sc.plot([cx - 0.44, cx + 0.44], [bass_lines_y[0] - 2.25, bass_lines_y[0] - 2.25], color="#475569", ls="--", lw=1.0)
            ax_sc.text(cx, bass_lines_y[0] - 3.35, "8vb (sounds D1, D2)", fontsize=7.4, style="italic", color="#334155", ha="center")

        if is_tutti:
            # Draw classical fermata arc + dot above the Bar 5 Tutti chord
            th_f = np.linspace(0.12 * np.pi, 0.88 * np.pi, 60)
            ax_sc.plot(cx + 0.42 * np.cos(th_f), y_top_sys + 2.35 + 0.65 * np.sin(th_f), color="#991b1b", lw=1.6, zorder=14)
            ax_sc.plot([cx], [y_top_sys + 2.50], "o", color="#991b1b", ms=3.5, zorder=14)
            ax_sc.text(cx, y_top_sys + 5.15, "8. All Seven Sisters (Tutti)", fontsize=8.7, fontweight="bold", color="#991b1b", ha="center")
            ax_sc.text(cx, y_bot_sys - 2.15, "[D1–G6 full 7-star cluster]\nTutti · semibreve (fermata)", fontsize=7.5, fontweight="bold", color="#991b1b", ha="center", va="top")
        else:
            note_list_str = " · ".join(n["note_symbol"] for n in ch["notes"])
            ax_sc.text(cx, y_top_sys + 5.15, f"{ch['order']}. {sname} (V={ch['v_mag']:.2f})", fontsize=8.4, fontweight="bold", color="#0f172a", ha="center")
            ax_sc.text(cx, y_bot_sys - (4.45 if sname == "Maia" else 1.85), f"[{note_list_str}]\n{ch['sp_type']} · {ch['note_value']}", fontsize=7.5, fontweight="bold", color="#1e3a8a", ha="center", va="top")

    ax_sc.set_xlim(0.0, 20.05)
    ax_sc.set_ylim(y_bot_sys - 5.6, y_top_sys + 8.3)
    ax_sc.set_xticks([]); ax_sc.set_yticks([])

    # Bottom 7 panels: shared-axis [0.05, 60] / d Amplitude Spectra of the 7 Sisters + Panel (h) 2^N optimization
    f_c3, f_c6 = C3_HZ / ALPHA_UNIV_HZ_PER_CPD, C6_HZ / ALPHA_UNIV_HZ_PER_CPD
    for idx_p, ch in enumerate(chord_specs_8[:7]):
        r_ax, c_ax = 1 + (idx_p // 4), idx_p % 4
        ax_p = fig.add_subplot(gs[r_ax, c_ax])
        ax_p.set_facecolor("#ffffff")

        ep = ch["epic_id"]
        sname = ch["name"]
        tc = np.asarray(cal_npz[f"t_{ep}"], dtype=np.float64)
        yc = np.asarray(cal_npz[f"ycor_{ep}"], dtype=np.float64)
        f_nyq = min(0.492 / float(np.median(np.diff(tc))), SHARED_F_MAX_CPD)
        fg_loc = np.arange(SHARED_F_MIN_CPD, f_nyq, 1.0 / (10.0 * (tc[-1] - tc[0])))
        ls_p = LombScargle(tc - np.mean(tc), yc).power(fg_loc, normalization="psd", method="fast")
        amp_ppm = 2.0 * np.sqrt(np.maximum(ls_p, 0.0) / len(tc))
        ymax_v = max(float(np.max(amp_ppm)) * 1.18, float(np.max(amp_ppm[fg_loc >= 0.15])) * 1.32, 60.0)

        ax_p.axvspan(f_c3, f_c6, color="#dbeafe", alpha=0.65)
        ax_p.fill_between(fg_loc, 0.0, amp_ppm, color="#3b82f6", alpha=0.22)
        ax_p.semilogx(fg_loc, amp_ppm, color="#1d4ed8", lw=1.05)

        dom_note = max(ch["notes"], key=lambda d: d["amp_ppm"])
        for m_it in ch["notes"]:
            fm = m_it["freq_cpd"]
            is_max = (abs(fm - dom_note["freq_cpd"]) < 1e-4)
            ax_p.axvline(fm, color="#dc2626" if is_max else "#64748b", ls="--" if is_max else ":", lw=1.2 if is_max else 0.85, alpha=0.9)
            am_val = m_it["amp_ppm"]
            if is_max:
                p_inf = cosmic_pitch_info(fm)
                x_tx = fm * 1.55 if fm < 3.5 else fm / 5.5
                ax_p.annotate(
                    f"{p_inf['pitch_class']} ({p_inf['octaves_below_c4']} oct < C4)",
                    xy=(fm, min(am_val, 0.86 * ymax_v)),
                    xytext=(x_tx, 0.83 * ymax_v),
                    fontsize=7.9, fontweight="bold", color="#991b1b",
                    bbox=dict(boxstyle="round,pad=0.20", fc="#fef2f2", ec="#dc2626", lw=0.9),
                    arrowprops=dict(arrowstyle="->", color="#dc2626", lw=0.9),
                )
            else:
                ax_p.text(fm * 1.06, min(am_val * 1.04, 0.72 * ymax_v), m_it["pitch_class"], fontsize=7.3, fontweight="bold", color="#334155")

        ax_p.set_xlim(SHARED_F_MIN_CPD, SHARED_F_MAX_CPD)
        ax_p.set_xticks([0.1, 1.0, 10.0, 50.0])
        ax_p.set_xticklabels(["0.1", "1", "10", "50"])
        ax_p.set_ylim(0.0, ymax_v)
        ax_p.set_xlabel(r"Frequency $f$ [$/\,\mathrm{d}$]", fontsize=8.5)
        ax_p.set_ylabel("Amplitude [ppm]", fontsize=8.5)
        ax_p.set_title(f"({chr(97 + idx_p)}) {ch['order']}. {sname} (V={ch['v_mag']:.2f}) — {ch['note_value'].capitalize()}", fontsize=9.4, fontweight="bold", loc="left")
        ax_p.grid(True, which="both", ls=":", alpha=0.32)

    ax_opt = fig.add_subplot(gs[2, 3])
    ax_opt.set_facecolor("#ffffff")
    ns_grid = np.arange(22, 28)
    fg_opt = np.linspace(0.085, 8.0, 16000)
    psd_by_s = {}
    for sname, ep, *_ in SISTERS_FAINT_TO_BRIGHT:
        tc = cal_npz[f"t_{ep}"]; yc = cal_npz[f"ycor_{ep}"]
        ls_o = LombScargle(tc - np.mean(tc), yc).power(fg_opt, normalization="psd", method="fast")
        psd_by_s[sname] = 4.0 * np.maximum(ls_o, 0.0) / len(tc)
    tot_denom = sum(np.sum(v) for v in psd_by_s.values())
    frac_tot, frac_spb = [], []
    for n_exp in ns_grid:
        al_n = (2 ** int(n_exp)) / 86400.0
        m_in = (fg_opt >= C3_HZ / al_n) & (fg_opt <= C6_HZ / al_n)
        frac_tot.append(100.0 * sum(np.sum(v[m_in]) for v in psd_by_s.values()) / tot_denom)
        frac_spb.append(100.0 * np.mean([np.sum(psd_by_s[sn][m_in]) / np.sum(psd_by_s[sn]) for sn, *_ in SISTERS_FAINT_TO_BRIGHT if sn != "Maia"]))

    ax_opt.plot(ns_grid, frac_tot, "o-", color="#1d4ed8", lw=2.0, ms=7, label="Total 7 Sisters power in [C3, C6]")
    ax_opt.plot(ns_grid, frac_spb, "s--", color="#0d9488", lw=1.7, ms=6, label="Mean 6 SPB Sisters fraction in [C3, C6]")
    ax_opt.axvline(25, color="#dc2626", ls=":", lw=1.4)
    idx_25 = int(np.where(ns_grid == 25)[0][0])
    ax_opt.annotate(
        f"Optimal N = 25 (2²⁵·f)\n{frac_tot[idx_25]:.1f}% power in [C3, C6]",
        xy=(25, frac_tot[idx_25]), xytext=(22.30, 82.0),
        fontsize=8.1, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.24", fc="#fef2f2", ec="#dc2626", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0),
    )
    ax_opt.set_xticks(ns_grid)
    ax_opt.set_xticklabels([f"$2^{{{n}}}$" for n in ns_grid])
    ax_opt.set_ylim(0.0, 100.0)
    ax_opt.set_xlabel(r"Cosmic octave multiplier $2^N$ ($\times\,f$)", fontsize=8.5)
    ax_opt.set_ylabel("Power captured in [C3, C6] [%]", fontsize=8.5)
    ax_opt.set_title("(h) Power-of-Two Scale Optimization", fontsize=9.4, fontweight="bold", loc="left")
    ax_opt.legend(loc="lower left", fontsize=7.4, framealpha=0.92)
    ax_opt.grid(True, ls=":", alpha=0.35)

    fig.suptitle(
        "Seven Sisters Progression (Faintest → Brightest → Full 7-Star Chord) & Amplitude Spectra ($f_{\\mathrm{audio}} = 2^{25}\\,f$)",
        fontsize=12.8, fontweight="bold", color="#0f172a", y=0.972,
    )
    out_score = FIG_DIR / "seven_sisters_4_4_score_and_periodograms.png"
    fig.savefig(out_score, dpi=185)
    plt.close(fig)
    shutil.copy2(out_score, ARTIFACT_DIR / out_score.name)
    return out_score


def build_tutti_pseudo_star(stars: list[dict], cal_npz: np.lib.npyio.NpzFile) -> dict:
    """Build combined 7-Sister pseudo-star record so the popup shows the combined waveform & amplitude spectrum on Bar 5!"""
    sister_names = {"Pleione", "Taygeta", "Merope", "Maia", "Electra", "Atlas", "Alcyone"}
    sisters = [s for s in stars if s["name"] in sister_names]

    # Build combined 10-day equal-weighted relative light curve across the 7 Sisters on a common grid
    t_grid_10 = np.linspace(0.0, UNIFORM_LC_DAYS, 480)
    y_sum = np.zeros_like(t_grid_10)
    for s in sisters:
        ts = np.asarray(s["lc_t"], dtype=float)
        ys = np.asarray(s["lc_y"], dtype=float)
        y_sum += np.interp(t_grid_10, ts, ys) / len(sisters)

    # Build RMS-combined 10x Rayleigh amplitude spectrum across the 7 Sisters, envelope-decimated onto log-f
    fg_u = np.linspace(SHARED_F_MIN_CPD, 24.4, 17500)
    a2_u = np.zeros_like(fg_u)
    for _, ep, *_ in SISTERS_FAINT_TO_BRIGHT:
        tc = np.asarray(cal_npz[f"t_{ep}"], dtype=np.float64)
        yc = np.asarray(cal_npz[f"ycor_{ep}"], dtype=np.float64)
        ls_p = LombScargle(tc - np.mean(tc), yc).power(fg_u, normalization="psd", method="fast")
        amp = 2.0 * np.sqrt(np.maximum(ls_p, 0.0) / len(tc))
        a2_u += (amp ** 2) / 7.0
    a_u = np.sqrt(a2_u)

    log_edges = np.geomspace(SHARED_F_MIN_CPD, 24.4, 421)
    edge_idx = np.searchsorted(fg_u, log_edges)
    f_out, a_out = [], []
    for b_i in range(420):
        i0, i1 = int(edge_idx[b_i]), int(edge_idx[b_i + 1])
        if i1 > i0:
            ipk = i0 + int(np.argmax(a_u[i0:i1]))
            f_out.append(float(fg_u[ipk]))
            a_out.append(float(a_u[ipk]))

    alcyone = next(s for s in sisters if s["name"] == "Alcyone")
    return {
        "tic_id": -7,
        "name": "All Seven Sisters",
        "full_name": "All Seven Sisters",
        "sp_type": "B6–B8",
        "var_class": "Combined Chord",
        "x_malin": alcyone["x_malin"],
        "y_malin": alcyone["y_malin"],
        "g_mag": 1.60,
        "dom_freq_cpd": 0.4360,
        "pitch_class": "E–G",
        "cosmic_desc": "D · D♯ · E · F · F♯ · G · B (24–28 oct < C4)",
        "lc_start_date": alcyone["lc_start_date"],
        "lc_t": [round(float(x), 4) for x in t_grid_10],
        "lc_y": [round(float(y), 1) for y in y_sum],
        "spec_f": [round(float(f), 4) for f in f_out],
        "spec_a": [round(float(a), 2) for a in a_out],
    }


def main() -> None:
    sonify = json.loads(SONIFY_INDEX_JSON.read_text())
    touch = json.loads(TOUCH_JSON.read_text())

    # Keep only the 7 individual Sisters (orders 1..7), then synthesize + append 8th `All Seven Sisters` Tutti chord!
    indiv_7 = [ch for ch in sonify["progression_4_4"] if not ch.get("is_tutti")][:7]
    assert len(indiv_7) == 7, f"Expected 7 Sisters, got {len(indiv_7)}"

    wav_p, m4a_p, tutti_entry = synthesize_seven_sisters_progression_with_tutti(indiv_7)
    prog_8 = indiv_7 + [tutti_entry]

    with np.load(CAL_79_NPZ) as cal_npz:
        score_p = engrave_5bar_grand_staff_and_spectra(prog_8, cal_npz)
        tutti_star = build_tutti_pseudo_star(touch["stars"], cal_npz)

    sonify["progression_4_4"] = prog_8
    sonify["progression_audio_m4a"] = str(m4a_p)
    sonify["tutti_display_star"] = tutti_star
    SONIFY_INDEX_JSON.write_text(json.dumps(sonify, indent=2))

    touch["progression_4_4"] = prog_8
    touch["tutti_display_star"] = tutti_star
    TOUCH_JSON.write_text(json.dumps(touch, separators=(",", ":")))

    print(f"[OK] Rendered studio progression `{m4a_p.name}` ({m4a_p.stat().st_size / 1024:.1f} KiB) ending on full 7-Sister Tutti chord.")
    print(f"[OK] Engraved 5-bar Grand Staff score `{score_p.name}` and updated JSON catalogs.")


if __name__ == "__main__":
    main()
