"""Step 3 - Visualisation: waveform, mel spectrogram, beat grid, tempo curve, stem activity."""

from __future__ import annotations

from pathlib import Path

import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")  # file output only; safe in scripts and background jobs
import matplotlib.pyplot as plt
import numpy as np

from .audio_io import load_mono
from .config import ANALYSIS_SR, HOP_LENGTH, SongPaths

STEM_ORDER = ["vocals", "drums", "bass", "other", "guitar", "piano"]


def _mel_db(y: np.ndarray, sr: int) -> np.ndarray:
    S = librosa.feature.melspectrogram(y=y, sr=sr, hop_length=HOP_LENGTH, n_mels=128, fmax=8000)
    return librosa.power_to_db(S, ref=np.max)


def _stem_activity(paths: SongPaths, sr: int, hop: int = 2048) -> tuple[list[str], np.ndarray, float]:
    """RMS loudness (dB) per stem -> matrix (n_stems, n_frames). Crude 'who is playing when'."""
    names = [n for n in STEM_ORDER if paths.stem(n).exists()]
    rows = []
    for n in names:
        y = load_mono(paths.stem(n), sr)
        rms = librosa.feature.rms(y=y, frame_length=hop * 2, hop_length=hop)[0]
        rows.append(librosa.amplitude_to_db(rms, ref=1.0))
    if not rows:
        return [], np.empty((0, 0)), hop / sr
    n = min(len(r) for r in rows)
    M = np.vstack([r[:n] for r in rows])
    return names, np.clip(M, -60, 0), hop / sr


def plot_overview(paths: SongPaths, rhythm: dict | None = None, out: Path | None = None) -> Path:
    """Whole-song overview: waveform, mel spectrogram, local tempo, stem activity."""
    paths.ensure_dirs()
    sr = ANALYSIS_SR
    y = load_mono(paths.audio, sr)
    dur = len(y) / sr
    stem_names, act, act_dt = _stem_activity(paths, sr)

    n_rows = 3 + (1 if stem_names else 0)
    heights = [1, 2.2, 1] + ([0.25 * len(stem_names) + 0.4] if stem_names else [])
    fig, axes = plt.subplots(n_rows, 1, figsize=(18, 2.3 * sum(heights)), sharex=True,
                             gridspec_kw={"height_ratios": heights})

    # 1. waveform
    librosa.display.waveshow(y, sr=sr, ax=axes[0], color="steelblue", alpha=0.8)
    axes[0].set(title=f"{paths.song_id} - waveform", ylabel="amplitude")

    # 2. mel spectrogram
    img = librosa.display.specshow(_mel_db(y, sr), sr=sr, hop_length=HOP_LENGTH,
                                   x_axis="time", y_axis="mel", fmax=8000, ax=axes[1], cmap="magma")
    axes[1].set(title="Mel spectrogram (dB)")
    fig.colorbar(img, ax=axes[1], format="%+2.0f dB", pad=0.005, fraction=0.02)

    # 3. local tempo
    if rhythm:
        for name, r in rhythm["analyses"].items():
            lt = r["local_tempo"]
            axes[2].plot(lt["times"], lt["bpm"], label=f"{name} (global {r['tempo_bpm']:.0f})")
        axes[2].legend(loc="upper right", fontsize=8)
    axes[2].set(title="Local tempo estimate", ylabel="BPM")
    axes[2].grid(alpha=0.3)

    # 4. stem activity
    if stem_names:
        ax = axes[3]
        ax.imshow(act, aspect="auto", origin="lower", cmap="viridis",
                  extent=[0, act.shape[1] * act_dt, -0.5, len(stem_names) - 0.5])
        ax.set_yticks(range(len(stem_names)), stem_names)
        ax.set(title="Stem activity (RMS dB, bright = loud)")

    axes[-1].set_xlim(0, dur)
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    out = out or paths.figures_dir / "overview.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"[plot] saved {out}")
    return out


def plot_zoom(paths: SongPaths, rhythm: dict, start: float = 30.0, length: float = 15.0,
              out: Path | None = None) -> Path:
    """Zoomed window where individual beats are visible: mix + drums + spectrogram with beat lines."""
    paths.ensure_dirs()
    sr = ANALYSIS_SR
    y = load_mono(paths.audio, sr)
    s0, s1 = int(start * sr), int(min(len(y), (start + length) * sr))
    seg = y[s0:s1]
    drums = load_mono(paths.stem("drums"), sr)[s0:s1] if paths.stem("drums").exists() else None

    n_rows = 3 if drums is not None else 2
    ratios = [1, 1, 2] if drums is not None else [1, 2]
    fig, axes = plt.subplots(n_rows, 1, figsize=(16, 2.6 * n_rows + 1),
                             gridspec_kw={"height_ratios": ratios})
    t = np.arange(len(seg)) / sr + start

    axes[0].plot(t, seg, lw=0.5, color="steelblue")
    axes[0].set(title=f"Mix {start:.0f}-{start + length:.0f}s", ylabel="amp")
    if drums is not None:
        axes[1].plot(t, drums, lw=0.5, color="darkorange")
        axes[1].set(title="Drums/percussion stem", ylabel="amp")

    ax_spec = axes[-1]
    librosa.display.specshow(_mel_db(seg, sr), sr=sr, hop_length=HOP_LENGTH, x_axis="time",
                             y_axis="mel", fmax=8000, ax=ax_spec, cmap="magma")
    # specshow starts at 0; shift tick labels by `start`
    ax_spec.set_xlim(0, length)

    colors = {"mix": "white", "drums": "cyan"}
    for name, r in rhythm["analyses"].items():
        bt = np.array(r["beat_times"])
        bt = bt[(bt >= start) & (bt <= start + length)]
        for ax in axes[:-1]:
            ax.vlines(bt, *ax.get_ylim(), colors="red" if name == "mix" else "teal",
                      lw=0.8, alpha=0.7, label=None)
        ax_spec.vlines(bt - start, 0, 8000, colors=colors.get(name, "w"), lw=0.8, alpha=0.8,
                       label=f"beats ({name})")
    ax_spec.legend(loc="upper right", fontsize=8)
    ax_spec.set_xlabel(f"time (s) from {start:.0f}s")
    for ax in axes[:-1]:
        ax.set_xlim(start, start + length)
        ax.tick_params(labelbottom=True)
    fig.tight_layout()
    out = out or paths.figures_dir / f"zoom_{int(start)}s.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"[plot] saved {out}")
    return out


def plot_melody(paths: SongPaths, melody: dict, start: float = 35.0, length: float = 25.0,
                out: Path | None = None) -> Path:
    """Plot 12-note scale degree profile, vocal pitch contour in semitones above Root, and top chords."""
    paths.ensure_dirs()
    key_info = melody["key"]
    note_dist = melody["scale_profile"]["note_distribution"]
    top_scale = melody["scale_profile"]["scale_candidates"][0]["scale"]

    fig, axes = plt.subplots(3, 1, figsize=(15, 10), gridspec_kw={"height_ratios": [1.2, 1.8, 1.0]})

    # 1. 12-Note & Scale Degree profile bar chart
    labels = list(note_dist.keys())
    vals = list(note_dist.values())
    colors = ["#2b8cbe" if v >= 0.05 else "#cbd5e8" for v in vals]
    axes[0].bar(labels, vals, color=colors, edgecolor="black", linewidth=0.6)
    axes[0].axhline(0.05, color="crimson", ls="--", lw=0.8, label="active note threshold (5%)")
    axes[0].set_title(
        f"1. Note & Scale Degree Usage | Key = {key_info['key']} "
        f"(Root = {key_info['root_note']} / {key_info['root_hz']} Hz) | Closest Scale/Mode: {top_scale}"
    )
    axes[0].set_ylabel("share of notes")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    # 2. Vocal pitch contour (in semitones above Root) over [start, start + length]
    times = np.array(melody["pitch_contour"]["times_s"], dtype=float)
    f0 = np.array([np.nan if v is None else float(v) for v in melody["pitch_contour"]["f0_hz"]], dtype=float)
    mask = (times >= start) & (times <= start + length)
    t_seg = times[mask]
    f0_seg = f0[mask]
    root_hz = float(key_info["root_hz"])
    semitones = 12.0 * np.log2(f0_seg / root_hz)

    axes[1].plot(t_seg, semitones, color="crimson", lw=1.6, marker=".", ms=3.5, label="Vocal melody pitch")
    note_ticks = list(range(-5, 18))
    note_names = [labels[i % 12] for i in note_ticks]
    axes[1].set_yticks(note_ticks, note_names, fontsize=8)
    for st in (0, 7, 12):
        axes[1].axhline(st, color="teal", ls="--", lw=0.9, alpha=0.6)
    axes[1].set_ylim(-5, 17)
    axes[1].set_xlim(start, start + length)
    axes[1].set_title(
        f"2. Vocal Melody Pitch Contour ({start:.0f}s–{start + length:.0f}s): "
        "Up = Higher Pitch, Down = Lower Pitch (teal lines = Root 1, Perfect 5th, Octave)"
    )
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel(f"Note (relative to {key_info['root_note']})")
    axes[1].grid(alpha=0.3)

    # 3. Top Western chords bar chart (with Roman numerals)
    top_chords = melody["chords"]["top_chords"]
    ch_names = [c.get("label", c["chord"]) for c in top_chords]
    ch_shares = [c["share"] for c in top_chords]
    axes[2].bar(ch_names, ch_shares, color="darkorange", edgecolor="black", linewidth=0.6)
    axes[2].set_title(f"3. Accompaniment Chord Progression Distribution in {key_info['key']} (Roman Numerals)")
    axes[2].set_ylabel("share of song")
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out = out or paths.figures_dir / "melody_harmony.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"[plot] saved {out}")
    return out


ROLE_COLORS = {
    "Intro": "#8da0cb",
    "Verse": "#66c2a5",
    "Pre-Chorus": "#ffd92f",
    "Chorus": "#fc8d62",
    "Bridge": "#e78ac3",
    "Outro": "#a6d854",
}


def plot_structure(paths: SongPaths, structure: dict, out: Path | None = None) -> Path:
    """Plot Self-Similarity Matrix (SSM), Novelty & Stem Dynamics curve, and Western Song Structure Timeline."""
    paths.ensure_dirs()
    dur = float(structure["duration_s"])
    sections = structure["sections"]
    nov_t = np.array(structure["novelty_curve"]["times_s"], dtype=float)
    nov_v = np.array(structure["novelty_curve"]["novelty"], dtype=float)
    bounds = [float(b) for b in structure["novelty_curve"]["boundary_times_s"]]
    ssm_mat = np.array(structure["ssm"]["matrix"], dtype=float)

    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 2, height_ratios=[2.2, 1.1, 1.0], width_ratios=[1.1, 1.4])

    # 1. Left Top: Self-Similarity Matrix (SSM)
    ax_ssm = fig.add_subplot(gs[0, 0])
    im = ax_ssm.imshow(
        ssm_mat,
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=[0, dur, 0, dur],
        vmin=0.2,
        vmax=1.0,
    )
    for b in bounds:
        ax_ssm.axhline(b, color="cyan", ls="--", lw=0.6, alpha=0.6)
        ax_ssm.axvline(b, color="cyan", ls="--", lw=0.6, alpha=0.6)
    ax_ssm.set_title("1. Self-Similarity Matrix (Bright blocks/stripes = repeated sections)")
    ax_ssm.set_xlabel("time (s)")
    ax_ssm.set_ylabel("time (s)")
    fig.colorbar(im, ax=ax_ssm, fraction=0.04, pad=0.02)

    # 2. Right Top: Section Energy & Arrangement Profile (Bar comparison across sections)
    ax_prof = fig.add_subplot(gs[0, 1])
    x = np.arange(len(sections))
    w = 0.25
    ax_prof.bar(x - w, [s["energy_norm"] for s in sections], width=w, label="Total Mix Energy", color="#2b8cbe")
    ax_prof.bar(x, [s["bass_norm"] for s in sections], width=w, label="Bass Stem Energy", color="#e34a33")
    ax_prof.bar(x + w, [s["vocals_norm"] for s in sections], width=w, label="Vocals Stem Energy", color="#31a354")
    ax_prof.set_xticks(x, [s["label"] for s in sections], rotation=30, ha="right", fontsize=9)
    ax_prof.set_ylim(0, 1.15)
    ax_prof.set_ylabel("Normalized RMS Energy (0–1)")
    ax_prof.set_title("2. Arrangement Dynamics per Section (Mix vs Bass vs Vocals)")
    ax_prof.legend(loc="upper right", fontsize=8)
    ax_prof.grid(axis="y", alpha=0.3)

    # 3. Middle Full-Width: Novelty Curve & Detected Section Boundaries
    ax_nov = fig.add_subplot(gs[1, :])
    ax_nov.plot(nov_t, nov_v, color="#d95f02", lw=1.5, label="Structural Novelty Curve (peaks = section changes)")
    ax_nov.fill_between(nov_t, 0, nov_v, color="#d95f02", alpha=0.18)
    for sec in sections:
        if sec["start_s"] > 0:
            ax_nov.axvline(sec["start_s"], color="teal", ls="--", lw=1.1, alpha=0.85)
        mid = 0.5 * (sec["start_s"] + sec["end_s"])
        ax_nov.text(mid, 1.03, sec["label"], ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax_nov.set_xlim(0, dur)
    ax_nov.set_ylim(0, 1.18)
    ax_nov.set_ylabel("Novelty (0–1)")
    ax_nov.set_title("3. Structural Novelty Curve & Section Boundaries")
    ax_nov.legend(loc="upper right", fontsize=8)
    ax_nov.grid(alpha=0.3)

    # 4. Bottom Full-Width: DAW-Style Color-Coded Western Song Structure Timeline
    ax_tl = fig.add_subplot(gs[2, :])
    for sec in sections:
        c = ROLE_COLORS.get(sec["role"], "#cccccc")
        start_s = sec["start_s"]
        width_s = sec["duration_s"]
        ax_tl.barh(0, width_s, left=start_s, height=0.65, color=c, edgecolor="black", linewidth=1.0)
        mid = start_s + 0.5 * width_s
        ch_txt = sec["top_chords"][0].split(" ")[0] if sec["top_chords"] else ""
        txt = f"{sec['label']}\n{int(start_s)}–{int(sec['end_s'])}s\n({ch_txt})"
        ax_tl.text(mid, 0, txt, ha="center", va="center", fontsize=8, fontweight="bold", color="black")

    ax_tl.set_xlim(0, dur)
    ax_tl.set_ylim(-0.55, 0.55)
    ax_tl.set_yticks([])
    ax_tl.set_xlabel("Time (seconds)")
    ax_tl.set_title(f"4. Western Song Structure Timeline | Form: {structure['form_summary']}")
    ax_tl.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    out = out or paths.figures_dir / "structure.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"[plot] saved {out}")
    return out


def plot_instruments(paths: SongPaths, instruments: dict, structure: dict | None = None, out: Path | None = None) -> Path:
    """Plot 11-layer Western instrument timeline heatmap, duty-cycle ranking, and Section x Instrument matrix."""
    paths.ensure_dirs()
    dur = float(instruments["duration_s"])
    layer_names = instruments["instrument_layers"]
    times = np.array(instruments["timeline"]["times_s"], dtype=float)
    mat = np.vstack([instruments["timeline"]["activity"][name] for name in layer_names])

    fig = plt.figure(figsize=(17, 12))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.15], width_ratios=[1.0, 1.35])

    # 1. Top Full-Width: 11-Layer Western Instrument & Production Timeline Heatmap
    ax_tl = fig.add_subplot(gs[0, :])
    im = ax_tl.imshow(
        mat,
        aspect="auto",
        origin="upper",
        cmap="viridis",
        extent=[0, dur, len(layer_names) - 0.5, -0.5],
        vmin=0.0,
        vmax=1.0,
    )
    ax_tl.set_yticks(range(len(layer_names)), layer_names, fontsize=9)
    ax_tl.set_xlabel("Time (seconds)")
    ax_tl.set_title("1. Western Instrument & Production Layer Timeline (Bright = Active, Dark = Silent)", pad=20)
    fig.colorbar(im, ax=ax_tl, fraction=0.015, pad=0.008, label="Activity (0–1)")

    # Overlay section boundaries if available
    sections = (structure or {}).get("sections") or instruments.get("section_orchestration") or []
    for sec in sections:
        t0 = float(sec["start_s"])
        t1 = float(sec["end_s"])
        if t0 > 0:
            ax_tl.axvline(t0, color="white", ls="--", lw=1.0, alpha=0.85)
        ax_tl.text(
            0.5 * (t0 + t1),
            -0.65,
            sec["label"],
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#222222",
        )

    # 2. Bottom Left: Overall Instrument Duty Cycle (% of Song Active)
    ax_bar = fig.add_subplot(gs[1, 0])
    summaries = sorted(instruments["summary"], key=lambda d: d["active_ratio"])
    b_names = [s["instrument"] for s in summaries]
    b_vals = [s["active_ratio"] * 100.0 for s in summaries]
    b_colors = ["#2b8cbe" if v >= 15.0 else "#a6bddb" for v in b_vals]
    bars = ax_bar.barh(b_names, b_vals, color=b_colors, edgecolor="black", linewidth=0.6)
    for bar, v in zip(bars, b_vals):
        ax_bar.text(min(98.0, v + 1.5), bar.get_y() + bar.get_height() / 2, f"{v:.0f}%", va="center", fontsize=8)
    ax_bar.set_xlim(0, 108)
    ax_bar.set_xlabel("% of Song Active (activity >= 0.25)")
    ax_bar.set_title("2. Instrument Presence Across Full Song")
    ax_bar.grid(axis="x", alpha=0.3)

    # 3. Bottom Right: Section x Instrument Orchestration Recipe Matrix
    ax_sec = fig.add_subplot(gs[1, 1])
    sec_orch = instruments.get("section_orchestration", [])
    if sec_orch:
        sec_labels = [s["label"] for s in sec_orch]
        orch_mat = np.array([
            [s["instrument_activity"][lname] for s in sec_orch]
            for lname in layer_names
        ])
        im2 = ax_sec.imshow(orch_mat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.0)
        ax_sec.set_xticks(range(len(sec_labels)), sec_labels, rotation=25, ha="right", fontsize=9)
        ax_sec.set_yticks(range(len(layer_names)), layer_names, fontsize=8.5)
        ax_sec.set_title("3. Producer's Orchestration Matrix (Instrument Activity per Section)")
        for r_i in range(len(layer_names)):
            for c_i in range(len(sec_labels)):
                val = orch_mat[r_i, c_i]
                txt_color = "white" if val >= 0.60 else "black"
                ax_sec.text(c_i, r_i, f"{val:.2f}", ha="center", va="center", fontsize=7.5, color=txt_color)
        fig.colorbar(im2, ax=ax_sec, fraction=0.025, pad=0.02)
    else:
        ax_sec.text(0.5, 0.5, "Run --steps structure first for section matrix", ha="center", va="center")

    fig.tight_layout()
    out = out or paths.figures_dir / "instruments.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"[plot] saved {out}")
    return out
