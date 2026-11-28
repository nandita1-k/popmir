"""Step 6 - Western Instrument & Production Layer Identification:
Decomposes the 6 separated stems into 10 Western instrument & production layers over 1s sliding windows,
summarizes active time ranges and duty cycles (% of song active), builds an Instrument x Section
orchestration matrix, and writes features/<song_id>/instruments.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np

from .audio_io import load_mono
from .config import ANALYSIS_SR, HOP_LENGTH, SongPaths

INSTRUMENT_LAYERS = [
    "Vocals (High / Belt)",
    "Vocals (Low-Mid / Chest)",
    "Synth Leads / Shimmer",
    "Synth Pads (Warm Chords)",
    "Electric / Acoustic Guitar",
    "Piano / Keys",
    "Synth Bass (Mid Pluck/Growl)",
    "Sub-Bass (Deep Low End)",
    "Hi-Hats / Cymbals",
    "Snare / Clap (Backbeat)",
    "Kick Drum",
]


def _band_rms_grid(
    S_power: np.ndarray,
    freqs: np.ndarray,
    f_low: float,
    f_high: float,
    frames_per_win: int,
    n_wins: int,
) -> np.ndarray:
    """Compute windowed RMS amplitude inside frequency band [f_low, f_high] Hz from power spectrogram."""
    mask = (freqs >= f_low) & (freqs < f_high)
    if not np.any(mask):
        return np.zeros(n_wins)
    band_rms = np.sqrt(np.mean(S_power[mask, :], axis=0))
    trimmed = band_rms[: n_wins * frames_per_win].reshape(n_wins, frames_per_win)
    return trimmed.mean(axis=1)


def _normalize_layer(arr: np.ndarray, mix_ref_peak: float, floor_db: float = -38.0) -> np.ndarray:
    """Convert linear band RMS into normalized perceptual activity [0, 1] gated against mix bleed."""
    if arr.size == 0 or mix_ref_peak <= 0:
        return np.zeros_like(arr)
    # If this stem/layer is negligible relative to the full mix (< -38 dB), suppress separation bleed
    layer_peak = float(np.percentile(arr, 98)) + 1e-9
    rel_to_mix_db = 20.0 * np.log10(layer_peak / (mix_ref_peak + 1e-9) + 1e-9)
    if rel_to_mix_db < floor_db:
        scale = max(0.0, (rel_to_mix_db - (floor_db - 12.0)) / 12.0) * 0.15
    else:
        scale = min(1.0, (rel_to_mix_db - floor_db) / 22.0 + 0.35)

    db_rel_own = 20.0 * np.log10(arr / layer_peak + 1e-9)
    norm_own = np.clip((db_rel_own + 30.0) / 30.0, 0.0, 1.0)
    return np.round(norm_own * scale, 3)


def _active_segments(times: np.ndarray, activity: np.ndarray, win_s: float, thresh: float = 0.25) -> list[dict]:
    """Merge consecutive active windows (>= thresh) into [start_s, end_s] intervals."""
    segs = []
    for t, val in zip(times, activity):
        if val >= thresh:
            if segs and (t - segs[-1]["end_s"]) <= win_s * 1.5:
                segs[-1]["end_s"] = round(float(t + win_s), 2)
                segs[-1]["mean_activity"] = round(
                    0.5 * (segs[-1]["mean_activity"] + float(val)), 3
                )
            else:
                segs.append({
                    "start_s": round(float(t), 2),
                    "end_s": round(float(t + win_s), 2),
                    "mean_activity": round(float(val), 3),
                })
    return [s for s in segs if (s["end_s"] - s["start_s"]) >= win_s]


def analyze_instruments(paths: SongPaths, force: bool = False, window_s: float = 1.0) -> dict:
    """Extract 11-layer Western instrument & production timeline from separated stems."""
    paths.ensure_dirs()
    out_json = paths.features_dir / "instruments.json"
    if out_json.exists() and not force:
        print(f"[instruments] cached result found for {paths.song_id} - skipping")
        return json.loads(out_json.read_text())

    sr = ANALYSIS_SR
    hop = HOP_LENGTH
    y_mix = load_mono(paths.audio, sr)
    duration_s = round(len(y_mix) / sr, 2)

    frames_per_win = max(1, int(round(window_s * sr / hop)))
    actual_win_s = (frames_per_win * hop) / sr

    S_mix = np.abs(librosa.stft(y_mix, n_fft=2048, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    n_wins = max(1, S_mix.shape[1] // frames_per_win)
    win_times = np.round(np.arange(n_wins) * actual_win_s, 2)

    mix_full_band = _band_rms_grid(S_mix, freqs, 20.0, 10000.0, frames_per_win, n_wins)
    mix_ref_peak = float(np.percentile(mix_full_band, 98)) + 1e-9

    def _load_stem_power(name: str) -> np.ndarray:
        p = paths.stem(name)
        if not p.exists():
            return np.zeros_like(S_mix)
        y = load_mono(p, sr)
        S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop)) ** 2
        if S.shape[1] < S_mix.shape[1]:
            S = np.pad(S, ((0, 0), (0, S_mix.shape[1] - S.shape[1])))
        return S[:, : S_mix.shape[1]]

    print("[instruments] decomposing 6 stems into 11 Western instrument & production layers...")
    S_voc = _load_stem_power("vocals")
    S_drm = _load_stem_power("drums")
    S_bas = _load_stem_power("bass")
    S_oth = _load_stem_power("other")
    S_gtr = _load_stem_power("guitar")
    S_pno = _load_stem_power("piano")

    # 1. Vocals: Low-Mid Chest register (130-450 Hz) vs High / Belt & Harmonics (450-4500 Hz)
    voc_low_raw = _band_rms_grid(S_voc, freqs, 130.0, 450.0, frames_per_win, n_wins)
    voc_high_raw = _band_rms_grid(S_voc, freqs, 450.0, 4500.0, frames_per_win, n_wins)

    # 2. Drums: Kick (25-140 Hz), Snare/Clap (180-2500 Hz), Hi-Hats/Cymbals (4000-11000 Hz)
    kick_raw = _band_rms_grid(S_drm, freqs, 25.0, 140.0, frames_per_win, n_wins)
    snare_raw = _band_rms_grid(S_drm, freqs, 180.0, 2500.0, frames_per_win, n_wins)
    hihat_raw = _band_rms_grid(S_drm, freqs, 4000.0, 11000.0, frames_per_win, n_wins)

    # 3. Bass: Sub-Bass (25-95 Hz) vs Synth Bass Mid Growl/Pluck (95-700 Hz)
    sub_bass_raw = _band_rms_grid(S_bas, freqs, 25.0, 95.0, frames_per_win, n_wins)
    synth_bass_raw = _band_rms_grid(S_bas, freqs, 95.0, 700.0, frames_per_win, n_wins)

    # 4. Other (Synths): Warm Pads/Chords (140-1200 Hz) vs Synth Leads/Shimmer (1200-8000 Hz)
    pads_raw = _band_rms_grid(S_oth, freqs, 140.0, 1200.0, frames_per_win, n_wins)
    leads_raw = _band_rms_grid(S_oth, freqs, 1200.0, 8000.0, frames_per_win, n_wins)

    # 5. Guitar & Piano stems
    guitar_raw = _band_rms_grid(S_gtr, freqs, 100.0, 5000.0, frames_per_win, n_wins)
    piano_raw = _band_rms_grid(S_pno, freqs, 80.0, 5000.0, frames_per_win, n_wins)

    raw_map = {
        "Vocals (High / Belt)": voc_high_raw,
        "Vocals (Low-Mid / Chest)": voc_low_raw,
        "Synth Leads / Shimmer": leads_raw,
        "Synth Pads (Warm Chords)": pads_raw,
        "Electric / Acoustic Guitar": guitar_raw,
        "Piano / Keys": piano_raw,
        "Synth Bass (Mid Pluck/Growl)": synth_bass_raw,
        "Sub-Bass (Deep Low End)": sub_bass_raw,
        "Hi-Hats / Cymbals": hihat_raw,
        "Snare / Clap (Backbeat)": snare_raw,
        "Kick Drum": kick_raw,
    }

    layers_summary = []
    timeline_matrix = {}
    for name in INSTRUMENT_LAYERS:
        act = _normalize_layer(raw_map[name], mix_ref_peak, floor_db=-34.0)
        timeline_matrix[name] = act.tolist()
        active_mask = act >= 0.25
        active_ratio = round(float(np.mean(active_mask)), 3)
        mean_act = round(float(np.mean(act)), 3)
        peak_act = round(float(np.max(act)), 3) if act.size else 0.0
        segs = _active_segments(win_times, act, actual_win_s, thresh=0.25)
        layers_summary.append({
            "instrument": name,
            "active_ratio": active_ratio,
            "mean_activity": mean_act,
            "peak_activity": peak_act,
            "n_segments": len(segs),
            "first_entry_s": segs[0]["start_s"] if segs else None,
            "last_exit_s": segs[-1]["end_s"] if segs else None,
            "segments": segs,
        })

    # If structure.json exists, compute Instrument x Section orchestration matrix
    struct_path = paths.features_dir / "structure.json"
    section_orchestration = []
    if struct_path.exists():
        struct_data = json.loads(struct_path.read_text())
        for sec in struct_data.get("sections", []):
            t0, t1 = float(sec["start_s"]), float(sec["end_s"])
            m = (win_times >= t0) & (win_times < t1)
            if not np.any(m):
                m = (win_times >= t0) & (win_times <= t1)
            sec_inst = {}
            active_names = []
            for name in INSTRUMENT_LAYERS:
                arr = np.array(timeline_matrix[name])
                val = round(float(np.mean(arr[m])), 3) if np.any(m) else 0.0
                sec_inst[name] = val
                if val >= 0.35:
                    active_names.append(name)
            section_orchestration.append({
                "section_index": sec["index"],
                "label": sec["label"],
                "start_s": sec["start_s"],
                "end_s": sec["end_s"],
                "instrument_activity": sec_inst,
                "prominent_instruments": active_names,
            })

    result = {
        "song_id": paths.song_id,
        "duration_s": duration_s,
        "window_s": round(actual_win_s, 3),
        "instrument_layers": INSTRUMENT_LAYERS,
        "summary": layers_summary,
        "section_orchestration": section_orchestration,
        "timeline": {
            "times_s": win_times.tolist(),
            "activity": timeline_matrix,
        },
    }

    out_json.write_text(json.dumps(result, indent=2))
    print(f"[instruments] Activity summary across {duration_s}s:")
    for item in sorted(layers_summary, key=lambda d: d["active_ratio"], reverse=True):
        print(
            f"  {item['instrument']:28s} | active {item['active_ratio']*100:5.1f}% of song "
            f"| mean={item['mean_activity']:.2f} peak={item['peak_activity']:.2f}"
        )
    print(f"[instruments] saved {out_json}")
    return result
