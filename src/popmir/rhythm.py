"""Step 2 - Rhythm: tempo, beat positions, local tempo curve, click track.

Phase 1 uses librosa's beat tracker (dynamic programming over an onset-strength
envelope). It assumes a roughly constant tempo and gives *beats only*
(no downbeats / bar lines). Later in Phase 1 we compare against neural beat/downbeat
trackers and add time-signature / bar-line detection.
"""

from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import find_peaks

from .audio_io import load_mono, save_wav
from .config import ANALYSIS_SR, HOP_LENGTH, SongPaths


def _tempo_candidates(onset_env: np.ndarray, sr: int, hop: int, k: int = 3) -> list[dict]:
    """Strongest periodicities in the global tempogram (helps spot 2x / 0.5x errors)."""
    tg = librosa.feature.tempogram(onset_envelope=onset_env, sr=sr, hop_length=hop)
    strength = tg.mean(axis=1)
    bpms = librosa.tempo_frequencies(tg.shape[0], sr=sr, hop_length=hop)
    mask = (bpms >= 50) & (bpms <= 220)
    idx = np.where(mask)[0]
    peaks, _ = find_peaks(strength[idx])
    if len(peaks) == 0:
        return []
    peaks = idx[peaks]
    top = peaks[np.argsort(strength[peaks])[::-1][:k]]
    s_max = strength[top].max()
    return [{"bpm": round(float(bpms[i]), 1), "strength": round(float(strength[i] / s_max), 3)} for i in top]


def analyze_signal(y: np.ndarray, sr: int = ANALYSIS_SR, hop: int = HOP_LENGTH) -> dict:
    """Tempo + beats for a mono signal. Returns a JSON-serialisable dict."""
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, aggregate=np.median)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=hop)
    tempo = float(np.atleast_1d(tempo)[0])
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop)

    ibi = np.diff(beat_times)                       # inter-beat intervals (s)
    ibi_med = float(np.median(ibi)) if len(ibi) else float("nan")
    ibi_cv = float(np.std(ibi) / np.mean(ibi)) if len(ibi) else float("nan")

    # Local (time-varying) tempo, sampled once per second for storage/plotting
    local = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, hop_length=hop, aggregate=None)
    frame_times = librosa.times_like(local, sr=sr, hop_length=hop)
    step = max(1, int(round(sr / hop)))             # ~1 s
    return {
        "tempo_bpm": round(tempo, 2),
        "tempo_from_ibi_bpm": round(60.0 / ibi_med, 2) if ibi_med == ibi_med else None,
        "tempo_candidates": _tempo_candidates(onset_env, sr, hop),
        "n_beats": int(len(beat_times)),
        "ibi_cv": round(ibi_cv, 4),                 # timing steadiness (lower = steadier)
        "beat_times": [round(float(t), 3) for t in beat_times],
        "local_tempo": {
            "times": [round(float(t), 2) for t in frame_times[::step]],
            "bpm": [round(float(b), 1) for b in local[::step]],
        },
    }


def analyze_rhythm(paths: SongPaths, force: bool = False, make_click: bool = True) -> dict:
    """Run beat tracking on the full mix and (if available) on the drums stem.

    Writes features/<song_id>/rhythm.json and <song_id>/beats_click_*.wav so you
    can *listen* to the detected beats over the music.
    """
    paths.ensure_dirs()
    out_json = paths.features_dir / "rhythm.json"
    if out_json.exists() and not force:
        print(f"[rhythm] cached result found for {paths.song_id} - skipping")
        return json.loads(out_json.read_text())

    sources: dict[str, Path] = {"mix": paths.audio}
    if paths.stem("drums").exists():
        sources["drums"] = paths.stem("drums")

    result: dict = {"song_id": paths.song_id, "sr": ANALYSIS_SR, "hop": HOP_LENGTH, "analyses": {}}
    y_mix = None
    for name, src in sources.items():
        y = load_mono(src, ANALYSIS_SR)
        if name == "mix":
            y_mix = y
            result["duration_s"] = round(len(y) / ANALYSIS_SR, 2)
        r = analyze_signal(y)
        result["analyses"][name] = r
        print(f"[rhythm] {name:5s}: {r['tempo_bpm']:6.1f} BPM | {r['n_beats']} beats | "
              f"IBI CV {r['ibi_cv']:.3f} | candidates {[c['bpm'] for c in r['tempo_candidates']]}")

        if make_click and y_mix is not None:
            clicks = librosa.clicks(times=np.array(r["beat_times"]), sr=ANALYSIS_SR,
                                    length=len(y_mix), click_freq=1500, click_duration=0.05)
            mix = 0.7 * y_mix / (np.max(np.abs(y_mix)) + 1e-9) + 0.5 * clicks
            save_wav(paths.features_dir / f"beats_click_{name}.wav", mix, ANALYSIS_SR)

    out_json.write_text(json.dumps(result, indent=1))
    print(f"[rhythm] saved {out_json}")
    return result
