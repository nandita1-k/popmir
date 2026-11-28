"""Step 4 - Melody & Harmony (Western): Key & Root Note (Tonic), vocal pitch contour (f0),
12-note & scale-degree profile, candidate Western scales/modes, and chord progression with Roman numerals.
"""

from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np

from .audio_io import load_mono
from .config import ANALYSIS_SR, HOP_LENGTH, SongPaths

PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# 12 semitone offsets above the Root note -> Western scale degree labels
SCALE_DEGREE_LABELS = [
    "1",    # 0  Root / Tonic (Unison)
    "b2",   # 1  Minor 2nd
    "2",    # 2  Major 2nd
    "b3",   # 3  Minor 3rd
    "3",    # 4  Major 3rd
    "4",    # 5  Perfect 4th
    "b5",   # 6  Tritone (#4 / b5)
    "5",    # 7  Perfect 5th
    "b6",   # 8  Minor 6th
    "6",    # 9  Major 6th
    "b7",   # 10 Minor 7th
    "7",    # 11 Major 7th
]

# Common Western scales and modes represented by their active semitone intervals above the Root note
SCALE_TEMPLATES: dict[str, list[int]] = {
    "Major (Ionian)": [0, 2, 4, 5, 7, 9, 11],
    "Major Pentatonic": [0, 2, 4, 7, 9],
    "Mixolydian": [0, 2, 4, 5, 7, 9, 10],
    "Lydian": [0, 2, 4, 6, 7, 9, 11],
    "Natural Minor (Aeolian)": [0, 2, 3, 5, 7, 8, 10],
    "Minor Pentatonic": [0, 3, 5, 8, 10],
    "Dorian": [0, 2, 3, 5, 7, 9, 10],
    "Harmonic Minor": [0, 2, 3, 5, 7, 8, 11],
    "Melodic Minor": [0, 2, 3, 5, 7, 9, 11],
    "Blues Scale": [0, 3, 5, 6, 7, 10],
}

# Roman numeral lookup for triad root offset (in semitones above key tonic)
_ROMAN_MAJOR = ["I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII"]
_ROMAN_MINOR = ["i", "bii", "ii", "biii", "iii", "iv", "#iv", "v", "bvi", "vi", "bvii", "vii"]

# Krumhansl-Schmuckler key profiles for Western Major / Minor
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _chord_roman(chord_name: str, tonic_idx: int) -> str:
    """Convert a chord like 'F#m' or 'D' into its Roman numeral relative to `tonic_idx`."""
    if chord_name == "N":
        return "N"
    is_minor = chord_name.endswith("m")
    root = chord_name[:-1] if is_minor else chord_name
    if root not in PITCH_CLASSES:
        return chord_name
    offset = (PITCH_CLASSES.index(root) - tonic_idx) % 12
    return _ROMAN_MINOR[offset] if is_minor else _ROMAN_MAJOR[offset]


def _extract_vocal_f0(y_vocals: np.ndarray, sr: int = ANALYSIS_SR, hop: int = HOP_LENGTH) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Track fundamental frequency (f0 in Hz) of the vocal stem using probabilistic YIN (pYIN).

    Frames with very low RMS energy (silence / instrumental breaks) are skipped first for speed
    and to prevent false pitch detections on separation bleed.
    """
    rms = librosa.feature.rms(y=y_vocals, frame_length=2048, hop_length=hop)[0]
    rms_thresh = float(np.percentile(rms, 30)) if rms.size else 0.0
    rms_thresh = max(rms_thresh, float(np.max(rms)) * 0.05)

    f0, voiced_flag, voiced_prob = librosa.pyin(
        y_vocals,
        fmin=float(librosa.note_to_hz("B1")),   # ~61.7 Hz
        fmax=float(librosa.note_to_hz("C6")),   # ~1046.5 Hz
        sr=sr,
        frame_length=2048,
        hop_length=hop,
    )
    n = min(len(f0), len(rms))
    f0 = f0[:n]
    voiced_flag = voiced_flag[:n]
    voiced_prob = voiced_prob[:n]
    active = (rms[:n] >= rms_thresh) & (~np.isnan(f0)) & (voiced_flag | (voiced_prob >= 0.15))
    f0_clean = np.where(active, f0, np.nan)

    # Bridge tiny 1-2 frame dropouts (< 60 ms) caused by consonants so the melody line stays continuous
    idx = np.arange(n)
    valid = ~np.isnan(f0_clean)
    if np.sum(valid) > 2:
        interp = np.interp(idx, idx[valid], f0_clean[valid])
        dist = np.min(np.abs(idx[:, None] - idx[valid][None, :]), axis=1)
        f0_clean = np.where(dist <= 2, interp, np.nan)

    times = librosa.frames_to_time(np.arange(n), sr=sr, hop_length=hop)
    return times, f0_clean, voiced_prob


def _estimate_key(
    chroma_harm: np.ndarray,
    f0_voiced: np.ndarray,
    chords: dict | None = None,
) -> dict:
    """Combine harmonic chroma, vocal pitch distribution, and chord roots to detect the Western Key."""
    # 1. Pitch-class energy from harmonic accompaniment (12,)
    chroma_mean = chroma_harm.mean(axis=1)
    chroma_norm = chroma_mean / (chroma_mean.sum() + 1e-9)

    # 2. Pitch-class histogram from voiced vocal f0 (12,)
    if len(f0_voiced) > 0:
        midi = librosa.hz_to_midi(f0_voiced)
        pc_vocal, _ = np.histogram(np.mod(np.round(midi), 12), bins=np.arange(13), density=True)
    else:
        pc_vocal = np.zeros(12)

    # 3. Diatonic chord-family support (I, IV, V, vi in Major; i, iv, v, bVI, bVII in Minor)
    chord_shares: dict[str, float] = {}
    if chords:
        for c in chords.get("top_chords", []):
            chord_shares[c["chord"]] = float(c["share"])

    best_key = None
    best_score = -1e9
    candidates = []
    for i, note in enumerate(PITCH_CLASSES):
        rot_maj = np.roll(_KS_MAJOR, i)
        rot_min = np.roll(_KS_MINOR, i)
        corr_maj = float(np.corrcoef(chroma_norm, rot_maj)[0, 1])
        corr_min = float(np.corrcoef(chroma_norm, rot_min)[0, 1])

        # Root (1), Perfect 5th (5), and Perfect 4th (4) prominence in vocal & accompaniment
        root_fifth_vocal = float(1.2 * pc_vocal[i] + 0.5 * pc_vocal[(i + 7) % 12] + 0.3 * pc_vocal[(i + 5) % 12])
        root_fifth_harm = float(1.2 * chroma_norm[i] + 0.5 * chroma_norm[(i + 7) % 12] + 0.3 * chroma_norm[(i + 5) % 12])

        # Diatonic chord progression support for Major key (I, IV, V, vi, ii) vs Minor key (i, iv, v, bVI, bVII)
        maj_chords = (
            1.0 * chord_shares.get(PITCH_CLASSES[i], 0.0)
            + 0.7 * chord_shares.get(PITCH_CLASSES[(i + 5) % 12], 0.0)
            + 0.7 * chord_shares.get(PITCH_CLASSES[(i + 7) % 12], 0.0)
            + 0.7 * chord_shares.get(f"{PITCH_CLASSES[(i + 9) % 12]}m", 0.0)
            + 0.4 * chord_shares.get(f"{PITCH_CLASSES[(i + 2) % 12]}m", 0.0)
        )
        min_chords = (
            1.0 * chord_shares.get(f"{PITCH_CLASSES[i]}m", 0.0)
            + 0.7 * chord_shares.get(f"{PITCH_CLASSES[(i + 5) % 12]}m", 0.0)
            + 0.6 * chord_shares.get(f"{PITCH_CLASSES[(i + 7) % 12]}m", 0.0)
            + 0.7 * chord_shares.get(PITCH_CLASSES[(i + 8) % 12], 0.0)
            + 0.7 * chord_shares.get(PITCH_CLASSES[(i + 10) % 12], 0.0)
        )

        score_maj = 0.35 * corr_maj + 0.20 * root_fifth_vocal + 0.20 * root_fifth_harm + 0.25 * maj_chords
        score_min = 0.35 * corr_min + 0.20 * root_fifth_vocal + 0.20 * root_fifth_harm + 0.25 * min_chords

        if score_maj >= score_min:
            mode, score = "Major", score_maj
        else:
            mode, score = "Minor", score_min

        candidates.append({
            "tonic": note,
            "mode": mode,
            "key": f"{note} {mode}",
            "score": round(score, 3),
        })
        if score > best_score:
            best_score = score
            best_key = candidates[-1]

    candidates.sort(key=lambda d: d["score"], reverse=True)
    tonic_idx = PITCH_CLASSES.index(best_key["tonic"])

    # Determine the singer's reference octave for the Root note (in Hz) from median vocal pitch
    if len(f0_voiced) > 0:
        med_midi = float(np.median(librosa.hz_to_midi(f0_voiced)))
        best_oct_midi = round((med_midi - 4 - tonic_idx) / 12.0) * 12 + tonic_idx
        root_hz = float(librosa.midi_to_hz(best_oct_midi))
        root_note_oct = str(librosa.midi_to_note(int(best_oct_midi), unicode=False))
    else:
        root_note_oct = f"{best_key['tonic']}3"
        root_hz = float(librosa.note_to_hz(root_note_oct))

    return {
        "key": best_key["key"],
        "tonic": best_key["tonic"],
        "mode": best_key["mode"],
        "tonic_pc_index": tonic_idx,
        "root_note": root_note_oct,
        "root_hz": round(root_hz, 2),
        "top_candidates": candidates[:3],
    }


def _scale_profile(f0_voiced: np.ndarray, chroma_harm: np.ndarray, tonic_idx: int) -> dict:
    """Compute 12-note / scale-degree usage relative to the key tonic and rank Western scales/modes."""
    if len(f0_voiced) > 0:
        midi = librosa.hz_to_midi(f0_voiced)
        rel_semitones = np.mod(np.round(midi) - tonic_idx, 12).astype(int)
        note_hist, _ = np.histogram(rel_semitones, bins=np.arange(13), density=True)
    else:
        note_hist = np.zeros(12)

    harm_rot = np.roll(chroma_harm.mean(axis=1), -tonic_idx)
    harm_rot = harm_rot / (harm_rot.sum() + 1e-9)

    # Blend vocal pitch-class histogram (70%) and harmonic accompaniment chroma (30%)
    profile = 0.7 * note_hist + 0.3 * harm_rot
    profile = profile / (profile.sum() + 1e-9)

    # Build human-readable labels pairing actual note name + scale degree, e.g. "A (1)", "B (2)", "C# (3)"
    note_labels = [
        f"{PITCH_CLASSES[(tonic_idx + i) % 12]} ({SCALE_DEGREE_LABELS[i]})"
        for i in range(12)
    ]

    scale_scores = []
    for name, intervals in SCALE_TEMPLATES.items():
        mask = np.zeros(12)
        mask[intervals] = 1.0
        in_scale = float(np.sum(profile * mask))
        out_of_scale = float(np.sum(profile * (1.0 - mask)))
        cos = float(np.dot(profile, mask) / (np.linalg.norm(profile) * np.linalg.norm(mask) + 1e-9))
        score = 0.65 * cos + 0.35 * (in_scale - 0.5 * out_of_scale)
        scale_scores.append({
            "scale": name,
            "score": round(score, 3),
            "in_scale_share": round(in_scale, 3),
            "notes": [PITCH_CLASSES[(tonic_idx + i) % 12] for i in intervals],
            "degrees": [SCALE_DEGREE_LABELS[i] for i in intervals],
        })
    scale_scores.sort(key=lambda d: d["score"], reverse=True)

    note_distribution = {
        note_labels[i]: round(float(profile[i]), 3) for i in range(12)
    }
    dominant_notes = [
        note_labels[i] for i in range(12) if profile[i] >= 0.05
    ]
    return {
        "note_distribution": note_distribution,
        "dominant_notes": dominant_notes,
        "scale_candidates": scale_scores[:5],
    }


def _extract_chords(chroma_harm: np.ndarray, sr: int = ANALYSIS_SR, hop: int = HOP_LENGTH, window_s: float = 1.0) -> dict:
    """Estimate Western Major/Minor triad chord timeline over 1-second windows."""
    frames_per_win = max(1, int(round(window_s * sr / hop)))
    n_frames = chroma_harm.shape[1]
    n_wins = n_frames // frames_per_win

    # Global pitch-class distribution acts as a gentle tie-breaker on the triad 3rd
    # during minimalist bass+drum passages where no chordal 3rd is explicitly played
    global_pc = chroma_harm.mean(axis=1)
    global_pc = global_pc / (np.max(global_pc) + 1e-9)

    # Build 24 triad templates (12 Major + 12 Minor)
    templates = []
    names = []
    prior_bias = []
    for i, root in enumerate(PITCH_CLASSES):
        maj = np.zeros(12)
        maj[[i, (i + 4) % 12, (i + 7) % 12]] = [1.0, 0.8, 0.9]
        templates.append(maj / np.linalg.norm(maj))
        names.append(root)
        prior_bias.append(0.08 * float(global_pc[(i + 4) % 12]))

        min_t = np.zeros(12)
        min_t[[i, (i + 3) % 12, (i + 7) % 12]] = [1.0, 0.8, 0.9]
        templates.append(min_t / np.linalg.norm(min_t))
        names.append(f"{root}m")
        prior_bias.append(0.08 * float(global_pc[(i + 3) % 12]))
    T = np.vstack(templates)  # (24, 12)
    prior_vec = np.array(prior_bias)

    raw_chords = []
    win_times = []
    for w in range(n_wins):
        seg = chroma_harm[:, w * frames_per_win : (w + 1) * frames_per_win].mean(axis=1)
        norm = np.linalg.norm(seg)
        if norm < 1e-4:
            raw_chords.append("N")
        else:
            sims = (T @ (seg / norm)) + prior_vec
            raw_chords.append(names[int(np.argmax(sims))])
        win_times.append(round(w * frames_per_win * hop / sr, 2))

    # Merge consecutive identical chords into segments
    segments = []
    for t, ch in zip(win_times, raw_chords):
        if segments and segments[-1]["chord"] == ch:
            segments[-1]["end_s"] = round(t + window_s, 2)
        else:
            segments.append({"start_s": t, "end_s": round(t + window_s, 2), "chord": ch})

    # Top chords by total duration
    totals: dict[str, float] = {}
    for seg in segments:
        if seg["chord"] != "N":
            totals[seg["chord"]] = totals.get(seg["chord"], 0.0) + (seg["end_s"] - seg["start_s"])
    total_dur = sum(totals.values()) or 1.0
    top_chords = [
        {"chord": k, "share": round(v / total_dur, 3)}
        for k, v in sorted(totals.items(), key=lambda kv: kv[1], reverse=True)[:8]
    ]
    return {
        "window_s": window_s,
        "top_chords": top_chords,
        "segments": segments,
    }


def _annotate_chords_with_roman(chords: dict, tonic_idx: int) -> None:
    """Attach Roman numeral function (e.g. 'I', 'IV', 'V', 'vi') to each top chord and segment."""
    for c in chords.get("top_chords", []):
        c["roman"] = _chord_roman(c["chord"], tonic_idx)
        c["label"] = f"{c['chord']} ({c['roman']})"
    for seg in chords.get("segments", []):
        seg["roman"] = _chord_roman(seg["chord"], tonic_idx)


def analyze_melody(paths: SongPaths, force: bool = False) -> dict:
    """Run Western Key detection, vocal pitch tracking, scale/mode ranking, and chord progression analysis."""
    paths.ensure_dirs()
    out_json = paths.features_dir / "melody.json"
    if out_json.exists() and not force:
        print(f"[melody] cached result found for {paths.song_id} - skipping")
        return json.loads(out_json.read_text())

    # 1. Load vocal stem (if separated) or full mix, caching pYIN f0 in vocal_f0.npz
    f0_cache = paths.features_dir / "vocal_f0.npz"
    if f0_cache.exists():
        print(f"[melody] loading cached vocal pitch (pYIN) from {f0_cache.name}...")
        npz = np.load(f0_cache)
        times, f0_hz = npz["times"], npz["f0_hz"]
    else:
        vocal_src = paths.stem("vocals") if paths.stem("vocals").exists() else paths.audio
        print(f"[melody] tracking vocal pitch (pYIN) on {vocal_src.name}...")
        y_vocals = load_mono(vocal_src, ANALYSIS_SR)
        times, f0_hz, _ = _extract_vocal_f0(y_vocals, ANALYSIS_SR, HOP_LENGTH)
        np.savez_compressed(f0_cache, times=times, f0_hz=f0_hz)
    f0_voiced = f0_hz[~np.isnan(f0_hz)]

    # 2. Build balanced harmonic accompaniment signal from chord stems (other + guitar + piano) and bass
    chord_stems = [paths.stem(s) for s in ("other", "guitar", "piano") if paths.stem(s).exists()]
    bass_path = paths.stem("bass")
    if chord_stems and bass_path.exists():
        y_ch = sum(load_mono(p, ANALYSIS_SR) for p in chord_stems)
        y_ba = load_mono(bass_path, ANALYSIS_SR)
        rms_ch = float(np.sqrt(np.mean(y_ch ** 2))) + 1e-9
        rms_ba = float(np.sqrt(np.mean(y_ba ** 2))) + 1e-9
        # Balance chordal stems (60%) and bass stem (40%) so sub-bass-heavy mixes don't drown out triad 3rds
        y_harm = 0.60 * (y_ch / rms_ch) + 0.40 * (y_ba / rms_ba)
    elif chord_stems:
        y_harm = sum(load_mono(p, ANALYSIS_SR) for p in chord_stems)
    else:
        y_mix = load_mono(paths.audio, ANALYSIS_SR)
        y_harm = librosa.effects.harmonic(y_mix)

    print("[melody] computing harmonic chromagram, Western Key, scale degrees, and chords...")
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=ANALYSIS_SR, hop_length=HOP_LENGTH)

    chords = _extract_chords(chroma, ANALYSIS_SR, HOP_LENGTH, window_s=1.0)
    key_info = _estimate_key(chroma, f0_voiced, chords=chords)
    _annotate_chords_with_roman(chords, key_info["tonic_pc_index"])
    scale_info = _scale_profile(f0_voiced, chroma, key_info["tonic_pc_index"])

    # Subsample pitch contour to ~21 Hz (every 2nd frame ~46 ms) for smooth plotting + compact JSON
    step = 2
    min_hz = round(float(np.percentile(f0_voiced, 5)), 1) if len(f0_voiced) else None
    med_hz = round(float(np.median(f0_voiced)), 1) if len(f0_voiced) else None
    max_hz = round(float(np.percentile(f0_voiced, 95)), 1) if len(f0_voiced) else None
    result = {
        "song_id": paths.song_id,
        "key": key_info,
        "vocal_range": {
            "min_hz": min_hz,
            "min_note": str(librosa.hz_to_note(min_hz, unicode=False)) if min_hz else None,
            "median_hz": med_hz,
            "median_note": str(librosa.hz_to_note(med_hz, unicode=False)) if med_hz else None,
            "max_hz": max_hz,
            "max_note": str(librosa.hz_to_note(max_hz, unicode=False)) if max_hz else None,
            "voiced_ratio": round(float(len(f0_voiced) / max(1, len(f0_hz))), 3),
        },
        "scale_profile": scale_info,
        "chords": chords,
        "pitch_contour": {
            "times_s": [round(float(t), 3) for t in times[::step]],
            "f0_hz": [round(float(f), 2) if not np.isnan(f) else None for f in f0_hz[::step]],
        },
    }

    out_json.write_text(json.dumps(result, indent=2))
    print(f"[melody] Key & Root Note : {key_info['key']} | Root = {key_info['root_note']} ({key_info['root_hz']} Hz)")
    print(f"[melody] Vocal range     : {result['vocal_range']['min_note']} ({min_hz} Hz) to {result['vocal_range']['max_note']} ({max_hz} Hz)")
    print(f"[melody] Dominant notes  : {scale_info['dominant_notes']}")
    top_scales = [(s["scale"], s["score"]) for s in scale_info["scale_candidates"][:3]]
    print(f"[melody] Top scales/modes: {top_scales}")
    top_ch = [(c["label"], c["share"]) for c in chords["top_chords"][:5]]
    print(f"[melody] Top chords      : {top_ch}")
    print(f"[melody] saved {out_json}")
    return result
