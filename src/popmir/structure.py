"""Step 5 - Western Song Structure Segmentation:
Segments a song into Intro, Verse, Pre-Chorus, Chorus, Bridge, and Outro with timestamps,
detects repeated sections from a Self-Similarity Matrix (SSM) and stem energy dynamics,
and saves features/<song_id>/structure.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter
from scipy.signal import find_peaks
from scipy.spatial.distance import cdist

from .audio_io import load_mono
from .config import ANALYSIS_SR, HOP_LENGTH, SongPaths


def _checkerboard_kernel(M: int) -> np.ndarray:
    """2D Gaussian-tapered checkerboard kernel of half-width M for Foote novelty detection."""
    g = np.outer(np.hanning(2 * M + 1), np.hanning(2 * M + 1))
    signs = np.ones((2 * M + 1, 2 * M + 1))
    signs[:M, M + 1 :] = -1.0
    signs[M + 1 :, :M] = -1.0
    signs[M, :] = 0.0
    signs[:, M] = 0.0
    K = g * signs
    return K / (np.sum(np.abs(K)) + 1e-9)


def _foote_novelty(S: np.ndarray, kernel_half_frames: int = 16) -> np.ndarray:
    """Slide a checkerboard kernel along the main diagonal of self-similarity matrix S."""
    N = S.shape[0]
    M = min(kernel_half_frames, max(2, N // 6))
    K = _checkerboard_kernel(M)
    pad = np.pad(S, M, mode="edge")
    nov = np.zeros(N, dtype=float)
    for i in range(N):
        patch = pad[i : i + 2 * M + 1, i : i + 2 * M + 1]
        nov[i] = max(0.0, float(np.sum(patch * K)))
    if nov.max() > 0:
        nov = nov / nov.max()
    return nov


def _resample_to_grid(feat: np.ndarray, grid_frames: int) -> np.ndarray:
    """Average a (d, n_frames) feature matrix into regular `grid_frames` buckets."""
    d, n = feat.shape
    n_bins = max(1, n // grid_frames)
    trimmed = feat[:, : n_bins * grid_frames].reshape(d, n_bins, grid_frames)
    return trimmed.mean(axis=2)


def analyze_structure(paths: SongPaths, force: bool = False) -> dict:
    """Compute self-similarity matrix, novelty curve, section boundaries, and Western section labels."""
    paths.ensure_dirs()
    out_json = paths.features_dir / "structure.json"
    if out_json.exists() and not force:
        print(f"[structure] cached result found for {paths.song_id} - skipping")
        return json.loads(out_json.read_text())

    sr = ANALYSIS_SR
    hop = HOP_LENGTH
    y_mix = load_mono(paths.audio, sr)
    duration_s = round(len(y_mix) / sr, 2)

    # Use exact frame duration for the ~0.5-second grid so timestamps never drift
    grid_frames = max(1, int(round(0.5 * sr / hop)))
    grid_s = (grid_frames * hop) / sr

    # 1. Harmonic feature: CQT chromagram with time-delay embedding (~4s context)
    chroma = librosa.feature.chroma_cqt(y=y_mix, sr=sr, hop_length=hop)
    chroma_grid = _resample_to_grid(chroma, grid_frames)
    chroma_grid_norm = librosa.util.normalize(chroma_grid, axis=0)
    chroma_stack = librosa.feature.stack_memory(chroma_grid_norm, n_steps=8, delay=1)

    # 2. Timbre feature: top 13 MFCCs
    mfcc = librosa.feature.mfcc(y=y_mix, sr=sr, hop_length=hop, n_mfcc=13)
    mfcc_grid = _resample_to_grid(mfcc, grid_frames)
    mfcc_norm = librosa.util.normalize(mfcc_grid - mfcc_grid.mean(axis=1, keepdims=True), axis=0)

    n_bins = chroma_grid.shape[1]
    grid_times = np.arange(n_bins) * grid_s

    # 3. Stem RMS activity envelopes (both linear and dB) on the exact same grid
    stem_names = ["vocals", "drums", "bass", "other", "guitar", "piano"]
    stem_rms: dict[str, np.ndarray] = {}
    stem_db: dict[str, np.ndarray] = {}
    for sname in stem_names:
        sp = paths.stem(sname)
        if sp.exists():
            ys = load_mono(sp, sr)
            rms = librosa.feature.rms(y=ys, frame_length=2048, hop_length=hop)
            r_grid = _resample_to_grid(rms, grid_frames)[0][:n_bins]
            stem_rms[sname] = r_grid
            db = librosa.amplitude_to_db(r_grid + 1e-7, ref=np.max(r_grid) + 1e-7)
            stem_db[sname] = (np.clip(db, -45.0, 0.0) + 45.0) / 45.0
        else:
            stem_rms[sname] = np.zeros(n_bins)
            stem_db[sname] = np.zeros(n_bins)

    mix_rms_raw = librosa.feature.rms(y=y_mix, frame_length=2048, hop_length=hop)
    mix_rms = _resample_to_grid(mix_rms_raw, grid_frames)[0][:n_bins]

    # Stack normalized dB stem activity vector (captures bass/vocal dropouts and entries cleanly)
    stem_db_mat = np.vstack([stem_db[s] for s in ("vocals", "drums", "bass", "other")])

    # 4. Build Self-Similarity Matrices (cosine similarity)
    sim_chroma = 1.0 - cdist(chroma_stack.T, chroma_stack.T, metric="cosine")
    sim_timbre = 1.0 - cdist(
        np.vstack([mfcc_norm, stem_db_mat * 1.5]).T,
        np.vstack([mfcc_norm, stem_db_mat * 1.5]).T,
        metric="cosine",
    )
    sim_chroma = np.nan_to_num(sim_chroma, nan=0.0)
    sim_timbre = np.nan_to_num(sim_timbre, nan=0.0)

    sim_chroma_smooth = median_filter(sim_chroma, size=(3, 3))
    S = np.clip(0.50 * sim_chroma_smooth + 0.50 * sim_timbre, 0.0, 1.0)
    S = gaussian_filter(S, sigma=1.0)

    # 5. Compute Novelty Curve (combine 6s and 12s checkerboard kernels + stem dB arrangement transitions)
    nov_short = _foote_novelty(S, kernel_half_frames=int(round(6.0 / grid_s)))
    nov_long = _foote_novelty(S, kernel_half_frames=int(round(11.0 / grid_s)))

    # Detect arrangement transitions (e.g., bass dropping out for Pre-Chorus/Bridge or slamming in for Chorus)
    win = max(2, int(round(3.0 / grid_s)))
    stem_change = np.zeros(n_bins)
    for b in range(win, n_bins - win):
        left_mean = stem_db_mat[:, b - win : b].mean(axis=1)
        right_mean = stem_db_mat[:, b : b + win].mean(axis=1)
        # Weight bass and vocals heavily since pop sections toggle bass/vocals at boundaries
        weights = np.array([1.2, 0.8, 1.5, 0.8])
        stem_change[b] = float(np.linalg.norm((right_mean - left_mean) * weights))
    if stem_change.max() > 0:
        stem_change = stem_change / stem_change.max()

    novelty = 0.35 * nov_long + 0.30 * nov_short + 0.35 * stem_change
    novelty = gaussian_filter(novelty, sigma=1.2)
    if novelty.max() > 0:
        novelty = novelty / novelty.max()

    # 6. Pick section boundary peaks (minimum section length ~11 seconds)
    min_dist_bins = int(round(11.5 / grid_s))
    peaks, props = find_peaks(novelty, distance=min_dist_bins, prominence=0.07, height=0.18)

    target_n_bounds = max(7, min(11, int(round(duration_s / 17.5))))
    if len(peaks) > target_n_bounds:
        order = np.argsort(props["prominences"])[::-1][:target_n_bounds]
        peaks = np.sort(peaks[order])

    # Check if there is a short Intro before main vocals/groove settle (~5-9s)
    intro_win_bins = np.arange(int(round(4.5 / grid_s)), min(n_bins, int(round(10.0 / grid_s))))
    if len(intro_win_bins) > 0:
        first_peak_s = (peaks[0] * grid_s) if len(peaks) > 0 else 999.0
        if first_peak_s > 13.0:
            intro_bin = int(intro_win_bins[np.argmax(novelty[intro_win_bins])])
            if novelty[intro_bin] >= 0.15:
                peaks = np.sort(np.append(peaks, intro_bin))

    # Filter out any boundary too close (< 4.5s) to 0 or duration_s, and enforce min 8s spacing
    clean_bins = [0]
    for p in peaks:
        t_p = p * grid_s
        if t_p < 4.5 or (duration_s - t_p) < 6.0:
            continue
        if (t_p - clean_bins[-1] * grid_s) < 8.5:
            continue
        clean_bins.append(int(p))
    clean_bins.append(n_bins)

    # 7. Load melody.json if available for vocal pitch and chord context per section
    melody_path = paths.features_dir / "melody.json"
    melody_data = json.loads(melody_path.read_text()) if melody_path.exists() else None
    pitch_t = np.array(melody_data["pitch_contour"]["times_s"]) if melody_data else np.array([])
    pitch_f0 = (
        np.array([np.nan if v is None else float(v) for v in melody_data["pitch_contour"]["f0_hz"]])
        if melody_data
        else np.array([])
    )
    chord_segs = melody_data["chords"]["segments"] if melody_data else []

    # 8. Compute per-segment descriptors
    vocal_max = float(np.max(stem_rms["vocals"])) + 1e-9
    vocal_rel = stem_rms["vocals"] / vocal_max
    raw_sections = []
    for idx in range(len(clean_bins) - 1):
        b0, b1 = clean_bins[idx], clean_bins[idx + 1]
        t0 = 0.0 if idx == 0 else round(b0 * grid_s, 1)
        t1 = duration_s if idx == len(clean_bins) - 2 else round(min(duration_s, b1 * grid_s), 1)
        dur = round(t1 - t0, 1)

        seg_mix = float(np.mean(mix_rms[b0:b1]))
        seg_voc = float(np.mean(stem_rms["vocals"][b0:b1]))
        seg_drm = float(np.mean(stem_rms["drums"][b0:b1]))
        seg_bas = float(np.mean(stem_rms["bass"][b0:b1]))
        seg_oth = float(np.mean(stem_rms["other"][b0:b1]))
        voc_active = float(np.mean(vocal_rel[b0:b1] >= 0.18))

        med_pitch_hz = None
        high_pitch_hz = None
        if len(pitch_t) > 0:
            m = (pitch_t >= t0) & (pitch_t <= t1) & (~np.isnan(pitch_f0))
            if np.any(m):
                med_pitch_hz = round(float(np.median(pitch_f0[m])), 1)
                high_pitch_hz = round(float(np.percentile(pitch_f0[m], 85)), 1)

        ch_counts: dict[str, float] = {}
        for cs in chord_segs:
            ov = max(0.0, min(t1, cs["end_s"]) - max(t0, cs["start_s"]))
            if ov > 0 and cs["chord"] != "N":
                lbl = f"{cs['chord']} ({cs.get('roman', '')})" if cs.get("roman") else cs["chord"]
                ch_counts[lbl] = ch_counts.get(lbl, 0.0) + ov
        top_seg_chords = [k for k, _ in sorted(ch_counts.items(), key=lambda kv: kv[1], reverse=True)[:3]]

        raw_sections.append({
            "index": idx,
            "b0": b0,
            "b1": b1,
            "start_s": t0,
            "end_s": t1,
            "duration_s": dur,
            "mix_rms": seg_mix,
            "vocals_rms": seg_voc,
            "drums_rms": seg_drm,
            "bass_rms": seg_bas,
            "other_rms": seg_oth,
            "vocal_active_ratio": round(voc_active, 3),
            "median_vocal_hz": med_pitch_hz,
            "high_vocal_hz": high_pitch_hz,
            "chroma_vec": chroma_grid_norm[:, b0:b1].mean(axis=1),
            "top_chords": top_seg_chords,
        })

    max_mix = max((s["mix_rms"] for s in raw_sections), default=1.0) or 1.0
    max_voc = max((s["vocals_rms"] for s in raw_sections), default=1.0) or 1.0
    max_bas = max((s["bass_rms"] for s in raw_sections), default=1.0) or 1.0
    max_drm = max((s["drums_rms"] for s in raw_sections), default=1.0) or 1.0
    max_f0 = max((s["high_vocal_hz"] or 0.0 for s in raw_sections), default=440.0) or 440.0
    min_f0 = min((s["median_vocal_hz"] or 440.0 for s in raw_sections), default=220.0) or 220.0

    n_sec = len(raw_sections)
    sec_sim = np.eye(n_sec)
    for i in range(n_sec):
        for j in range(i + 1, n_sec):
            vi = raw_sections[i]["chroma_vec"]
            vj = raw_sections[j]["chroma_vec"]
            c_sim = float(np.dot(vi, vj) / (np.linalg.norm(vi) * np.linalg.norm(vj) + 1e-9))
            block = S[raw_sections[i]["b0"] : raw_sections[i]["b1"], raw_sections[j]["b0"] : raw_sections[j]["b1"]]
            b_sim = float(np.percentile(block, 80)) if block.size else 0.0
            sec_sim[i, j] = sec_sim[j, i] = 0.55 * c_sim + 0.45 * b_sim

    for i, s in enumerate(raw_sections):
        s["energy_norm"] = round(s["mix_rms"] / max_mix, 3)
        s["vocals_norm"] = round(s["vocals_rms"] / max_voc, 3)
        s["bass_norm"] = round(s["bass_rms"] / max_bas, 3)
        s["drums_norm"] = round(s["drums_rms"] / max_drm, 3)
        others = [sec_sim[i, j] for j in range(n_sec) if abs(i - j) >= 1]
        s["repetition_score"] = round(float(np.max(others)) if others else 0.0, 3)
        f0_val = s["high_vocal_hz"] or min_f0
        s["pitch_norm"] = round((f0_val - min_f0) / max(1.0, max_f0 - min_f0), 3)
        # Chorus score requires BOTH high overall energy AND strong bass + drums + vocals
        s["chorus_score"] = round(
            0.25 * s["energy_norm"]
            + 0.30 * s["bass_norm"]
            + 0.15 * s["drums_norm"]
            + 0.15 * s["vocals_norm"]
            + 0.15 * s["pitch_norm"],
            3,
        )

    # 9. Assign Western structural roles: Intro, Verse, Pre-Chorus, Chorus, Bridge, Outro
    roles = [""] * n_sec
    if n_sec >= 1 and raw_sections[0]["start_s"] == 0.0 and (
        raw_sections[0]["duration_s"] <= 11.0 or raw_sections[0]["vocals_norm"] < 0.65
    ):
        roles[0] = "Intro"

    if n_sec >= 2 and (
        raw_sections[-1]["energy_norm"] < 0.70
        or raw_sections[-1]["vocals_norm"] < 0.50
        or raw_sections[-1]["duration_s"] <= 15.0
    ):
        roles[-1] = "Outro"

    # Identify Chorus sections: must have strong bass (>= 0.65), high energy (>= 0.80), and strong vocals
    interior = [i for i in range(n_sec) if roles[i] == ""]
    if interior:
        anchor_chorus = max(interior, key=lambda i: raw_sections[i]["chorus_score"])
        anchor_score = raw_sections[anchor_chorus]["chorus_score"]
        for i in interior:
            s = raw_sections[i]
            # First full vocal section after Intro (starting < 20s) is Verse 1, not Chorus
            if s["start_s"] < 20.0:
                continue
            if (
                s["bass_norm"] >= 0.65
                and s["energy_norm"] >= 0.80
                and s["vocals_norm"] >= 0.58
                and s["chorus_score"] >= anchor_score * 0.78
            ):
                roles[i] = "Chorus"

    # If two adjacent sections were both marked Chorus before 90s (e.g. Chorus 1 followed immediately
    # by Verse 2 which also has high bass), check which one has higher vocal energy/pitch:
    # in pop form (Verse 1 -> Pre-Chorus 1 -> Chorus 1 -> Verse 2 -> Pre-Chorus 2 -> Chorus 2),
    # the section immediately after Chorus 1 and before Pre-Chorus 2 is Verse 2!
    for i in range(1, n_sec - 1):
        if roles[i - 1] == "Chorus" and roles[i] == "Chorus":
            # If the next section (i+1) has a bass drop (Pre-Chorus 2) or leads into another Chorus,
            # then section i is Verse 2!
            if (i + 1 < n_sec and raw_sections[i + 1]["bass_norm"] < 0.65) or (
                raw_sections[i]["vocals_norm"] < raw_sections[i - 1]["vocals_norm"]
            ):
                roles[i] = "Verse"

    # Identify Bridge: occurs after at least 2 Choruses (or after 52% of song duration) and before final Chorus
    chorus_indices = [i for i, r in enumerate(roles) if r == "Chorus"]
    if len(chorus_indices) >= 2:
        last_chorus = chorus_indices[-1]
        prev_chorus = chorus_indices[-2]
        for i in range(prev_chorus + 1, last_chorus):
            if roles[i] == "" and raw_sections[i]["start_s"] >= 0.50 * duration_s:
                roles[i] = "Bridge"

    # Identify Pre-Chorus vs Verse for remaining unlabeled sections
    for i in range(n_sec):
        if roles[i] != "":
            continue
        next_is_chorus = (i + 1 < n_sec) and (roles[i + 1] == "Chorus")
        bass_drop = raw_sections[i]["bass_norm"] < 0.65
        after_verse = (i - 1 >= 0) and (roles[i - 1] == "Verse")
        if next_is_chorus and (bass_drop or after_verse):
            roles[i] = "Pre-Chorus"
        elif raw_sections[i]["start_s"] >= 0.52 * duration_s and not any(r == "Bridge" for r in roles):
            roles[i] = "Bridge"
        else:
            roles[i] = "Verse"

    # Number repeated occurrences (Verse 1, Verse 2, Pre-Chorus 1, Pre-Chorus 2, Chorus 1, Chorus 2, Chorus 3)
    role_totals: dict[str, int] = {}
    for r in roles:
        role_totals[r] = role_totals.get(r, 0) + 1

    role_counts: dict[str, int] = {}
    sections_out = []
    for i, s in enumerate(raw_sections):
        base_role = roles[i]
        role_counts[base_role] = role_counts.get(base_role, 0) + 1
        label = f"{base_role} {role_counts[base_role]}" if role_totals[base_role] > 1 else base_role

        best_match_idx = None
        best_match_sim = -1.0
        for j in range(n_sec):
            if i != j and sec_sim[i, j] > best_match_sim:
                best_match_sim = float(sec_sim[i, j])
                best_match_idx = j

        sections_out.append({
            "index": i + 1,
            "role": base_role,
            "label": label,
            "start_s": s["start_s"],
            "end_s": s["end_s"],
            "duration_s": s["duration_s"],
            "energy_norm": s["energy_norm"],
            "vocals_norm": s["vocals_norm"],
            "bass_norm": s["bass_norm"],
            "drums_norm": s["drums_norm"],
            "vocal_active_ratio": s["vocal_active_ratio"],
            "median_vocal_hz": s["median_vocal_hz"],
            "median_vocal_note": (
                str(librosa.hz_to_note(s["median_vocal_hz"], unicode=False))
                if s["median_vocal_hz"]
                else None
            ),
            "top_chords": s["top_chords"],
            "repetition_score": s["repetition_score"],
            "most_similar_section_index": (best_match_idx + 1) if best_match_idx is not None else None,
            "most_similar_section_similarity": round(best_match_sim, 3) if best_match_idx is not None else None,
        })

    for sec in sections_out:
        m_idx = sec.pop("most_similar_section_index")
        sec["most_similar_section"] = sections_out[m_idx - 1]["label"] if m_idx else None

    repeated_groups: dict[str, list[dict]] = {}
    for sec in sections_out:
        repeated_groups.setdefault(sec["role"], []).append({
            "label": sec["label"],
            "start_s": sec["start_s"],
            "end_s": sec["end_s"],
            "duration_s": sec["duration_s"],
        })

    form_sequence = " -> ".join(sec["label"] for sec in sections_out)
    result = {
        "song_id": paths.song_id,
        "duration_s": duration_s,
        "grid_s": round(grid_s, 4),
        "n_sections": len(sections_out),
        "form_summary": form_sequence,
        "sections": sections_out,
        "repeated_groups": repeated_groups,
        "novelty_curve": {
            "times_s": [round(float(t), 2) for t in grid_times],
            "novelty": [round(float(v), 3) for v in novelty],
            "boundary_times_s": [sec["start_s"] for sec in sections_out[1:]],
        },
        "ssm": {
            "step_s": round(grid_s * 2, 3),
            "matrix": np.round(S[::2, ::2], 3).tolist(),
        },
    }

    out_json.write_text(json.dumps(result, indent=2))
    print(f"[structure] Form ({len(sections_out)} sections): {form_sequence}")
    for sec in sections_out:
        ch_str = ", ".join(sec["top_chords"][:2]) if sec["top_chords"] else "-"
        print(
            f"  {sec['index']:2d}. {sec['label']:14s} | {sec['start_s']:5.1f}s - {sec['end_s']:5.1f}s "
            f"({sec['duration_s']:4.1f}s) | energy={sec['energy_norm']:.2f} bass={sec['bass_norm']:.2f} "
            f"vocals={sec['vocals_norm']:.2f} | chords: {ch_str}"
        )
    print(f"[structure] saved {out_json}")
    return result
