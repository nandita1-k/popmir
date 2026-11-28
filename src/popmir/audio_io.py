"""Audio loading / saving helpers (thin wrappers so every module behaves the same)."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def load_mono(path: str | Path, sr: int) -> np.ndarray:
    """Load as mono float32 at `sr` Hz (used for analysis)."""
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return y


def load_stereo(path: str | Path, sr: int) -> np.ndarray:
    """Load as (2, n_samples) float32 at `sr` Hz (used for separation).

    Mono files are duplicated to two channels because Demucs expects stereo.
    """
    y, _ = librosa.load(str(path), sr=sr, mono=False)
    if y.ndim == 1:
        y = np.stack([y, y])
    elif y.shape[0] > 2:            # 5.1 etc. -> keep front L/R
        y = y[:2]
    return y.astype(np.float32)


def save_wav(path: str | Path, y: np.ndarray, sr: int) -> None:
    """Save mono (n,) or multi-channel (channels, n) audio as 16-bit WAV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = y.T if y.ndim == 2 else y           # soundfile wants (n, channels)
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if peak > 1.0:                              # avoid clipping
        data = data / peak
    sf.write(str(path), data, sr, subtype="PCM_16")


def duration_seconds(path: str | Path) -> float:
    return float(librosa.get_duration(path=str(path)))
