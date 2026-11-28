"""Central paths and per-song folder layout.

Large data (raw audio, stems) lives inside `PROJECT_ROOT / "data"` by default,
or can be overridden via the environment variable POPMIR_DATA.
"""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("POPMIR_DATA", PROJECT_ROOT / "data"))
CACHE_ROOT = PROJECT_ROOT / ".cache"

# Keep all model weights and library caches inside project .cache
os.environ.setdefault("TORCH_HOME", str(CACHE_ROOT / "torch"))
os.environ.setdefault("HF_HOME", str(CACHE_ROOT / "huggingface"))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_ROOT / "matplotlib"))

RAW_DIR = DATA_ROOT / "raw"                # original audio files
STEMS_DIR = DATA_ROOT / "stems"            # <song_id>/<stem>.wav
FEATURES_DIR = DATA_ROOT / "features"      # <song_id>/*.json / *.npz
ANNOTATIONS_DIR = DATA_ROOT / "annotations"  # manual labels (ground truth)
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

# Analysis sample rates
SEPARATION_SR = 44_100   # Demucs models are trained at 44.1 kHz stereo
ANALYSIS_SR = 22_050     # plenty for rhythm/harmony; halves compute cost
HOP_LENGTH = 512         # ~23 ms per frame at 22.05 kHz


def song_id_from_path(path: str | Path) -> str:
    """Stable, filesystem/DB-friendly id from a filename."""
    stem = Path(path).stem
    stem = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode()
    stem = re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_").lower()
    return stem or "song"


@dataclass(frozen=True)
class SongPaths:
    """All input/output locations for one song."""

    song_id: str
    audio: Path

    @classmethod
    def from_audio(cls, audio: str | Path, song_id: str | None = None) -> "SongPaths":
        audio = Path(audio).resolve()
        return cls(song_id=song_id or song_id_from_path(audio), audio=audio)

    @property
    def stems_dir(self) -> Path:
        return STEMS_DIR / self.song_id

    @property
    def features_dir(self) -> Path:
        return FEATURES_DIR / self.song_id

    @property
    def figures_dir(self) -> Path:
        return FIGURES_DIR / self.song_id

    def stem(self, name: str) -> Path:
        return self.stems_dir / f"{name}.wav"

    def ensure_dirs(self) -> None:
        for d in (self.stems_dir, self.features_dir, self.figures_dir):
            d.mkdir(parents=True, exist_ok=True)
