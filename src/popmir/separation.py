"""Step 1 - Source separation with Demucs.

Splits a mix into stems. Default model `htdemucs` gives 4 stems:
    vocals, drums, bass, other
`htdemucs_6s` additionally separates guitar and piano.
`htdemucs_ft` is a fine-tuned bag of 4 models: slightly cleaner, ~4x slower.

We call the model directly (instead of the `demucs` CLI) so audio I/O goes
through librosa/soundfile, avoiding torchaudio backend issues on Windows.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .audio_io import load_stereo, save_wav
from .config import SEPARATION_SR, SongPaths


def separate(
    paths: SongPaths,
    model_name: str = "htdemucs",
    shifts: int = 1,
    force: bool = False,
) -> dict[str, Path]:
    """Separate `paths.audio` into stems under `paths.stems_dir`.

    shifts: number of random time-shifts averaged (1 = fast; 5 = cleaner, 5x slower).
    Returns {stem_name: wav_path}. Skips work if stems already exist (unless force).
    """
    from demucs.apply import apply_model        # imported lazily: heavy
    from demucs.pretrained import get_model

    paths.ensure_dirs()
    manifest = paths.stems_dir / "manifest.json"
    if manifest.exists() and not force:
        info = json.loads(manifest.read_text())
        resolved = {k: paths.stem(k) if paths.stem(k).exists() else Path(v) for k, v in info["stems"].items()}
        if info.get("model") == model_name and all(p.exists() for p in resolved.values()):
            print(f"[separate] cached stems found for {paths.song_id} - skipping")
            return resolved

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[separate] model={model_name} device={device} shifts={shifts}")

    model = get_model(model_name)               # downloads weights on first use (~80 MB)
    model.eval()
    sr = getattr(model, "samplerate", SEPARATION_SR)

    wav = torch.from_numpy(load_stereo(paths.audio, sr))       # (2, n)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    wav = (wav - mean) / std                                    # same normalisation as demucs CLI

    t0 = time.time()
    with torch.no_grad():
        sources = apply_model(
            model, wav[None], device=device, shifts=shifts,
            split=True, overlap=0.25, progress=True,
        )[0]                                                    # (n_sources, 2, n)
    sources = sources * std + mean
    elapsed = time.time() - t0

    out: dict[str, Path] = {}
    for name, src in zip(model.sources, sources):
        p = paths.stem(name)
        save_wav(p, src.cpu().numpy(), sr)
        out[name] = p

    manifest.write_text(json.dumps({
        "song_id": paths.song_id,
        "source_audio": f"data/raw/{paths.audio.name}",
        "model": model_name,
        "shifts": shifts,
        "samplerate": sr,
        "device": device,
        "seconds": round(elapsed, 1),
        "stems": {k: f"data/stems/{paths.song_id}/{v.name}" for k, v in out.items()},
    }, indent=2))
    print(f"[separate] done in {elapsed:.0f}s -> {paths.stems_dir}")
    return out


def stem_energy_report(stems: dict[str, Path], sr: int = 22_050) -> dict[str, float]:
    """Share of total energy per stem - a quick sanity check of the separation."""
    from .audio_io import load_mono

    energy = {name: float(np.sum(load_mono(p, sr) ** 2)) for name, p in stems.items()}
    total = sum(energy.values()) or 1.0
    return {k: round(v / total, 3) for k, v in energy.items()}
