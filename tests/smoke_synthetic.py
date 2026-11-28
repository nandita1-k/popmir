"""Smoke test: synthesise a 30 s clip at a known tempo, then check the rhythm step recovers it.

    python tests/smoke_synthetic.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from popmir.audio_io import save_wav
from popmir.config import RAW_DIR, SongPaths

BPM, SR, DUR = 100.0, 44_100, 30.0


def synth() -> np.ndarray:
    t = np.arange(int(SR * DUR)) / SR
    y = np.zeros_like(t)
    beat = 60.0 / BPM
    for i, bt in enumerate(np.arange(0, DUR, beat)):
        n = int(bt * SR)
        k = np.arange(int(0.15 * SR))
        kick = np.sin(2 * np.pi * (60 + 80 * np.exp(-k / 800)) * k / SR) * np.exp(-k / 2500)
        amp = 1.0 if i % 4 == 0 else 0.6                    # accent on beat 1 of each bar
        y[n:n + len(k)] += amp * kick[: len(y) - n]
    y += 0.08 * np.sin(2 * np.pi * 138.6 * t)
    notes = [277.2, 311.1, 349.2, 370.0, 415.3, 370.0, 349.2, 311.1]
    for j, f in enumerate(notes * 8):
        s, e = int(j * beat * SR), int((j + 1) * beat * SR)
        if s >= len(y):
            break
        seg = t[s:e] - t[s]
        y[s:e] += 0.15 * np.sin(2 * np.pi * f * seg) * np.minimum(1, seg * 20)
    return np.stack([y, y]) / np.max(np.abs(y)) * 0.9


def main() -> int:
    path = RAW_DIR / "_synthetic_100bpm.wav"
    save_wav(path, synth(), SR)
    paths = SongPaths.from_audio(path)

    if "--separate" in sys.argv:
        from popmir.separation import separate, stem_energy_report
        print(stem_energy_report(separate(paths, force=True)))

    from popmir.rhythm import analyze_rhythm
    from popmir.visualize import plot_overview, plot_zoom

    r = analyze_rhythm(paths, force=True)
    plot_overview(paths, r)
    plot_zoom(paths, r, start=5, length=10)

    est = r["analyses"]["mix"]["tempo_bpm"]
    ok = abs(est - BPM) / BPM < 0.03
    print(f"\nexpected {BPM} BPM, got {est} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
