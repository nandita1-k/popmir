r"""Phase 1 single-song analysis CLI (`popmir`).

Examples (run from the project root):

    python scripts/analyze_song.py "data/raw/my_song.mp3" --steps separate --model htdemucs_6s
    python scripts/analyze_song.py "data/raw/my_song.mp3" --steps rhythm
    python scripts/analyze_song.py "data/raw/my_song.mp3" --steps plot
    python scripts/analyze_song.py "data/raw/my_song.mp3" --steps melody
    python scripts/analyze_song.py "data/raw/my_song.mp3" --steps structure
    python scripts/analyze_song.py "data/raw/my_song.mp3" --steps instruments

Each step caches its output; use --force to recompute.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from popmir.config import SongPaths

ALL_STEPS = ["separate", "rhythm", "melody", "structure", "instruments", "plot"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", help="path to an audio file (mp3/wav/flac/m4a)")
    ap.add_argument("--song-id", help="override the auto-generated song id")
    ap.add_argument("--steps", default=",".join(ALL_STEPS), help=f"comma list from {ALL_STEPS}")
    ap.add_argument("--model", default="htdemucs", help="htdemucs | htdemucs_ft | htdemucs_6s")
    ap.add_argument("--shifts", type=int, default=1, help="Demucs shift trick (quality vs speed)")
    ap.add_argument("--zoom-start", type=float, default=30.0, help="start (s) of zoomed beat plot")
    ap.add_argument("--zoom-length", type=float, default=15.0)
    ap.add_argument("--force", action="store_true", help="recompute even if cached")
    args = ap.parse_args(argv)

    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    unknown = set(steps) - set(ALL_STEPS)
    if unknown:
        ap.error(f"unknown steps: {unknown}")

    paths = SongPaths.from_audio(args.audio, args.song_id)
    if not paths.audio.exists():
        ap.error(f"file not found: {paths.audio}")
    print(f"song_id = {paths.song_id}\naudio   = {paths.audio}")

    rhythm = None
    if "separate" in steps:
        from popmir.separation import separate, stem_energy_report
        stems = separate(paths, model_name=args.model, shifts=args.shifts, force=args.force)
        print("[separate] energy share per stem:", stem_energy_report(stems))

    if "rhythm" in steps:
        from popmir.rhythm import analyze_rhythm
        rhythm = analyze_rhythm(paths, force=args.force)

    melody = None
    if "melody" in steps:
        from popmir.melody import analyze_melody
        from popmir.visualize import plot_melody
        melody = analyze_melody(paths, force=args.force)
        plot_melody(paths, melody)

    structure = None
    if "structure" in steps:
        from popmir.structure import analyze_structure
        from popmir.visualize import plot_structure
        structure = analyze_structure(paths, force=args.force)
        plot_structure(paths, structure)

    instruments = None
    if "instruments" in steps:
        from popmir.instruments import analyze_instruments
        from popmir.visualize import plot_instruments
        instruments = analyze_instruments(paths, force=args.force)
        plot_instruments(paths, instruments, structure)

    if "plot" in steps:
        from popmir.visualize import plot_instruments, plot_melody, plot_overview, plot_structure, plot_zoom
        if rhythm is None:
            rj = paths.features_dir / "rhythm.json"
            rhythm = json.loads(rj.read_text()) if rj.exists() else None
        if melody is None:
            mj = paths.features_dir / "melody.json"
            melody = json.loads(mj.read_text()) if mj.exists() else None
        if structure is None:
            sj = paths.features_dir / "structure.json"
            structure = json.loads(sj.read_text()) if sj.exists() else None
        if instruments is None:
            ij = paths.features_dir / "instruments.json"
            instruments = json.loads(ij.read_text()) if ij.exists() else None
        plot_overview(paths, rhythm)
        if rhythm:
            plot_zoom(paths, rhythm, start=args.zoom_start, length=args.zoom_length)
        else:
            print("[plot] no rhythm.json yet - run --steps rhythm for beat plots")
        if melody:
            plot_melody(paths, melody)
        if structure:
            plot_structure(paths, structure)
        if instruments:
            plot_instruments(paths, instruments, structure)

    print("\nOutputs:")
    for d in (paths.stems_dir, paths.features_dir, paths.figures_dir):
        if d.exists():
            for f in sorted(d.iterdir()):
                print(f"  {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
