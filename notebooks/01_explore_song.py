# %% [markdown]
# # 01 - Explore One Song (`popmir` Phase 1)
# Run cell by cell in VS Code ("Run Cell" above each `# %%`).
# Each cell calls the same library code as `scripts/analyze_song.py`.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from IPython.display import Audio, Image, display

from popmir.config import RAW_DIR, SongPaths

AUDIO = RAW_DIR / "02 - Cruel Summer.mp3"   # <-- put your song file name here
paths = SongPaths.from_audio(AUDIO)
print(paths.song_id, paths.audio.exists())

# %% Step 1 - source separation (6 stems: vocals, drums, bass, guitar, piano, other)
from popmir.separation import separate, stem_energy_report

stems = separate(paths, model_name="htdemucs_6s")
print(stem_energy_report(stems))

# %% Listen to each stem (use headphones)
for name, p in stems.items():
    print(name)
    display(Audio(str(p)))

# %% Step 2 - rhythm
from popmir.rhythm import analyze_rhythm

rhythm = analyze_rhythm(paths)
for src, r in rhythm["analyses"].items():
    print(src, r["tempo_bpm"], "BPM | candidates:", r["tempo_candidates"], "| IBI CV:", r["ibi_cv"])

# %% Listen: music + click on every detected beat
display(Audio(str(paths.features_dir / "beats_click_mix.wav")))

# %% Step 3 - overview & zoomed beat plots
from popmir.visualize import plot_overview, plot_zoom

display(Image(str(plot_overview(paths, rhythm))))
display(Image(str(plot_zoom(paths, rhythm, start=30, length=15))))

# %% Step 4 - Western melody, key, scale & chord progression
from popmir.melody import analyze_melody
from popmir.visualize import plot_melody

melody = analyze_melody(paths)
display(Image(str(plot_melody(paths, melody))))

# %% Step 5 - Western song structure segmentation (SSM & Foote novelty)
from popmir.structure import analyze_structure
from popmir.visualize import plot_structure

structure = analyze_structure(paths)
display(Image(str(plot_structure(paths, structure))))

# %% Step 6 - 11-layer Western instrument & production orchestration timeline
from popmir.instruments import analyze_instruments
from popmir.visualize import plot_instruments

instruments = analyze_instruments(paths)
display(Image(str(plot_instruments(paths, instruments, structure))))
