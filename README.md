# PopMIR — Dissecting Pop Song Composition & Production with Audio DSP and Deep Learning

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Demucs v4](https://img.shields.io/badge/Source%20Separation-Demucs%20v4-orange.svg)
![librosa](https://img.shields.io/badge/Audio%20DSP-librosa%200.11-purple.svg)

**PopMIR** is a modular Music Information Retrieval (MIR) pipeline written in Python that reverse-engineers how modern pop songs are composed, arranged, and produced. Given a single stereo audio track, PopMIR separates the mix into 6 isolated instrument stems, extracts rhythm/tempo/meter, estimates the musical key, vocal melody contour, scale degrees, and Roman-numeral chord progression, segments the song's structural form (`Intro`, `Verse`, `Pre-Chorus`, `Chorus`, `Bridge`, `Outro`), and maps an 11-layer instrument orchestration matrix across the entire song.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Raw Stereo Audio<br/>(.mp3 / .wav)"] --> B["Step 1: Source Separation<br/>(Demucs v4 Hybrid Transformer)"]
    B --> C["6 Isolated Stems<br/>vocals, drums, bass,<br/>guitar, piano, other"]
    A --> D["Step 2: Rhythm & Meter<br/>(Tempogram, Beat Tracking,<br/>IBI Steadiness, Click Tracks)"]
    C --> D
    C --> E["Step 4: Melody & Harmony<br/>(pYIN Vocal Pitch, CQT Chroma,<br/>Key, Scale Degrees, Roman Chords)"]
    A --> F["Step 5: Song Structure<br/>(Self-Similarity Matrix, Foote<br/>Checkerboard Novelty, Section Roles)"]
    C --> F
    E --> F
    C --> G["Step 6: 11-Layer Instrument<br/>Sub-Band Timeline &<br/>Producer Orchestration Matrix"]
    F --> G
    D --> H["Step 3 & Visual Dashboards<br/>(overview, zoom_30s, melody_harmony,<br/>structure, instruments .png)"]
    E --> H
    F --> H
    G --> H
```

### Core Modules (`src/popmir/`)

| Module | DSP / ML Technique | Extracted Features & Outputs |
| :--- | :--- | :--- |
| [`separation.py`](src/popmir/separation.py) | Meta **Demucs v4** (`htdemucs_6s` Hybrid Transformer) | 6 isolated stereo WAV stems (`vocals`, `drums`, `bass`, `guitar`, `piano`, `other`) + acoustic energy share per stem (`manifest.json`) |
| [`rhythm.py`](src/popmir/rhythm.py) | Onset-strength envelope, autocorrelation **Tempogram**, dynamic-programming beat tracker | Global BPM, harmonic tempo candidates (`1x`, `2x`, `0.5x`, `2/3x` polyrhythms), beat timestamps, timing steadiness (`IBI CV`), and audible click-track overlays (`rhythm.json`) |
| [`melody.py`](src/popmir/melody.py) | Probabilistic YIN (**pYIN**) fundamental frequency ($f_0$) tracker + **Constant-Q Transform (CQT)** harmonic chromagram + **Krumhansl-Schmuckler** key profiles | Musical Key & Root Note (Hz), vocal range & pitch contour in semitones relative to Root, 12-note scale degree distribution, mode matching (`Ionian`, `Mixolydian`, `Lydian`, `Aeolian`), and 1s Roman-numeral chord progression (`melody.json`) |
| [`structure.py`](src/popmir/structure.py) | Time-lag embedded CQT Chroma + MFCC + 6-stem dB **Self-Similarity Matrix (SSM)** + **Foote Checkerboard Novelty** kernel | Section boundary timestamps, repeated section similarity blocks, and Western pop form labels (`Intro`, `Verse`, `Pre-Chorus`, `Chorus`, `Bridge`, `Outro` in `structure.json`) |
| [`instruments.py`](src/popmir/instruments.py) | 11-band STFT frequency decomposition across separated stems with `-34 dB` mix-bleed gating | 1-second sliding activity timeline for 11 production layers (`Kick Drum`, `Snare/Clap`, `Hi-Hats`, `Sub-Bass`, `Synth Bass`, `Synth Pads`, `Synth Leads`, `Guitar`, `Piano`, `Low-Mid Vocals`, `High/Belt Vocals`) + **Section × Instrument Orchestration Matrix** (`instruments.json`) |
| [`visualize.py`](src/popmir/visualize.py) | `matplotlib` + `librosa.display` | 5 publication-quality visual dashboards per song (`overview.png`, `zoom_30s.png`, `melody_harmony.png`, `structure.png`, `instruments.png`) |

---

## Case Study: Comparing Two Contrasting Pop Productions

To demonstrate how PopMIR reveals different songwriting and production formulas, we analyzed two contrasting tracks from the same pop album (*Lover*):
1. **Track 1 — *"Cruel Summer"*** (`02_cruel_summer`, `178.4s`): A wall-of-sound 80s synth-pop stadium anthem.
2. **Track 2 — *"I Think He Knows"*** (`06_i_think_he_knows`, `173.4s`): A minimalist funk-pop groove built on slap/plucked bass and finger snaps.

### Side-by-Side Quantitative Findings

| Musical & DSP Dimension | Song 1: *Cruel Summer* (`178.4s`) | Song 2: *I Think He Knows* (`173.4s`) |
| :--- | :--- | :--- |
| **Production Style** | Maximalist Wall-of-Sound Synth-Pop | Minimalist Funk-Pop / Slap-Bass & Finger-Snap Groove |
| **6-Stem Energy Share** | `Drums 56.1%`, `Vocals 23.2%`, `Synths 12.9%`, `Bass 7.6%`, `Guitar 0.1%` | **`Bass 78.7%`**, `Drums 12.4%`, `Vocals 6.6%`, `Synths 2.1%`, `Guitar 0.2%` |
| **Tempo & Rhythmic Feel** | **170 BPM** (`172.3` double-time / `86.1` half-time in 4/4) with **`112.3 BPM` (`2/3x`) 3+3+2 tresillo cross-rhythm** | **100 BPM** (`99.4 BPM` in 4/4, `198.8 BPM` 8th-note double-time, `50 BPM` half-time finger-snap verse) |
| **Timing Jitter (`IBI CV`)** | `0.044` (mix) / `0.059` (drums) | `0.019` (mix) / **`0.015` (drums — laser-locked studio grid)** |
| **Key & Reference Root** | **`A Major`** (`Root = A4 / 440.0 Hz`) | **`A# / Bb Major`** (`Root = A#3 / 233.08 Hz`) |
| **Vocal Range & Register Strategy** | `F3 – D5` (`66.6%` voiced; sustained high chest belt centered on `A4`) | `G3 – D5` (`53.1%` voiced; low conversational `A#3–C4` verse leaping **+1 full octave** into `A#4–D5` falsetto chorus) |
| **Scale & Chord Progression** | `Major (Ionian)` / Major Pentatonic (`1–2–3–5–6`); `A (I) 29.2%`, `D (IV) 25.3%`, `F#m (vi) 21.9%`, `C#m (iii) 14.6%`, `E (V) 5.6%` | `Major (Ionian)` (`1–2–3` core); `A# (I) 38.1%`, `Gm (vi) 23.1%`, `D# (IV) 12.7%`, `F (V) 9.8%`, `Dm (iii) 6.4%` |
| **Producer's Arrangement Formula** | Full bass in Verse (`1.00`) → **Bass drops out in Pre-Chorus (`0.03`)** while synths/vocals swell → Bass slams back in on Chorus (`0.82`) | **Zero Kick Drum, Guitar, or Synth Pads for first 38.8s** → Kick + Sub-Bass + Rhythm Guitar explode on Chorus → **Synth Pads & Leads held back until Bridge (`115s`) & final Chorus** |

---

## Visual Dashboards & DSP Walkthrough

### 1. Whole-Song Overview & Stem Activity (`overview.png`)

Compare the waveform and 6-stem activity heatmaps of the two songs:
* In ***Cruel Summer*** (top), the waveform is mastered near `±1.0` throughout, punctuated by two dramatic silence canyons before the first chorus (`0:51`) and the bridge shout (`2:02`), while the `bass` row shows dark purple dropouts during the Pre-Choruses (`0:22–0:35` and `1:08–1:20`).
* In ***I Think He Knows*** (bottom), the waveform looks like a skyline of alternating quiet verses (`±0.4`) and explosive full-volume choruses (`±1.0`), with a 16-second drum-and-bass dropout during the Bridge (`1:56–2:12`).

#### *Cruel Summer* — Overview
![Cruel Summer Overview](reports/figures/02_cruel_summer/overview.png)

#### *I Think He Knows* — Overview
![I Think He Knows Overview](reports/figures/06_i_think_he_knows/overview.png)

---

### 2. 15-Second Beat & Rhythm Microscope (`zoom_30s.png`)

Zooming into `30s–45s` (the transition from Pre-Chorus 1 into Chorus 1):
* In ***Cruel Summer***, the orange `drums` stem reveals repeating **3-hit clusters** (`boom-boom-clap`) every `~1.4s`—the visual time-domain signature of the **3+3+2 tresillo syncopation**.
* In ***I Think He Knows***, from `30s–36s` the orange `drums` stem shows razor-thin spikes on **every second teal beat line** (`1.2s` apart = `50 BPM` finger snaps on beats 2 & 4), followed by a 2.6-second drum pause (`36s–38.6s`), and then the full drum kit hitting on **every single beat line** (`0.6s` apart = `100 BPM`) at `38.6s`.

#### *Cruel Summer* — 15s Beat Microscope (`30s–45s`)
![Cruel Summer Zoom](reports/figures/02_cruel_summer/zoom_30s.png)

#### *I Think He Knows* — 15s Beat Microscope (`30s–45s`)
![I Think He Knows Zoom](reports/figures/06_i_think_he_knows/zoom_30s.png)

---

### 3. Western Melody, Scale Degrees, Vocal Pitch Contour & Roman Chords (`melody_harmony.png`)

* In ***Cruel Summer*** (`A Major`), Panel 2 (`35s–60s`) shows three repeating melodic arches in the chorus hook peaking on the **Perfect 5th `E5 (5)`** and resolving onto the **Root `A4 (1)`**.
* In ***I Think He Knows*** (`A# / Bb Major`), Panel 2 (`35s–60s`) captures the **1-octave falsetto leap** at `37.8s`: the vocal pitch sits on the lower teal root line (`A#3 = 233 Hz`) during the Pre-Chorus (`35s–37.6s`), shoots straight up 12 semitones to the upper teal octave line (`A#4 = 466 Hz`) for the Chorus (`38s–55s`), and drops back down an octave when Verse 2 enters (`59.5s`).

#### *Cruel Summer* — Melody & Harmony
![Cruel Summer Melody and Harmony](reports/figures/02_cruel_summer/melody_harmony.png)

#### *I Think He Knows* — Melody & Harmony
![I Think He Knows Melody and Harmony](reports/figures/06_i_think_he_knows/melody_harmony.png)

---

### 4. Self-Similarity Matrix (SSM) & Song Structure Segmentation (`structure.png`)

Combining time-delay embedded CQT chroma, MFCC timbre, and 6-stem dB transitions into a Self-Similarity Matrix:
* Off-diagonal bright blocks prove mathematically where `Chorus 1`, `Chorus 2`, and `Chorus 3` repeat the same harmonic and timbral material.
* Panel 2 (`Arrangement Dynamics per Section`) contrasts each song's dynamic blueprint: *Cruel Summer* drops the bass out in the Pre-Chorus (`bass = 0.03`) and Bridge (`bass = 0.24`), whereas *I Think He Knows* holds both mix and bass energy low (`0.19–0.27`) across the Intro, Verse, and Pre-Chorus 1 before surging 4× higher (`1.00`) in Chorus 1 and muting the bass completely (`0.00`) in the Bridge.

#### *Cruel Summer* — Song Structure & Self-Similarity Matrix
![Cruel Summer Structure](reports/figures/02_cruel_summer/structure.png)

#### *I Think He Knows* — Song Structure & Self-Similarity Matrix
![I Think He Knows Structure](reports/figures/06_i_think_he_knows/structure.png)

---

### 5. 11-Layer Western Instrument Timeline & Producer's Orchestration Matrix (`instruments.png`)

By splitting the 6 separated stems into 11 frequency-band and register layers and cross-tabulating against the detected structural sections, Panel 3 generates a quantitative **Producer's Orchestration Matrix**:
* In ***I Think He Knows***, the matrix reveals that `Kick Drum` (`0.00`), `Electric Guitar` (`0.00`), `Synth Pads` (`0.00`), and `Synth Leads` (`0.00`) are completely absent for the first `38.8s`; `Electric Guitar` (`0.43–0.48`) switches on exclusively during the Choruses; and `Synth Pads` (`0.80–0.82`) and `Synth Leads` (`0.60–0.67`) are held in reserve for two full minutes until the Bridge (`114.9s`) and final Chorus (`134.4s`)!

#### *Cruel Summer* — 11-Layer Instrument Timeline & Orchestration Matrix
![Cruel Summer Instruments](reports/figures/02_cruel_summer/instruments.png)

#### *I Think He Knows* — 11-Layer Instrument Timeline & Orchestration Matrix
![I Think He Knows Instruments](reports/figures/06_i_think_he_knows/instruments.png)

---

## Repository Structure

```text
popmir/
├── src/popmir/
│   ├── __init__.py
│   ├── config.py          # Paths, sample rates (44.1 kHz separation / 22.05 kHz analysis), cache config
│   ├── audio_io.py        # Mono/stereo loaders and 16-bit PCM WAV export
│   ├── separation.py      # Step 1: Demucs v4 (4-stem / 6-stem) source separation & stem energy report
│   ├── rhythm.py          # Step 2: Tempogram candidates, beat tracking, IBI CV steadiness, click tracks
│   ├── melody.py          # Step 4: pYIN vocal pitch contour, CQT chroma, Key, scale degrees, Roman chords
│   ├── structure.py       # Step 5: Self-Similarity Matrix, Foote novelty, Western section segmentation
│   ├── instruments.py     # Step 6: 11-layer STFT sub-band instrument timeline & orchestration matrix
│   └── visualize.py       # Step 3 & plots: overview, zoom_30s, melody_harmony, structure, instruments
├── scripts/
│   └── analyze_song.py    # Modular CLI runner (--steps separate,rhythm,melody,structure,instruments,plot)
├── notebooks/
│   └── 01_explore_song.py # Interactive VS Code / Jupyter notebook (# %% cells)
├── tests/
│   └── smoke_synthetic.py # Self-contained synthetic 100 BPM test (runs without external MP3s)
├── data/
│   ├── raw/               # Place input .mp3 / .wav files here (git-ignored)
│   ├── stems/             # Separated WAV stems (git-ignored) + manifest.json
│   └── features/          # Extracted JSON feature summaries per song
├── reports/figures/       # Generated PNG visual dashboards per song
├── requirements.txt
├── pyproject.toml
└── LICENSE                # MIT License
```

---

## Getting Started

### 1. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Synthetic Smoke Test (No External MP3 Required)

Verify your installation by synthesizing a 30-second test track at 100.0 BPM and running the rhythm and visualization pipeline:

```bash
python tests/smoke_synthetic.py
```

### 3. Analyze Any Song Step-by-Step

Place an `.mp3` or `.wav` file inside `data/raw/` and run all steps at once or one step at a time:

```bash
# Run individual steps:
python scripts/analyze_song.py "data/raw/my_song.mp3" --steps separate --model htdemucs_6s
python scripts/analyze_song.py "data/raw/my_song.mp3" --steps rhythm
python scripts/analyze_song.py "data/raw/my_song.mp3" --steps plot
python scripts/analyze_song.py "data/raw/my_song.mp3" --steps melody
python scripts/analyze_song.py "data/raw/my_song.mp3" --steps structure
python scripts/analyze_song.py "data/raw/my_song.mp3" --steps instruments

# Or run the full 6-step pipeline in a single command:
python scripts/analyze_song.py "data/raw/my_song.mp3" --model htdemucs_6s
```

---

## License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for full text.

> **Note on Audio Copyright:** No copyrighted `.mp3` or `.wav` audio files are included in this repository. Only the analysis code, extracted numerical JSON metrics, and generated visual charts are committed for educational and research purposes.
