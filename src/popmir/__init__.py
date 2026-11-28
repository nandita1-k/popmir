"""popmir - Music Information Retrieval toolkit for Western / Pop music.

Each analysis step lives in its own module and can be re-run independently:

    separation  -> stems (vocals / drums / bass / guitar / piano / other)
    rhythm      -> tempo, beats, local tempo curve, click track
    melody      -> Western key, root note, vocal pitch contour, scale/mode profile, chords
    structure   -> Self-Similarity Matrix (SSM), Foote novelty, Western section segmentation
    instruments -> 11-layer Western instrument & production timeline + orchestration matrix
    visualize   -> waveform, spectrogram, beat grid, melody, structure, and instrument plots
"""

__version__ = "0.1.0"
