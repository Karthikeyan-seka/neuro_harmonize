import os
import glob
import numpy as np
import music21
from music21 import converter, instrument, note, chord


def parse_dataset(data_folder):
    """
    Parses all MIDI files in the data folder and extracts (Melody, Chord) pairs.
    """
    all_melody_notes = []
    all_chords = []

    files = glob.glob(os.path.join(data_folder, "*.mid"))
    print(f"Found {len(files)} MIDI files. Parsing...")

    for file in files[:10]:  # LIMIT to 10 files for fast testing during dev
        try:
            midi = converter.parse(file)
            print(f"Parsing {os.path.basename(file)}...")

            # 1. Extract parts (Assume Top Part = Melody, Others = Harmony)
            try:
                parts = instrument.partitionByInstrument(midi)
                melody_part = parts.parts[0]  # Top staff
                chord_part = parts.parts[1] if len(parts) > 1 else parts.parts[0]
            except:
                melody_part = midi.flat

            # 2. Align Notes to Chords
            # We iterate through melody notes and find what chord is playing at that time
            melody_notes = melody_part.flat.notes
            chord_objects = chord_part.flat.getElementsByClass(chord.Chord)

            for n in melody_notes:
                if isinstance(n, note.Note):
                    # Find chord at this offset
                    current_chord = chord_objects.getElementsByOffset(n.offset)

                    if len(current_chord) > 0:
                        # Success: Found a pair
                        # Input: Melody Note (MIDI Number, e.g., 60)
                        all_melody_notes.append(n.pitch.midi)

                        # Target: Chord Root + Quality (e.g., "C Major")
                        # Simplification: We just take the root for now to prove it works
                        root_name = current_chord[0].root().name
                        all_chords.append(root_name)  # e.g., "C", "G", "F#"

        except Exception as e:
            print(f"Error parsing {file}: {e}")

    return all_melody_notes, all_chords


def prepare_tensors(notes, chords):
    """
    Converts lists of notes/chords into format for LSTM
    """
    # 1. Create Vocabularies
    unique_notes = sorted(set(notes))
    unique_chords = sorted(set(chords))

    note_to_int = {n: i for i, n in enumerate(unique_notes)}
    chord_to_int = {c: i for i, c in enumerate(unique_chords)}

    # 2. Convert to Integers
    X = np.array([note_to_int[n] for n in notes])
    y = np.array([chord_to_int[c] for c in chords])

    return X, y, len(unique_notes), len(unique_chords), unique_chords