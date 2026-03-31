import numpy as np
import tensorflow as tf
from music21 import stream, note, chord, tempo, pitch
from modules.data_processor import parse_dataset, prepare_tensors

# --- CONFIGURATION ---
# The famous triplet motif: G#3, C#4, E4 ...
# We repeat it 4 times (Standard 1st measure of Moonlight Sonata)
MOONLIGHT_SEQ = [56, 61, 64, 56, 61, 64, 56, 61, 64, 56, 61, 64]
OUTPUT_FILE = "moonlight_ai_version.mid"
EMOTION_MODE = "Minor"  # Forcing the 'Sad' rule


def create_minor_triad(root_name, octave=3):
    """
    Creates a Minor Triad (Root, Minor 3rd, Perfect 5th).
    Logic: Minor 3rd is 3 semitones above root.
    """
    try:
        # 1. Root
        root_n = note.Note(f"{root_name}{octave}")

        # 2. Intervals for MINOR Chord
        # Minor 3rd = +3 semitones (e.g., C -> Eb)
        # Perfect 5th = +7 semitones (e.g., C -> G)
        third_n = root_n.transpose(3)
        fifth_n = root_n.transpose(7)

        # 3. Create Chord
        my_chord = chord.Chord([root_n, third_n, fifth_n])
        my_chord.quarterLength = 2.0  # Sustain the chord longer (Atmospheric)
        return my_chord
    except:
        return note.Rest(quarterLength=2.0)


# --- MAIN EXECUTION ---
print("--- 🌙 GENERATING MOONLIGHT SONATA (AI VER.) ---")

# 1. Load Brain
print("1. Loading Model...")
notes, chords = parse_dataset("data/")
_, _, n_vocab, c_vocab, unique_chords = prepare_tensors(notes, chords)
model = tf.keras.models.load_model('harmonizer_model.h5')

# 2. Setup Score
score = stream.Score()
score.insert(0, tempo.MetronomeMark(number=50))  # Slow Adagio tempo

melody_part = stream.Part()
melody_part.id = 'Triplets'
harmony_part = stream.Part()
harmony_part.id = 'Deep Bass'

print("2. Harmonizing...")

# We change chord only once every 3 notes (Every triplet group)
# Harmonic Rhythm: 1 Chord per beat
GROUP_SIZE = 3

for i in range(0, len(MOONLIGHT_SEQ), GROUP_SIZE):

    # Get the triplet (e.g., G#, C#, E)
    triplet_group = MOONLIGHT_SEQ[i: i + GROUP_SIZE]

    # A. WRITE MELODY (The Rippling Triplets)
    for note_val in triplet_group:
        n = note.Note(note_val)
        n.quarterLength = 1 / 3  # Triplet timing (approximate for MIDI)
        melody_part.append(n)

    # B. PREDICT CHORD (Based on the first note of the group)
    # The AI looks at G#3 (56) and decides the harmony
    strong_note = triplet_group[0]
    safe_idx = strong_note % n_vocab
    input_tensor = np.array([[safe_idx]])

    prediction = model.predict(input_tensor, verbose=0)
    pred_root = unique_chords[np.argmax(prediction)]

    # C. APPLY "SAD" RULE (Symbolic Critic)
    # Even if AI predicts Major, we force it to Minor to match the song's mood
    print(f"   Triplet {triplet_group} -> AI Root: {pred_root} | Rule: Force {EMOTION_MODE}")

    chord_obj = create_minor_triad(pred_root, octave=2)  # Low octave for dramatic bass
    chord_obj.quarterLength = 1.0  # Held for the duration of the triplet
    harmony_part.append(chord_obj)

# 3. Save
score.append(melody_part)
score.append(harmony_part)
score.write('midi', fp=OUTPUT_FILE)
print(f"✅ DONE! Saved to '{OUTPUT_FILE}'")