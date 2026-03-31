import numpy as np
import tensorflow as tf
from music21 import stream, note, chord, tempo, pitch
from modules.data_processor import parse_dataset, prepare_tensors

# --- CONFIGURATION ---
MELODY_SEQ = [60, 60, 67, 67, 69, 69, 67]  # Twinkle Twinkle
OUTPUT_FILE = "smooth_demo.mid"
NOTES_PER_CHORD = 2  # Change chord every 2 melody notes (Half Note feel)


def create_major_triad(root_name, duration_value):
    """Creates a chord that lasts for 'duration_value' beats."""
    try:
        root_n = note.Note(f"{root_name}3")
        third_n = root_n.transpose(4)  # Major 3rd
        fifth_n = root_n.transpose(7)  # Perfect 5th

        my_chord = chord.Chord([root_n, third_n, fifth_n])
        my_chord.quarterLength = duration_value
        return my_chord
    except:
        return note.Rest(quarterLength=duration_value)


# --- MAIN EXECUTION ---
print("--- 🎧 GENERATING SMOOTH MIDI ---")

# 1. Load Brain
notes, chords = parse_dataset("data/")
_, _, n_vocab, c_vocab, unique_chords = prepare_tensors(notes, chords)
model = tf.keras.models.load_model('harmonizer_model.h5')

# 2. Setup Score
score = stream.Score()
score.insert(0, tempo.MetronomeMark(number=100))
melody_part = stream.Part()
harmony_part = stream.Part()

print("2. Harmonizing with Harmonic Rhythm...")

# --- THE NEW LOGIC ---
# We iterate in steps of 2 (0, 2, 4...)
for i in range(0, len(MELODY_SEQ), NOTES_PER_CHORD):

    # 1. Get the Melody Segment (e.g., [60, 60])
    segment = MELODY_SEQ[i: i + NOTES_PER_CHORD]

    # 2. Add Melody Notes to Track (One by one)
    for note_val in segment:
        n = note.Note(note_val)
        n.quarterLength = 1.0  # Each melody note is short (1 beat)
        melody_part.append(n)

    # 3. Predict Chord based ONLY on the first note (Strong Beat)
    strong_beat_note = segment[0]
    safe_idx = strong_beat_note % n_vocab
    input_tensor = np.array([[safe_idx]])

    prediction = model.predict(input_tensor, verbose=0)
    pred_root = unique_chords[np.argmax(prediction)]

    # 4. Add ONE Chord to Track (Duration = Length of segment)
    # If segment has 2 notes, chord lasts 2.0 beats
    chord_duration = float(len(segment))
    chord_obj = create_major_triad(pred_root, chord_duration)

    harmony_part.append(chord_obj)

    print(f"   Segment {segment} -> Holding Chord: {pred_root} Major (Duration: {chord_duration})")

# 3. Save
score.append(melody_part)
score.append(harmony_part)
score.write('midi', fp=OUTPUT_FILE)
print(f"✅ SUCCESS! Smooth audio saved to '{OUTPUT_FILE}'")