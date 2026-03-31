import streamlit as st
import numpy as np
import tensorflow as tf
import time
import os
import io
import librosa
import random
import statistics
import pandas as pd
import plotly.express as px
from music21 import converter, note, chord, stream, midi, instrument, tempo

# --- OPTIONAL DEPENDENCIES (For Wow Factors) ---
try:
    from midi2audio import FluidSynth

    FLUIDSYNTH_AVAILABLE = True
except ImportError:
    FLUIDSYNTH_AVAILABLE = False

# Custom Module Imports
from modules.data_processor import parse_dataset, prepare_tensors
from modules.emotion_engine import analyze_genre_and_emotion


# ==========================================
# 1. HELPER FUNCTIONS
# ==========================================

def extract_melody_from_audio(audio_path_or_bytes, target_tempo=120):
    """Converts audio into a sequence of MIDI notes, preserving rests."""
    try:
        y, sr = librosa.load(audio_path_or_bytes, sr=22050, mono=True)
        hop_length = 512
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C6'), sr=sr, hop_length=hop_length
        )

        steps_per_beat = 2
        seconds_per_beat = 60.0 / target_tempo
        frames_per_step = max(1, int((seconds_per_beat * sr / hop_length) / steps_per_beat))

        smoothed_sequence = []
        for i in range(0, len(f0), frames_per_step):
            chunk_f0 = f0[i:i + frames_per_step]
            chunk_voiced = voiced_flag[i:i + frames_per_step]
            if np.sum(chunk_voiced) < (frames_per_step * 0.25):
                smoothed_sequence.append(0)
            else:
                valid_pitches = chunk_f0[chunk_voiced]
                midi_notes = [int(round(librosa.hz_to_midi(hz))) for hz in valid_pitches]
                try:
                    best_note = statistics.mode(midi_notes)
                except statistics.StatisticsError:
                    best_note = midi_notes[0]
                smoothed_sequence.append(best_note)

        while smoothed_sequence and smoothed_sequence[0] == 0: smoothed_sequence.pop(0)
        while smoothed_sequence and smoothed_sequence[-1] == 0: smoothed_sequence.pop()
        return smoothed_sequence
    except Exception as e:
        st.error(f"Audio processing error: {e}")
        return []


def midi_to_note_name(midi_number):
    if midi_number == 0: return "Rest"
    notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    return f"{notes[midi_number % 12]}{(midi_number // 12) - 1}"


def generate_lyrics(prompt, context):
    """WOW FACTOR 5: AI Lyric Generation based on Mood and Genre"""
    mood = context['mode']
    genre = context['genre']

    if mood == "Minor":
        v1 = f"Shadows falling, the {genre.lower()} beat is slow,\nSearching for a light I used to know."
        ch = "But I keep holding on, through the echo and the pain,\nWaiting for the sun to break the rain."
    else:
        v1 = f"Sun is shining, the {genre.lower()} rhythm's tight,\nEverything is feeling so right."
        ch = "Yeah we're flying high, leaving the world behind,\nThe greatest feeling that we'll ever find!"

    return f"**Verse 1:**\n{v1}\n\n**Chorus:**\n{ch}"


def human_vel(base_vel, variance=10):
    """Applies a Gaussian distribution to note velocity for a natural, human-like feel."""
    return max(1, min(127, int(random.gauss(base_vel, variance))))


def create_human_chord(notes_list, duration, velocity):
    """Helper to create a chord with explicit velocity."""
    c = chord.Chord(notes_list, quarterLength=duration)
    c.volume.velocity = velocity
    return c


def create_full_band_midi(melody_sequence, generated_chords, context, lead_instrument_choice):
    """Generates the full 5-track arrangement with sidechain ducking and mixing."""
    s = stream.Score()
    s.insert(0, tempo.MetronomeMark(number=context['tempo']))

    melody_part = stream.Part(id='Melody')
    chord_part = stream.Part(id='Chords')
    pad_part = stream.Part(id='Pad')
    bass_part = stream.Part(id='Bass')
    drum_part = stream.Part(id='Drums')

    # 1. SET THE LEAD INSTRUMENT
    mute_melody = "Mute" in lead_instrument_choice
    if "Saxophone" in lead_instrument_choice:
        melody_part.insert(0, instrument.AltoSaxophone())
    elif "Electric Guitar" in lead_instrument_choice:
        melody_part.insert(0, instrument.ElectricGuitar())
    elif "Piano" in lead_instrument_choice:
        melody_part.insert(0, instrument.Piano())
    elif "Trumpet" in lead_instrument_choice:
        melody_part.insert(0, instrument.Trumpet())
    else:
        melody_part.insert(0, instrument.Flute())

    # 2. SET THE BACKING TRACK INSTRUMENTS
    if context['genre'] == 'Rock':
        chord_part.insert(0, instrument.ElectricGuitar())
        pad_part.insert(0, instrument.StringInstrument())
        bass_part.insert(0, instrument.ElectricBass())
    elif context['genre'] == 'Ballad':
        chord_part.insert(0, instrument.Piano())
        pad_part.insert(0, instrument.StringInstrument())
        bass_part.insert(0, instrument.AcousticBass())
    else:  # Pop
        chord_part.insert(0, instrument.ElectricPiano())
        pad_part.insert(0, instrument.StringInstrument())
        bass_part.insert(0, instrument.FretlessBass())  # Fretless best emulates a deep synth/808 sine wave

    # Channel 10 for Drums
    drum_inst = instrument.Percussion()
    drum_inst.midiChannel = 9
    drum_part.insert(0, drum_inst)

    current_offset = 0.0
    STEP_DURATION = 0.5
    NOTES_PER_CHORD = 4

    for i in range(0, len(melody_sequence), NOTES_PER_CHORD):
        chunk = melody_sequence[i:i + NOTES_PER_CHORD]
        duration = float(len(chunk)) * STEP_DURATION

        # --- 1. MELODY (LEAD) ---
        for n_idx, n_val in enumerate(chunk):
            if n_val == 0 or mute_melody:
                n = note.Rest(quarterLength=STEP_DURATION)
            else:
                n = note.Note(n_val)
                n.quarterLength = STEP_DURATION
                # MIXING: Lead is the loudest track (115)
                n.volume.velocity = human_vel(115, 10)
            melody_part.insert(current_offset + (n_idx * STEP_DURATION), n)

        # --- 2. HARMONY, BASS, AND PADS ---
        if i < len(generated_chords):
            chunk_chords = generated_chords[i:i + NOTES_PER_CHORD]
            active_chord = next((c for c in chunk_chords if c != "Rest"), "Rest")

            if active_chord == "Rest":
                chord_part.insert(current_offset, note.Rest(quarterLength=duration))
                pad_part.insert(current_offset, note.Rest(quarterLength=duration))
                bass_part.insert(current_offset, note.Rest(quarterLength=duration))
            else:
                root_str = active_chord.split()[0]
                quality = active_chord.split()[1]

                try:
                    root_n = note.Note(f"{root_str}4")
                    third = root_n.transpose(3) if "Minor" in quality else root_n.transpose(4)
                    fifth = root_n.transpose(7)

                    # --- SIDECHAIN PAD EFFECT ---
                    # We chop the pad into 8th notes and duck the volume on the downbeats
                    step_p = 0.0
                    while step_p < duration:
                        is_kick_beat = (current_offset + step_p) % 1.0 == 0
                        # Duck volume to 40 on the kick, swell to 75 on the offbeat
                        ducked_vel = 40 if is_kick_beat else 75
                        pad_c = create_human_chord([root_n, third, fifth, root_n.transpose(12)], 0.5,
                                                   human_vel(ducked_vel, 5))
                        pad_part.insert(current_offset + step_p, pad_c)
                        step_p += 0.5

                    bass_root = note.Note(f"{root_str}2")
                    bass_octave = bass_root.transpose(12)
                    bass_fifth = bass_root.transpose(7)

                    # --- DYNAMIC GENRE ARRANGEMENTS ---
                    if context['genre'] == 'Rock':
                        # MIXING: Dropped chord volume from 115 to 85 to stop clashing
                        c1 = create_human_chord([root_n, fifth, root_n.transpose(12)], 1.5, human_vel(85))
                        chord_part.insert(current_offset, c1)
                        if duration > 1.5:
                            c2 = create_human_chord([root_n, fifth, root_n.transpose(12)], duration - 1.5,
                                                    human_vel(75))
                            chord_part.insert(current_offset + 1.5, c2)

                        step_b = 0.0
                        while step_b < duration:
                            is_down = (step_b % 1.0 == 0)
                            bn = note.Note(bass_root.pitch if is_down else bass_octave.pitch, quarterLength=0.5)
                            bn.volume.velocity = human_vel(100 if is_down else 85)
                            bass_part.insert(current_offset + step_b, bn)
                            step_b += 0.5

                    elif context['genre'] == 'Pop':
                        # MIXING: Dropped pop stab volume to 80
                        c1 = create_human_chord([root_n, third, fifth, root_n.transpose(12)], 0.75, human_vel(80))
                        chord_part.insert(current_offset, c1)
                        if duration >= 1.75:
                            c2 = create_human_chord([root_n, third, fifth], 0.5, human_vel(70))
                            chord_part.insert(current_offset + 1.25, c2)

                        # THE 808 SUB-BASS (Pop)
                        # We drop the octave by 12 steps for a deep rumble, and use long sustained notes
                        sub_808 = bass_root.transpose(-12)
                        groove_offsets = [(0.0, 1.0, sub_808, 105), (1.5, 0.5, sub_808, 95)]
                        for off, dur, pitch_n, vel in groove_offsets:
                            if off < duration:
                                bn = note.Note(pitch_n.pitch, quarterLength=dur)
                                bn.volume.velocity = human_vel(vel)
                                bass_part.insert(current_offset + off, bn)

                    else:  # Ballad
                        # Soft flowing arpeggios, mixed down to 60-70
                        arp_seq = [root_n, fifth, root_n.transpose(12), third.transpose(12),
                                   fifth.transpose(12), third.transpose(12), root_n.transpose(12), fifth]
                        step_arp = 0.0
                        arp_idx = 0
                        while step_arp < duration:
                            arp_n = note.Note(arp_seq[arp_idx % len(arp_seq)].pitch, quarterLength=0.5)
                            arp_n.volume.velocity = human_vel(60 + (arp_idx % 4) * 4, 5)
                            chord_part.insert(current_offset + step_arp, arp_n)
                            step_arp += 0.5
                            arp_idx += 1

                        bn = note.Note(bass_root.pitch, quarterLength=duration * 0.75)
                        bn.volume.velocity = human_vel(85)
                        bass_part.insert(current_offset, bn)
                        if duration > 1.0:
                            bn_pass = note.Note(bass_fifth.pitch, quarterLength=duration * 0.25)
                            bn_pass.volume.velocity = human_vel(70)
                            bass_part.insert(current_offset + duration * 0.75, bn_pass)
                except:
                    pass

        # --- 3. DRUMS (16th Note Grid) ---
        step_d = 0.0
        while step_d < duration:
            exact_beat = (current_offset + step_d) % 4.0
            is_downbeat = (exact_beat % 1.0 == 0)
            is_eighth = (exact_beat % 0.5 == 0)

            if context['genre'] == 'Rock':
                if is_eighth: drum_part.insert(current_offset + step_d, note.Note(42, quarterLength=0.25, volume={
                    'velocity': human_vel(95 if is_downbeat else 75)}))
                if exact_beat == 0.0 or exact_beat == 2.5: drum_part.insert(current_offset + step_d,
                                                                            note.Note(36, quarterLength=0.5, volume={
                                                                                'velocity': human_vel(115)}))
                if exact_beat == 1.0 or exact_beat == 3.0: drum_part.insert(current_offset + step_d,
                                                                            note.Note(38, quarterLength=0.5, volume={
                                                                                'velocity': human_vel(115)}))
                if exact_beat == 1.75 or exact_beat == 3.75: drum_part.insert(current_offset + step_d,
                                                                              note.Note(38, quarterLength=0.25, volume={
                                                                                  'velocity': human_vel(50)}))
                if exact_beat == 0.0 and current_offset % 16.0 == 0.0: drum_part.insert(current_offset + step_d,
                                                                                        note.Note(49, quarterLength=1.0,
                                                                                                  volume={
                                                                                                      'velocity': human_vel(
                                                                                                          110)}))

            elif context['genre'] == 'Pop':
                drum_part.insert(current_offset + step_d, note.Note(42, quarterLength=0.25, volume={
                    'velocity': human_vel(85 if is_eighth else 65)}))
                if is_downbeat: drum_part.insert(current_offset + step_d,
                                                 note.Note(36, quarterLength=0.5, volume={'velocity': human_vel(110)}))
                if exact_beat == 1.0 or exact_beat == 3.0: drum_part.insert(current_offset + step_d,
                                                                            note.Note(39, quarterLength=0.5, volume={
                                                                                'velocity': human_vel(110)}))
                if exact_beat % 1.0 == 0.5: drum_part.insert(current_offset + step_d, note.Note(46, quarterLength=0.5,
                                                                                                volume={
                                                                                                    'velocity': human_vel(
                                                                                                        85)}))

            else:  # Ballad
                if is_eighth: drum_part.insert(current_offset + step_d,
                                               note.Note(51, quarterLength=0.25, volume={'velocity': human_vel(60)}))
                if exact_beat == 0.0: drum_part.insert(current_offset + step_d, note.Note(36, quarterLength=0.5,
                                                                                          volume={'velocity': human_vel(
                                                                                              80)}))
                if exact_beat == 2.0: drum_part.insert(current_offset + step_d, note.Note(37, quarterLength=0.5,
                                                                                          volume={'velocity': human_vel(
                                                                                              95)}))

            step_d += 0.25

        current_offset += duration

    # Compile the final score
    s.insert(0, melody_part)
    s.insert(0, chord_part)
    s.insert(0, pad_part)
    s.insert(0, bass_part)
    s.insert(0, drum_part)

    st.session_state.current_score = s

    mf = midi.translate.streamToMidiFile(s)
    temp_out = "temp_generated.mid"
    mf.open(temp_out, 'wb')
    mf.write()
    mf.close()

    with open(temp_out, 'rb') as f:
        midi_bytes = f.read()
    return midi_bytes, temp_out


# ==========================================
# 2. CONFIGURATION & STATE
# ==========================================
st.set_page_config(page_title="Neuro-Harmonize", layout="wide")
st.title("🎹 Neuro-Harmonize: AI Music Studio")

if 'stream_data' not in st.session_state: st.session_state.stream_data = [60, 62, 64, 65, 67, 67, 69, 67]
if 'generated_chords' not in st.session_state: st.session_state.generated_chords = []
if 'current_score' not in st.session_state: st.session_state.current_score = None


@st.cache_resource
def load_resources():
    try:
        notes, chords = parse_dataset("data/")
        X, y, n_vocab, c_vocab, unique_chords = prepare_tensors(notes, chords)
        model = tf.keras.models.load_model('harmonizer_model.h5')
        return model, unique_chords, n_vocab
    except:
        return None, [], 0


model, chord_names, n_vocab = load_resources()

# ==========================================
# 3. UI: LIVE STUDIO
# ==========================================
st.sidebar.header("1. Producer Controls")
user_prompt = st.sidebar.text_area("Song Vibe / Prompt", "I want an energetic pop song")
context = analyze_genre_and_emotion(user_prompt)
st.sidebar.markdown(f"**Genre:** {context['genre']} | **Tempo:** {context['tempo']} BPM | **Mode:** {context['mode']}")

st.sidebar.header("2. Input Data")
# UPDATED: Added "Upload MIDI (.mid)" to the options
input_source = st.sidebar.radio("Input Source",
                                ["Live Microphone 🎙️", "Upload Audio (.wav)", "Upload MIDI (.mid)", "Random Melody"])

st.sidebar.header("3. Instrumentation")
lead_instrument_name = st.sidebar.selectbox(
    "Lead Instrument (Your Melody)",
    [
        "🎷 Alto Saxophone",
        "🎸 Electric Guitar",
        "🎹 Acoustic Piano",
        "🎺 Trumpet",
        "🪈 Flute",
        "🔇 Mute Melody (Backing Track Only)"
    ]
)

st.markdown("### 🔹 Step 1: Input Melody")
col1, col2 = st.columns([1, 2])

with col1:
    if input_source == "Live Microphone 🎙️":
        st.info("Ensure you have Streamlit v1.36+ installed for native audio recording!")
        audio_value = st.audio_input("🎤 Record your humming")
        if audio_value:
            with open("temp_mic.wav", "wb") as f:
                f.write(audio_value.getbuffer())
            with st.spinner("Extracting pitch..."):
                st.session_state.stream_data = extract_melody_from_audio("temp_mic.wav", context['tempo'])
                st.success("Live audio processed!")

    elif input_source == "Upload Audio (.wav)":
        audio_file = st.file_uploader("Upload Audio", type=["wav"])
        if audio_file and st.button("Extract Pitch"):
            st.session_state.stream_data = extract_melody_from_audio(audio_file, context['tempo'])

    # NEW FEATURE: MIDI Upload and parsing
    elif input_source == "Upload MIDI (.mid)":
        midi_file = st.file_uploader("Upload MIDI Melody", type=["mid", "midi"])
        if midi_file and st.button("Extract Melody"):
            with st.spinner("Parsing MIDI data..."):
                try:
                    with open("temp_input.mid", "wb") as f:
                        f.write(midi_file.getbuffer())

                    midi_stream = converter.parse("temp_input.mid")
                    parts = instrument.partitionByInstrument(midi_stream)

                    notes_to_parse = None
                    if parts:
                        notes_to_parse = parts.parts[0].recurse()
                    else:
                        notes_to_parse = midi_stream.flat.notes

                    extracted_seq = []
                    for element in notes_to_parse:
                        if isinstance(element, note.Note):
                            extracted_seq.append(element.pitch.midi)
                        elif isinstance(element, chord.Chord):
                            extracted_seq.append(element.root().midi)
                        elif isinstance(element, note.Rest):
                            extracted_seq.append(0)

                    if extracted_seq:
                        if len(extracted_seq) > 64:
                            st.warning("MIDI file is very long. Truncating to the first 64 notes for preview.")
                            extracted_seq = extracted_seq[:64]
                        st.session_state.stream_data = extracted_seq
                        st.success("MIDI Melody extracted successfully!")
                    else:
                        st.error("No valid notes found in the MIDI file.")
                except Exception as e:
                    st.error(f"Error parsing MIDI: {e}")

    elif input_source == "Random Melody":
        if st.button("🎲 Generate Random Melody"):
            st.session_state.stream_data = np.random.randint(55, 75, size=8).tolist()

with col2:
    pitch_contour = [n for n in st.session_state.stream_data if n != 0]
    if pitch_contour:
        st.markdown("**Live Pitch Contour Analysis:**")
        st.line_chart(pd.DataFrame(pitch_contour, columns=['Pitch']), height=150, color="#2196F3")

# ==========================================
# 4. EXECUTION & XAI VISUALIZATION
# ==========================================
st.markdown("---")
st.markdown("### 🔹 Step 2: Neuro-Symbolic Processing & XAI Engine")

if st.button("▶ Harmonize & Arrange Full Band", type="primary"):
    st.session_state.generated_chords = []
    progress_bar = st.progress(0)

    graph_placeholder = st.empty()

    for i, note_input in enumerate(st.session_state.stream_data):
        note_name = midi_to_note_name(note_input)

        if note_input == 0:
            final_chord = "Rest"
        else:
            start_idx = max(0, i - 3)
            window = st.session_state.stream_data[start_idx: i + 1]

            while len(window) < 4:
                window.insert(0, 0)

            window = [n % max(1, n_vocab) for n in window]
            input_tensor = np.array([window])

            prediction = model.predict(input_tensor, verbose=0)

            temperature = 0.3
            prediction[0] = np.power(prediction[0], 1 / temperature)
            prediction[0] = prediction[0] / np.sum(prediction[0])

            top3_idx = np.argsort(prediction[0])[-3:][::-1]
            top3_chords = [chord_names[idx] for idx in top3_idx]
            top3_probs = prediction[0][top3_idx] * 100

            df_probs = pd.DataFrame({"Chord": top3_chords, "Probability (%)": top3_probs})
            fig = px.bar(df_probs, x="Probability (%)", y="Chord", orientation='h',
                         title=f"LSTM Probabilities for Note '{note_name}' (Windowed Context)",
                         color="Probability (%)", color_continuous_scale="Blues")
            fig.update_layout(height=250, margin=dict(l=0, r=0, t=30, b=0))

            graph_placeholder.plotly_chart(fig, use_container_width=True, key=f"xai_chart_{i}")

            raw_chord = chord_names[np.argmax(prediction)]
            final_chord = f"{raw_chord} {context['mode']}"

        st.session_state.generated_chords.append(final_chord)
        progress_bar.progress((i + 1) / len(st.session_state.stream_data))
        time.sleep(0.3)

    # ==========================================
# 5. WOW FACTORS: LYRICS, AUDIO, SHEET MUSIC
# ==========================================
if st.session_state.generated_chords:
    st.markdown("---")
    st.markdown("### 🔹 Final Output & Export")
    st.success(" ➡️ ".join([c for c in st.session_state.generated_chords if c != "Rest"]))

    midi_bytes, midi_path = create_full_band_midi(
        st.session_state.stream_data,
        st.session_state.generated_chords,
        context,
        lead_instrument_name
    )

    col_a, col_b = st.columns(2)

    with col_a:
        st.download_button("📥 Download MIDI", data=midi_bytes, file_name="song.mid", mime="audio/midi")

        st.markdown("#### 📄 Sheet Music")
        if st.button("Generate Sheet Music (MusicXML)"):
            try:
                xml_path = "output_score.xml"
                st.session_state.current_score.write('musicxml', fp=xml_path)
                with open(xml_path, "rb") as f:
                    st.download_button("Download Notation (.xml)", data=f, file_name="sheet_music.xml")
                st.success("Successfully generated standard notation! Open this in MuseScore or Sibelius.")
            except Exception as e:
                st.error(f"Sheet music engine requires 'music21' configuration. {e}")

    with col_b:
        with st.expander("🎤 View AI Generated Lyrics"):
            lyrics = generate_lyrics(user_prompt, context)
            st.markdown(lyrics)

    st.markdown("---")
    st.markdown("#### 🎧 Studio Render (Audio Playback)")
    if st.button("Render High-Fidelity WAV"):
        if FLUIDSYNTH_AVAILABLE:
            if os.path.exists("soundfont.sf2"):
                with st.spinner("Synthesizing audio..."):
                    fs = FluidSynth('soundfont.sf2')
                    fs.midi_to_audio(midi_path, 'output.wav')
                    st.audio('output.wav', format='audio/wav')
            else:
                st.warning(
                    "⚠️ FluidSynth is installed, but 'soundfont.sf2' is missing from your folder. Download a free GM SoundFont and place it in the project directory.")
        else:
            st.warning(
                "⚠️ Audio rendering requires FluidSynth. \n\n**To enable:** \n1. Install FluidSynth on your OS (`brew install fluidsynth` or `apt-get install fluidsynth`)\n2. `pip install midi2audio`\n3. Add a `soundfont.sf2` file to this folder.")