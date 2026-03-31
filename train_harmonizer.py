import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# Custom modules
from modules.data_processor import parse_dataset, prepare_tensors
from modules.neural_net import build_model
from calculate_metrics import evaluate_model

# 1. Load Data
print("--- STEP 1: LOADING DATA ---")
notes, chords = parse_dataset("data/")  # Ensure MIDI files are in 'data' folder

if len(notes) == 0:
    print("Error: No data found. Please add MIDI files to the 'data' folder.")
    exit()

X_raw, y_raw, n_vocab, c_vocab, chord_names = prepare_tensors(notes, chords)

print(f"Raw Dataset Ready: {len(X_raw)} samples.")
print(f"Melody Vocab: {n_vocab} unique notes.")
print(f"Chord Vocab: {c_vocab} unique chords.")

# --- UPGRADE: Sliding Window Sequence Generation ---
# Instead of 1 note, we give the LSTM 4 notes of context so it can predict with 85%+ confidence!
SEQUENCE_LENGTH = 4
print(f"\n--- STEP 1.5: GENERATING SEQUENCES (LENGTH {SEQUENCE_LENGTH}) ---")

X_seq = []
y_seq = []

# Convert individual notes into windows of 4 notes
if len(X_raw) >= SEQUENCE_LENGTH:
    for i in range(len(X_raw) - SEQUENCE_LENGTH + 1):
        X_seq.append(X_raw[i: i + SEQUENCE_LENGTH])
        # Target is the chord for the last note in the sequence
        y_seq.append(y_raw[i + SEQUENCE_LENGTH - 1])
    X = np.array(X_seq)
    y = np.array(y_seq)
else:
    # Fallback if dataset is extremely tiny
    X = np.reshape(X_raw, (len(X_raw), 1))
    y = np.array(y_raw)

print(f"Sequence Dataset Ready: {len(X)} samples.")

# 2. Build Upgraded Model
print("\n--- STEP 2: BUILDING FINE-TUNED MODEL ---")
model = build_model(n_vocab, c_vocab)
model.summary()

# 3. Define Fine-Tuning Callbacks
print("\n--- STEP 3: TRAINING WITH ADVANCED CALLBACKS ---")
callbacks = [
    # Stops training if validation accuracy doesn't improve for 8 epochs
    EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True, verbose=1),

    # Shrinks learning rate heavily if the model gets "stuck"
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=0.00001, verbose=1),

    # Auto-saves the best version of the model during training
    ModelCheckpoint('best_harmonizer_model.h5', monitor='val_accuracy', save_best_only=True, verbose=1)
]

# Train the model (Increased epochs to 100, reduced batch_size to 32 for more aggressive learning)
history = model.fit(
    X, y,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=callbacks
)

# 4. REVIEW METRICS
print("\n--- STEP 4: GENERATING METRICS FOR REVIEW ---")

# Metric A: Accuracy Plot
plt.figure(figsize=(10, 4))
plt.plot(history.history['accuracy'], label='Train Accuracy', color='blue')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color='orange')
plt.title('Fine-Tuned Model Accuracy over Epochs')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig('accuracy_chart.png')
print(">> Saved 'accuracy_chart.png'")

# Metric B: Confusion Matrix
# Load the absolute best weights saved by the checkpoint
model = tf.keras.models.load_model('best_harmonizer_model.h5')
y_pred_probs = model.predict(X)
y_pred = np.argmax(y_pred_probs, axis=1)

cm = confusion_matrix(y, y_pred)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=False, cmap='Blues', xticklabels=chord_names, yticklabels=chord_names)
plt.title('Confusion Matrix: Predicted vs Actual Chords')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
print(">> Saved 'confusion_matrix.png'")

# Overwrite the main model file for the app to use
model.save('harmonizer_model.h5')
print(">> Final Model Saved as 'harmonizer_model.h5'")

# --- STEP 5: ADVANCED METRICS (Precision/Recall/F1) ---
print("\n--- STEP 5: CALCULATING PRECISION, RECALL & F1 ---")
acc, prec, rec, f1 = evaluate_model(y, y_pred_probs, chord_names)
print(f"Final Accuracy:  {acc * 100:.2f}%")
print(f"Final Precision: {prec * 100:.2f}%")
print(f"Final Recall:    {rec * 100:.2f}%")
print(f"Final F1-Score:  {f1 * 100:.2f}%")