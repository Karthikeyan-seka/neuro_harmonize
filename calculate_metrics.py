import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report


def evaluate_model(y_true, y_pred_probs, class_names=None):
    """
    Calculates and prints performance metrics for the Neuro-Harmonize model.

    Args:
        y_true (array): Ground truth (correct) integer labels.
        y_pred_probs (array): Output from model.predict() (probabilities) OR predicted labels.
        class_names (list): Optional list of chord names ['C', 'G', 'Am'] for the report.
    """

    # 1. Convert Softmax Probabilities to Integers (if needed)
    if y_pred_probs.ndim > 1:
        y_pred = np.argmax(y_pred_probs, axis=1)
    else:
        y_pred = y_pred_probs

    # 2. Calculate Metrics
    # 'weighted': Calculates metrics for each label, and finds their average
    # weighted by support (the number of true instances for each label).
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    # 3. Print Clean Summary
    print("\n" + "=" * 50)
    print("🎵 NEURO-HARMONIZE MODEL EVALUATION 🎵")
    print("=" * 50)
    print(f"✅ Accuracy:   {acc:.4f}  (Overall Correctness)")
    print(f"🎯 Precision:  {prec:.4f}  (Avoids False Positives)")
    print(f"🔍 Recall:     {rec:.4f}  (Finds All Positives)")
    print(f"⚖️  F1 Score:   {f1:.4f}  (Balance of Prec/Rec)")
    print("-" * 50)

    # 4. Detailed Report (Per-Chord Breakdown)
    if class_names is not None:
        print("\n--- Detailed Performance per Chord ---")
        # Generate a text report showing main classification metrics
        try:
            report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
            print(report)
        except Exception as e:
            print(f"Could not generate full report (Labels might not match vocab size): {e}")
            print(classification_report(y_true, y_pred, zero_division=0))

    return acc, prec, rec, f1


# --- USAGE EXAMPLE ---
if __name__ == "__main__":
    # This block allows you to test the script independently
    print("Running test with dummy data...")

    # Mock Data (0=C Maj, 1=G Maj, 2=A Min)
    y_test_dummy = [0, 1, 2, 0, 1, 2, 0, 0]
    y_pred_dummy = [0, 2, 2, 0, 1, 1, 0, 1]
    classes = ["C Maj", "G Maj", "A Min"]

    evaluate_model(y_test_dummy, np.array(y_pred_dummy), classes)