from textblob import TextBlob

# --- GENRE DEFINITIONS ---
# This acts as your "Symbolic Knowledge Base"
GENRE_RULES = {
    "Rock": {
        "tempo": 120,
        "bass_pattern": "eighths",  # Plays 8 times per bar
        "drum_pattern": "rock_beat",
        "chord_type": "Major"
    },
    "Ballad": {
        "tempo": 70,
        "bass_pattern": "sustained",  # Plays once per bar
        "drum_pattern": "slow_waltz",
        "chord_type": "Minor"
    },
    "Pop": {
        "tempo": 100,
        "bass_pattern": "quarter",  # Plays 4 times per bar
        "drum_pattern": "disco",
        "chord_type": "Major"
    }
}


def analyze_genre_and_emotion(text_input):
    """
    Determines the Genre and Key based on user text.
    Args:
        text_input (str): The user's prompt (e.g., "I feel sad")
    Returns:
        dict: Contains genre, tempo, styles, mode, and UI color.
    """
    # Safety check for empty input
    if not text_input or not isinstance(text_input, str):
        text_input = "neutral"

    blob = TextBlob(text_input.lower())
    polarity = blob.sentiment.polarity

    # 1. Simple Keyword Matching for Genre
    # (In Phase 2, you could use a Classifier Model here)
    if any(word in text_input.lower() for word in ["rock", "energy", "fast", "loud", "excited", "angry"]):
        genre = "Rock"
    elif any(word in text_input.lower() for word in ["sad", "slow", "cry", "lonely", "calm", "depressed"]):
        genre = "Ballad"
    else:
        genre = "Pop"  # Default

    # 2. Adjust Mode based on Sentiment
    # Positive polarity = Major, Negative = Minor
    mode = "Major" if polarity >= 0 else "Minor"

    # 3. Get the Rules from Knowledge Base
    rules = GENRE_RULES[genre]

    # 4. Return Context Dictionary
    return {
        "genre": genre,
        "tempo": rules["tempo"],
        "bass_style": rules["bass_pattern"],
        "drum_style": rules["drum_pattern"],
        "mode": mode,  # Sentiment overrides default rule
        "ui_color": "#FF5722" if genre == "Rock" else "#2196F3"
    }