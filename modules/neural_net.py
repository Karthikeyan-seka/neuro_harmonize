import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Embedding, Bidirectional, BatchNormalization


def build_model(n_vocab, c_vocab):
    """
    Builds an advanced Bidirectional LSTM for high-confidence harmonic prediction.
    """
    model = Sequential()

    # 1. Embedding Layer: Maps discrete notes to a dense vector space
    model.add(Embedding(input_dim=n_vocab, output_dim=128))

    # 2. Bidirectional LSTM: Reads the melody forwards AND backwards for context
    model.add(Bidirectional(LSTM(256, return_sequences=True)))
    model.add(Dropout(0.3))

    # 3. Second LSTM Layer for deeper pattern recognition
    model.add(Bidirectional(LSTM(128)))
    model.add(Dropout(0.3))

    # 4. Dense Network with Batch Normalization for stable training
    model.add(Dense(128, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.2))

    # 5. Output Layer: Softmax distribution across the chord vocabulary
    model.add(Dense(c_vocab, activation='softmax'))

    # Compile with Adam optimizer (custom learning rate)
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
    model.compile(loss='sparse_categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])

    return model