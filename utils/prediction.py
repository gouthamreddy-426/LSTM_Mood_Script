import pickle
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


model = load_model(
    "model/emotion_lstm.keras"
)

with open(
    "model/tokenizer.pkl",
    "rb"
) as f:
    tokenizer = pickle.load(f)

with open(
    "model/label_encoder.pkl",
    "rb"
) as f:
    encoder = pickle.load(f)

MAX_LENGTH = 50


def predict_emotion(text):

    sequence = tokenizer.texts_to_sequences(
        [text]
    )

    padded = pad_sequences(
        sequence,
        maxlen=MAX_LENGTH,
        padding="post"
    )

    predictions = model.predict(
        padded,
        verbose=0
    )[0]

    index = np.argmax(
        predictions
    )

    emotion = encoder.inverse_transform(
        [index]
    )[0]

    confidence = float(
        predictions[index]
    )

    return (
        emotion,
        confidence,
        predictions
    )