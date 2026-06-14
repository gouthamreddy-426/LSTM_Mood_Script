import os
import pickle
import pandas as pd

from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding
from tensorflow.keras.layers import LSTM
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout
from tensorflow.keras.utils import to_categorical


# -----------------------------
# Load Dataset
# -----------------------------

def load_file(filepath):

    texts = []
    labels = []

    with open(filepath, "r", encoding="utf-8") as file:

        for line in file:

            line = line.strip()

            if ";" not in line:
                continue

            text, label = line.rsplit(";", 1)

            texts.append(text)
            labels.append(label)

    return pd.DataFrame(
        {
            "text": texts,
            "emotion": labels
        }
    )


train_df = load_file("dataset/train.txt")
test_df = load_file("dataset/test.txt")
val_df = load_file("dataset/val.txt")

print("Train Shape :", train_df.shape)
print("Test Shape :", test_df.shape)
print("Validation Shape :", val_df.shape)


# -----------------------------
# Label Encoding
# -----------------------------

encoder = LabelEncoder()

y_train = encoder.fit_transform(
    train_df["emotion"]
)

y_test = encoder.transform(
    test_df["emotion"]
)

y_val = encoder.transform(
    val_df["emotion"]
)

num_classes = len(
    encoder.classes_
)

y_train = to_categorical(
    y_train,
    num_classes=num_classes
)

y_test = to_categorical(
    y_test,
    num_classes=num_classes
)

y_val = to_categorical(
    y_val,
    num_classes=num_classes
)


# -----------------------------
# Tokenization
# -----------------------------

MAX_WORDS = 10000
MAX_LENGTH = 50

tokenizer = Tokenizer(
    num_words=MAX_WORDS,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(
    train_df["text"]
)

X_train = tokenizer.texts_to_sequences(
    train_df["text"]
)

X_test = tokenizer.texts_to_sequences(
    test_df["text"]
)

X_val = tokenizer.texts_to_sequences(
    val_df["text"]
)

X_train = pad_sequences(
    X_train,
    maxlen=MAX_LENGTH,
    padding="post"
)

X_test = pad_sequences(
    X_test,
    maxlen=MAX_LENGTH,
    padding="post"
)

X_val = pad_sequences(
    X_val,
    maxlen=MAX_LENGTH,
    padding="post"
)


# -----------------------------
# Save Tokenizer and Encoder
# -----------------------------

os.makedirs(
    "model",
    exist_ok=True
)

with open(
    "model/tokenizer.pkl",
    "wb"
) as f:
    pickle.dump(
        tokenizer,
        f
    )

with open(
    "model/label_encoder.pkl",
    "wb"
) as f:
    pickle.dump(
        encoder,
        f
    )


# -----------------------------
# Build LSTM Model
# -----------------------------

model = Sequential()

model.add(
    Embedding(
        input_dim=MAX_WORDS,
        output_dim=128,
        input_length=MAX_LENGTH
    )
)

model.add(
    LSTM(
        128,
        dropout=0.2,
        recurrent_dropout=0.2
    )
)

model.add(
    Dense(
        64,
        activation="relu"
    )
)

model.add(
    Dropout(
        0.3
    )
)

model.add(
    Dense(
        num_classes,
        activation="softmax"
    )
)


# -----------------------------
# Compile
# -----------------------------

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# -----------------------------
# Train
# -----------------------------

history = model.fit(
    X_train,
    y_train,
    validation_data=(
        X_val,
        y_val
    ),
    epochs=10,
    batch_size=64
)


# -----------------------------
# Evaluate
# -----------------------------

loss, accuracy = model.evaluate(
    X_test,
    y_test
)

print(
    f"\nTest Accuracy: {accuracy*100:.2f}%"
)


# -----------------------------
# Save Model
# -----------------------------

model.save(
    "model/emotion_lstm.keras"
)

print(
    "\nModel Saved Successfully!"
)