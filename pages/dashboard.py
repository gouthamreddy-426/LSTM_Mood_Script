import streamlit as st
import pandas as pd


def load_file(filepath):

    texts = []
    labels = []

    with open(
        filepath,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            line = line.strip()

            if ";" not in line:
                continue

            text, label = line.rsplit(
                ";",
                1
            )

            texts.append(text)
            labels.append(label)

    return pd.DataFrame(
        {
            "Text": texts,
            "Emotion": labels
        }
    )


df = load_file(
    "dataset/train.txt"
)

st.title(
    "📊 Dashboard"
)

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Training Samples",
        len(df)
    )

with col2:
    st.metric(
        "Emotion Classes",
        df["Emotion"].nunique()
    )

st.subheader(
    "Dataset Preview"
)

st.dataframe(
    df.head(20)
)