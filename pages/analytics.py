import streamlit as st
import pandas as pd
import plotly.express as px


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
    "📈 Analytics"
)

fig1 = px.histogram(
    df,
    x="Emotion",
    color="Emotion",
    title="Emotion Distribution"
)

st.plotly_chart(
    fig1,
    use_container_width=True
)

df["Length"] = (
    df["Text"]
    .astype(str)
    .apply(len)
)

fig2 = px.histogram(
    df,
    x="Length",
    title="Text Length Distribution"
)

st.plotly_chart(
    fig2,
    use_container_width=True
)

st.subheader(
    "Dataset Preview"
)

st.dataframe(
    df.head(20)
)