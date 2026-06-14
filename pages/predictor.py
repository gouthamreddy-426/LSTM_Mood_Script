import streamlit as st
import pandas as pd

from utils.prediction import (
    predict_emotion
)

st.title(
    "🎯 Emotion Predictor"
)

text = st.text_area(
    "Enter Text",
    height=200
)

if st.button(
    "Predict Emotion"
):

    if text.strip() == "":
        st.warning(
            "Please enter some text."
        )

    else:

        emotion, confidence, predictions = (
            predict_emotion(text)
        )

        st.success(
            f"Predicted Emotion: {emotion.upper()}"
        )

        st.info(
            f"Confidence: {confidence*100:.2f}%"
        )

        emotions = [
            "anger",
            "fear",
            "joy",
            "love",
            "sadness",
            "surprise"
        ]

        df = pd.DataFrame(
            {
                "Emotion": emotions,
                "Probability": predictions
            }
        )

        st.subheader(
            "Prediction Probabilities"
        )

        st.bar_chart(
            df.set_index(
                "Emotion"
            )
        )