import streamlit as st

st.set_page_config(
    page_title="MoodScript AI",
    page_icon="😊",
    layout="wide"
)

st.title(
    "😊 MoodScript AI"
)

st.subheader(
    "Emotion Detection from Text using LSTM"
)

st.markdown("---")

st.write("""
MoodScript AI predicts emotions from text.

Supported Emotions:
• Joy
• Sadness
• Anger
• Fear
• Love
• Surprise
""")