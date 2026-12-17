"""Minimal Streamlit demo for the trained AG News classifier."""

from pathlib import Path
import sys

import pandas as pd
import streamlit as st
import tensorflow as tf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import LABELS, RNN_MODEL_PATH  # noqa: E402
from src.preprocessing import clean_text  # noqa: E402

st.set_page_config(page_title="AG News classifier", page_icon="📰")


@st.cache_resource
def load_model() -> tf.keras.Model:
    return tf.keras.models.load_model(RNN_MODEL_PATH)


st.title("📰 AG News classifier")
st.caption("Four-class news classification: World, Sports, Business, Sci/Tech.")

if not RNN_MODEL_PATH.is_file():
    st.error(
        f"No trained model found at `{RNN_MODEL_PATH}`. "
        "Run `notebooks/05_rnn_classification.ipynb` first."
    )
    st.stop()

model = load_model()

example = (
    "Oil prices climbed to a record high on Friday as demand outpaced supply, "
    "pushing energy shares higher across European markets."
)
text = st.text_area("Article text", value=example, height=160)

if st.button("Classify", type="primary") and text.strip():
    cleaned = clean_text(text)
    if not cleaned:
        st.warning("Nothing to classify after cleaning the input.")
        st.stop()

    probabilities = model(tf.constant([cleaned]), training=False).numpy()[0]
    scores = pd.Series(probabilities, index=LABELS).sort_values(ascending=False)

    st.subheader(f"Prediction: {scores.index[0]}")
    st.bar_chart(scores, horizontal=True, height=220)
    st.dataframe(
        scores.rename("probability").to_frame().style.format("{:.2%}"),
        use_container_width=True,
    )

with st.expander("How the input is processed"):
    st.markdown(
        "The demo applies the same `clean_text` step used for training "
        "(lowercase, source-tag removal, punctuation stripping) before the "
        "model's built-in `TextVectorization` layer tokenizes it."
    )
