import json

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from src.config import FINAL_MODEL_PATH, LABELS, MAX_LEN, VOCAB_PATH
from src.features.sequence_representation import pad_sequences, texts_to_sequences
from src.preprocessing import clean_text

st.set_page_config(page_title="Classer un article", page_icon="📰")
st.title("Classification d’un article")
st.write("Saisissez un titre et une description pour trouver la catégorie de l’article.")


@st.cache_resource
def load_model_and_vocabulary():
    model = tf.keras.models.load_model(FINAL_MODEL_PATH, compile=False)
    with open(VOCAB_PATH, encoding="utf-8") as file:
        vocabulary = json.load(file)
    return model, vocabulary


if not FINAL_MODEL_PATH.exists() or not VOCAB_PATH.exists():
    st.error("Le modèle ou son vocabulaire n’a pas encore été enregistré.")
    st.info("Lancez le notebook 06_lstm_gru_comparison.ipynb, puis ouvrez cette application.")
    st.stop()

model, vocabulary = load_model_and_vocabulary()

with st.form("article"):
    title = st.text_input("Titre de l’article")
    description = st.text_area("Description de l’article", height=180)
    predict_button = st.form_submit_button("Classer l’article")

if predict_button:
    article = clean_text(title + " " + description)

    if not article:
        st.warning("Saisissez un titre ou une description.")
    else:
        sequence = texts_to_sequences([article], vocabulary)
        padded_sequence = np.array(pad_sequences(sequence, MAX_LEN))
        probabilities = model.predict(padded_sequence, verbose=0)[0]
        best_index = int(np.argmax(probabilities))

        st.success(f"Catégorie prédite : {LABELS[best_index]}")
        st.subheader("Probabilités")
        chart_data = pd.DataFrame(
            {"Probabilité (%)": probabilities * 100},
            index=LABELS,
        )
        st.bar_chart(chart_data)
        for label, probability in zip(LABELS, probabilities):
            st.write(f"{label} : {probability:.1%}")
