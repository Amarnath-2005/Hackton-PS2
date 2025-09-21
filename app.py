# app.py

import streamlit as st
import pandas as pd
import os
import sys

sys.path.append('/content/drive/MyDrive/draft3')
from src.inference import get_predictions
from src import config

@st.cache_data
def convert_df_to_csv(df):
    return df.to_csv(index=False).encode('utf-8')

st.title("🛍️ Multilingual Query–Category Relevance (v3)")
st.write("Upload a CSV file for prediction using the LoRA + Keyword model.")

uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    input_df = pd.read_csv(uploaded_file)
    st.write("### Input Data Preview:")
    st.dataframe(input_df.head())

    if st.button("Run Inference"):
        adapter_path = os.path.join(config.MODEL_SAVE_PATH, "adapter_config.json")
        if not os.path.exists(adapter_path):
            st.error(f"Adapter not found at {config.MODEL_SAVE_PATH}. Please train the model first.")
        else:
            with st.spinner('Running predictions... This will take a while.'):
                predictions = get_predictions(input_df)
                results_df = input_df.copy()
                results_df['prediction'] = predictions
                st.session_state['results_df'] = results_df
                st.success('Inference complete!')

if 'results_df' in st.session_state:
    results_df = st.session_state['results_df']
    st.write("### Prediction Results")
    st.dataframe(results_df)

    csv_to_download = convert_df_to_csv(results_df)
    st.download_button(
        label="Download Predictions as CSV",
        data=csv_to_download,
        file_name='predictions.csv',
        mime='text/csv',
    )
