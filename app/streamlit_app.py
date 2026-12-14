import os
import sys
from pathlib import Path
import pandas as pd
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import location
from src.features import PCA_COLUMNS

API = os.getenv('API_URL', 'http://127.0.0.1:8000')
st.set_page_config(page_title='Payment Fraud Risk', page_icon='💳')
st.title('Payment fraud risk demo')
st.caption('Public ULB/Worldline credit-card benchmark. PCA features are anonymized; this is a portfolio demonstration, not a MoMo fraud system.')
test_path = location('data/processed/test.parquet')
if not test_path.exists():
    st.error('Run the data pipeline first.')
    st.stop()
frame = pd.read_parquet(test_path)
kind = st.selectbox('Example type', ['Ordinary transaction', 'Known fraud example'])
subset = frame[frame['Class'] == (1 if kind == 'Known fraud example' else 0)].head(50)
index = st.slider('Example number', 1, len(subset), 1)
row = subset.iloc[index - 1]
amount = st.number_input('Amount', min_value=0.0, value=float(row['Amount']))
st.write('Anonymized PCA fields are taken from the selected example.')
with st.expander('View model input'):
    st.json({'Time': float(row['Time']), 'Amount': amount, **{name: float(row[name]) for name in PCA_COLUMNS}})
if st.button('Estimate risk'):
    payload = {'Time': float(row['Time']), 'Amount': amount, **{name: float(row[name]) for name in PCA_COLUMNS}}
    try:
        response = requests.post(f'{API}/predict', json=payload, timeout=15)
        response.raise_for_status()
        result = response.json()
        st.metric('Estimated fraud probability', f"{result['fraud_probability']:.2%}")
        st.write(f"Flagged: **{'Yes' if result['prediction'] else 'No'}** · Threshold: {result['threshold']:.4f} · Model version: {result['model_version']}")
        st.caption(f"Known dataset label for this example: {int(row['Class'])}. One example does not establish production performance.")
    except requests.RequestException as exc:
        st.error(f'API request failed: {exc}')
