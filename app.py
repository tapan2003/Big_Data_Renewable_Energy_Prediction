import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Renewable Power Prediction', layout='wide')
st.title('Renewable Power Prediction')
st.caption('Estimate solar or wind generation from environmental conditions and installed capacity.')
kind = st.sidebar.radio('Energy source', ['solar', 'wind'], format_func=str.title)
if not (ROOT / 'artifacts' / f'{kind}.joblib').exists():
    st.info('Run python evaluate.py to train and save the models.')
    st.stop()

metrics = json.loads((ROOT / 'evaluation.json').read_text())[kind]
artifact = joblib.load(ROOT / 'artifacts' / f'{kind}.joblib')
prediction_tab, evaluation_tab = st.tabs(['Power estimate', 'Model evaluation'])
with prediction_tab:
    with st.form('weather'):
        fields = {}
        columns = st.columns(2)
        for i, (feature, values) in enumerate(metrics['feature_ranges'].items()):
            fields[feature] = columns[i % 2].number_input(feature, value=values['median'],
                                                         min_value=values['min'], max_value=values['max'])
        submitted = st.form_submit_button('Estimate generation')
    if submitted:
        data = pd.DataFrame([fields], columns=artifact['features'])
        estimate = float(artifact['model'].predict(data)[0])
        st.metric('Estimated generation (MW)', f'{estimate:.2f}')
        st.caption('Prediction uses weather observations supplied in the form.')
with evaluation_tab:
    st.subheader('Chronological holdout results')
    st.caption(f"{metrics['test_rows']:,} observations from {metrics['cutoff']} onward")
    st.dataframe(pd.DataFrame(metrics['models']).T, width='stretch')
    monthly = pd.DataFrame(metrics['monthly_errors']).set_index('month')
    st.subheader('Monthly generation estimates')
    st.line_chart(monthly[['actual_mean_mw', 'predicted_mean_mw']])
    st.subheader('Monthly mean absolute error (MW)')
    st.bar_chart(monthly['mae_mw'])
