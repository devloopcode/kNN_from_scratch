"""Streamlit demo (Step 14). Run with: streamlit run app/streamlit_app.py"""

import joblib
import pandas as pd
import streamlit as st

from knn.config import MODELS_DIR
from knn.data import load_train

MODEL_PATH = MODELS_DIR / "knn_pipeline.joblib"
LOW_CONFIDENCE = 0.6  # Step 14: predictions at or below this were wrong far more often
N_NEIGHBORS_SHOWN = 5

st.title("Which dry bean is it?")
st.write("Start from a typical bean, change its measurements, and see how my kNN votes.")

if not MODEL_PATH.exists():
    st.error("No saved model found. Run notebooks 06, 07, 08 and 11 first.")
    st.stop()

model = joblib.load(MODEL_PATH)
X, y = load_train()

# The median bean is not a real row, so it does not simply find itself at distance 0.
start = st.selectbox("Start from the median bean of class", sorted(y.unique()))
median_bean = X[y == start].median()
columns = st.columns(2)
values = {
    name: columns[i % 2].number_input(name, value=float(median_bean[name]), format="%.6f", key=f"{start}-{name}")
    for i, name in enumerate(X.columns)
}
bean = pd.DataFrame([values])

probabilities = pd.Series(model.predict_proba(bean)[0], index=model.classes_, name="Vote share")
st.subheader(f"Prediction: {model.predict(bean)[0]}")
if probabilities.max() <= LOW_CONFIDENCE:
    st.warning("The neighbors disagree. This prediction is uncertain.")
st.bar_chart(probabilities, x_label="Class", y_label="Vote share")

st.write(f"The {N_NEIGHBORS_SHOWN} nearest training beans (distance measured after scaling):")
distances, rows = model.named_steps["knn"].kneighbors(model.named_steps["scale"].transform(bean))
nearest = X.iloc[rows[0, :N_NEIGHBORS_SHOWN]].copy()
nearest.insert(0, "Class", y.iloc[rows[0, :N_NEIGHBORS_SHOWN]])
nearest.insert(1, "Distance", distances[0, :N_NEIGHBORS_SHOWN])
st.dataframe(nearest, hide_index=True)
