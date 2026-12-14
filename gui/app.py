import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common.mlfeatures import ARABIC_STOPWORDS, clean_text, extract_image_features, load_image

MODEL_DIR = os.path.join(ROOT, "models")

st.set_page_config(page_title="Machine Learning Project", page_icon="🌱", layout="wide")


@st.cache_resource
def load_part_a():
    with open(os.path.join(MODEL_DIR, "part_a_metadata.json")) as f:
        meta = json.load(f)
    models = {
        "Linear Regression": joblib.load(os.path.join(MODEL_DIR, "part_a_linear_regression.joblib")),
        f"KNN (k={meta['best_knn']['k']})": joblib.load(os.path.join(MODEL_DIR, "part_a_knn_regressor.joblib")),
    }
    return meta, models


@st.cache_resource
def load_part_b():
    with open(os.path.join(MODEL_DIR, "part_b_metadata.json")) as f:
        meta = json.load(f)
    models = {
        "Logistic Regression": joblib.load(os.path.join(MODEL_DIR, "part_b_logistic_regression.joblib")),
        f"KNN (k={meta['best_knn']['k']})": joblib.load(os.path.join(MODEL_DIR, "part_b_knn.joblib")),
    }
    return meta, models


@st.cache_resource
def load_part_c():
    with open(os.path.join(MODEL_DIR, "part_c_metadata.json")) as f:
        meta = json.load(f)
    models = {
        "Logistic Regression": joblib.load(os.path.join(MODEL_DIR, "part_c_logistic_regression.joblib")),
        "Linear SVM": joblib.load(os.path.join(MODEL_DIR, "part_c_linear_svm.joblib")),
    }
    return meta, models


st.title("Machine Learning Project - three models")
st.caption("Trained models loaded from models/. Nothing is retrained here.")

tab_a, tab_b, tab_c = st.tabs(["Part A - crop yield", "Part B - cassava leaf", "Part C - news text"])

with tab_a:
    meta_a, models_a = load_part_a()
    st.subheader("Predict the yield from the field's attributes")
    left, right = st.columns(2)
    with left:
        state = st.selectbox("State", meta_a["categories"]["State"])
        crop = st.selectbox("Crop", meta_a["categories"]["Crop"])
        season = st.selectbox("Season", meta_a["categories"]["Season"])
        year = st.number_input("Year", min_value=1990, max_value=2035, value=2024, step=1)
    with right:
        area = st.number_input("Area (hectares)", min_value=0.5, value=1000.0, step=100.0)
        rainfall = st.number_input("Annual rainfall (mm)", min_value=0.0, value=1100.0, step=50.0)
        fertilizer = st.number_input("Fertilizer", min_value=0.0, value=150000.0, step=10000.0)
        pesticide = st.number_input("Pesticide", min_value=0.0, value=500.0, step=50.0)
    model_a = st.radio("Model", list(models_a), horizontal=True, key="model_a")
    if st.button("Predict yield", type="primary"):
        row = pd.DataFrame([{
            "Year": year, "State": state, "Crop": crop, "Season": season, "Area": area,
            "Annual_Rainfall": rainfall, "Fertilizer": fertilizer, "Pesticide": pesticide,
        }])
        pred = float(models_a[model_a].predict(row)[0])
        st.metric("Predicted yield (source units per unit area)", f"{pred:,.2f}")
        if meta_a["target_transform"] == "log1p":
            st.caption("The model was trained on log(1 + yield); the number shown is already mapped back.")
        st.caption(f"Model: {model_a}. Test R2 of this model: "
                   f"{[m['R2'] for m in meta_a['test_metrics'] if m['model'].startswith(model_a.split(' ')[0])]}")

with tab_b:
    meta_b, models_b = load_part_b()
    st.subheader("Classify a cassava leaf photo")
    uploaded = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])
    model_b = st.radio("Model", list(models_b), horizontal=True, key="model_b")
    if uploaded is not None:
        image = load_image(uploaded)
        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(image, caption="Resized to 128x128 and normalised, exactly as in training")
        with col2:
            if st.button("Classify leaf", type="primary"):
                features = extract_image_features(image).reshape(1, -1)
                pipe = models_b[model_b]
                label = pipe.predict(features)[0]
                st.metric("Predicted class", label)
                if hasattr(pipe.named_steps["model"], "predict_proba"):
                    proba = pipe.predict_proba(features)[0]
                    st.bar_chart(pd.DataFrame({"probability": proba}, index=pipe.named_steps["model"].classes_))
                st.caption(f"Model: {model_b}. Test accuracy of the two classifiers: "
                           f"{meta_b['test_accuracy']}")

with tab_c:
    meta_c, models_c = load_part_c()
    st.subheader("Is this news chunk about wheat?")
    text = st.text_area("Paste a news chunk", height=180,
                        value="Egypt raised its wheat import target for the season as global prices fell.")
    model_c = st.radio("Model", list(models_c), horizontal=True, key="model_c")
    if st.button("Classify text", type="primary"):
        cleaned = clean_text(text, set(ENGLISH_STOP_WORDS) | ARABIC_STOPWORDS)
        pipe = models_c[model_c]
        label = pipe.predict([cleaned])[0]
        st.metric("Predicted class", meta_c["label_names"][str(label)])
        if hasattr(pipe.named_steps["clf"], "predict_proba"):
            proba = pipe.predict_proba([cleaned])[0]
            st.bar_chart(pd.DataFrame({"probability": proba}, index=[meta_c["label_names"][str(c)] for c in pipe.named_steps["clf"].classes_]))
        with st.expander("Text after cleaning"):
            st.write(cleaned if cleaned else "(nothing left after cleaning)")
        st.caption(f"Model: {model_c}, TF-IDF vocabulary of {meta_c['vocabulary_size']:,} terms")
