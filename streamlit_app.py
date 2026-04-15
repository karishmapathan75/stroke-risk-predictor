from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import lightgbm as lgb
import joblib
import streamlit as st

# ── Model definition ────────────────────────────────────────────────────────

class StrokeMLP(nn.Module):
    def __init__(self, cat_dims, num_numerical, hidden_dims, dropout):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_unique, emb_dim) for num_unique, emb_dim in cat_dims
        ])
        total_emb_dim = sum(emb_dim for _, emb_dim in cat_dims)
        input_dim = total_emb_dim + num_numerical
        layers = []
        in_dim = input_dim
        for out_dim in hidden_dims:
            layers += [nn.Linear(in_dim, out_dim), nn.BatchNorm1d(out_dim), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, cat_inputs, num_inputs):
        embedded = [emb(cat_inputs[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat(embedded + [num_inputs], dim=1)
        return self.network(x).squeeze(1)


# ── Load models (cached so they only load once) ─────────────────────────────

MODEL_DIR = Path(__file__).parent

@st.cache_resource
def load_models():
    checkpoint = torch.load(MODEL_DIR / "model_mlp.pt", map_location="cpu", weights_only=False)
    mlp = StrokeMLP(
        cat_dims=checkpoint["cat_dims"],
        num_numerical=checkpoint["num_numerical"],
        hidden_dims=checkpoint["hidden_dims"],
        dropout=checkpoint["dropout"],
    )
    mlp.load_state_dict(checkpoint["model_state_dict"])
    mlp.eval()
    threshold = checkpoint.get("best_threshold", 0.5)

    lgb_model = lgb.Booster(model_file=str(MODEL_DIR / "model_lgb.txt"))
    preprocessor = joblib.load(MODEL_DIR / "preprocessor.pkl")
    return mlp, threshold, lgb_model, preprocessor

mlp_model, MLP_THRESHOLD, lgb_model, preprocessor = load_models()
scaler = preprocessor["scaler"]
label_encoders = preprocessor["label_encoders"]
CAT_COLS = preprocessor["cat_cols"]
NUM_COLS = preprocessor["num_cols"]


def preprocess(row: dict):
    df = pd.DataFrame([row])
    for col in CAT_COLS:
        df[col] = label_encoders[col].transform(df[col].astype(str))
    df[NUM_COLS] = scaler.transform(df[NUM_COLS])
    cat_tensor = torch.tensor(df[CAT_COLS].values, dtype=torch.long)
    num_tensor = torch.tensor(df[NUM_COLS].values, dtype=torch.float32)
    return cat_tensor, num_tensor, df


# ── UI ───────────────────────────────────────────────────────────────────────

st.title("Stroke Risk Predictor")
st.write("Enter a patient's details to get a stroke risk prediction from two models.")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.slider("Age", 1, 100, 50)
    hypertension = st.selectbox("Hypertension", [0, 1], format_func=lambda x: "Yes" if x else "No")
    heart_disease = st.selectbox("Heart Disease", [0, 1], format_func=lambda x: "Yes" if x else "No")
    ever_married = st.selectbox("Ever Married", ["Yes", "No"])

with col2:
    work_type = st.selectbox("Work Type", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
    residence_type = st.selectbox("Residence Type", ["Urban", "Rural"])
    avg_glucose_level = st.number_input("Average Glucose Level", min_value=50.0, max_value=300.0, value=100.0)
    bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)
    smoking_status = st.selectbox("Smoking Status", ["never smoked", "formerly smoked", "smokes", "Unknown"])

if st.button("Predict Stroke Risk", type="primary"):
    row = {
        "gender": gender, "age": float(age), "hypertension": hypertension,
        "heart_disease": heart_disease, "ever_married": ever_married,
        "work_type": work_type, "Residence_type": residence_type,
        "avg_glucose_level": avg_glucose_level, "bmi": bmi,
        "smoking_status": smoking_status,
    }
    cat_tensor, num_tensor, df = preprocess(row)

    with torch.no_grad():
        mlp_prob = torch.sigmoid(mlp_model(cat_tensor, num_tensor)).item()
    mlp_pred = "Yes" if mlp_prob >= MLP_THRESHOLD else "No"

    lgb_prob = float(lgb_model.predict(df[CAT_COLS + NUM_COLS])[0])
    lgb_pred = "Yes" if lgb_prob >= 0.5 else "No"

    st.header("Results")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("MLP (Neural Network)")
        color = "red" if mlp_pred == "Yes" else "green"
        st.markdown(f"**Stroke risk:** :{color}[{mlp_pred}]")
        st.metric("Probability", f"{mlp_prob * 100:.1f}%")
    with c2:
        st.subheader("LightGBM (Gradient Boosting)")
        color = "red" if lgb_pred == "Yes" else "green"
        st.markdown(f"**Stroke risk:** :{color}[{lgb_pred}]")
        st.metric("Probability", f"{lgb_prob * 100:.1f}%")

    st.info("Note: These predictions are for educational purposes only, not medical advice.")
