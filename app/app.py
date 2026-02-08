import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Diamonds Price Predictor", page_icon="💎")

st.title("💎 Previsão de Preço de Diamantes")
st.write("Preencha as características do diamante e clique em **Prever**.")

# Caminho do modelo treinado (na raiz do projeto, pasta models/)
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "diamond_price_model.joblib"

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado em: {MODEL_PATH}\n"
            "Treine o modelo antes: python train.py"
        )
    return joblib.load(MODEL_PATH)

model = load_model()

with st.form("diamond_form"):
    col1, col2 = st.columns(2)

    with col1:
        carat = st.number_input("carat", min_value=0.1, max_value=10.0, value=1.0, step=0.01)
        cut = st.selectbox("cut", ["Fair", "Good", "Very Good", "Premium", "Ideal"])
        color = st.selectbox("color", ["D", "E", "F", "G", "H", "I", "J"])
        clarity = st.selectbox("clarity", ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"])

    with col2:
        depth = st.number_input("depth", min_value=40.0, max_value=80.0, value=61.5, step=0.1)
        table = st.number_input("table", min_value=40.0, max_value=100.0, value=57.0, step=0.1)
        x = st.number_input("x (length)", min_value=0.0, max_value=20.0, value=6.5, step=0.01)
        y = st.number_input("y (width)", min_value=0.0, max_value=20.0, value=6.5, step=0.01)
        z = st.number_input("z (depth)", min_value=0.0, max_value=20.0, value=4.0, step=0.01)

    submitted = st.form_submit_button("Prever")

if submitted:
    input_df = pd.DataFrame([{
        "carat": carat,
        "cut": cut,
        "color": color,
        "clarity": clarity,
        "depth": depth,
        "table": table,
        "x": x,
        "y": y,
        "z": z,
    }])

    pred = model.predict(input_df)[0]
    st.success(f"Preço previsto: **${pred:,.2f}**")
