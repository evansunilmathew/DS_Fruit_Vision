from pathlib import Path
import joblib
from PIL import Image
import streamlit as st

from cnn_features import extract_cnn_embedding_from_pil

st.set_page_config(page_title="Fruit Photo Classifier", page_icon="🍓", layout="centered")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "fruit_image_model.pkl"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("🍓 Fruit Photo Classifier")
st.write("Upload a fruit image to classify it using MobileNetV2 embeddings.")

if not MODEL_PATH.exists():
    st.error("`fruit_image_model.pkl` not found. Run `python .\\train_image.py` first.")
    st.stop()

model = load_model()
uploaded_file = st.file_uploader("Choose a fruit image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    features = extract_cnn_embedding_from_pil(image).reshape(1, -1)
    prediction = model.predict(features)[0]

    st.success(f"### Predicted Fruit: **{str(prediction).replace('_', ' ').title()}**")

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        confidence = float(probabilities.max() * 100)
        st.metric("Confidence", f"{confidence:.1f}%")

        top_idx = probabilities.argsort()[::-1][:3]
        st.subheader("Top Matches")
        for i in top_idx:
            label = str(model.classes_[i]).replace("_", " ").title()
            prob = float(probabilities[i] * 100)
            st.write(f"- **{label}:** {prob:.1f}%")
