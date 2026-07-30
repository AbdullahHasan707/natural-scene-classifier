import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json

# ------------------------- Page Config -------------------------
st.set_page_config(
    page_title="Nature Scene Classifier",
    page_icon="🏞️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------- Custom CSS -------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
    }

    .main-header {
        background: linear-gradient(90deg, #1b5e20, #43a047);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }

    .prediction-card {
        background: linear-gradient(135deg, #e8f5e9, #c8e6c9);
        padding: 2rem;
        border-radius: 16px;
        text-align: center;
        box-shadow: 0 8px 20px rgba(0,0,0,0.08);
        margin-top: 1.5rem;
    }

    .stProgress > div > div > div > div {
        background-color: #43a047;
    }

    .sidebar .sidebar-content {
        background-color: #f1f8e9;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------- Load Model -------------------------
@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model("vgg16_scene_classifier.keras")
    with open("class_names.json", "r") as f:
        class_names = json.load(f)
    return model, class_names

model, class_names = load_assets()

# ------------------------- Sidebar -------------------------
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2917/2917242.png", width=80)
    st.title("About the Model")
    st.markdown("""
    **Model:** VGG16 (Transfer Learning)  
    **Dataset:** Intel Image Classification  
    **Classes:** 6 natural scenes  
    **Test Accuracy:** ≈ 85%
    
    ---
    **Classes:**
    - 🏢 Buildings  
    - 🌲 Forest  
    - 🧊 Glacier  
    - ⛰️ Mountain  
    - 🌊 Sea  
    - 🛣️ Street  
    """)
    st.info("Upload a clear image for best results.")

# ------------------------- Main Header -------------------------
st.markdown("""
<div class="main-header">
    <h1>🏞️ Natural Scene Classifier</h1>
    <p>Upload an image and let AI identify the scene</p>
</div>
""", unsafe_allow_html=True)

# ------------------------- File Uploader -------------------------
uploaded_file = st.file_uploader(
    "Drag & drop or click to upload an image",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed"
)

col1, col2 = st.columns([1, 1])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    with col1:
        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

    # Preprocess
    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    with st.spinner("🔍 Analyzing the scene..."):
        preds = model.predict(img_array, verbose=0)[0]
        pred_idx = np.argmax(preds)
        pred_label = class_names[pred_idx]
        confidence = preds[pred_idx] * 100

    with col2:
        st.subheader("Prediction Result")
        
        st.markdown(f"""
        <div class="prediction-card">
            <h2 style="color:#1b5e20; margin-bottom:0.3rem;">{pred_label.title()}</h2>
            <h3 style="color:#2e7d32;">{confidence:.1f}% Confidence</h3>
        </div>
        """, unsafe_allow_html=True)

        st.write("")
        st.write("**All Class Probabilities**")

        # Sort predictions
        sorted_preds = sorted(zip(class_names, preds), key=lambda x: x[1], reverse=True)

        for cls, prob in sorted_preds:
            percentage = prob * 100
            st.progress(float(prob), text=f"{cls.title():<10} {percentage:.1f}%")

else:
    st.info("👆 Please upload an image to get started")