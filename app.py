import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import json
from PIL import Image
import os

# =========================
# Paths
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "model", "fish_model.h5")
CLASS_NAMES_PATH = os.path.join(BASE_DIR, "..", "class_names.json")

# =========================
# Load Model & Classes
# =========================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_class_names():
    with open(CLASS_NAMES_PATH, "r") as f:
        return json.load(f)

model = load_model()
class_names = load_class_names()

# =========================
# Preprocess Function
# =========================
def preprocess(img):
    img = img.resize((224, 224))
    arr = image.img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return arr

# =========================
# Custom Styles (CSS)
# =========================
st.markdown(
    """
    <style>
    /* Subtle background */
    .stApp {
        background: linear-gradient(135deg, #f9fcff, #e6f2ff);
    }

    /* Title Styling */
    .stTitle {
        font-size: 42px !important;
        color: #003366;
        text-align: center;
        font-weight: 900;
        margin-bottom: 20px;
    }

    /* Subtext */
    .stMarkdown {
        font-size: 18px !important;
        color: #00264d;
        text-align: center;
    }

    /* File uploader */
    .stFileUploader {
        text-align: center;
        padding: 15px;
        border-radius: 12px;
        background: #ffffffcc;
        border: 2px dashed #0077b6;
        transition: all 0.2s ease-in-out;
    }
    .stFileUploader:hover {
        background: #f1faff;
        border-color: #005f99;
    }

    /* Uploaded image */
    .uploadedImage {
        border: 3px solid #0077b6;
        border-radius: 15px;
        box-shadow: 0px 4px 15px rgba(0,0,0,0.15);
        margin: 20px auto;
        display: block;
    }

    /* Success box */
    .stSuccess {
        background-color: #e6f4ea !important;
        color: #1b5e20 !important;
        font-size: 20px !important;
        border-radius: 10px;
        padding: 12px;
        text-align: center;
        font-weight: bold;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0077b6, #0096c7, #00b4d8);
        color: white;
    }
    section[data-testid="stSidebar"] .css-1d391kg {
        color: white !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================
# Sidebar
# =========================
st.sidebar.title("ℹ️ About")
st.sidebar.info(
    """
    **Fish Species Classifier**  
    Upload a fish image and our deep learning model will predict its species.  

    ✅ Built with **TensorFlow & Streamlit**  
    ✅ Model: MobileNetV2  
    ✅ Author: Rubika  
    """
)

# =========================
# App Layout
# =========================
st.title("🐟 Fish Species Classification")
st.write("Upload a fish image to **predict its species**.")

uploaded_file = st.file_uploader("📷 Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="📸 Uploaded Image", use_container_width=True, output_format="PNG")
    
    arr = preprocess(img)
    pred = model.predict(arr)
    idx = np.argmax(pred)
    pred_class = class_names[idx]
    
    st.success(f"🎯 Predicted Species: **{pred_class}**")
