import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input

# Load model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("mango_classification_mobilenetv3_model.keras")
    return model

model = load_model()

# Class labels (UPDATE if needed)
class_labels = [
    "Amrapali",
    "Baiganpalli",
    "Dasheri",
    "Hapus",
    "Kalmi",
    "Kesar",
    "Neelam",
    "Ranwal"
]

st.title("🥭 MangoVision")
st.write("Upload a mango image to classify its variety")

uploaded_file = st.file_uploader("Upload Image", type=["jpg","png","jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width='stretch')

    if st.button("Predict"):
        with st.spinner("Analyzing..."):
            img = image.resize((224,224))
            img_array = np.array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = preprocess_input(img_array)

            preds = model.predict(img_array)[0]

            idx = np.argmax(preds)
            label = class_labels[idx]
            conf = preds[idx]*100

            st.success(f"Prediction: {label}")
            st.info(f"Confidence: {conf:.2f}%")

            st.subheader("Top 3 Predictions")
            top3 = preds.argsort()[-3:][::-1]
            for i in top3:
                st.write(f"{class_labels[i]} → {preds[i]*100:.2f}%")
