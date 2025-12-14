import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input
from PIL import Image
import matplotlib.pyplot as plt
from lime import lime_image
from skimage.segmentation import mark_boundaries

# -------------------------------
# CONFIG
# -------------------------------
IMG_SIZE = (128, 128)
CLASS_NAMES = ['colon_aca', 'colon_n', 'lung_aca', 'lung_n', 'lung_scc']

st.set_page_config(page_title="Cancer Detection", layout="centered")
st.title("🧬 Lung & Colon Cancer Detection")

st.markdown("""
**Model:** EfficientNetV2  
**Feature Enhancement:** Wavelet Scattering Transform (WST)   
**Explainability:** Grad-CAM & LIME  
""")


# -------------------------------
# LOAD MODEL
# -------------------------------
@st.cache_resource
def load_trained_model():
    return load_model("model/efficientnet_model.h5")

model = load_trained_model()

# -------------------------------
# IMAGE PREPROCESSING
# -------------------------------
def preprocess_image(img):
    img = img.resize(IMG_SIZE)
    img_array = np.array(img)
    img_array = preprocess_input(img_array)
    return np.expand_dims(img_array, axis=0)

# -------------------------------
# GRAD-CAM
# -------------------------------
def grad_cam(img_array, model, layer_name="top_conv"):
    grad_model = tf.keras.models.Model(
        model.inputs,
        [model.get_layer(layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        class_idx = tf.argmax(predictions[0])
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / tf.reduce_max(heatmap)
    return heatmap.numpy()

# -------------------------------
# LIME
# -------------------------------
explainer = lime_image.LimeImageExplainer()

def lime_predict(images):
    images = preprocess_input(images)
    return model.predict(images)

# -------------------------------
# UI
# -------------------------------
uploaded_file = st.file_uploader("Upload Histopathology Image", type=["jpg","png","jpeg"])

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=True)

    img_array = preprocess_image(img)
    preds = model.predict(img_array)
    pred_class = CLASS_NAMES[np.argmax(preds)]
    confidence = np.max(preds) * 100

    st.subheader("Prediction Result")
    st.write(f"**Class:** {pred_class}")
    st.write(f"**Confidence:** {confidence:.2f}%")

    # -------------------------------
    # Grad-CAM
    # -------------------------------
    st.subheader("Grad-CAM Visualization")
    heatmap = grad_cam(img_array, model)

    fig, ax = plt.subplots()
    ax.imshow(img)
    ax.imshow(heatmap, cmap="jet", alpha=0.5)
    ax.axis("off")
    st.pyplot(fig)

    # -------------------------------
    # LIME
    # -------------------------------
    st.subheader("LIME Explanation")
    explanation = explainer.explain_instance(
        np.array(img.resize(IMG_SIZE)).astype("double"),
        lime_predict,
        top_labels=1,
        hide_color=0,
        num_samples=1000
    )

    lime_img, mask = explanation.get_image_and_mask(
        explanation.top_labels[0],
        positive_only=True,
        hide_rest=False
    )

    fig2, ax2 = plt.subplots()
    ax2.imshow(mark_boundaries(lime_img, mask))
    ax2.axis("off")
    st.pyplot(fig2)
