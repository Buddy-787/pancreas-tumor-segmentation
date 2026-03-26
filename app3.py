import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras import backend as K
from PIL import Image
import cv2
import cv2

import io

# Define and register the custom metric
@tf.keras.utils.register_keras_serializable()
def dice_coefficient(y_true, y_pred):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + 1e-7) / (K.sum(y_true_f) + K.sum(y_pred_f) + 1e-7)

@tf.keras.utils.register_keras_serializable()
def iou(y_true, y_pred):
    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - intersection
    return (intersection + 1e-7) / (union + 1e-7)

# Load the model with the registered custom function
@st.cache_resource
def load_model_with_custom_objects():
    return tf.keras.models.load_model(
        'best_unet_model.keras',
        custom_objects={
            'dice_coefficient': dice_coefficient,
            'iou': iou
        }
    )

# Load the model
model = load_model_with_custom_objects()

# Streamlit application
st.title("Cancer Segmentation using U-Net")
st.write("Upload a grayscale image to segment cancer regions.")

uploaded_file = st.file_uploader("Choose a grayscale image...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # Load the uploaded image
    image = Image.open(uploaded_file).convert("L")  # Convert to grayscale
    st.image(image, caption="Uploaded Image", width="stretch")

    # Preprocess the image
    img_array = np.array(image)
    img_resized = cv2.resize(img_array, (128, 128))  # Resize to match model input size
    img_normalized = img_resized / 255.0  # Normalize pixel values
    img_input = np.expand_dims(img_normalized, axis=(0, -1))  # Add batch and channel dimensions

    # Predict the mask
    prediction = model.predict(img_input)
    predicted_mask = np.squeeze(prediction > 0.5)  # Apply threshold and squeeze dimensions

    # Create a red (darker) mask
    mask_overlay = np.zeros_like(img_resized, dtype=np.uint8)
    mask_overlay[predicted_mask] = 255  # Darker red tone
    # mask_overlay = cv2.merge([mask_overlay, mask_overlay * 0, mask_overlay * 0])  # Red mask in RGB
    
    mask_overlay = cv2.merge([mask_overlay*0, mask_overlay, mask_overlay * 0])  # green mask in RGB
    
    # mask_overlay = cv2.merge([mask_overlay*0, mask_overlay * 0, mask_overlay])  # blue mask in RGB

    # Overlay the mask on the original image
    overlaid_image = cv2.cvtColor(img_resized, cv2.COLOR_GRAY2RGB)  # Convert to RGB
    overlaid_image = cv2.addWeighted(overlaid_image, 0.7, mask_overlay, 0.3, 0)

    st.image(overlaid_image, caption="Segmented Image with Mask", width="stretch")

    # Allow users to download the segmented image
    segmented_image_pil = Image.fromarray(overlaid_image)  # Convert to PIL Image
    buf = io.BytesIO()
    segmented_image_pil.save(buf, format="PNG")
    byte_im = buf.getvalue()
    
    st.download_button(
        label="Download Segmented Image",
        data=byte_im,
        file_name="segmented_image.png",
        mime="image/png"
    )
