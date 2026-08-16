import streamlit as st
import numpy as np
from streamlit_drawable_canvas import st_canvas
from tensorflow import keras
from PIL import Image, ImageOps

st.set_page_config(page_title="Digit Classifier", page_icon="🔢", layout="centered")

st.title("🔢 Handwritten Digit Classifier")
st.write("Draw a digit (0–9) below, and the neural network will predict it.")


@st.cache_resource
def load_model():
    return keras.models.load_model("model.h5")


model = load_model()

col1, col2 = st.columns(2)

with col1:
    st.subheader("Draw here")
    canvas_result = st_canvas(
        fill_color="black",
        stroke_width=18,
        stroke_color="white",
        background_color="black",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas",
    )

with col2:
    st.subheader("Prediction")
    predict_placeholder = st.empty()
    chart_placeholder = st.empty()


def preprocess(image_data: np.ndarray) -> np.ndarray:
    """Convert the 280x280 RGBA canvas drawing into a 28x28 normalized array."""
    # Use alpha channel-free RGB, convert to grayscale
    img = Image.fromarray(image_data.astype("uint8"), mode="RGBA").convert("L")
    img = img.resize((28, 28), Image.LANCZOS)
    arr = np.array(img).astype("float32") / 255.0
    return arr


if canvas_result.image_data is not None and canvas_result.image_data.sum() > 0:
    arr = preprocess(canvas_result.image_data)
    pred = model.predict(arr.reshape(1, 28, 28), verbose=0)[0]
    predicted_digit = int(np.argmax(pred))

    predict_placeholder.markdown(f"## Predicted digit: **{predicted_digit}**")
    predict_placeholder.markdown(
        f"## Predicted digit: **{predicted_digit}**  \nConfidence: {pred[predicted_digit]*100:.1f}%"
    )
    chart_placeholder.bar_chart({"probability": pred})
else:
    predict_placeholder.info("Waiting for you to draw a digit...")

st.divider()
if st.button("Clear prediction / rerun"):
    st.rerun()
