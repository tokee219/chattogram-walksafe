from pathlib import Path

import streamlit as st
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best.pt"

st.set_page_config(page_title="Chattogram WalkSafe", page_icon="🚶")
st.title("Chattogram WalkSafe")
st.write("Upload a footpath photo to check if it is blocked.")


@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


if not MODEL_PATH.exists():
    st.error("Model file not found. Add the trained model as models/best.pt in the repo.")
    st.stop()

model = load_model()


def level(p_blocked):
    # Approximate levels from the model's confidence (not measured area).
    if p_blocked < 0.30:
        return "Clear"
    elif p_blocked < 0.70:
        return "Partially Blocked"
    return "Heavily Blocked"


file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file).convert("RGB")
    st.image(img, use_container_width=True)

    result = model.predict(img, verbose=False)[0]
    names = result.names  # {0: 'Encroached', 1: 'Unencroached'}
    blocked_id = [k for k, v in names.items() if v == "Encroached"][0]
    p_blocked = float(result.probs.data[blocked_id])
    answer = level(p_blocked)

    st.subheader(answer)
    st.write(f"Chance of obstruction: {p_blocked:.0%}")
