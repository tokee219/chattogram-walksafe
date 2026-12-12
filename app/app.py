from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best.pt"
REPORTS_PATH = ROOT / "reports.csv"

NOT_FOOTPATH_LIMIT = 0.50  # if the model gives NotFootpath this much or more, stop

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
place = st.text_input("Place name (for example, GEC Circle)")
col1, col2 = st.columns(2)
lat = col1.number_input("Latitude", value=22.3569, format="%.6f")
lon = col2.number_input("Longitude", value=91.7832, format="%.6f")

if file:
    img = Image.open(file).convert("RGB")
    st.image(img, use_container_width=True)

    result = model.predict(img, verbose=False)[0]
    names = result.names  # {0: 'Encroached', 1: 'NotFootpath', 2: 'Unencroached'}
    probs = result.probs.data.tolist()
    p = {names[i]: probs[i] for i in names}

    if p["NotFootpath"] >= NOT_FOOTPATH_LIMIT:
        st.warning("No footpath detected. Please upload a clear photo of a footpath.")
    else:
        # chance of obstruction among the two footpath classes
        p_blocked = p["Encroached"] / (p["Encroached"] + p["Unencroached"])
        answer = level(p_blocked)

        st.subheader(answer)
        st.write(f"Chance of obstruction: {p_blocked:.0%}")

        if st.button("Save report"):
            row = {
                "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "place": place,
                "latitude": lat,
                "longitude": lon,
                "p_blocked": round(p_blocked, 3),
                "level": answer,
            }
            pd.DataFrame([row]).to_csv(
                REPORTS_PATH, mode="a", header=not REPORTS_PATH.exists(), index=False
            )
            st.success("Saved")

if REPORTS_PATH.exists():
    st.subheader("Saved reports")
    data = pd.read_csv(REPORTS_PATH)
    st.dataframe(data)
    st.map(data[["latitude", "longitude"]])

st.caption("Note: results are a model estimate. The three levels are approximate.")
