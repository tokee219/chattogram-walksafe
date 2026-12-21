from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

from obstacles import detect_obstacles, draw_boxes, summary

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best.pt"            # footpath classifier (3 classes)
OBSTACLE_PATH = ROOT / "models" / "obstacles.pt"    # obstacle detector (our own model)
REPORTS_PATH = ROOT / "reports.csv"

NOT_FOOTPATH_LIMIT = 0.50  # NotFootpath probability at or above this means "no footpath"

st.set_page_config(page_title="Chattogram WalkSafe", page_icon="🚶")
st.title("Chattogram WalkSafe")
st.write("Upload a footpath photo to check if it is blocked.")


@st.cache_resource
def load_classifier():
    return YOLO(str(MODEL_PATH))


@st.cache_resource
def load_obstacle_model():
    return YOLO(str(OBSTACLE_PATH))


if not MODEL_PATH.exists():
    st.error("Model file not found. Add the trained model as models/best.pt in the repo.")
    st.stop()

classifier = load_classifier()
obstacle_model = load_obstacle_model() if OBSTACLE_PATH.exists() else None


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

    result = classifier.predict(img, verbose=False)[0]
    names = result.names  # {0: 'Encroached', 1: 'NotFootpath', 2: 'Unencroached'}
    probs = result.probs.data.tolist()
    p = {names[i]: probs[i] for i in names}

    if p["NotFootpath"] >= NOT_FOOTPATH_LIMIT:
        st.image(img, use_container_width=True)
        st.warning("No footpath detected. Please upload a clear photo of a footpath.")
    else:
        p_blocked = p["Encroached"] / (p["Encroached"] + p["Unencroached"])
        answer = level(p_blocked)

        obstacles = []
        if obstacle_model is not None and answer != "Clear":
            obstacles = detect_obstacles(obstacle_model, img)

        if obstacles:
            st.image(draw_boxes(img, obstacles), use_container_width=True)
        else:
            st.image(img, use_container_width=True)

        st.subheader(answer)
        st.write(f"Chance of obstruction: {p_blocked:.0%}")

        if obstacles:
            st.write(f"Marked obstacles: {summary(obstacles)}")
        elif answer != "Clear" and obstacle_model is not None:
            st.write("No single obstacle could be marked on this photo.")
        st.caption("Pedestrians are not marked as a blockage.")

        if st.button("Save report"):
            row = {
                "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "place": place,
                "latitude": lat,
                "longitude": lon,
                "p_blocked": round(p_blocked, 3),
                "level": answer,
                "obstacles": summary(obstacles),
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
