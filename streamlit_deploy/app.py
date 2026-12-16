import os, io, json, csv
from pathlib import Path
import numpy as np, cv2, streamlit as st
from ultralytics import YOLO

try:
    if not os.environ.get("OPENROUTER_API_KEY") and "OPENROUTER_API_KEY" in st.secrets:
        os.environ["OPENROUTER_API_KEY"] = st.secrets["OPENROUTER_API_KEY"]
except Exception:
    pass

from pipeline import *

st.set_page_config(page_title="Business Card Reader", layout="wide")
st.title("Multilingual Business Card Reader")

@st.cache_resource
def load_model():
    found = sorted(Path(".").rglob("best.pt"), key=lambda p: p.stat().st_mtime)
    if not found:
        st.error("best.pt not found. Put it in the app folder or train the model first.")
        st.stop()
    return YOLO(str(found[-1]))

model = load_model()
target = st.sidebar.selectbox("Translate to", ["None", "English", "Arabic", "French", "Spanish"])
file = st.file_uploader("Upload a business card", type=["jpg", "jpeg", "png"])

if file:
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    with st.spinner("Reading card..."):
        out = run_pipeline(img, model, None if target == "None" else target)

    c1, c2 = st.columns(2)
    c1.image(cv2.cvtColor(out["card"], cv2.COLOR_BGR2RGB), caption="Detected card")
    c1.caption(f"OCR languages: {out['ocr']['lang']} | confidence: {out['ocr']['mean_conf']}")
    with c1.expander("Raw OCR text"):
        st.text(out["raw_ocr_text"])

    edited = {}
    for k, v in out["original"].items():
        if isinstance(v, list):
            edited[k] = [x.strip() for x in c2.text_area(k, "\n".join(v)).splitlines() if x.strip()]
        else:
            edited[k] = c2.text_input(k, v or "") or None

    for issue in out["validation"]["issues"]:
        st.warning(issue)

    if out["translated"]:
        st.subheader(f"Translation ({target})")
        st.json(out["translated"])

    record = {"original": edited, "translated": out["translated"]}
    st.download_button("Export JSON", json.dumps(record, ensure_ascii=False, indent=2),
                       "card.json", "application/json")
    buf = io.StringIO(); w = csv.writer(buf); w.writerow(edited.keys())
    w.writerow(["; ".join(v) if isinstance(v, list) else (v or "") for v in edited.values()])
    st.download_button("Export CSV", "\ufeff" + buf.getvalue(), "card.csv", "text/csv")