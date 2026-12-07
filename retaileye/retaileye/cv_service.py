"""
RetailEye CV service: exposes the OpenCV shelf pipeline over HTTP so the
web app can use it.

Run from this folder:
    pip install -r ../requirements.txt
    uvicorn cv_service:app --port 8001

Optional: put reference product photos in ./planogram named <SKU_ID>.jpg
(e.g. COKE_330_6P.jpg). Their ORB descriptors are used to guess which SKU
belongs next to each gap. Without reference photos every gap is returned
with expected_sku = "UNKNOWN", and the web app asks Gemini to name it.
"""
import base64
import glob
import os

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

from cv_pipeline import process_shelf_image

PLANOGRAM_DIR = os.environ.get(
    "PLANOGRAM_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "planogram")
)


def load_planogram(directory):
    """Build {sku_id: {"descriptors": ORB descriptors}} from reference photos."""
    orb = cv2.ORB_create(nfeatures=500)
    planogram = {}
    for path in glob.glob(os.path.join(directory, "*")):
        sku_id, ext = os.path.splitext(os.path.basename(path))
        if ext.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        _, descriptors = orb.detectAndCompute(image, None)
        planogram[sku_id] = {"descriptors": descriptors}
    return planogram


PLANOGRAM = load_planogram(PLANOGRAM_DIR) if os.path.isdir(PLANOGRAM_DIR) else {}

app = FastAPI(title="RetailEye CV service")


@app.get("/health")
def health():
    return {"status": "ok", "planogram_skus": len(PLANOGRAM)}


def to_api_gap(gap):
    """Convert one pipeline gap (numpy types, 0-based level) to the app's JSON shape."""
    return {
        "shelf_level": int(gap["shelf_level"]) + 1,
        "x_position_cm": round(float(gap["x_position_cm"]), 1),
        "gap_width_cm": round(float(gap["width_cm"]), 1),
        "expected_sku": gap.get("expected_sku", "UNKNOWN"),
        "confidence": round(float(gap.get("confidence", 0.0)), 2),
    }


@app.post("/analyze")
async def analyze(image: UploadFile = File(...)):
    data = await image.read()
    image_bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode the uploaded image")

    result = process_shelf_image(image_bgr, PLANOGRAM)

    ok, jpeg = cv2.imencode(".jpg", result["annotated_frame"])
    annotated = "data:image/jpeg;base64," + base64.b64encode(jpeg.tobytes()).decode() if ok else None

    return {
        "source": "opencv",
        "shelf_count": int(result["shelf_count"]),
        "gaps": [to_api_gap(g) for g in result["gaps"]],
        "annotated_frame": annotated,
    }
