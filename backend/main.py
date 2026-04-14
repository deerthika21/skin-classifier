from fastapi import FastAPI, File, UploadFile, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from database import get_db, Prediction
from gradcam import get_gradcam_heatmap, preprocess_for_gradcam
import tensorflow as tf
import numpy as np

app = FastAPI(title="Skin Disease Classifier API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

CLASS_NAMES = [
    "Melanoma",
    "Melanocytic nevi",
    "Basal cell carcinoma",
    "Actinic keratoses",
    "Benign keratosis",
    "Dermatofibroma",
    "Vascular lesions"
]

RISK = {
    "Melanoma":              "high",
    "Basal cell carcinoma":  "high",
    "Actinic keratoses":     "medium",
    "Vascular lesions":      "medium",
    "Melanocytic nevi":      "low",
    "Benign keratosis":      "low",
    "Dermatofibroma":        "low"
}

print("Loading model...")
model = tf.keras.models.load_model("skin_model.keras")
print("Model ready!")


@app.get("/")
def root():
    return {"status": "Skin classifier API is running"}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    img_bytes = await file.read()
    img_array = preprocess_for_gradcam(img_bytes)

    # Get predictions
    probs = model.predict(img_array, verbose=0)[0]
    top3_idx = np.argsort(probs)[-3:][::-1]

    predictions = [
        {
            "disease": CLASS_NAMES[i],
            "confidence": round(float(probs[i]) * 100, 1)
        }
        for i in top3_idx
    ]

    top_class  = predictions[0]["disease"]
    risk_level = RISK.get(top_class, "low")

    # Generate Grad-CAM
    try:
        heatmap_b64 = get_gradcam_heatmap(model, img_array)
    except Exception:
        heatmap_b64 = None

    # Save to database
    db.add(Prediction(
        filename   = file.filename,
        top_class  = top_class,
        confidence = predictions[0]["confidence"],
        risk_level = risk_level
    ))
    db.commit()

    return {
        "predictions": predictions,
        "risk_level":  risk_level,
        "gradcam":     heatmap_b64
    }


@app.get("/history")
def history(db: Session = Depends(get_db)):
    rows = db.query(Prediction).order_by(
        Prediction.created_at.desc()
    ).limit(10).all()
    return [
        {
            "disease":    r.top_class,
            "confidence": r.confidence,
            "risk":       r.risk_level,
            "time":       r.created_at.strftime("%b %d, %H:%M")
        }
        for r in rows
    ]