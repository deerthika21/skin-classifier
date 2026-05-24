# 🔬 Skin Disease Classifier AI

An AI-powered web app that detects 7 types of skin diseases from images.

## ✨ What it does
- Upload a skin image → AI classifies the disease
- Shows confidence % for top 3 predictions
- Shows risk level (High / Medium / Low)
- Shows Grad-CAM heatmap (what AI focused on)
- Saves prediction history

## 🏥 Diseases Detected
| Disease | Risk |
|---------|------|
| Melanoma | 🔴 High |
| Melanocytic Nevi | 🟢 Low |
| Basal Cell Carcinoma | 🔴 High |
| Actinic Keratoses | 🟡 Medium |
| Benign Keratosis | 🟢 Low |
| Dermatofibroma | 🟢 Low |
| Vascular Lesions | 🟡 Medium |

## 📊 Model Performance
- **Accuracy: 88.72%** on HAM10000 dataset
- Base model: EfficientNetB0 (Transfer Learning)
- Training images: 10,015

## 🛠️ Tech Stack
- **AI:** TensorFlow + EfficientNetB0
- **Backend:** FastAPI + SQLite
- **Frontend:** React + Vite

## 🚀 Run Locally

### Backend
```bash
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

## ⚠️ Disclaimer
For educational purposes only. Not a substitute for professional medical advice.

## 👩‍💻 Author
*Deerthika*
