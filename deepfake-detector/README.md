# DeepFake Image Detection System (MVP)

This is a beginner-friendly end-to-end college MVP web app that lets users upload an image and get a prediction:

- `REAL`
- `FAKE / DEEPFAKE`

Tech stack:
 - Frontend: React + Tailwind CSS
 - Backend: Flask (Python)
 - AI/ML: TensorFlow/Keras
 - Image processing: OpenCV + Pillow

## What you need

- Python 3.9+ (recommended)
- Node.js 18+ (recommended)

## Project structure

```
deepfake-detector/
│
├── backend/
│   ├── app.py
│   ├── requirements.txt
│   └── model/
│       └── deepfake_model.h5
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── (Vite + Tailwind config files)
│
└── README.md
```

## Backend (Flask) setup and run

1. Open a terminal and go to the backend folder:
   - `cd deepfake-detector/backend`

2. Create a virtual environment (Windows):
   - `python -m venv venv`
   - `venv\\Scripts\\activate`

3. Install dependencies:
   - `pip install -r requirements.txt`

4. Start the API server:
   - `python app.py`

Backend runs at:
- `http://localhost:5000`

### API endpoint

`POST /predict`

- Content type: `multipart/form-data`
- Form field name: `image`

Example response:
```json
{
  "prediction": "Fake",
  "confidence": "92%"
}
```

## Frontend (React) setup and run

1. Open another terminal and go to the frontend folder:
   - `cd deepfake-detector/frontend`

2. Install dependencies:
   - `npm install`

3. Start the dev server:
   - `npm run dev`

Frontend runs at:
- `http://localhost:5173`

## Model file note (mock fallback)

The backend expects your trained Keras model at:
- `backend/model/deepfake_model.h5`

If the file is missing or cannot be loaded, the app automatically uses a deterministic mock prediction so the MVP remains fully runnable for demos.

To use the real model, replace `backend/model/deepfake_model.h5` with your trained model file.

## Optional: Train your own model (recommended for accurate demos)

If you don’t have a trained model yet, you can train one using the scripts in `training/`.

### 1) Create a small subset

Place your images in two folders (any subfolders are OK):
- REAL images folder
- FAKE/DEEPFAKE images folder

Then run:

```powershell
cd deepfake-detector\training
python make_subset.py `
  --source_real "PATH_TO_REAL_IMAGES" `
  --source_fake "PATH_TO_FAKE_IMAGES" `
  --out_dir "data" `
  --train_per_class 800 `
  --val_per_class 200
```

### 2) Train (exports `backend/model/deepfake_model.h5`)

```powershell
python train_model.py `
  --data_dir "data" `
  --epochs 8 `
  --batch_size 16
```

It will also write:
- `backend/model/training_metrics.json` (includes validation confusion matrix)

### 3) Restart the backend

```powershell
cd ..\backend
venv\Scripts\python app.py
```

