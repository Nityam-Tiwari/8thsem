# Training Guide (Real Model)

This folder helps you train a real `deepfake_model.h5` that the Flask backend will load in **Model mode**.

## 1. Create a small dataset subset (recommended for MVP)

Prepare two folders containing images:
- `REAL` images: any sources (labeled real)
- `FAKE/DEEPFAKE` images: any sources (labeled fake)

The easiest layout is just any folder with images inside (subfolders are OK).

Then run:

```powershell
python make_subset.py `
  --source_real "PATH_TO_REAL_IMAGES" `
  --source_fake "PATH_TO_FAKE_IMAGES" `
  --out_dir "data" `
  --train_per_class 800 `
  --val_per_class 200
```

This creates:
`training/data/train/real`, `training/data/train/fake`, `training/data/val/real`, `training/data/val/fake`

## 2. Train the model

Run from inside the `training` folder:

```powershell
python train_model.py `
  --data_dir "data" `
  --epochs 8 `
  --batch_size 16
```

Outputs:
- `backend/model/deepfake_model.h5` (overwritten)
- `backend/model/training_metrics.json` (accuracy + confusion matrix data)

## 3. Backend + UI

Restart Flask backend after training:

```powershell
cd ..\backend
venv\Scripts\python app.py
```

Then open the UI:
- React: `http://localhost:5173`
- Flask API: `http://localhost:5000`

## Notes for presentation

- The model is a transfer-learning classifier (`MobileNetV2` + classification head).
- The exported model output means **P(fake)** (probability that the image is FAKE).
- Your report should include `training_metrics.json` confusion matrix + validation accuracy.

