# PyTorch FastAPI Backend (Milestone 1: Clean-Image Inference)

Backend API for **Adversarial Robustness Amplification in CNNs Through Adaptive Lightweight Defense Mechanism**.

## Checkpoint Requirements

Place the three trained `.pth` `state_dict` files inside `backend/models/`:

- `backend/models/MobileNetV2_best.pth`
- `backend/models/ShuffleNetV2_best.pth`
- `backend/models/SqueezeNet_best.pth`

## Windows PowerShell Setup & Run

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

## Endpoints

- `GET /health` — Backend status, CUDA/CPU device info, and checkpoint load status.
- `GET /api/models` — Lists `MobileNetV2`, `ShuffleNetV2`, and `SqueezeNet` with load status.
- `POST /api/predict` — Accepts `model_name` (form field) and `file` (image upload), returning `predicted_class`, `confidence`, and `probabilities`.
