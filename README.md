# Adversarial Robustness Amplification in CNNs Through Adaptive Lightweight Defense Mechanism

Interactive research demo and PyTorch evaluation suite comparing **MobileNetV2**, **ShuffleNetV2**, and **SqueezeNet** on **CIFAR-10** under **FGSM** and **PGD-10** attacks with lightweight preprocessing defenses (**Gaussian**, **JPEG**, **Bit-Depth**) and **validation-driven Adaptive Selection**.

---

## Prerequisites (Windows)
1. **Python 3.10 – 3.12** (with `python` added to PATH)
2. **Node.js 18+** (includes `npm`)

---

## Quick Start (Recommended)

1. **Start the PyTorch FastAPI Backend:**
   Double-click `start_backend.bat` (or run `.\start_backend.bat` in PowerShell).
   - On first run, it creates `backend\.venv`, installs `backend\requirements.txt`, and starts Uvicorn at `http://127.0.0.1:8000`.

2. **Start the React + Vite Frontend:**
   Double-click `start_frontend.bat` (or run `.\start_frontend.bat` in PowerShell).
   - On first run, it installs `npm` packages and starts Vite at `http://localhost:5173`.

3. Open `http://localhost:5173` in your browser.

---

## Configuring the Backend URL
By default, the frontend connects to `http://127.0.0.1:8000`.
To change it, edit `BACKEND_BASE_URL` in [src/services/apiClient.ts](src/services/apiClient.ts):
```ts
export const BACKEND_BASE_URL = 'http://127.0.0.1:8000';
```

---

## Before Creating a `.zip` to Share
To keep the archive small and portable, **exclude** these local/generated folders when zipping:
- `node_modules\`
- `dist\`
- `backend\.venv\`
- `backend\__pycache__\`

**Keep** `backend\checkpoints\` (`MobileNetV2_best.zip`, `ShuffleNetV2_best.zip`, `SqueezeNet_best.zip`) and `public\samples\` so the models and CIFAR-10 sample images work out of the box.
