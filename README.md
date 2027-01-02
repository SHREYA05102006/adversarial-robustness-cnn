# Adversarial Robustness Amplification in Convolutional Neural Networks Through Adaptive Lightweight Defense Mechanisms

An end-to-end **PyTorch + FastAPI + React (TypeScript)** research platform and interactive laboratory for evaluating and mitigating $L_\infty$ adversarial attacks (**FGSM** and **PGD-10**) on lightweight Convolutional Neural Networks (**MobileNetV2**, **ShuffleNetV2**, **SqueezeNet**) using **validation-driven adaptive preprocessing defenses** (**Gaussian Denoising**, **JPEG Compression**, and **Bit-Depth Reduction**).

**GitHub Repository:** https://github.com/SHREYA05102006/adversarial-robustness-cnn.git

---

## Quick Start (Windows)

### Prerequisites
1. **Python 3.10 – 3.12** (with `python` added to PATH)
2. **Node.js 18+** (includes `npm`)

### Option A: One-Click Launchers (Recommended)
1. **Start the PyTorch FastAPI Backend:** Double-click `start_backend.bat` (or run `.\start_backend.bat` in PowerShell). On first run, it creates `backend\.venv`, installs `backend\requirements.txt`, and starts Uvicorn at `http://127.0.0.1:8000`.
2. **Start the React + Vite Frontend:** Double-click `start_frontend.bat` (or run `.\start_frontend.bat` in PowerShell). On first run, it installs `npm` packages and starts Vite at `http://localhost:5173`.
3. Open `http://localhost:5173` in your browser.

### Option B: Manual PowerShell Commands
```powershell
# Terminal 1 — Backend (run from the backend/ directory)
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

```powershell
# Terminal 2 — Frontend (open a separate PowerShell terminal in the project root directory)
npm install
npm run dev
```

### Configuring the Backend URL
By default, the frontend connects to `http://127.0.0.1:8000`. To change it, edit `BACKEND_BASE_URL` in [src/services/apiClient.ts](src/services/apiClient.ts):
```ts
export const BACKEND_BASE_URL = 'http://127.0.0.1:8000';
```

### Before Creating a `.zip` to Share
To keep the archive small and portable, **exclude** these local/generated folders when zipping:
- `node_modules\`
- `dist\`
- `backend\.venv\`
- `backend\__pycache__\`

**Keep** `backend\checkpoints\` (`MobileNetV2_best.zip`, `ShuffleNetV2_best.zip`, `SqueezeNet_best.zip`) and `public\samples\` so the models and CIFAR-10 sample images work out of the box.

---

## Table of Contents
1. [Project Overview & Problem Statement](#1-project-overview--problem-statement)
2. [Objectives & Key Features](#2-objectives--key-features)
3. [System Architecture & Workflow](#3-system-architecture--workflow)
4. [Dataset Details (CIFAR-10)](#4-dataset-details-cifar-10)
5. [Target Lightweight CNN Models](#5-target-lightweight-cnn-models)
6. [Adversarial Attack Algorithms](#6-adversarial-attack-algorithms)
7. [Lightweight Preprocessing Defenses](#7-lightweight-preprocessing-defenses)
8. [Validation-Driven Adaptive Defense Selection](#8-validation-driven-adaptive-defense-selection)
9. [Technologies & Software Requirements](#9-technologies--software-requirements)
10. [Project Folder Structure](#10-project-folder-structure)
11. [Selected Implementation Excerpts](#11-selected-implementation-excerpts)
12. [Experimental Configuration & Evaluation Methodology](#12-experimental-configuration--evaluation-methodology)
13. [Verified Results](#13-verified-results)
14. [Application Screenshots](#14-application-screenshots)
15. [Limitations & Future Enhancements](#15-limitations--future-enhancements)

---

## 1. Project Overview & Problem Statement

Deep Convolutional Neural Networks (CNNs) deployed on edge and mobile devices rely on lightweight architectures such as **MobileNetV2**, **ShuffleNetV2**, and **SqueezeNet** for low-latency inference. However, these models are highly vulnerable to **adversarial examples**—inputs perturbed with small-magnitude, visually subtle $L_\infty$-bounded perturbations ($\varepsilon = 8/255$) that can severely degrade classification accuracy (with preliminary notebook results indicating near-zero accuracy under undefended PGD-10, pending final seed-locked evaluation).

**Problem Statement:**
- Heavyweight defenses such as adversarial training are computationally expensive and degrade clean accuracy.
- A single static lightweight preprocessing filter does not perform uniformly well across all CNN architectures and attack types.

**Proposed Solution:**
- A **validation-driven adaptive defense mechanism** that evaluates three fast input-transformation defenses on a held-out **5,000-image validation split** and locks the optimal defense per `(Model, Attack)` pair prior to test evaluation—achieving robustness amplification without retraining or modifying model weights.

---

## 2. Objectives & Key Features

- **Real-Time PyTorch Defense Pipeline:** Live end-to-end execution (`Clean → Attack → Adaptive/Fixed Defense → Defended Prediction`) via FastAPI and PyTorch.
- **Three Lightweight CNNs:** Pretrained `torchvision` architectures fine-tuned on CIFAR-10 (`MobileNetV2`, `ShuffleNetV2`, `SqueezeNet`).
- **Gradient-Based Attacks:** Untargeted **FGSM** ($\varepsilon = 8/255$) and **PGD-10** ($\varepsilon = 8/255$, $\alpha = 2/255$, 10 steps, random start) computed via `torch.autograd.grad` in `[0, 1]` pixel space.
- **Three Lightweight Defenses:** Gaussian Denoising (`3×3`, $\sigma = 1.0$), JPEG Compression (`Quality = 50`), and Bit-Depth Reduction (`4-bit`, 16 levels).
- **Interactive 4-Tab Research Dashboard:**
  1. **Defense Simulator:** Genuine `32×32` CIFAR-10 test samples + custom image upload, 3-stage visual pipeline, amplified perturbation difference map, and live PyTorch telemetry.
  2. **Benchmarks & Charts:** Clean vs. Attacked grouped bar charts, FGSM/PGD recovery comparisons, and the Validation-Selected Adaptive Defense Matrix.
  3. **Efficiency & Trade-offs:** Model parameter/size footprint cards, defense latency bar chart, and Accuracy vs. Latency scatter plot.
  4. **Methodology & Pipeline:** 6-step zero-leakage adaptive workflow, hyperparameters, and reproducibility checklist.

---

## 3. System Architecture & Workflow

```text
[React + Vite Frontend]  ──(multipart/form-data)──►  [FastAPI Backend (main.py)]
   • SimulatorTab.tsx                                    │
   • apiClient.ts                                        ▼
   • experimentData.ts                          [PyTorch Pipeline (inference.py)]
                                                 1. Resize 224×224, [0, 1] tensor
                                                 2. Clean Inference (eval mode)
                                                 3. FGSM / PGD-10 (autograd.grad)
                                                 4. Adaptive Defense Selection
                                                 5. Gaussian / JPEG / Bit-Depth
                                                 6. Defended Inference + Latency
```

---

## 4. Dataset Details (CIFAR-10)

| Property | Specification |
| :--- | :--- |
| **Dataset** | CIFAR-10 (10 classes) |
| **Classes** | `airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck` |
| **Splits** | 45,000 Train / 5,000 Validation / 10,000 Test |
| **Input Resolution** | `224 × 224` RGB (upscaled from native `32 × 32`) |
| **Normalization** | ImageNet `mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]` |

---

## 5. Target Lightweight CNN Models

| Model | Parameters | Checkpoint Archive Size (`backend/checkpoints/`) | Key Architectural Mechanism |
| :--- | :---: | :---: | :--- |
| **MobileNetV2** | `2,236,682` | `8.77 MB` (`9,194,251` bytes) | Inverted residuals & linear bottlenecks with depthwise separable convolutions |
| **ShuffleNetV2** | `1,263,854` | `4.99 MB` (`5,232,011` bytes) | Channel split & channel shuffle for memory-efficient feature reuse |
| **SqueezeNet** | `727,626` | `2.80 MB` (`2,931,095` bytes) | Fire modules (`1×1` squeeze + `1×1` and `3×3` expand layers) |

---

## 6. Adversarial Attack Algorithms

Both attacks are implemented in `backend/inference.py` using `torch.autograd.grad` with respect to the unnormalized `[0, 1]` input tensor `x_01`:

1. **FGSM (Fast Gradient Sign Method):**
   - Single-step untargeted $L_\infty$ attack with $\varepsilon = 8/255$:
     $$x_{\text{adv}} = \text{clip}_{[0,1]}\big(x + \varepsilon \cdot \text{sign}(\nabla_x \mathcal{L}(\theta, x, y))\big)$$
2. **PGD-10 (Projected Gradient Descent):**
   - Iterative untargeted $L_\infty$ attack with $\varepsilon = 8/255$, step size $\alpha = 2/255$, `steps = 10`, and **random start** uniformly sampled in $[-\varepsilon, +\varepsilon]$:
     $$x^{(t+1)} = \Pi_{[0,1] \cap \mathcal{B}_\infty(x, \varepsilon)}\big(x^{(t)} + \alpha \cdot \text{sign}(\nabla_{x^{(t)}} \mathcal{L}(\theta, x^{(t)}, y))\big)$$

---

## 7. Lightweight Preprocessing Defenses

All defenses operate in `[0, 1]` pixel space **before** ImageNet normalization (`apply_defense_tensor` in `backend/inference.py`):

| Defense | Parameters | Mechanism | Recorded Avg Preprocessing Latency |
| :--- | :--- | :--- | :---: |
| **Gaussian Denoising** | `3×3` kernel, $\sigma = 1.0$ | Depthwise 2D convolution (`groups=3`, reflect padding) attenuating high-frequency noise | `1.2429 ms` |
| **JPEG Compression** | `Quality = 50` | Lossy PIL JPEG encode/decode round-trip stripping subtle $L_\infty$ perturbations | `3.4553 ms` |
| **Bit-Depth Reduction** | `4-bit` (16 levels) | Uniform quantization (`round(x * 15) / 15`) suppressing small-magnitude noise | `0.0570 ms` |

> *Note: Listed values represent recorded per-image preprocessing latency only, not total CNN inference latency.*

---

## 8. Validation-Driven Adaptive Defense Selection

To prevent test-data leakage, the adaptive selector chooses the defense that maximizes accuracy on the **5,000-image validation split** for each `(Model, Attack)` pair:

| Target CNN | Attack | Selected Defense | Validation Acc |
| :--- | :---: | :---: | :---: |
| **MobileNetV2** | `FGSM` | **Gaussian** | `24.50%` |
| **MobileNetV2** | `PGD-10` | **JPEG (Q=50)** | `47.96%` |
| **ShuffleNetV2** | `FGSM` | **JPEG (Q=50)** | `41.74%` |
| **ShuffleNetV2** | `PGD-10` | **JPEG (Q=50)** | `62.00%` |
| **SqueezeNet** | `FGSM` | **JPEG (Q=50)** | `23.58%` |
| **SqueezeNet** | `PGD-10` | **JPEG (Q=50)** | `35.44%` |

---

## 9. Technologies & Software Requirements

- **Backend:** Python `3.10 – 3.12` (tested on `3.12.10`), PyTorch (`>=2.2.0`), torchvision (`>=0.17.0`), FastAPI (`>=0.110.0`), Uvicorn (`>=0.29.0`), Pillow (`>=10.2.0`)
- **Frontend:** Node.js `18+`, React `19`, TypeScript, Vite `8`, Tailwind CSS `4`, Recharts `3`, Lucide React

---

## 10. Project Folder Structure

```text
miniproject/
├── backend/
│   ├── checkpoints/              # Trained CIFAR-10 state_dict archives (.zip)
│   │   ├── MobileNetV2_best.zip
│   │   ├── ShuffleNetV2_best.zip
│   │   └── SqueezeNet_best.zip
│   ├── results/                  # Saved evaluation outputs (32-image test)
│   ├── evaluate_cifar10.py       # Standalone batched CIFAR-10 test evaluator
│   ├── inference.py              # Preprocessing, FGSM, PGD-10, defenses, pipeline
│   ├── main.py                   # FastAPI server & REST endpoints
│   ├── model_loader.py           # Strict checkpoint loader (CUDA/CPU)
│   └── requirements.txt
├── public/samples/               # 5 genuine 32×32 CIFAR-10 test PNGs
├── src/
│   ├── components/
│   │   ├── SimulatorTab.tsx      # Tab 1: Interactive Defense Simulator
│   │   ├── BenchmarksTab.tsx     # Tab 2: Experimental Benchmarks & Charts
│   │   ├── EfficiencyTab.tsx     # Tab 3: Efficiency & Trade-off Analysis
│   │   └── MethodologyTab.tsx    # Tab 4: Methodology & Adaptive Pipeline
│   ├── data/experimentData.ts    # Centralized metrics & adaptive mappings
│   ├── services/
│   │   ├── apiClient.ts          # FastAPI HTTP client
│   │   └── defenseEngine.ts      # Telemetry & client-side utilities
│   ├── utils/sampleImages.ts     # CIFAR-10 sample loader
│   └── App.tsx                   # Main dashboard shell
├── start_backend.bat             # Windows backend launcher
├── start_frontend.bat            # Windows frontend launcher
└── README.md
```

---

## 11. Selected Implementation Excerpts

### Model Loading (`backend/model_loader.py`)
```python
model = build_architecture(model_name)
state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
model.load_state_dict(state_dict, strict=True)
model.to(device)
model.eval()
```

### Lightweight Defenses (`backend/inference.py`)
```python
def apply_defense_tensor(x_01: torch.Tensor, defense_name: str) -> torch.Tensor:
    if defense_name == "Gaussian":
        kernel = _build_gaussian_kernel_3x3(1.0, x_01.device)
        padded = F.pad(x_01, (1, 1, 1, 1), mode="reflect")
        return torch.clamp(F.conv2d(padded, kernel, groups=3), 0.0, 1.0)
    if defense_name == "BitDepth":
        return torch.clamp(torch.round(x_01 * 15.0) / 15.0, 0.0, 1.0)
```

---

## 12. Experimental Configuration & Evaluation Methodology

- **Training:** `AdamW` (`lr = 0.0001`, `weight_decay = 0.0001`), `batch_size = 64`, `5 epochs`, `seed = 42`, pretrained `torchvision` weights.
- **Zero Test-Data Leakage:** Adaptive defense selection is frozen using only the 5,000-image validation split before evaluating on the 10,000-image test split.

---

## 13. Verified Results

### Preliminary Recorded Notebook Test Accuracies (`src/data/experimentData.ts`)
> **Note:** Preliminary recorded results — pending final seed-locked evaluation.

| Model | Clean | FGSM (Undef.) | FGSM + Adaptive | PGD-10 (Undef.) | PGD-10 + Adaptive |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV2** | `93.10%` | `12.36%` | `34.63%` (Gaussian) | `0.00%` | `47.75%` (JPEG) |
| **ShuffleNetV2** | `92.53%` | `15.01%` | `41.01%` (JPEG) | `0.00%` | `62.37%` (JPEG) |
| **SqueezeNet** | `88.53%` | `11.93%` | `23.07%` (JPEG) | `0.00%` | `35.61%` (JPEG) |

### Local 32-Image Verification (`backend/evaluate_cifar10.py --limit 32`)
- Executed on CPU (`seed=42`) across all 3 models and 11 conditions; results saved to `backend/results/cifar10_test_evaluation.json` and `.csv`.
- *The full 10,000-image local re-evaluation has not been run on CPU due to runtime (~20 hours estimated on CPU).*

---

## 14. Application Screenshots

> *Add your screenshots to `docs/screenshots/` to render them below:*

![Simulator](docs/screenshots/simulator.png)
![Benchmarks](docs/screenshots/benchmarks.png)
![Efficiency](docs/screenshots/efficiency.png)
![Methodology](docs/screenshots/methodology.png)

---

## 15. Limitations & Future Enhancements

- **Limitations:** CIFAR-10 (`32×32` upscaled to `224×224`) scope; non-differentiable defenses (JPEG, Bit-Depth) may be vulnerable to BPDA/EOT-aware adaptive attackers; current argmax selection does not penalize JPEG latency.
- **Future Enhancements:** Cost-aware adaptive selection (balancing accuracy vs. latency), GPU-accelerated full 10,000-image seed-locked verification, and extension to ImageNet-scale datasets.
