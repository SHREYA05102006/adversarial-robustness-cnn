from contextlib import asynccontextmanager
from typing import Dict, Any, Optional
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import torch
import torch.nn as nn

from inference import run_fgsm_attack, run_full_pipeline, run_inference, run_pgd_attack
from model_loader import MODEL_CHECKPOINTS, get_device, load_all_models

DEVICE: torch.device = get_device()
LOADED_MODELS: Dict[str, nn.Module] = {}
LOAD_ERRORS: Dict[str, str] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global LOADED_MODELS, LOAD_ERRORS
    LOADED_MODELS, LOAD_ERRORS = load_all_models(DEVICE)
    yield
    LOADED_MODELS.clear()


app = FastAPI(
    title="Adaptive Lightweight Defense Lab — PyTorch Inference API",
    description=(
        "Milestone 1: Real PyTorch model loading and clean-image inference "
        "for CIFAR-10 lightweight CNNs (MobileNetV2, ShuffleNetV2, SqueezeNet)."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

# Vite default dev server ports
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok" if len(LOADED_MODELS) == len(MODEL_CHECKPOINTS) else "degraded",
        "device": str(DEVICE),
        "cuda_available": torch.cuda.is_available(),
        "loaded_models": list(LOADED_MODELS.keys()),
        "load_errors": LOAD_ERRORS,
    }


@app.get("/api/models")
def list_models() -> Dict[str, Any]:
    return {
        "models": [
            {
                "name": name,
                "checkpoint": filename,
                "loaded": name in LOADED_MODELS,
                "error": LOAD_ERRORS.get(name),
            }
            for name, filename in MODEL_CHECKPOINTS.items()
        ]
    }


@app.post("/api/predict")
async def predict(
    model_name: str = Form(...),
    file: UploadFile = File(...),
) -> Dict[str, Any]:
    if model_name not in MODEL_CHECKPOINTS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid model_name '{model_name}'. Choose from: {list(MODEL_CHECKPOINTS.keys())}",
        )

    if model_name not in LOADED_MODELS:
        raise HTTPException(
            status_code=503,
            detail=f"Model '{model_name}' is not loaded: {LOAD_ERRORS.get(model_name, 'Unknown error')}",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        result = run_inference(LOADED_MODELS[model_name], image_bytes, DEVICE)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "model": model_name,
        "device": str(DEVICE),
        **result,
    }


@app.post("/api/attack/fgsm")
async def attack_fgsm(
    model_name: str = Form(...),
    file: UploadFile = File(...),
    true_label: Optional[str] = Form(None),
    epsilon: float = Form(8.0 / 255.0),
) -> Dict[str, Any]:
    if model_name not in MODEL_CHECKPOINTS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid model_name '{model_name}'. Choose from: {list(MODEL_CHECKPOINTS.keys())}",
        )

    if model_name not in LOADED_MODELS:
        raise HTTPException(
            status_code=503,
            detail=f"Model '{model_name}' is not loaded: {LOAD_ERRORS.get(model_name, 'Unknown error')}",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        result = run_fgsm_attack(
            LOADED_MODELS[model_name],
            image_bytes,
            DEVICE,
            true_label=true_label,
            epsilon=epsilon,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "model": model_name,
        "device": str(DEVICE),
        **result,
    }


@app.post("/api/attack/pgd")
async def attack_pgd(
    model_name: str = Form(...),
    file: UploadFile = File(...),
    true_label: Optional[str] = Form(None),
    epsilon: float = Form(8.0 / 255.0),
    alpha: float = Form(2.0 / 255.0),
    steps: int = Form(10),
) -> Dict[str, Any]:
    if model_name not in MODEL_CHECKPOINTS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid model_name '{model_name}'. Choose from: {list(MODEL_CHECKPOINTS.keys())}",
        )

    if model_name not in LOADED_MODELS:
        raise HTTPException(
            status_code=503,
            detail=f"Model '{model_name}' is not loaded: {LOAD_ERRORS.get(model_name, 'Unknown error')}",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        result = run_pgd_attack(
            LOADED_MODELS[model_name],
            image_bytes,
            DEVICE,
            true_label=true_label,
            epsilon=epsilon,
            alpha=alpha,
            steps=steps,
            random_start=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "model": model_name,
        "device": str(DEVICE),
        **result,
    }


@app.post("/api/pipeline/run")
async def pipeline_run(
    model_name: str = Form(...),
    file: UploadFile = File(...),
    attack: str = Form("None"),
    defense: str = Form("None"),
    true_label: Optional[str] = Form(None),
) -> Dict[str, Any]:
    if model_name not in MODEL_CHECKPOINTS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid model_name '{model_name}'. Choose from: {list(MODEL_CHECKPOINTS.keys())}",
        )

    if model_name not in LOADED_MODELS:
        raise HTTPException(
            status_code=503,
            detail=f"Model '{model_name}' is not loaded: {LOAD_ERRORS.get(model_name, 'Unknown error')}",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        result = run_full_pipeline(
            LOADED_MODELS[model_name],
            model_name,
            image_bytes,
            DEVICE,
            attack=attack,
            defense=defense,
            true_label=true_label,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "model": model_name,
        "device": str(DEVICE),
        **result,
    }
