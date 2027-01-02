from pathlib import Path
from typing import Dict, Tuple
import torch
import torch.nn as nn
from torchvision import models

MODELS_DIR = Path(__file__).resolve().parent / "checkpoints"

MODEL_CHECKPOINTS: Dict[str, str] = {
    "MobileNetV2": "MobileNetV2_best.zip",
    "ShuffleNetV2": "ShuffleNetV2_best.zip",
    "SqueezeNet": "SqueezeNet_best.zip",
}


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_architecture(model_name: str) -> nn.Module:
    if model_name == "MobileNetV2":
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(model.last_channel, 10)
        return model
    if model_name == "ShuffleNetV2":
        model = models.shufflenet_v2_x1_0(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 10)
        return model
    if model_name == "SqueezeNet":
        model = models.squeezenet1_1(weights=None)
        model.classifier[1] = nn.Conv2d(512, 10, kernel_size=1)
        return model
    raise ValueError(f"Unsupported model name: {model_name}")


def load_all_models(
    device: torch.device,
) -> Tuple[Dict[str, nn.Module], Dict[str, str]]:
    """
    Loads all three checkpoints once with strict=True state_dict verification.
    Returns (loaded_models, load_errors).
    """
    loaded_models: Dict[str, nn.Module] = {}
    load_errors: Dict[str, str] = {}

    for model_name, filename in MODEL_CHECKPOINTS.items():
        ckpt_path = MODELS_DIR / filename
        if not ckpt_path.exists():
            load_errors[model_name] = f"Checkpoint not found: {ckpt_path}"
            continue
        if ckpt_path.is_dir():
            load_errors[model_name] = (
                f"Expected a .pth checkpoint file, but found a directory: {ckpt_path}"
            )
            continue

        try:
            model = build_architecture(model_name)
            state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(state_dict, strict=True)
            model.to(device)
            model.eval()
            loaded_models[model_name] = model
        except Exception as exc:
            load_errors[model_name] = f"Failed to load {filename}: {exc}"

    return loaded_models, load_errors
