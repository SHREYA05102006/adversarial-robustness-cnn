import base64
import math
import time
from io import BytesIO
from typing import Dict, Any, Optional
from PIL import Image, UnidentifiedImageError
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

preprocess_transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Unsupported or corrupted image file: {exc}") from exc

    tensor = preprocess_transform(image).unsqueeze(0)
    return tensor


def run_inference(
    model: nn.Module,
    image_bytes: bytes,
    device: torch.device,
) -> Dict[str, Any]:
    input_tensor = preprocess_image(image_bytes).to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    top_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
    class_probabilities = {
        cls_name: round(float(prob), 6)
        for cls_name, prob in zip(CIFAR10_CLASSES, probs)
    }

    return {
        "predicted_class": CIFAR10_CLASSES[top_idx],
        "confidence": round(float(probs[top_idx]), 6),
        "probabilities": class_probabilities,
    }


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
normalize_tensor = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
resize_to_tensor = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ]
)


def _format_prediction(logits: torch.Tensor) -> Dict[str, Any]:
    probs = F.softmax(logits, dim=1).squeeze(0).detach().cpu().tolist()
    top_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
    return {
        "predicted_class": CIFAR10_CLASSES[top_idx],
        "confidence": round(float(probs[top_idx]), 6),
        "probabilities": {
            cls_name: round(float(prob), 6)
            for cls_name, prob in zip(CIFAR10_CLASSES, probs)
        },
    }


def run_fgsm_attack(
    model: nn.Module,
    image_bytes: bytes,
    device: torch.device,
    true_label: Optional[str] = None,
    epsilon: float = 8.0 / 255.0,
) -> Dict[str, Any]:
    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Unsupported or corrupted image file: {exc}") from exc

    x_01 = resize_to_tensor(image).unsqueeze(0).to(device).requires_grad_(True)
    x_norm = normalize_tensor(x_01)

    logits_clean = model(x_norm)
    clean_prediction = _format_prediction(logits_clean)

    if true_label is not None and true_label.strip() != "":
        normalized_label = true_label.strip().lower()
        if normalized_label not in CIFAR10_CLASSES:
            raise ValueError(
                f"Invalid true_label '{true_label}'. Must be one of: {CIFAR10_CLASSES}"
            )
        target_idx = CIFAR10_CLASSES.index(normalized_label)
        label_source = "ground_truth"
    else:
        target_idx = int(logits_clean.argmax(dim=1).item())
        label_source = "pseudo_label"

    target_tensor = torch.tensor([target_idx], dtype=torch.long, device=device)
    loss = F.cross_entropy(logits_clean, target_tensor)

    grad = torch.autograd.grad(loss, x_01, retain_graph=False, create_graph=False)[0]
    x_adv_01 = torch.clamp(x_01 + epsilon * grad.sign(), 0.0, 1.0).detach()

    with torch.no_grad():
        logits_adv = model(normalize_tensor(x_adv_01))
    adversarial_prediction = _format_prediction(logits_adv)

    adv_uint8 = (x_adv_01.squeeze(0).cpu().permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype("uint8")
    adv_pil = Image.fromarray(adv_uint8, mode="RGB")
    buf = BytesIO()
    adv_pil.save(buf, format="PNG")
    b64_str = base64.b64encode(buf.getvalue()).decode("ascii")

    return {
        "attack": "FGSM",
        "epsilon": round(float(epsilon), 6),
        "label_used": CIFAR10_CLASSES[target_idx],
        "label_source": label_source,
        "clean_prediction": clean_prediction,
        "adversarial_prediction": adversarial_prediction,
        "adversarial_image_base64": f"data:image/png;base64,{b64_str}",
    }


def run_pgd_attack(
    model: nn.Module,
    image_bytes: bytes,
    device: torch.device,
    true_label: Optional[str] = None,
    epsilon: float = 8.0 / 255.0,
    alpha: float = 2.0 / 255.0,
    steps: int = 10,
    random_start: bool = True,
) -> Dict[str, Any]:
    if epsilon <= 0 or epsilon > 1.0:
        raise ValueError(f"Invalid epsilon '{epsilon}'. Must be in (0, 1].")
    if alpha <= 0 or alpha > 1.0:
        raise ValueError(f"Invalid alpha '{alpha}'. Must be in (0, 1].")
    if steps < 1 or steps > 100:
        raise ValueError(f"Invalid steps '{steps}'. Must be between 1 and 100.")

    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Unsupported or corrupted image file: {exc}") from exc

    model.eval()
    x_clean = resize_to_tensor(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits_clean = model(normalize_tensor(x_clean))
    clean_prediction = _format_prediction(logits_clean)

    if true_label is not None:
        normalized_label = true_label.strip().lower()
        if normalized_label not in CIFAR10_CLASSES:
            raise ValueError(
                f"Invalid true_label '{true_label}'. Must be one of: {CIFAR10_CLASSES}"
            )
        target_idx = CIFAR10_CLASSES.index(normalized_label)
        label_source = "ground_truth"
    else:
        target_idx = int(logits_clean.argmax(dim=1).item())
        label_source = "pseudo_label"

    target_tensor = torch.tensor([target_idx], dtype=torch.long, device=device)

    if random_start:
        x_adv = torch.clamp(
            x_clean + torch.empty_like(x_clean).uniform_(-epsilon, epsilon),
            0.0,
            1.0,
        )
    else:
        x_adv = x_clean.clone()

    steps_executed = 0
    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        logits = model(normalize_tensor(x_adv))
        loss = F.cross_entropy(logits, target_tensor)
        grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)[0]
        x_adv = x_adv.detach() + alpha * grad.sign()
        delta = torch.clamp(x_adv - x_clean, min=-epsilon, max=epsilon)
        x_adv = torch.clamp(x_clean + delta, 0.0, 1.0)
        steps_executed += 1

    max_linf_delta = float((x_adv - x_clean).abs().max().item())

    with torch.no_grad():
        logits_adv = model(normalize_tensor(x_adv))
    adversarial_prediction = _format_prediction(logits_adv)

    adv_uint8 = (x_adv.squeeze(0).cpu().permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype("uint8")
    adv_pil = Image.fromarray(adv_uint8, mode="RGB")
    buf = BytesIO()
    adv_pil.save(buf, format="PNG")
    b64_str = base64.b64encode(buf.getvalue()).decode("ascii")

    return {
        "attack": "PGD",
        "epsilon": round(float(epsilon), 6),
        "alpha": round(float(alpha), 6),
        "steps": steps_executed,
        "random_start": random_start,
        "max_linf_delta": round(max_linf_delta, 6),
        "label_used": CIFAR10_CLASSES[target_idx],
        "label_source": label_source,
        "clean_prediction": clean_prediction,
        "adversarial_prediction": adversarial_prediction,
        "adversarial_image_base64": f"data:image/png;base64,{b64_str}",
    }


# Validation-selected Adaptive Defense Mapping (never test accuracy)
ADAPTIVE_SELECTION: Dict[str, Dict[str, str]] = {
    "FGSM": {
        "MobileNetV2": "Gaussian",
        "ShuffleNetV2": "JPEG",
        "SqueezeNet": "JPEG",
    },
    "PGD": {
        "MobileNetV2": "JPEG",
        "ShuffleNetV2": "JPEG",
        "SqueezeNet": "JPEG",
    },
}

VALID_ATTACKS = {"None", "FGSM", "PGD"}
VALID_DEFENSES = {"None", "Gaussian", "JPEG", "BitDepth", "Adaptive"}


def resolve_defense(model_name: str, attack: str, defense: str) -> str:
    if attack == "None" or defense == "None":
        return "None"
    if defense == "Adaptive":
        return ADAPTIVE_SELECTION[attack][model_name]
    return defense


def _tensor_to_png_b64(x_01: torch.Tensor) -> str:
    uint8_arr = (
        (x_01.squeeze(0).detach().cpu().permute(1, 2, 0).numpy() * 255.0)
        .round()
        .clip(0, 255)
        .astype("uint8")
    )
    pil_img = Image.fromarray(uint8_arr, mode="RGB")
    buf = BytesIO()
    pil_img.save(buf, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def _build_gaussian_kernel_3x3(sigma: float, device: torch.device) -> torch.Tensor:
    coords = torch.tensor([-1.0, 0.0, 1.0], device=device)
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    kernel_2d = torch.outer(g, g)
    kernel_2d = kernel_2d / kernel_2d.sum()
    return kernel_2d.view(1, 1, 3, 3).repeat(3, 1, 1, 1)


def apply_defense_tensor(x_01: torch.Tensor, defense_name: str) -> torch.Tensor:
    if defense_name == "None":
        return x_01
    if defense_name == "Gaussian":
        kernel = _build_gaussian_kernel_3x3(1.0, x_01.device)
        padded = F.pad(x_01, (1, 1, 1, 1), mode="reflect")
        out = F.conv2d(padded, kernel, groups=3)
        return torch.clamp(out, 0.0, 1.0)
    if defense_name == "JPEG":
        uint8_arr = (
            (x_01.squeeze(0).detach().cpu().permute(1, 2, 0).numpy() * 255.0)
            .round()
            .clip(0, 255)
            .astype("uint8")
        )
        pil_img = Image.fromarray(uint8_arr, mode="RGB")
        buf = BytesIO()
        pil_img.save(buf, format="JPEG", quality=50)
        buf.seek(0)
        decoded = Image.open(buf).convert("RGB")
        return transforms.ToTensor()(decoded).unsqueeze(0).to(x_01.device)
    if defense_name == "BitDepth":
        # 4-bit: 16 uniformly spaced intensity levels (0..15)
        return torch.clamp(torch.round(x_01 * 15.0) / 15.0, 0.0, 1.0)
    raise ValueError(f"Unsupported defense '{defense_name}'")


def run_full_pipeline(
    model: nn.Module,
    model_name: str,
    image_bytes: bytes,
    device: torch.device,
    attack: str = "None",
    defense: str = "None",
    true_label: Optional[str] = None,
) -> Dict[str, Any]:
    if attack not in VALID_ATTACKS:
        raise ValueError(f"Invalid attack '{attack}'. Must be one of: {sorted(VALID_ATTACKS)}")
    if defense not in VALID_DEFENSES:
        raise ValueError(f"Invalid defense '{defense}'. Must be one of: {sorted(VALID_DEFENSES)}")

    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Unsupported or corrupted image file: {exc}") from exc

    model.eval()
    x_clean = resize_to_tensor(image).unsqueeze(0).to(device)

    # 1. Clean prediction
    with torch.no_grad():
        logits_clean = model(normalize_tensor(x_clean))
    clean_prediction = _format_prediction(logits_clean)

    if true_label is not None:
        normalized_label = true_label.strip().lower()
        if normalized_label not in CIFAR10_CLASSES:
            raise ValueError(
                f"Invalid true_label '{true_label}'. Must be one of: {CIFAR10_CLASSES}"
            )
        target_idx = CIFAR10_CLASSES.index(normalized_label)
        label_source = "ground_truth"
    else:
        target_idx = int(logits_clean.argmax(dim=1).item())
        label_source = "pseudo_label"

    target_tensor = torch.tensor([target_idx], dtype=torch.long, device=device)

    # 2. Attack (if selected)
    if attack == "None":
        x_adv = x_clean
        adversarial_prediction = None
        adversarial_image_b64 = None
    elif attack == "FGSM":
        eps = 8.0 / 255.0
        x_in = x_clean.clone().requires_grad_(True)
        logits_in = model(normalize_tensor(x_in))
        loss = F.cross_entropy(logits_in, target_tensor)
        grad = torch.autograd.grad(loss, x_in, retain_graph=False, create_graph=False)[0]
        x_adv = torch.clamp(x_in + eps * grad.sign(), 0.0, 1.0).detach()
        with torch.no_grad():
            adversarial_prediction = _format_prediction(model(normalize_tensor(x_adv)))
        adversarial_image_b64 = _tensor_to_png_b64(x_adv)
    else:
        # PGD-10
        eps = 8.0 / 255.0
        alpha = 2.0 / 255.0
        x_adv = torch.clamp(
            x_clean + torch.empty_like(x_clean).uniform_(-eps, eps),
            0.0,
            1.0,
        )
        for _ in range(10):
            x_adv = x_adv.detach().requires_grad_(True)
            logits_step = model(normalize_tensor(x_adv))
            loss = F.cross_entropy(logits_step, target_tensor)
            grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)[0]
            x_adv = x_adv.detach() + alpha * grad.sign()
            delta = torch.clamp(x_adv - x_clean, min=-eps, max=eps)
            x_adv = torch.clamp(x_clean + delta, 0.0, 1.0)
        with torch.no_grad():
            adversarial_prediction = _format_prediction(model(normalize_tensor(x_adv)))
        adversarial_image_b64 = _tensor_to_png_b64(x_adv)

    # 3. Defense selection & 4. Defense application (timed)
    resolved_defense = resolve_defense(model_name, attack, defense)
    if resolved_defense == "None":
        x_def = x_adv
        defense_latency_ms = 0.0
        defended_prediction = adversarial_prediction or clean_prediction
        defended_image_b64 = adversarial_image_b64 or _tensor_to_png_b64(x_clean)
    else:
        t0 = time.perf_counter()
        x_def = apply_defense_tensor(x_adv, resolved_defense)
        defense_latency_ms = (time.perf_counter() - t0) * 1000.0
        # 5. Defended prediction
        with torch.no_grad():
            defended_prediction = _format_prediction(model(normalize_tensor(x_def)))
        defended_image_b64 = _tensor_to_png_b64(x_def)

    return {
        "attack": attack,
        "requested_defense": defense,
        "resolved_defense": resolved_defense,
        "defense_latency_ms": round(float(defense_latency_ms), 4),
        "label_used": CIFAR10_CLASSES[target_idx],
        "label_source": label_source,
        "clean_prediction": clean_prediction,
        "adversarial_prediction": adversarial_prediction,
        "defended_prediction": defended_prediction,
        "adversarial_image_base64": adversarial_image_b64,
        "defended_image_base64": defended_image_b64,
    }
