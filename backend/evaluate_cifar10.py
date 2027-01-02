import argparse
import csv
import json
import pickle
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from inference import ADAPTIVE_SELECTION, apply_defense_tensor, normalize_tensor
from model_loader import get_device, load_all_models

DEFAULT_DATA_DIR = r"C:\Users\admin\Downloads\cifar-10-python\cifar-10-python\cifar-10-batches-py"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Cifar10TestBatchDataset(Dataset):
    def __init__(self, test_batch_path: Path, limit: Optional[int] = None) -> None:
        if not test_batch_path.exists():
            raise FileNotFoundError(f"CIFAR-10 test_batch not found: {test_batch_path}")

        with open(test_batch_path, "rb") as f:
            batch = pickle.load(f, encoding="bytes")

        data = batch[b"data"]
        labels = batch[b"labels"]

        if len(data) != 10000 or len(labels) != 10000:
            raise ValueError(
                f"Expected 10,000 test images and labels, got {len(data)} images and {len(labels)} labels."
            )

        if limit is not None:
            data = data[:limit]
            labels = labels[:limit]

        self.images = data.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        self.labels = labels
        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
            ]
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        pil_img = Image.fromarray(self.images[idx], mode="RGB")
        x_01 = self.transform(pil_img)
        y = int(self.labels[idx])
        return x_01, y


def batch_fgsm(
    model: nn.Module,
    x_clean: torch.Tensor,
    y: torch.Tensor,
    epsilon: float = 8.0 / 255.0,
) -> torch.Tensor:
    x_in = x_clean.clone().detach().requires_grad_(True)
    logits = model(normalize_tensor(x_in))
    loss = F.cross_entropy(logits, y)
    grad = torch.autograd.grad(loss, x_in, retain_graph=False, create_graph=False)[0]
    return torch.clamp(x_in + epsilon * grad.sign(), 0.0, 1.0).detach()


def batch_pgd10(
    model: nn.Module,
    x_clean: torch.Tensor,
    y: torch.Tensor,
    epsilon: float = 8.0 / 255.0,
    alpha: float = 2.0 / 255.0,
    steps: int = 10,
) -> torch.Tensor:
    x_adv = torch.clamp(
        x_clean + torch.empty_like(x_clean).uniform_(-epsilon, epsilon),
        0.0,
        1.0,
    )
    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        logits = model(normalize_tensor(x_adv))
        loss = F.cross_entropy(logits, y)
        grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)[0]
        x_adv = x_adv.detach() + alpha * grad.sign()
        delta = torch.clamp(x_adv - x_clean, min=-epsilon, max=epsilon)
        x_adv = torch.clamp(x_clean + delta, 0.0, 1.0)
    return x_adv.detach()


def apply_batch_defense(x_01: torch.Tensor, defense_name: str) -> torch.Tensor:
    if defense_name == "None":
        return x_01
    if defense_name in ("Gaussian", "BitDepth"):
        return apply_defense_tensor(x_01, defense_name)
    if defense_name == "JPEG":
        # apply_defense_tensor('JPEG') expects a single [1, 3, H, W] tensor
        defended_list = [
            apply_defense_tensor(x_01[i : i + 1], "JPEG")
            for i in range(x_01.shape[0])
        ]
        return torch.cat(defended_list, dim=0)
    raise ValueError(f"Unsupported defense: {defense_name}")


def evaluate_condition(
    model: nn.Module,
    model_name: str,
    loader: DataLoader,
    device: torch.device,
    attack: str,
    defense: str,
    seed: int,
) -> Dict[str, Any]:
    set_reproducible_seed(seed)
    model.eval()

    resolved_defense = (
        ADAPTIVE_SELECTION[attack][model_name]
        if defense == "Adaptive" and attack in ADAPTIVE_SELECTION
        else defense
    )

    total = 0
    correct = 0
    attack_time_s = 0.0
    defense_time_s = 0.0
    inference_time_s = 0.0

    t_eval_start = time.perf_counter()

    for x_clean, y in loader:
        x_clean = x_clean.to(device)
        y = y.to(device)
        batch_size = y.size(0)
        total += batch_size

        # 1. Attack generation
        if attack == "None":
            x_adv = x_clean
        else:
            sync_device(device)
            t0 = time.perf_counter()
            if attack == "FGSM":
                x_adv = batch_fgsm(model, x_clean, y)
            elif attack == "PGD":
                x_adv = batch_pgd10(model, x_clean, y)
            else:
                raise ValueError(f"Unsupported attack: {attack}")
            sync_device(device)
            attack_time_s += time.perf_counter() - t0

        # 2. Defense application
        if resolved_defense == "None":
            x_def = x_adv
        else:
            sync_device(device)
            t0 = time.perf_counter()
            x_def = apply_batch_defense(x_adv, resolved_defense)
            sync_device(device)
            defense_time_s += time.perf_counter() - t0

        # 3. Model inference
        sync_device(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(normalize_tensor(x_def))
            preds = logits.argmax(dim=1)
        sync_device(device)
        inference_time_s += time.perf_counter() - t0

        correct += int((preds == y).sum().item())

    total_eval_s = time.perf_counter() - t_eval_start
    accuracy_pct = (100.0 * correct / total) if total > 0 else 0.0
    avg_defense_ms = (defense_time_s * 1000.0 / total) if total > 0 else 0.0
    avg_inference_ms = (inference_time_s * 1000.0 / total) if total > 0 else 0.0

    return {
        "model": model_name,
        "condition": f"{attack} + {defense}" if attack != "None" else "Clean",
        "attack": attack,
        "requested_defense": defense,
        "resolved_defense": resolved_defense,
        "accuracy_pct": round(accuracy_pct, 4),
        "correct": correct,
        "total": total,
        "attack_time_s": round(attack_time_s, 4),
        "defense_time_s": round(defense_time_s, 4),
        "inference_time_s": round(inference_time_s, 4),
        "avg_defense_latency_ms": round(avg_defense_ms, 4),
        "avg_inference_latency_ms": round(avg_inference_ms, 4),
        "total_eval_time_s": round(total_eval_s, 4),
        "device": str(device),
        "seed": seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CIFAR-10 10,000-image Test Evaluation")
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "cifar10_test_evaluation.json"
    csv_path = out_dir / "cifar10_test_evaluation.csv"

    if (json_path.exists() or csv_path.exists()) and not args.overwrite:
        print(
            f"WARNING: Output files already exist in {out_dir}. "
            "Pass --overwrite to replace them. Exiting without overwriting."
        )
        return

    device = get_device()
    models, errors = load_all_models(device)
    if errors:
        raise RuntimeError(f"Checkpoint loading errors: {errors}")

    dataset = Cifar10TestBatchDataset(Path(args.data_dir) / "test_batch", limit=args.limit)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Warm-up pass
    dummy = torch.zeros((1, 3, 224, 224), device=device)
    for m in models.values():
        with torch.no_grad():
            _ = m(normalize_tensor(dummy))
    sync_device(device)

    conditions = [
        ("None", "None"),
        ("FGSM", "None"),
        ("PGD", "None"),
        ("FGSM", "Gaussian"),
        ("FGSM", "JPEG"),
        ("FGSM", "BitDepth"),
        ("PGD", "Gaussian"),
        ("PGD", "JPEG"),
        ("PGD", "BitDepth"),
        ("FGSM", "Adaptive"),
        ("PGD", "Adaptive"),
    ]

    results: List[Dict[str, Any]] = []
    for model_name, model in models.items():
        for attack, defense in conditions:
            res = evaluate_condition(
                model=model,
                model_name=model_name,
                loader=loader,
                device=device,
                attack=attack,
                defense=defense,
                seed=args.seed,
            )
            results.append(res)
            print(
                f"[{res['model']}] {res['condition']} (resolved={res['resolved_defense']}): "
                f"{res['accuracy_pct']:.2f}% ({res['correct']}/{res['total']}) | "
                f"def_lat={res['avg_defense_latency_ms']:.4f} ms"
            )

    payload = {
        "dataset": "CIFAR-10 test_batch",
        "total_images": len(dataset),
        "batch_size": args.batch_size,
        "seed": args.seed,
        "device": str(device),
        "adaptive_selection": ADAPTIVE_SELECTION,
        "results": results,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    if results:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

    print(f"Saved JSON: {json_path}")
    print(f"Saved CSV:  {csv_path}")


if __name__ == "__main__":
    main()
