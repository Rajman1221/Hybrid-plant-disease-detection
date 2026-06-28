"""Hybrid plant disease model for Colab."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def install_missing_packages() -> None:
    """Install missing packages."""
    required = {
        "kaggle": "kaggle",
        "kagglehub": "kagglehub",
        "sklearn": "scikit-learn",
        "seaborn": "seaborn",
        "gradio": "gradio",
    }
    missing = [pip_name for module_name, pip_name in required.items() if importlib.util.find_spec(module_name) is None]
    if missing:
        print(f"Installing missing packages: {missing}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


install_missing_packages()


import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


# config

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class Config:
    dataset_slug: str = "vipoooool/new-plant-diseases-dataset"
    working_dir: str = "/content"
    extract_dir_name: str = "plantvillage_dataset"
    output_dir_name: str = "hybrid_plant_disease_outputs"
    image_size: int = 224
    val_split: float = 0.20
    batch_size: int = 16
    num_workers: int = 2
    head_epochs: int = 5
    finetune_epochs: int = 10
    head_lr: float = 1e-3
    backbone_lr: float = 3e-5
    weight_decay: float = 2e-4
    dropout: float = 0.35
    label_smoothing: float = 0.05
    grad_clip_norm: float = 1.0
    patience: int = 5
    seed: int = 42
    expected_num_classes: int = 38
    unfreeze_eff_blocks: int = 3
    unfreeze_vit_layers: int = 6
    checkpoint_name: str = "best_hybrid_model.pth"
    history_name: str = "training_history.json"
    class_names_name: str = "class_names.json"
    metrics_name: str = "evaluation_metrics.json"
    report_name: str = "classification_report.txt"
    run_gradio_demo: bool = False
    resume_if_checkpoint_exists: bool = True
    tta_eval: bool = False

    @property
    def working_path(self) -> Path:
        return Path(self.working_dir)

    @property
    def extract_path(self) -> Path:
        return self.working_path / self.extract_dir_name

    @property
    def output_path(self) -> Path:
        return self.working_path / self.output_dir_name

    @property
    def checkpoint_path(self) -> Path:
        return self.output_path / self.checkpoint_name

    @property
    def history_path(self) -> Path:
        return self.output_path / self.history_name

    @property
    def class_names_path(self) -> Path:
        return self.output_path / self.class_names_name

    @property
    def metrics_path(self) -> Path:
        return self.output_path / self.metrics_name

    @property
    def report_path(self) -> Path:
        return self.output_path / self.report_name


CFG = Config()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_ENABLED = DEVICE.type == "cuda"


# helpers

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def is_colab() -> bool:
    return importlib.util.find_spec("google.colab") is not None


def format_seconds(seconds: float) -> str:
    minutes = int(seconds // 60)
    remaining_seconds = int(seconds % 60)
    return f"{minutes:02d}:{remaining_seconds:02d}"


def print_run_summary(cfg: Config) -> None:
    print("\nRun configuration")
    print(f"  dataset         : {cfg.dataset_slug}")
    print(f"  image size      : {cfg.image_size}x{cfg.image_size}")
    print(f"  batch size      : {cfg.batch_size}")
    print(f"  head epochs     : {cfg.head_epochs}")
    print(f"  finetune epochs : {cfg.finetune_epochs}")
    print(f"  backbone lr     : {cfg.backbone_lr}")
    print(f"  output folder   : {cfg.output_path}")


# data

def setup_kaggle_credentials() -> None:
    """Set up kaggle.json."""
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"
    local_candidates = [
        Path.cwd() / "kaggle.json",
        Path("/content/kaggle.json"),
    ]

    if kaggle_json.exists():
        os.chmod(kaggle_json, 0o600)
        return

    ensure_dir(kaggle_dir)

    for candidate in local_candidates:
        if candidate.exists():
            with candidate.open("rb") as src, kaggle_json.open("wb") as dst:
                dst.write(src.read())
            os.chmod(kaggle_json, 0o600)
            print(f"Using Kaggle credentials from: {candidate}")
            return

    if not is_colab():
        raise FileNotFoundError(
            "Kaggle API key not found. Put kaggle.json in ~/.kaggle/kaggle.json or in the current folder."
        )

    raise FileNotFoundError(
        "kaggle.json not found.\n"
        "In Colab, first run a separate upload cell, then run the training script.\n"
        "Example:\n"
        "from google.colab import files\n"
        "files.upload()\n"
        "Upload kaggle.json so it is saved in /content."
    )


def download_and_extract_dataset(cfg: Config) -> Path:
    """Download the dataset."""
    ensure_dir(cfg.working_path)
    ensure_dir(cfg.extract_path)

    already_extracted = any(cfg.extract_path.rglob("*.*"))
    if already_extracted:
        print(f"Using existing extracted dataset at: {cfg.extract_path}")
        return cfg.extract_path

    setup_kaggle_credentials()
    download_errors: list[str] = []

    try:
        # first try the normal Kaggle way
        print(f"Trying Kaggle Python API download for: {cfg.dataset_slug}")
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(
            cfg.dataset_slug,
            path=str(cfg.extract_path),
            unzip=True,
            quiet=False,
        )

        if any(cfg.extract_path.rglob("*.*")):
            print(f"Kaggle Python API download succeeded: {cfg.extract_path}")
            return cfg.extract_path
        raise FileNotFoundError("Kaggle API finished but no files were extracted.")
    except Exception as error:
        message = f"Kaggle Python API failed: {error}"
        download_errors.append(message)
        print(message)

    try:
        # if that fails, try kagglehub
        print(f"Trying kagglehub fallback for: {cfg.dataset_slug}")
        import kagglehub

        download_path = kagglehub.dataset_download(
            cfg.dataset_slug,
            output_dir=str(cfg.extract_path),
            force_download=True,
        )
        resolved_path = Path(download_path)
        if any(resolved_path.rglob("*.*")):
            print(f"kagglehub download succeeded: {resolved_path}")
            return resolved_path
        if any(cfg.extract_path.rglob("*.*")):
            print(f"kagglehub download succeeded: {cfg.extract_path}")
            return cfg.extract_path
        raise FileNotFoundError("kagglehub finished but no dataset files were found.")
    except Exception as error:
        message = f"kagglehub failed: {error}"
        download_errors.append(message)
        print(message)

    raise RuntimeError(
        "All Kaggle download methods failed.\n"
        "Review the errors below and confirm your Kaggle credentials are valid.\n"
        + "\n".join(download_errors)
    )


def collect_plantvillage_samples(
    dataset_root: Path,
    expected_num_classes: int = 38,
) -> tuple[list[tuple[Path, str]], list[str]]:
    """Find image files and class names."""
    skip_dir_names = {"train", "valid", "val", "validation", "test"}
    skip_parent_names = {"grayscale", "segmented", "test"}

    samples_by_class: dict[str, list[Path]] = defaultdict(list)

    for directory in dataset_root.rglob("*"):
        if not directory.is_dir():
            continue

        label_name = directory.name.strip()
        lower_label = label_name.lower()

        if lower_label in skip_dir_names or "background" in lower_label:
            continue

        parent_names = {parent.name.lower() for parent in directory.parents}
        if parent_names.intersection(skip_parent_names):
            continue

        image_files = sorted(
            [child for child in directory.iterdir() if child.is_file() and child.suffix.lower() in IMAGE_EXTENSIONS]
        )
        if not image_files:
            continue

        samples_by_class[label_name].extend(image_files)

    if not samples_by_class:
        raise FileNotFoundError(
            "No image samples were found. Check that the Kaggle dataset was extracted correctly."
        )

    class_names = sorted(samples_by_class.keys())
    samples: list[tuple[Path, str]] = []
    for class_name in class_names:
        for image_path in samples_by_class[class_name]:
            samples.append((image_path, class_name))

    print(f"Detected {len(samples):,} images across {len(class_names)} classes.")
    if len(class_names) != expected_num_classes:
        print(
            f"Warning: detected {len(class_names)} classes, while the project expects {expected_num_classes}. "
            "This can happen if your Kaggle dataset version has a different folder layout."
        )

    class_counts = Counter(label for _, label in samples)
    print("Top 10 class counts:")
    for class_name, count in class_counts.most_common(10):
        print(f"  {class_name}: {count}")

    return samples, class_names


def stratified_train_val_split(
    samples: list[tuple[Path, str]],
    val_split: float,
    seed: int,
) -> tuple[list[tuple[Path, str]], list[tuple[Path, str]]]:
    labels = [label for _, label in samples]
    train_samples, val_samples = train_test_split(
        samples,
        test_size=val_split,
        random_state=seed,
        stratify=labels,
        shuffle=True,
    )
    print(f"Train samples: {len(train_samples):,}")
    print(f"Validation samples: {len(val_samples):,}")
    return train_samples, val_samples


# dataset

class PlantVillageDataset(Dataset):
    def __init__(
        self,
        samples: list[tuple[Path, str]],
        class_to_idx: dict[str, int],
        transform: transforms.Compose | None = None,
    ) -> None:
        self.samples = [(image_path, class_to_idx[label]) for image_path, label in samples]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def build_transforms(cfg: Config) -> tuple[transforms.Compose, transforms.Compose]:
    # resize, augment, normalize
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                cfg.image_size,
                scale=(0.85, 1.0),
                ratio=(0.90, 1.10),
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=20),
            transforms.RandomAffine(degrees=0, scale=(0.90, 1.10)),
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=0.18,
                        contrast=0.18,
                        saturation=0.14,
                        hue=0.03,
                    )
                ],
                p=0.35,
            ),
            transforms.RandomPerspective(distortion_scale=0.12, p=0.15),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(
                p=0.15,
                scale=(0.02, 0.08),
                ratio=(0.30, 3.30),
                value="random",
            ),
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.Resize((cfg.image_size, cfg.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_transform, val_transform


def build_dataloaders(
    train_samples: list[tuple[Path, str]],
    val_samples: list[tuple[Path, str]],
    class_names: list[str],
    cfg: Config,
) -> tuple[DataLoader, DataLoader, transforms.Compose, transforms.Compose]:
    train_transform, val_transform = build_transforms(cfg)
    class_to_idx = {class_name: idx for idx, class_name in enumerate(class_names)}

    train_dataset = PlantVillageDataset(train_samples, class_to_idx, transform=train_transform)
    val_dataset = PlantVillageDataset(val_samples, class_to_idx, transform=val_transform)

    loader_args = {
        "batch_size": cfg.batch_size,
        "num_workers": cfg.num_workers,
        "pin_memory": DEVICE.type == "cuda",
        "persistent_workers": cfg.num_workers > 0,
    }

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_args)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_args)
    return train_loader, val_loader, train_transform, val_transform


# model

class HybridPlantDiseaseModel(nn.Module):
    """EfficientNet + ViT model."""

    def __init__(
        self,
        num_classes: int,
        dropout: float = 0.4,
        freeze_backbones: bool = True,
        pretrained: bool = True,
    ) -> None:
        super().__init__()

        eff_weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        vit_weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None

        self.efficientnet = models.efficientnet_b0(weights=eff_weights)
        self.vit = models.vit_b_16(weights=vit_weights)

        self.efficientnet_feature_dim = self.efficientnet.classifier[1].in_features
        self.vit_feature_dim = self.vit.hidden_dim
        fused_dim = self.efficientnet_feature_dim + self.vit_feature_dim

        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(512, num_classes),
        )

        if freeze_backbones:
            self.freeze_backbones()

    def freeze_backbones(self) -> None:
        for parameter in self.efficientnet.parameters():
            parameter.requires_grad = False
        for parameter in self.vit.parameters():
            parameter.requires_grad = False

    def unfreeze_top_layers(self, eff_blocks: int = 2, vit_layers: int = 4) -> None:
        for parameter in self.classifier.parameters():
            parameter.requires_grad = True

        efficientnet_blocks = list(self.efficientnet.features.children())
        for block in efficientnet_blocks[-eff_blocks:]:
            for parameter in block.parameters():
                parameter.requires_grad = True

        encoder_layers = list(self.vit.encoder.layers.children())
        for layer in encoder_layers[-vit_layers:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True

        for parameter in self.vit.encoder.ln.parameters():
            parameter.requires_grad = True

        self.vit.class_token.requires_grad = True
        self.vit.encoder.pos_embedding.requires_grad = True

    def extract_efficientnet_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feature_map = self.efficientnet.features(x)
        pooled = self.efficientnet.avgpool(feature_map)
        pooled = torch.flatten(pooled, 1)
        return pooled, feature_map

    def extract_vit_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.vit._process_input(x)
        batch_size = x.shape[0]
        class_token = self.vit.class_token.expand(batch_size, -1, -1)
        x = torch.cat([class_token, x], dim=1)
        x = self.vit.encoder(x)
        x = x[:, 0]
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # join local and global features
        efficientnet_features, _ = self.extract_efficientnet_features(x)
        vit_features = self.extract_vit_features(x)
        fused_features = torch.cat([efficientnet_features, vit_features], dim=1)
        logits = self.classifier(fused_features)
        return logits


# train

class EarlyStopping:
    def __init__(self, patience: int = 4, min_delta: float = 0.0) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0

    def step(self, loss: float) -> bool:
        if loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


def create_optimizer(model: HybridPlantDiseaseModel, head_lr: float, backbone_lr: float, weight_decay: float) -> torch.optim.Optimizer:
    head_params = []
    efficientnet_params = []
    vit_params = []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("classifier"):
            head_params.append(parameter)
        elif name.startswith("efficientnet"):
            efficientnet_params.append(parameter)
        elif name.startswith("vit"):
            vit_params.append(parameter)

    param_groups: list[dict[str, Any]] = []
    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr, "weight_decay": weight_decay})
    if efficientnet_params:
        param_groups.append({"params": efficientnet_params, "lr": backbone_lr, "weight_decay": weight_decay})
    if vit_params:
        param_groups.append({"params": vit_params, "lr": backbone_lr, "weight_decay": weight_decay})

    return torch.optim.AdamW(param_groups)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    grad_clip_norm: float,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type=DEVICE.type, enabled=AMP_ENABLED):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        if grad_clip_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct / max(total, 1)
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module) -> tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        with autocast(device_type=DEVICE.type, enabled=AMP_ENABLED):
            outputs = model(images)
            loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct / max(total, 1)
    return epoch_loss, epoch_acc


def save_checkpoint(model: nn.Module, cfg: Config, class_names: list[str]) -> None:
    ensure_dir(cfg.output_path)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "config": asdict(cfg),
    }
    torch.save(checkpoint, cfg.checkpoint_path)


def run_training_phase(
    model: HybridPlantDiseaseModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    phase_name: str,
    num_epochs: int,
    start_epoch: int,
    history: dict[str, list[Any]],
    cfg: Config,
    class_names: list[str],
    best_val_loss: float,
    best_val_acc: float,
) -> tuple[dict[str, list[Any]], int, float, float]:
    scaler = GradScaler(DEVICE.type, enabled=AMP_ENABLED)
    early_stopping = EarlyStopping(patience=cfg.patience)
    current_epoch = start_epoch

    print(f"\nStarting phase: {phase_name}")
    for phase_epoch in range(1, num_epochs + 1):
        current_epoch += 1
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            cfg.grad_clip_norm,
        )
        val_loss, val_acc = validate_one_epoch(model, val_loader, criterion)
        scheduler.step(val_loss)
        elapsed = time.time() - start_time

        is_better_checkpoint = val_acc > best_val_acc or (
            abs(val_acc - best_val_acc) < 1e-8 and val_loss < best_val_loss
        )
        if is_better_checkpoint:
            best_val_loss = val_loss
            best_val_acc = val_acc
            save_checkpoint(model, cfg, class_names)
            print(f"  Saved new best checkpoint with val_acc={val_acc:.4f}, val_loss={val_loss:.4f}")

        history["epoch"].append(current_epoch)
        history["phase"].append(phase_name)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        save_json(cfg.history_path, history)

        print(
            f"Epoch {current_epoch:02d} | "
            f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | "
            f"lr={optimizer.param_groups[0]['lr']:.6f} | "
            f"time={format_seconds(elapsed)}"
        )

        if early_stopping.step(val_loss):
            print(f"Early stopping triggered in phase: {phase_name}")
            break

    return history, current_epoch, best_val_loss, best_val_acc


def train_hybrid_model(
    model: HybridPlantDiseaseModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_names: list[str],
    cfg: Config,
) -> dict[str, list[Any]]:
    ensure_dir(cfg.output_path)
    history: dict[str, list[Any]] = defaultdict(list)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    best_val_loss = float("inf")
    best_val_acc = 0.0
    current_epoch = 0

    optimizer = create_optimizer(
        model=model,
        head_lr=cfg.head_lr,
        backbone_lr=cfg.backbone_lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )

    history, current_epoch, best_val_loss, best_val_acc = run_training_phase(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        phase_name="Head only",
        num_epochs=cfg.head_epochs,
        start_epoch=current_epoch,
        history=history,
        cfg=cfg,
        class_names=class_names,
        best_val_loss=best_val_loss,
        best_val_acc=best_val_acc,
    )

    model.unfreeze_top_layers(eff_blocks=cfg.unfreeze_eff_blocks, vit_layers=cfg.unfreeze_vit_layers)
    optimizer = create_optimizer(
        model=model,
        head_lr=cfg.head_lr / 2,
        backbone_lr=cfg.backbone_lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )

    history, _, _, _ = run_training_phase(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        phase_name="Fine tune",
        num_epochs=cfg.finetune_epochs,
        start_epoch=current_epoch,
        history=history,
        cfg=cfg,
        class_names=class_names,
        best_val_loss=best_val_loss,
        best_val_acc=best_val_acc,
    )

    return history


def load_best_checkpoint(model: HybridPlantDiseaseModel, checkpoint_path: Path) -> list[str]:
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded best checkpoint from: {checkpoint_path}")
    return checkpoint["class_names"]


def load_model_for_inference(checkpoint_path: str | Path) -> tuple[HybridPlantDiseaseModel, list[str], transforms.Compose]:
    """Load saved model for demo."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    class_names = checkpoint["class_names"]
    saved_cfg = checkpoint.get("config", {})

    cfg = Config()
    if isinstance(saved_cfg, dict):
        cfg.image_size = int(saved_cfg.get("image_size", cfg.image_size))
        cfg.dropout = float(saved_cfg.get("dropout", cfg.dropout))

    model = HybridPlantDiseaseModel(
        num_classes=len(class_names),
        dropout=cfg.dropout,
        freeze_backbones=False,
        pretrained=False,
    ).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    _, val_transform = build_transforms(cfg)
    return model, class_names, val_transform


# eval

@torch.no_grad()
def collect_predictions(model: nn.Module, loader: DataLoader, tta_eval: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_targets = []
    all_predictions = []
    all_probabilities = []

    for images, labels in loader:
        images = images.to(DEVICE, non_blocking=True)
        outputs = model(images)
        if tta_eval:
            flipped_outputs = model(torch.flip(images, dims=[3]))
            outputs = (outputs + flipped_outputs) / 2
        probabilities = torch.softmax(outputs, dim=1).cpu().numpy()
        predictions = probabilities.argmax(axis=1)

        all_targets.extend(labels.numpy().tolist())
        all_predictions.extend(predictions.tolist())
        all_probabilities.extend(probabilities.tolist())

    return np.array(all_targets), np.array(all_predictions), np.array(all_probabilities)


def evaluate_model(
    model: nn.Module,
    val_loader: DataLoader,
    class_names: list[str],
    cfg: Config,
) -> dict[str, Any]:
    y_true, y_pred, y_prob = collect_predictions(model, val_loader, tta_eval=cfg.tta_eval)

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1_score, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    report_text = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0,
    )

    confusion = confusion_matrix(y_true, y_pred)

    metrics = {
        "accuracy": float(accuracy),
        "precision_weighted": float(precision),
        "recall_weighted": float(recall),
        "f1_weighted": float(f1_score),
        "tta_eval": cfg.tta_eval,
    }

    save_json(cfg.metrics_path, metrics)
    with cfg.report_path.open("w", encoding="utf-8") as file:
        file.write(report_text)

    print("\nEvaluation Metrics")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1_score:.4f}")
    print(f"TTA eval : {cfg.tta_eval}")
    print("\nClassification Report")
    print(report_text)

    plot_confusion_matrix(confusion, class_names, cfg.output_path / "confusion_matrix.png")
    return metrics


def plot_training_history(history: dict[str, list[Any]], output_path: Path) -> None:
    if not history.get("epoch"):
        return

    epochs = history["epoch"]
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
    plt.plot(epochs, history["val_loss"], label="Val Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_acc"], label="Train Accuracy", linewidth=2)
    plt.plot(epochs, history["val_acc"], label="Val Accuracy", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()


def plot_confusion_matrix(confusion: np.ndarray, class_names: list[str], output_path: Path) -> None:
    plt.figure(figsize=(20, 16))
    sns.heatmap(
        confusion,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()


# predict

def load_and_prepare_image(image_source: str | Path | Image.Image, transform: transforms.Compose) -> tuple[Image.Image, torch.Tensor]:
    if isinstance(image_source, Image.Image):
        image = image_source.convert("RGB")
    else:
        image = Image.open(image_source).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)
    return image, tensor


@torch.no_grad()
def predict_single_image(
    model: nn.Module,
    image_source: str | Path | Image.Image,
    transform: transforms.Compose,
    class_names: list[str],
) -> dict[str, Any]:
    image, tensor = load_and_prepare_image(image_source, transform)
    model.eval()
    logits = model(tensor)
    probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
    predicted_idx = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_idx])

    return {
        "image": image,
        "predicted_index": predicted_idx,
        "predicted_class": class_names[predicted_idx],
        "confidence": confidence,
        "probabilities": probabilities,
    }


def show_sample_prediction(
    model: nn.Module,
    sample_image_path: Path,
    transform: transforms.Compose,
    class_names: list[str],
    output_path: Path,
) -> dict[str, Any]:
    prediction = predict_single_image(model, sample_image_path, transform, class_names)

    plt.figure(figsize=(6, 6))
    plt.imshow(prediction["image"])
    plt.axis("off")
    plt.title(
        f"Predicted: {prediction['predicted_class']}\n"
        f"Confidence: {prediction['confidence'] * 100:.2f}%"
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Sample image: {sample_image_path}")
    print(f"Predicted class: {prediction['predicted_class']}")
    print(f"Confidence: {prediction['confidence'] * 100:.2f}%")
    return prediction


# gradcam

class GradCAM:
    """Grad-CAM for the CNN branch."""

    def __init__(self, model: HybridPlantDiseaseModel, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None

        self.forward_handle = self.target_layer.register_forward_hook(self._save_activations)
        self.backward_handle = self.target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        self.activations = output.detach()

    def _save_gradients(
        self,
        module: nn.Module,
        grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor | None, ...],
    ) -> None:
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        input_tensor = input_tensor.clone().detach().requires_grad_(True)

        logits = self.model(input_tensor)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        score = logits[:, class_idx].sum()
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

    def close(self) -> None:
        self.forward_handle.remove()
        self.backward_handle.remove()


def denormalize_tensor(image_tensor: torch.Tensor) -> np.ndarray:
    image = image_tensor[0].detach().cpu().permute(1, 2, 0).numpy()
    image = (image * np.array(IMAGENET_STD)) + np.array(IMAGENET_MEAN)
    image = np.clip(image, 0, 1)
    return image


def overlay_heatmap(image: np.ndarray, cam: np.ndarray, alpha: float = 0.40) -> np.ndarray:
    heatmap = plt.get_cmap("jet")(cam)[..., :3]
    blended = np.clip((1 - alpha) * image + alpha * heatmap, 0, 1)
    return (blended * 255).astype(np.uint8)


def generate_gradcam_visualization(
    model: HybridPlantDiseaseModel,
    image_source: str | Path | Image.Image,
    transform: transforms.Compose,
    class_names: list[str],
    output_path: Path,
) -> dict[str, Any]:
    image, tensor = load_and_prepare_image(image_source, transform)
    prediction = predict_single_image(model, image, transform, class_names)

    gradcam = GradCAM(model, model.efficientnet.features[-1])
    cam = gradcam.generate(tensor, class_idx=prediction["predicted_index"])
    gradcam.close()

    normalized_image = denormalize_tensor(tensor)
    overlay = overlay_heatmap(normalized_image, cam)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.axis("off")
    plt.title("Original Leaf Image")

    plt.subplot(1, 2, 2)
    plt.imshow(overlay)
    plt.axis("off")
    plt.title(f"Grad-CAM: {prediction['predicted_class']}")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()

    print("Grad-CAM explanation generated successfully.")
    return {
        "prediction": prediction,
        "cam": cam,
        "overlay": overlay,
    }


# demo

def launch_gradio_demo(
    model: HybridPlantDiseaseModel,
    transform: transforms.Compose,
    class_names: list[str],
) -> None:
    import gradio as gr

    def gradio_predict(image: Image.Image) -> tuple[dict[str, float], Image.Image]:
        prediction = predict_single_image(model, image, transform, class_names)

        top_indices = np.argsort(prediction["probabilities"])[::-1][:3]
        top_predictions = {
            class_names[index]: float(prediction["probabilities"][index])
            for index in top_indices
        }

        gradcam = GradCAM(model, model.efficientnet.features[-1])
        _, tensor = load_and_prepare_image(image, transform)
        cam = gradcam.generate(tensor, class_idx=prediction["predicted_index"])
        gradcam.close()

        overlay = overlay_heatmap(denormalize_tensor(tensor), cam)
        return top_predictions, Image.fromarray(overlay)

    demo = gr.Interface(
        fn=gradio_predict,
        inputs=gr.Image(type="pil", label="Upload Leaf Image"),
        outputs=[
            gr.Label(num_top_classes=3, label="Predicted Disease Classes"),
            gr.Image(type="pil", label="Grad-CAM Explanation"),
        ],
        title="Hybrid Plant Disease Detection",
        description=(
            "Hybrid EfficientNetB0 + Vision Transformer model for PlantVillage disease identification. "
            "The confidence scores come from the fused classifier, and the Grad-CAM map shows where the CNN branch focused."
        ),
    )

    demo.launch(share=False)


# run

def main(cfg: Config) -> None:
    set_seed(cfg.seed)
    ensure_dir(cfg.output_path)

    print(f"Using device: {DEVICE}")
    print(f"AMP enabled: {AMP_ENABLED}")
    print_run_summary(cfg)

    dataset_root = download_and_extract_dataset(cfg)
    all_samples, class_names = collect_plantvillage_samples(
        dataset_root,
        expected_num_classes=cfg.expected_num_classes,
    )
    save_json(cfg.class_names_path, {"class_names": class_names})

    train_samples, val_samples = stratified_train_val_split(all_samples, cfg.val_split, cfg.seed)
    train_loader, val_loader, _, val_transform = build_dataloaders(train_samples, val_samples, class_names, cfg)

    model = HybridPlantDiseaseModel(
        num_classes=len(class_names),
        dropout=cfg.dropout,
        freeze_backbones=True,
    ).to(DEVICE)

    history: dict[str, list[Any]]
    if cfg.resume_if_checkpoint_exists and cfg.checkpoint_path.exists():
        print("Checkpoint found. Skipping training and loading saved weights.")
        loaded_class_names = load_best_checkpoint(model, cfg.checkpoint_path)
        if loaded_class_names != class_names:
            print("Warning: class names from checkpoint differ from current dataset scan.")
        history = load_json(cfg.history_path) if cfg.history_path.exists() else defaultdict(list)
    else:
        print("No saved checkpoint found. Starting training.")
        history = train_hybrid_model(model, train_loader, val_loader, class_names, cfg)
        load_best_checkpoint(model, cfg.checkpoint_path)

    plot_training_history(history, cfg.output_path / "training_curves.png")
    evaluate_model(model, val_loader, class_names, cfg)

    sample_image_path = random.choice(val_samples)[0]
    show_sample_prediction(
        model=model,
        sample_image_path=sample_image_path,
        transform=val_transform,
        class_names=class_names,
        output_path=cfg.output_path / "sample_prediction.png",
    )

    generate_gradcam_visualization(
        model=model,
        image_source=sample_image_path,
        transform=val_transform,
        class_names=class_names,
        output_path=cfg.output_path / "gradcam_visualization.png",
    )

    if cfg.run_gradio_demo:
        launch_gradio_demo(model, val_transform, class_names)

    print("\nPipeline completed successfully.")
    print(f"Saved outputs in: {cfg.output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the hybrid plant disease model.")
    parser.add_argument(
        "--force-train",
        action="store_true",
        help="Ignore any saved checkpoint and train again.",
    )
    parser.add_argument(
        "--run-demo",
        action="store_true",
        help="Launch the built-in Gradio demo after training/evaluation.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size.",
    )
    parser.add_argument(
        "--head-epochs",
        type=int,
        default=None,
        help="Override head training epochs.",
    )
    parser.add_argument(
        "--finetune-epochs",
        type=int,
        default=None,
        help="Override fine-tuning epochs.",
    )
    parser.add_argument(
        "--head-lr",
        type=float,
        default=None,
        help="Override classifier learning rate.",
    )
    parser.add_argument(
        "--backbone-lr",
        type=float,
        default=None,
        help="Override backbone fine-tuning learning rate.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=None,
        help="Override classifier dropout.",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=None,
        help="Override label smoothing.",
    )
    parser.add_argument(
        "--unfreeze-eff-blocks",
        type=int,
        default=None,
        help="Override number of EfficientNet feature blocks to fine-tune.",
    )
    parser.add_argument(
        "--unfreeze-vit-layers",
        type=int,
        default=None,
        help="Override number of ViT encoder layers to fine-tune.",
    )
    parser.add_argument(
        "--tta-eval",
        action="store_true",
        help="Use horizontal-flip test-time augmentation during evaluation.",
    )
    return parser.parse_args()


def apply_args(cfg: Config, args: argparse.Namespace) -> Config:
    if args.force_train:
        cfg.resume_if_checkpoint_exists = False
    if args.run_demo:
        cfg.run_gradio_demo = True
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.head_epochs is not None:
        cfg.head_epochs = args.head_epochs
    if args.finetune_epochs is not None:
        cfg.finetune_epochs = args.finetune_epochs
    if args.head_lr is not None:
        cfg.head_lr = args.head_lr
    if args.backbone_lr is not None:
        cfg.backbone_lr = args.backbone_lr
    if args.dropout is not None:
        cfg.dropout = args.dropout
    if args.label_smoothing is not None:
        cfg.label_smoothing = args.label_smoothing
    if args.unfreeze_eff_blocks is not None:
        cfg.unfreeze_eff_blocks = args.unfreeze_eff_blocks
    if args.unfreeze_vit_layers is not None:
        cfg.unfreeze_vit_layers = args.unfreeze_vit_layers
    if args.tta_eval:
        cfg.tta_eval = True
    return cfg


if __name__ == "__main__":
    args = parse_args()
    cfg = apply_args(CFG, args)
    main(cfg)
