"""Train the WildEye species classifier via transfer learning.

This is a real, runnable training pipeline. Point it at a directory of labelled
camera-trap images laid out as an ``ImageFolder`` (one sub-directory per class),
and it fine-tunes the MobileNetV3-Large backbone + classification head and writes
a checkpoint that ``wild_eye.models.species_classifier.load_classifier`` can load.

Dataset layout
--------------
    data_dir/
        deer/           img001.jpg, img002.jpg, ...
        black_bear/     ...
        empty/          ...
        human/          ...

Class folder names must match ``wild_eye.SPECIES_LABELS`` (unknown folders are
reported and skipped). Public camera-trap datasets suitable for this include the
LILA.science collections (e.g. Snapshot Serengeti, Caltech Camera Traps) and
iWildCam; download one, arrange it into the layout above, and run:

    python scripts/train_model.py --data-dir /path/to/data --epochs 15 \
        --output models/wildeye_classifier.pt

The model head is multi-label (sigmoid + BCE), so single-label folder targets are
encoded as one-hot vectors -- consistent with how the classifier scores frames
that may contain more than one species.

Note: this trainer needs the MobileNetV3 ImageNet weights (downloaded by
torchvision on first use) and a real image dataset; neither ships with the repo.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import ImageFolder

from wild_eye import NUM_SPECIES, SPECIES_LABELS
from wild_eye.models.species_classifier import (
    WildEyeClassifier,
    get_inference_transform,
    get_training_transform,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("train_model")


def _build_target_transform() -> callable:
    """Map an ImageFolder class index to a multi-hot target over SPECIES_LABELS."""
    label_to_idx = {label: i for i, label in enumerate(SPECIES_LABELS)}

    def _target(folder_class_name: str) -> torch.Tensor:
        target = torch.zeros(NUM_SPECIES, dtype=torch.float32)
        idx = label_to_idx.get(folder_class_name)
        if idx is not None:
            target[idx] = 1.0
        return target

    return _target


def _make_datasets(data_dir: Path, val_fraction: float, seed: int):
    """Load the ImageFolder twice (train/val transforms) and split by index."""
    train_view = ImageFolder(str(data_dir), transform=get_training_transform())
    val_view = ImageFolder(str(data_dir), transform=get_inference_transform())

    unknown = [c for c in train_view.classes if c not in SPECIES_LABELS]
    if unknown:
        logger.warning("Folders not in SPECIES_LABELS (their samples train nothing): %s", unknown)
    known = [c for c in train_view.classes if c in SPECIES_LABELS]
    logger.info("Found %d known species folders: %s", len(known), known)

    # Re-map each sample's ImageFolder class index to a multi-hot target vector.
    target_of = _build_target_transform()
    idx_to_class = {v: k for k, v in train_view.class_to_idx.items()}
    targets = [target_of(idx_to_class[label_idx]) for _, label_idx in train_view.samples]

    n = len(train_view)
    n_val = max(1, int(n * val_fraction))
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=generator).tolist()
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    return train_view, val_view, targets, train_idx, val_idx


class _MultiHotDataset(torch.utils.data.Dataset):
    """Wrap an ImageFolder view + precomputed multi-hot targets over a subset."""

    def __init__(self, base: ImageFolder, targets: list[torch.Tensor], indices: list[int]) -> None:
        self._base = base
        self._targets = targets
        self._indices = indices

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, i: int):
        real = self._indices[i]
        image, _ = self._base[real]
        return image, self._targets[real]


@torch.no_grad()
def _evaluate(model: WildEyeClassifier, loader: DataLoader, device: str) -> dict[str, float]:
    model.eval()
    tp = torch.zeros(NUM_SPECIES)
    fp = torch.zeros(NUM_SPECIES)
    fn = torch.zeros(NUM_SPECIES)
    correct_top1 = 0
    total = 0
    for images, targets in loader:
        probs = torch.sigmoid(model(images.to(device))).cpu()
        preds = (probs >= 0.5).float()
        tp += (preds * targets).sum(0)
        fp += (preds * (1 - targets)).sum(0)
        fn += ((1 - preds) * targets).sum(0)
        # Top-1 accuracy against the argmax of the (single) positive target.
        correct_top1 += (probs.argmax(1) == targets.argmax(1)).sum().item()
        total += images.size(0)
    precision = (tp / (tp + fp + 1e-8)).mean().item()
    recall = (tp / (tp + fn + 1e-8)).mean().item()
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return {
        "top1_accuracy": correct_top1 / max(total, 1),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
    }


def train(args: argparse.Namespace) -> None:
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training on device: %s", device)

    base_train, base_val, targets, train_idx, val_idx = _make_datasets(
        Path(args.data_dir), args.val_fraction, args.seed
    )
    train_ds = _MultiHotDataset(base_train, targets, train_idx)
    val_ds = _MultiHotDataset(base_val, targets, val_idx)
    logger.info("Train samples: %d | Val samples: %d", len(train_ds), len(val_ds))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model = WildEyeClassifier(num_classes=NUM_SPECIES, pretrained=not args.no_pretrained).to(device)
    if args.freeze_backbone:
        for name, param in model.named_parameters():
            if not name.startswith("classifier"):
                param.requires_grad = False
        logger.info("Backbone frozen: training the classification head only.")

    criterion = nn.BCEWithLogitsLoss()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1 = -1.0
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for images, target in train_loader:
            images, target = images.to(device), target.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), target)
            loss.backward()
            optimizer.step()
            running += loss.item() * images.size(0)
        scheduler.step()

        metrics = _evaluate(model, val_loader, device)
        logger.info(
            "epoch %d/%d | train_loss=%.4f | val_f1=%.3f | val_top1=%.3f",
            epoch, args.epochs, running / max(len(train_ds), 1),
            metrics["macro_f1"], metrics["top1_accuracy"],
        )

        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "num_classes": NUM_SPECIES,
                    "species_labels": SPECIES_LABELS,
                    "epoch": epoch,
                    "val_metrics": metrics,
                },
                output,
            )
            logger.info("Saved best checkpoint (val_f1=%.3f) -> %s", best_f1, output)

    logger.info("Training complete. Best val macro-F1=%.3f", best_f1)
    logger.info("Final metrics: %s", json.dumps(metrics))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the WildEye species classifier.")
    p.add_argument("--data-dir", required=True, help="ImageFolder root (one sub-dir per species).")
    p.add_argument("--output", default="models/wildeye_classifier.pt", help="Checkpoint output path.")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--freeze-backbone", action="store_true", help="Train only the head (faster).")
    p.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Start from random backbone weights instead of ImageNet (offline/testing).",
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None, help="cpu / cuda / mps (auto-detected if unset).")
    return p.parse_args()


if __name__ == "__main__":
    train(_parse_args())
