import argparse
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# --- 1. Ultra-Compact Modern Architecture (configurable family) ---


class SqueezeExcitation(nn.Module):
    """Channel attention to recalibrate feature maps."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        reduced = max(4, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, reduced),
            nn.GELU(),
            nn.Linear(reduced, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x).view(x.shape[0], x.shape[1], 1, 1)


class CompactModernBlock(nn.Module):
    """Depthwise-Separable Residual Block with LayerNorm, GELU, and SE Attention."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(
            in_ch,
            in_ch,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_ch,
            bias=False,
        )
        self.norm1 = nn.GroupNorm(1, in_ch)
        self.act = nn.GELU()

        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.norm2 = nn.GroupNorm(1, out_ch)
        self.se = SqueezeExcitation(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_ch, out_ch, kernel_size=1, stride=stride, bias=False
                ),
                nn.GroupNorm(1, out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        res = self.shortcut(x)
        out = self.act(self.norm1(self.dw(x)))
        out = self.norm2(self.pw(out))
        out = self.se(out)
        return self.act(out + res)


class CompactModernSonarCNN(nn.Module):
    """Configurable depthwise-separable sonar CNN."""

    def __init__(
        self,
        num_classes: int = 13,
        widths: tuple[int, int, int, int] = (16, 32, 64, 128),
        dropout: float = 0.2,
    ):
        super().__init__()
        c0, c1, c2, c3 = widths

        self.stem = nn.Sequential(
            nn.Conv2d(1, c0, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(1, c0),
            nn.GELU(),
        )
        self.stage1 = CompactModernBlock(c0, c1, stride=2)
        self.stage2 = CompactModernBlock(c1, c2, stride=2)
        self.stage3 = CompactModernBlock(c2, c3, stride=2)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head_norm = nn.LayerNorm(c3)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c3, num_classes))

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x).flatten(1)
        x = self.head_norm(x)
        return self.head(x)


class UltraCompactModernSonarCNN(CompactModernSonarCNN):
    """The original model (~37k params), kept for backwards compatibility."""

    def __init__(self, num_classes: int = 13):
        super().__init__(num_classes=num_classes, widths=(16, 32, 64, 128))


MODEL_CONFIGS: dict[str, tuple[int, int, int, int]] = {
    "nano": (8, 16, 24, 32),
    "micro": (12, 24, 48, 80),
    "base": (16, 32, 64, 128),
    "large": (32, 64, 128, 256),
}


def build_model(name: str, num_classes: int) -> nn.Module:
    if name not in MODEL_CONFIGS:
        raise ValueError(
            f"Unknown model '{name}'. Options: {list(MODEL_CONFIGS)}"
        )
    return CompactModernSonarCNN(
        num_classes=num_classes, widths=MODEL_CONFIGS[name]
    )


# --- 2. Aspect-Ratio-Preserving Preprocessing & In-RAM Dataset ---


def load_and_letterbox(path: str, img_size: int = 224, fill: int = 0) -> torch.Tensor:
    """Loads a grayscale image, preserves aspect ratio, and pads to (img_size, img_size).

    Returns a uint8 tensor of shape (1, img_size, img_size) to minimize RAM usage.
    """
    with Image.open(path) as img:
        img = img.convert("L")
        img = ImageOps.pad(
            img,
            (img_size, img_size),
            method=Image.Resampling.BILINEAR,
            color=fill,
            centering=(0.5, 0.5),
        )
        arr = np.array(img, dtype=np.uint8, copy=True)
    return torch.from_numpy(arr).unsqueeze(0)


class CachedSonarDataset(Dataset):
    """Sonar dataset that caches letterboxed uint8 tensors in RAM."""

    def __init__(
        self,
        images: list[torch.Tensor],
        labels: list[int],
        augment: bool = False,
    ):
        self.images = images
        self.labels = labels
        self.augment = (
            transforms.RandomAffine(degrees=3, translate=(0.02, 0.02), fill=0.0)
            if augment
            else None
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Convert uint8 [0, 255] -> float32 [0, 1]
        img = self.images[idx].to(dtype=torch.float32).div_(255.0)
        if self.augment is not None:
            img = self.augment(img)
        # Normalize to [-1, 1] (equivalent to Normalize(mean=[0.5], std=[0.5]))
        img.sub_(0.5).div_(0.5)
        return img, self.labels[idx]


def preload_splits(
    csv_path: str, img_size: int = 224
) -> tuple[dict[str, tuple[list[torch.Tensor], list[int]]], list[str]]:
    """Loads and letterboxes all splits into RAM once using parallel threads."""
    df = pd.read_csv(csv_path)
    label_map = (
        df[["label", "class_name"]].drop_duplicates().sort_values("label")
    )
    class_names = label_map["class_name"].tolist()

    max_workers = min(16, (os.cpu_count() or 4))
    splits: dict[str, tuple[list[torch.Tensor], list[int]]] = {}

    for split in ("train", "val", "test"):
        sub = df[df["split"] == split].reset_index(drop=True)
        paths = sub["image_path"].tolist()
        labels = sub["label"].astype(int).tolist()
        if not paths:
            splits[split] = ([], [])
            continue

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            images = list(
                pool.map(lambda p: load_and_letterbox(p, img_size), paths)
            )
        ram_mb = len(images) * img_size * img_size / (1024 * 1024)
        print(f"Cached '{split}' split: {len(images)} images ({ram_mb:.1f} MB RAM)")
        splits[split] = (images, labels)

    return splits, class_names


# --- 3. Plotting Helpers ---


def plot_learning_curves(history: dict, save_path: str = "learning_curves.png"):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, history["train_loss"], "o-", color="royalblue", label="Train Loss", lw=2)
    ax1.plot(epochs, history["val_loss"], "s-", color="firebrick", label="Val Loss", lw=2)
    ax1.set_title("Cross-Entropy Loss Across Epochs", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend()

    ax2.plot(
        epochs,
        [acc * 100 for acc in history["train_acc"]],
        "o-",
        color="royalblue",
        label="Train Acc",
        lw=2,
    )
    ax2.plot(
        epochs,
        [acc * 100 for acc in history["val_acc"]],
        "s-",
        color="firebrick",
        label="Val Acc",
        lw=2,
    )
    ax2.set_title("Classification Accuracy Across Epochs", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved learning curves to: {save_path}")


def evaluate_and_plot_confusion_matrix(
    model,
    loader,
    device,
    class_names,
    split_name: str,
    save_path: str,
):
    model.eval()
    all_preds, all_targets = [], []
    use_amp = device.type == "cuda"

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(labels.numpy())

    cm = confusion_matrix(
        all_targets, all_preds, labels=list(range(len(class_names)))
    )

    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, xticks_rotation=45)
    ax.set_title(
        f"Confusion Matrix - {split_name.capitalize()} Split",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)

    acc = np.trace(cm) / np.sum(cm) if np.sum(cm) > 0 else 0.0
    print(
        f"{split_name.capitalize()} Final Accuracy: {acc:.2%} | Saved plot to:"
        f" {save_path}"
    )
    return acc


# --- 4. Training Pipeline ---


def train_model(
    model_name: str = "base",
    csv_path: str = "dataset_2.5m.csv",
    num_epochs: int = 35,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    out_root: str = "results_pareto",
    img_size: int = 224,
    preloaded_splits: dict | None = None,
    class_names: list[str] | None = None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cudnn.benchmark = True

    out_dir = Path(out_root) / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Using device: {device}")
    print(f"[{model_name}] output directory: {out_dir}")

    if preloaded_splits is None or class_names is None:
        preloaded_splits, class_names = preload_splits(csv_path, img_size=img_size)

    train_imgs, train_lbls = preloaded_splits["train"]
    val_imgs, val_lbls = preloaded_splits["val"]
    test_imgs, test_lbls = preloaded_splits["test"]

    train_dataset = CachedSonarDataset(train_imgs, train_lbls, augment=True)
    train_eval_dataset = CachedSonarDataset(train_imgs, train_lbls, augment=False)
    val_dataset = CachedSonarDataset(val_imgs, val_lbls, augment=False)
    test_dataset = CachedSonarDataset(test_imgs, test_lbls, augment=False)

    # num_workers=0 avoids multiprocessing pickling overhead since data is already in RAM
    loader_kwargs = dict(batch_size=batch_size, num_workers=0, pin_memory=use_cuda)
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    train_eval_loader = DataLoader(train_eval_dataset, shuffle=False, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    num_classes = len(class_names)
    model = build_model(model_name, num_classes).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"[{model_name}] model initialized with {num_params:,} parameters.")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    warmup_epochs = 3

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(
            max(1, num_epochs - warmup_epochs)
        )
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_val_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, num_epochs + 1):
        # --- Training ---
        model.train()
        train_loss, train_correct, total_train = 0.0, 0, 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_cuda):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            total_train += labels.size(0)

        scheduler.step()

        epoch_train_loss = train_loss / total_train
        epoch_train_acc = train_correct / total_train

        # --- Validation ---
        model.eval()
        val_loss, val_correct, total_val = 0.0, 0, 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with torch.amp.autocast(device.type, enabled=use_cuda):
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                total_val += labels.size(0)

        epoch_val_loss = val_loss / total_val
        epoch_val_acc = val_correct / total_val

        history["train_loss"].append(epoch_train_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_loss"].append(epoch_val_loss)
        history["val_acc"].append(epoch_val_acc)

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch [{epoch:02d}/{num_epochs:02d}] (lr: {current_lr:.6f}) | "
            f"Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.2%} | "
            f"Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc:.2%}"
        )

        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), out_dir / "best.pth")

    # --- 5. Generate Visual Diagnostics ---
    print("\n--- Generating Plots ---")
    plot_learning_curves(history, save_path=str(out_dir / "learning_curves.png"))

    model.load_state_dict(torch.load(out_dir / "best.pth", weights_only=True))

    evaluate_and_plot_confusion_matrix(
        model=model,
        loader=train_eval_loader,
        device=device,
        class_names=class_names,
        split_name="train",
        save_path=str(out_dir / "confusion_matrix_train.png"),
    )
    evaluate_and_plot_confusion_matrix(
        model=model,
        loader=val_loader,
        device=device,
        class_names=class_names,
        split_name="validation",
        save_path=str(out_dir / "confusion_matrix_val.png"),
    )

    test_acc = float("nan")
    if len(test_dataset) > 0:
        test_acc = evaluate_and_plot_confusion_matrix(
            model=model,
            loader=test_loader,
            device=device,
            class_names=class_names,
            split_name="test",
            save_path=str(out_dir / "confusion_matrix_test.png"),
        )

    return {
        "model": model_name,
        "params": num_params,
        "val_acc": max(history["val_acc"]),
        "test_acc": test_acc,
        "out_dir": str(out_dir),
    }


# --- 5. Pareto Frontier ---


def plot_pareto_frontier(
    results: pd.DataFrame,
    metric: str = "test_acc",
    save_path: str = "pareto_frontier.png",
):
    df = results.sort_values("params").reset_index(drop=True)
    params = df["params"].to_numpy(dtype=float)
    acc = df[metric].to_numpy(dtype=float) * 100.0

    on_front = np.ones(len(df), dtype=bool)
    for i in range(len(df)):
        for j in range(len(df)):
            if i == j:
                continue
            dominates = (
                params[j] <= params[i]
                and acc[j] >= acc[i]
                and (params[j] < params[i] or acc[j] > acc[i])
            )
            if dominates:
                on_front[i] = False
                break

    fig, ax = plt.subplots(figsize=(9, 6))
    frontier = df[on_front].sort_values("params")
    ax.plot(
        frontier["params"],
        frontier[metric] * 100.0,
        "--",
        color="gray",
        lw=1.5,
        label="Pareto frontier",
        zorder=2,
    )
    ax.scatter(
        params,
        acc,
        s=110,
        c=np.where(on_front, "crimson", "steelblue"),
        edgecolors="black",
        zorder=3,
    )

    for _, row in df.iterrows():
        label = (
            f"{row['model']}\n{row['params']:,} params"
            f"  {row[metric] * 100:.1f}%"
        )
        ax.annotate(
            label,
            (row["params"], row[metric] * 100.0),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=9,
        )

    ax.set_xscale("log")
    ax.set_xlabel("Parameters (log scale)")
    ax.set_ylabel(f"{metric.replace('_', ' ').title()} (%)")
    ax.set_title("Accuracy vs. Model Size - Pareto Frontier", fontsize=13, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)

    print("\nPareto frontier (non-dominated models):")
    for _, row in frontier.iterrows():
        print(
            f"  {row['model']:<8} {row['params']:>9,} params"
            f"  {metric}={row[metric]:.2%}"
        )
    print(f"Saved Pareto plot to: {save_path}")


def run_pareto_search(
    csv_path: str,
    num_epochs: int,
    batch_size: int,
    lr: float,
    models: list[str],
    out_root: str = "results_pareto",
    img_size: int = 224,
):
    dataset_name = Path(csv_path).stem
    run_root = Path(out_root) / dataset_name
    run_root.mkdir(parents=True, exist_ok=True)
    print(f"Results directory: {run_root}")

    # Load and letterbox the dataset into RAM once for all models
    preloaded_splits, class_names = preload_splits(csv_path, img_size=img_size)

    results = []
    for name in models:
        print("\n" + "=" * 70)
        print(f"Training model '{name}'")
        print("=" * 70)
        results.append(
            train_model(
                model_name=name,
                csv_path=csv_path,
                num_epochs=num_epochs,
                batch_size=batch_size,
                lr=lr,
                out_root=str(run_root),
                img_size=img_size,
                preloaded_splits=preloaded_splits,
                class_names=class_names,
            )
        )

    df = pd.DataFrame(results).sort_values("params").reset_index(drop=True)
    results_csv = run_root / "pareto_results.csv"
    df.to_csv(results_csv, index=False)
    print(f"\nSaved per-model metrics to: {results_csv}")

    plot_pareto_frontier(
        df, metric="test_acc", save_path=str(run_root / "pareto_frontier.png")
    )
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Train several sizes of the same sonar CNN architecture and plot the "
            "accuracy vs. parameter-count Pareto frontier."
        )
    )
    parser.add_argument("--csv", type=str, default="dataset_2.5m.csv")
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(MODEL_CONFIGS),
        help=f"Comma-separated models to train. Options: {list(MODEL_CONFIGS)}",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--out-root", type=str, default="results_pareto")
    args = parser.parse_args()

    run_pareto_search(
        csv_path=args.csv,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        models=[m.strip() for m in args.models.split(",") if m.strip()],
        out_root=args.out_root,
        img_size=args.img_size,
    )