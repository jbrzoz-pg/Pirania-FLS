"""Train and evaluate the object-crop (OC) classifier: ResNet18 on 224x224 sonar crops.

Classes (9): manta, rockan_000, rockan_045, ..., rockan_315 (object type + approach angle).
Model: ResNet18 pre-trained on ImageNet, first convolution adapted to one channel
(RGB weights summed), head replaced by dropout(0.3) + linear layer.

Split modes:
  --split cv       (default, used in the paper) stratified k-fold cross-validation:
                   the crops of each class are randomly divided into k parts; in fold k,
                   test = part k, validation = part k+1, training = the remaining parts
                   (60/20/20 for k=5). Every crop is tested exactly once and the
                   confusion matrix / reports are computed from all folds together.
  --split random   one random 60/20/20 split per class
  --split folders  use the train/val/test folders written by make_crop_dataset.py
                   (split per recording, i.e. test recordings unseen in training)

Outputs (in --out):
  fold<k>/best.pth (cv) or best.pth  weights of the best model by validation accuracy
  cv_folds.csv                       (cv only) per-fold accuracies + mean and std
  confusion_matrix.csv / .png        9x9 confusion matrix on the test crops
  accuracy_object_angle.csv / .png   object x approach angle -> accuracy table
  classification_report.txt          precision / recall / F1 per class
  predictions.csv                    prediction for every test crop

Usage (reproduces the paper: 82.8% type+angle, 95.3% type only):
  python scripts/train_oc_resnet18.py --data data/dataset_crops_60_20_20 --out results_oc_cv
"""
import argparse
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# The 225 deg Rockan class folder is called "rockan_215" in crop sets made from the
# original recording names (transcription error); the real angle is 225 deg.
# Both names sort to the same position, so class indices are unchanged.
CLASS_FIX = {"rockan_215": "rockan_225"}


# ----------------------------------------------------------------------------- data
def list_images(data_dir: Path):
    """Return a list of (path, class, split) for all images in train/val/test."""
    items = []
    for split in ("train", "val", "test"):
        split_dir = data_dir / split
        if not split_dir.is_dir():
            continue
        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            cls = CLASS_FIX.get(cls_dir.name, cls_dir.name)
            for f in sorted(cls_dir.iterdir()):
                if f.suffix.lower() in IMG_EXT:
                    items.append((f, cls, split))
    return items


def make_splits(items, mode: str, seed: int):
    if mode == "folders":
        return {s: [(p, c) for p, c, sp in items if sp == s] for s in ("train", "val", "test")}

    # mode == "random": random 60/20/20 separately for every class (approach)
    rng = random.Random(seed)
    by_class = {}
    for p, c, _ in items:
        by_class.setdefault(c, []).append(p)
    splits = {"train": [], "val": [], "test": []}
    for c, paths in sorted(by_class.items()):
        paths = sorted(paths)
        rng.shuffle(paths)
        n = len(paths)
        n_train = round(0.6 * n)
        n_val = round(0.2 * n)
        splits["train"] += [(p, c) for p in paths[:n_train]]
        splits["val"] += [(p, c) for p in paths[n_train:n_train + n_val]]
        splits["test"] += [(p, c) for p in paths[n_train + n_val:]]
    return splits


def make_cv_splits(items, n_folds: int, seed: int):
    """List of {train, val, test} splits for cross-validation (stratified by class)."""
    rng = random.Random(seed)
    parts = [[] for _ in range(n_folds)]
    for c in sorted({c for _, c, _ in items}):
        paths = sorted(p for p, cc, _ in items if cc == c)
        rng.shuffle(paths)
        for i, p in enumerate(paths):
            parts[i % n_folds].append((p, c))
    folds = []
    for k in range(n_folds):
        v = (k + 1) % n_folds
        folds.append({
            "test": parts[k],
            "val": parts[v],
            "train": [x for j in range(n_folds) if j not in (k, v) for x in parts[j]],
        })
    return folds


class SonarDataset(Dataset):
    def __init__(self, samples, class_to_idx, transform):
        self.samples = samples
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, cls = self.samples[i]
        img = Image.open(path).convert("L")
        return self.transform(img), self.class_to_idx[cls]


def build_transforms(img_size: int):
    norm = transforms.Normalize([0.5], [0.25])
    # NOTE: no rotations or flips - they would change the approach direction, i.e. the label.
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor(),
        transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.3),
        norm,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        norm,
    ])
    return train_tf, eval_tf


# ----------------------------------------------------------------------------- model
def build_model(num_classes: int, pretrained: bool):
    if pretrained:
        try:
            net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        except Exception as e:  # no internet etc.
            print(f"[!] Could not download ImageNet weights ({e}) - training from scratch.")
            net = models.resnet18(weights=None)
    else:
        net = models.resnet18(weights=None)

    # single-channel input (sonar = grey scale): sum the RGB weights of the first layer
    old = net.conv1
    net.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    with torch.no_grad():
        net.conv1.weight.copy_(old.weight.sum(dim=1, keepdim=True))
    net.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(net.fc.in_features, num_classes))
    return net


def run_epoch(model, loader, device, criterion, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    all_pred, all_true = [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            pred = out.argmax(1)
            total_loss += loss.item() * len(y)
            correct += (pred == y).sum().item()
            n += len(y)
            all_pred.append(pred.cpu())
            all_true.append(y.cpu())
    return total_loss / n, correct / n, torch.cat(all_true).numpy(), torch.cat(all_pred).numpy()


def train_and_eval(splits, classes, class_to_idx, args, device, model_path: Path):
    """Train on splits['train'], select the model by splits['val'], evaluate on splits['test']."""
    train_tf, eval_tf = build_transforms(args.img_size)
    dl = lambda s, tf, sh: DataLoader(SonarDataset(splits[s], class_to_idx, tf),
                                      batch_size=args.batch, shuffle=sh, num_workers=0)
    train_dl, val_dl, test_dl = dl("train", train_tf, True), dl("val", eval_tf, False), dl("test", eval_tf, False)

    # class weights inversely proportional to class frequency (Manta has more crops)
    y_train = np.array([class_to_idx[c] for _, c in splits["train"]])
    freq = np.bincount(y_train, minlength=len(classes)).astype(float)
    w = torch.tensor(freq.sum() / (len(classes) * np.maximum(freq, 1)), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)

    model = build_model(len(classes), pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    best_acc = -1.0
    for ep in range(1, args.epochs + 1):
        tr_loss, tr_acc, _, _ = run_epoch(model, train_dl, device, criterion, optimizer)
        va_loss, va_acc, _, _ = run_epoch(model, val_dl, device, criterion)
        scheduler.step()
        mark = ""
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({"state_dict": model.state_dict(), "classes": classes,
                        "img_size": args.img_size}, model_path)
            mark = "  *"
        print(f"ep {ep:3d} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
              f"val loss {va_loss:.3f} acc {va_acc:.3f}{mark}")

    # ---- evaluate the best model on the test set
    model.load_state_dict(torch.load(model_path, map_location=device)["state_dict"])
    _, te_acc, y_true, y_pred = run_epoch(model, test_dl, device, criterion)
    return best_acc, te_acc, y_true, y_pred


# ----------------------------------------------------------------------------- reports
def split_class(name: str):
    """'rockan_045' -> ('rockan', '045');  'manta' -> ('manta', '-')."""
    if "_" in name:
        obj, ang = name.rsplit("_", 1)
        return obj, ang
    return name, "-"


def save_confusion_matrix(y_true, y_pred, classes, out: Path):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    pd.DataFrame(cm, index=[f"true_{c}" for c in classes],
                 columns=[f"pred_{c}" for c in classes]).to_csv(out / "confusion_matrix.csv")

    with np.errstate(invalid="ignore", divide="ignore"):
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(np.nan_to_num(cm_norm), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Classification confusion matrix (verification set)")
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i].sum() == 0:
                continue
            v = cm_norm[i, j]
            ax.text(j, i, f"{v:.0%}\n({cm[i, j]})", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="row fraction")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    return cm


def save_object_angle_table(y_true, y_pred, classes, out: Path):
    """Object x approach-angle table; each cell is the accuracy on the test crops.

    - 'class (type+angle)': object type AND approach angle recognised correctly
    - 'object type'       : object type (manta/rockan) recognised correctly, any angle
    """
    rows = []
    for idx, c in enumerate(classes):
        mask = y_true == idx
        n = int(mask.sum())
        obj, ang = split_class(c)
        if n == 0:
            rows.append(dict(object=obj, angle=ang, n=0, cls=np.nan, type=np.nan))
            continue
        pred_obj = np.array([split_class(classes[p])[0] for p in y_pred[mask]])
        rows.append(dict(
            object=obj, angle=ang, n=n,
            cls=float((y_pred[mask] == idx).mean()),
            type=float((pred_obj == obj).mean()),
        ))
    df = pd.DataFrame(rows)

    angles = sorted(df["angle"].unique(), key=lambda a: (a == "-", a))
    t_cls = df.pivot(index="object", columns="angle", values="cls").reindex(columns=angles)
    t_obj = df.pivot(index="object", columns="angle", values="type").reindex(columns=angles)
    t_n = df.pivot(index="object", columns="angle", values="n").reindex(columns=angles)

    with open(out / "accuracy_object_angle.csv", "w", encoding="utf-8") as f:
        f.write("# Classification accuracy (type + approach angle)\n")
        t_cls.to_csv(f, float_format="%.3f")
        f.write("\n# Accuracy of the object type alone\n")
        t_obj.to_csv(f, float_format="%.3f")
        f.write("\n# Number of test crops\n")
        t_n.to_csv(f)

    fig, axes = plt.subplots(2, 1, figsize=(11, 5.5))
    for ax, t, title in [
        (axes[0], t_cls, "Accuracy: type + approach angle"),
        (axes[1], t_obj, "Accuracy: object type only"),
    ]:
        data = t.to_numpy(dtype=float)
        ax.imshow(np.ma.masked_invalid(data), cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(t.columns)), [f"{a}°" if a != "-" else "none" for a in t.columns])
        ax.set_yticks(range(len(t.index)), t.index)
        ax.set_xlabel("Approach angle")
        ax.set_title(title)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                if not np.isnan(data[i, j]):
                    n = int(t_n.iloc[i, j])
                    ax.text(j, i, f"{data[i, j]:.0%}\n(n={n})", ha="center", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "accuracy_object_angle.png", dpi=150)
    plt.close(fig)
    return t_cls, t_obj, t_n


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/dataset_crops_60_20_20"),
                    help="crop set written by make_crop_dataset.py (train/val/test/<class>/)")
    ap.add_argument("--out", type=Path, default=Path("results_oc_cv"))
    ap.add_argument("--split", choices=["cv", "random", "folders"], default="cv")
    ap.add_argument("--folds", type=int, default=5, help="number of folds for --split cv")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    items = list_images(args.data)
    if not items:
        raise SystemExit(f"no images in {args.data}/{{train,val,test}}/<class>/")
    classes = sorted({c for _, c, _ in items})
    class_to_idx = {c: i for i, c in enumerate(classes)}
    if args.split == "cv":
        folds = make_cv_splits(items, args.folds, args.seed)
    else:
        folds = [make_splits(items, args.split, args.seed)]

    print(f"Device: {device} | split: {args.split} | classes: {classes}")
    counts = pd.DataFrame({s: pd.Series([c for _, c in v]).value_counts() for s, v in folds[0].items()})
    print(counts.reindex(classes).fillna(0).astype(int).to_string(), "\n")

    obj_of = np.array([split_class(c)[0] for c in classes])
    y_true_all, y_pred_all, test_files, fold_rows = [], [], [], []
    for k, splits in enumerate(folds):
        if len(folds) > 1:
            print(f"\n========== FOLD {k + 1}/{len(folds)} ==========")
            torch.manual_seed(args.seed + k)
            model_path = args.out / f"fold{k + 1}" / "best.pth"
        else:
            model_path = args.out / "best.pth"
        best_acc, te_acc, y_true, y_pred = train_and_eval(splits, classes, class_to_idx, args, device, model_path)
        print(f"Best val acc: {best_acc:.3f} | TEST acc (type + angle): {te_acc:.3f}")
        y_true_all.append(y_true)
        y_pred_all.append(y_pred)
        test_files += [p.relative_to(args.data).as_posix() for p, _ in splits["test"]]
        fold_rows.append(dict(fold=k + 1, val_acc=best_acc, test_acc=te_acc,
                              test_acc_typ=float((obj_of[y_true] == obj_of[y_pred]).mean())))

    y_true = np.concatenate(y_true_all)
    y_pred = np.concatenate(y_pred_all)
    if len(folds) > 1:
        fdf = pd.DataFrame(fold_rows)
        summary = fdf.drop(columns="fold").agg(["mean", "std"]).reset_index().rename(columns={"index": "fold"})
        pd.concat([fdf, summary]).to_csv(args.out / "cv_folds.csv", index=False, float_format="%.4f")
        print("\n========== CROSS-VALIDATION ==========")
        print(fdf.to_string(index=False, float_format="%.3f"))
        print(f"TEST acc (type + angle): {fdf.test_acc.mean():.3f} +/- {fdf.test_acc.std():.3f} | "
              f"type only: {fdf.test_acc_typ.mean():.3f} +/- {fdf.test_acc_typ.std():.3f}")
        print(f"(tables below = predictions from all {len(folds)} folds, every crop tested once)")

    save_confusion_matrix(y_true, y_pred, classes, args.out)
    t_cls, t_obj, t_n = save_object_angle_table(y_true, y_pred, classes, args.out)

    report = classification_report(y_true, y_pred, labels=range(len(classes)),
                                   target_names=classes, digits=3, zero_division=0)
    (args.out / "classification_report.txt").write_text(report, encoding="utf-8")
    pd.DataFrame({
        "crop": test_files,
        "true_class": [classes[i] for i in y_true],
        "pred_class": [classes[i] for i in y_pred],
    }).to_csv(args.out / "predictions.csv", index=False)

    pd.set_option("display.float_format", "{:.2f}".format)
    print("\nAccuracy (type + approach angle) - object x angle:")
    print(t_cls.to_string())
    print("\nAccuracy of the object type alone:")
    print(t_obj.to_string())
    print("\n" + report)
    print(f"Results saved in: {args.out}")


if __name__ == "__main__":
    main()
