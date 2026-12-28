"""Per-(config, model) distribution of failed vs passed test frames.

Position of a test frame inside the annotated object window (no video lookup):

    position = (frame - min_object_frame) / (max_object_frame - min_object_frame)

where min/max are that video's object-frame range across all splits, i.e. its
[start, end] sampling window. 0 = start of the window, 1 = end of the window.

For every config/model this writes:
  * ``<out-dir>/<config>/<model>.png``            -- passed/failed counts, 2 panels
  * ``<out-dir>/predictions/<config>/<model>.csv`` -- per-frame predictions
                                                     (all test rows incl. background)

The ``background`` class is excluded from the plots because those frames are
sampled from *outside* the object window, so their position is not meaningful
here. Their predictions are still exported so they can be inspected separately.

Configs are discovered automatically from ``--results-dir``: every subdirectory
that contains ``<model>/best.pth`` is treated as a config, with manifest
``<manifest-dir>/<config>.csv``.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from train_final_v2 import build_model

MODELS = ["nano", "micro", "base", "large"]


class TestFrameDataset(Dataset):
    """Test-split images; also returns the row index so predictions can be aligned."""

    def __init__(self, df: pd.DataFrame, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("L")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(row["label"]), idx


def discover_configs(results_dir: Path, models: list[str]) -> list[str]:
    """Subdirectories of results_dir that contain at least one model checkpoint."""
    if not results_dir.is_dir():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")
    configs = []
    for d in sorted(results_dir.iterdir()):
        if d.is_dir() and any((d / m / "best.pth").exists() for m in models):
            configs.append(d.name)
    return configs


def predict(model, loader, device):
    """Returns (argmax predictions, max softmax confidence) aligned with the dataset."""
    preds = np.full(len(loader.dataset), -1, dtype=np.int64)
    confs = np.zeros(len(loader.dataset), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for images, labels, idx in loader:
            outputs = model(images.to(device))
            probs = torch.softmax(outputs, dim=1)
            conf, pred = probs.max(dim=1)
            preds[idx.numpy()] = pred.cpu().numpy()
            confs[idx.numpy()] = conf.cpu().numpy()
    return preds, confs


def plot_distribution(df, config, model_name, acc, bins, out_path, density=False):
    passed = df.loc[df["is_correct"], "position"].to_numpy()
    failed = df.loc[~df["is_correct"], "position"].to_numpy()

    fig, (ax_pass, ax_fail) = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True)
    common = dict(
        bins=bins,
        range=(0.0, 1.0),
        density=density,
        edgecolor="black",
        linewidth=0.4,
    )
    ax_pass.hist(passed, color="seagreen", alpha=0.65, **common)
    ax_fail.hist(failed, color="crimson", alpha=0.65, **common)

    if len(passed):
        ax_pass.axvline(passed.mean(), color="black", ls="--", lw=1.2)
    if len(failed):
        ax_fail.axvline(failed.mean(), color="black", ls="--", lw=1.2)

    ylabel = "Density" if density else "Count (frames)"
    ax_pass.set_title(f"Passed  (n={len(passed)})", fontsize=12, fontweight="bold")
    ax_fail.set_title(f"Failed  (n={len(failed)})", fontsize=12, fontweight="bold")
    for ax in (ax_pass, ax_fail):
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("Position within the annotated window  (0 = start, 1 = end)")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.5)

    fig.suptitle(
        f"{config}  |  {model_name}  |  test accuracy {acc:.1%}",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def run_config(
    config,
    manifest_path,
    results_dir,
    out_dir,
    models,
    bins,
    batch_size,
    device,
    summary,
    keep_background,
    density,
):
    df_all = pd.read_csv(manifest_path)
    df_test = df_all[df_all["split"] == "test"].reset_index(drop=True).copy()
    if df_test.empty:
        print(f"[{config}] no test rows, skipping.")
        return

    # Window-relative position, from the object rows only (background lies
    # outside the window).
    obj_rows = df_all[df_all["class_name"] != "background"]
    span = (
        obj_rows.groupby("video_source")["frame_idx"]
        .agg(["min", "max"])
        .to_dict("index")
    )

    def window_position(row):
        lo = span[row["video_source"]]["min"]
        hi = span[row["video_source"]]["max"]
        return min(max((row["frame_idx"] - lo) / max(hi - lo, 1), 0.0), 1.0)

    df_test["position"] = [window_position(r) for _, r in df_test.iterrows()]

    label_map = df_all[["label", "class_name"]].drop_duplicates().sort_values("label")
    class_names = label_map["class_name"].tolist()
    num_classes = len(class_names)
    id_to_class = dict(enumerate(class_names))

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    loader = DataLoader(
        TestFrameDataset(df_test, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    pred_dir = out_dir / "predictions" / config

    for model_name in models:
        ckpt = results_dir / config / model_name / "best.pth"
        if not ckpt.exists():
            print(f"[{config}/{model_name}] checkpoint missing: {ckpt}")
            continue

        model = build_model(model_name, num_classes).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))

        preds, confs = predict(model, loader, device)
        df_test["pred_label"] = preds
        df_test["pred_class"] = [id_to_class[int(p)] for p in preds]
        df_test["confidence"] = confs
        df_test["is_correct"] = preds == df_test["label"].to_numpy()

        # Export all test predictions (background included) for reuse.
        pred_dir.mkdir(parents=True, exist_ok=True)
        cols = [
            "image_path", "video_source", "frame_idx", "object", "angle",
            "height_m", "frequency_mhz", "class_name", "label", "split",
            "pred_label", "pred_class", "confidence", "is_correct", "position",
        ]
        df_test[cols].to_csv(pred_dir / f"{model_name}.csv", index=False)

        # Plots: object frames only (background has no meaningful window position).
        df_plot = (
            df_test if keep_background
            else df_test[df_test["class_name"] != "background"]
        )
        acc = df_plot["is_correct"].mean()
        out_path = out_dir / config / f"{model_name}.png"
        plot_distribution(df_plot, config, model_name, acc, bins, out_path, density)

        n_failed = int((~df_plot["is_correct"]).sum())
        summary.append({
            "config": config,
            "model": model_name,
            "params": sum(p.numel() for p in model.parameters()),
            "test_acc_object": acc,
            "test_acc_all": df_test["is_correct"].mean(),
            "n_passed": int(df_plot["is_correct"].sum()),
            "n_failed": n_failed,
            "mean_pos_passed": df_plot.loc[df_plot["is_correct"], "position"].mean(),
            "mean_pos_failed": df_plot.loc[~df_plot["is_correct"], "position"].mean(),
        })
        print(
            f"[{config}/{model_name}] object-acc={acc:.2%} "
            f"(all={df_test['is_correct'].mean():.2%}) "
            f"passed={len(df_plot) - n_failed} failed={n_failed} -> {out_path}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Failed vs passed test-frame distributions per config and model."
    )
    parser.add_argument("--results-dir", type=str, default="results_pareto_imp")
    parser.add_argument("--manifest-dir", type=str, default=".")
    parser.add_argument("--out-dir", type=str, default="frame_position_plots_imp")
    parser.add_argument("--configs", type=str, default="",
                        help="Comma-separated config names (default: auto-discover)")
    parser.add_argument("--models", type=str, default=",".join(MODELS))
    parser.add_argument("--bins", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--density", action="store_true")
    parser.add_argument("--keep-background", action="store_true")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    manifest_dir = Path(args.manifest_dir)
    out_dir = Path(args.out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    configs = (
        [c.strip() for c in args.configs.split(",") if c.strip()]
        if args.configs
        else discover_configs(results_dir, models)
    )
    print(f"Configs: {configs}")

    summary = []
    for config in configs:
        manifest = manifest_dir / f"{config}.csv"
        if not manifest.exists():
            print(f"[{config}] manifest not found: {manifest}, skipping.")
            continue
        print(f"\n=== {config} ===")
        run_config(
            config, manifest, results_dir, out_dir, models, args.bins,
            args.batch_size, device, summary, args.keep_background, args.density,
        )

    if summary:
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_path = out_dir / "summary.csv"
        pd.DataFrame(summary).to_csv(summary_path, index=False)
        print(f"\nSaved summary to: {summary_path}")


if __name__ == "__main__":
    main()
