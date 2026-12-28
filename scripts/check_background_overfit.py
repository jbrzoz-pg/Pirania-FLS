"""Overtraining check on background test frames.

For every config/model this inspects the test frames whose TRUE class is
``background`` but that were predicted as some object+angle. Because background
frames still carry the ``object``/``angle`` of the video they came from, we can
ask whether the model predicted *that same class*.

    source_class = f"{object}_{angle:03d}"   (the video's annotated class)

A high rate of ``pred_class == source_class`` on background frames suggests the
model is recognising the video/object context even when the object is not in
the annotated window -- a possible sign of overtraining (memorisation). It does
not prove it: the object could still be partially visible, or the background
could carry class-specific sonar artefacts.

Each mistaken background frame is categorised as:
  * ``same_class``              -- predicted exactly the source video's class
  * ``same_object_other_angle`` -- same object, different angle
  * ``other_object``            -- different object entirely

Outputs (under --out-dir):
  * ``summary.csv``
  * ``detail/<config>/<model>.csv`` -- every mistaken background frame
  * ``background_overfit.png``      -- mistakes per model, split by category

Predictions are reused from ``--pred-dir`` when present (written by
``analyze_frame_positions.py``); otherwise inference is run here.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image

from train_final_v2 import build_model
from analyze_frame_positions import (
    MODELS,
    TestFrameDataset,
    discover_configs,
    predict,
)


def run_inference(config, manifest, results_dir, model_name, device):
    """Fallback: run the model on the test split and return a prediction frame."""
    df_all = pd.read_csv(manifest)
    df_test = df_all[df_all["split"] == "test"].reset_index(drop=True).copy()
    label_map = df_all[["label", "class_name"]].drop_duplicates().sort_values("label")
    class_names = label_map["class_name"].tolist()
    id_to_class = dict(enumerate(class_names))

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    loader = DataLoader(
        TestFrameDataset(df_test, transform), batch_size=64, shuffle=False,
        num_workers=0,
    )
    model = build_model(model_name, len(class_names)).to(device)
    model.load_state_dict(
        torch.load(results_dir / config / model_name / "best.pth",
                   map_location=device, weights_only=True)
    )
    preds, confs = predict(model, loader, device)
    df_test["pred_label"] = preds
    df_test["pred_class"] = [id_to_class[int(p)] for p in preds]
    df_test["confidence"] = confs
    return df_test


def categorise(row, source_class):
    if row["pred_class"] == source_class:
        return "same_class"
    pred_object = str(row["pred_class"]).rsplit("_", 1)[0]
    if pred_object == str(row["object"]):
        return "same_object_other_angle"
    return "other_object"


def analyse(config, manifest, results_dir, pred_dir, out_dir, models, device, summary):
    detail_dir = out_dir / "detail" / config

    for model_name in models:
        pred_csv = pred_dir / config / f"{model_name}.csv"
        if pred_csv.exists():
            df = pd.read_csv(pred_csv)
        else:
            ckpt = results_dir / config / model_name / "best.pth"
            if not ckpt.exists():
                continue
            df = run_inference(config, manifest, results_dir, model_name, device)

        bg = df[df["class_name"] == "background"].copy()
        if bg.empty:
            print(f"[{config}/{model_name}] no background test frames.")
            continue

        bg["source_class"] = [
            f"{o}_{int(a):03d}" for o, a in zip(bg["object"], bg["angle"])
        ]
        bg["is_mistake"] = bg["pred_class"] != "background"
        mistaken = bg[bg["is_mistake"]].copy()
        mistaken["category"] = [
            categorise(r, s)
            for (_, r), s in zip(mistaken.iterrows(), mistaken["source_class"])
        ]

        n_bg = len(bg)
        n_correct = int((~bg["is_mistake"]).sum())
        n_mistaken = len(mistaken)
        n_same = int((mistaken["category"] == "same_class").sum())
        n_same_obj = int((mistaken["category"] == "same_object_other_angle").sum())
        n_other = int((mistaken["category"] == "other_object").sum())

        object_classes = sorted(
            set(df.loc[df["class_name"] != "background", "class_name"])
        )
        chance = 1.0 / max(len(object_classes), 1)

        summary.append({
            "config": config,
            "model": model_name,
            "n_background_test": n_bg,
            "n_background_correct": n_correct,
            "n_background_mistaken": n_mistaken,
            "bg_recall": n_correct / n_bg,
            "n_same_class": n_same,
            "n_same_object_other_angle": n_same_obj,
            "n_other_object": n_other,
            "same_class_rate_of_mistakes": (n_same / n_mistaken) if n_mistaken else np.nan,
            "chance_same_class": chance,
        })

        detail_dir.mkdir(parents=True, exist_ok=True)
        cols = [
            "image_path", "video_source", "frame_idx", "object", "angle",
            "source_class", "pred_class", "confidence", "category",
        ]
        for c in cols:
            if c not in mistaken.columns:
                mistaken[c] = np.nan
        mistaken[cols].to_csv(detail_dir / f"{model_name}.csv", index=False)

        print(
            f"[{config}/{model_name}] bg mistaken={n_mistaken}/{n_bg} "
            f"same_class={n_same} same_object={n_same_obj} other={n_other} "
            f"(same-class {n_same / n_mistaken:.0%} of mistakes, chance {chance:.0%})"
            if n_mistaken else
            f"[{config}/{model_name}] bg mistaken=0/{n_bg}"
        )


def plot_summary(summary, out_path):
    df = pd.DataFrame(summary)
    configs = df["config"].unique().tolist()
    models = [m for m in MODELS if m in set(df["model"])]

    n = len(configs)
    cols = min(2, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 4.5 * rows),
                             squeeze=False)
    axes = axes.ravel()
    cats = ["same_class", "same_object_other_angle", "other_object"]
    colors = {"same_class": "crimson",
              "same_object_other_angle": "orange",
              "other_object": "steelblue"}
    colmap = {
        "same_class": "n_same_class",
        "same_object_other_angle": "n_same_object_other_angle",
        "other_object": "n_other_object",
    }

    for ax, config in zip(axes, configs):
        sub = df[df["config"] == config].set_index("model").reindex(models)
        x = np.arange(len(models))
        bottom = np.zeros(len(models))
        for cat in cats:
            vals = sub[colmap[cat]].fillna(0).to_numpy()
            ax.bar(x, vals, bottom=bottom, color=colors[cat], label=cat,
                   edgecolor="black", linewidth=0.4)
            bottom += vals
        chance = (
            float(sub["chance_same_class"].dropna().iloc[0])
            if sub["chance_same_class"].notna().any() else np.nan
        )
        ax.set_title(config, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_ylabel("Mistaken background frames")
        if not np.isnan(chance):
            ax.text(0.99, 0.97, f"chance same-class ≈ {chance:.0%}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=9)

    for ax in axes[len(configs):]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(
        "Background test frames predicted as an object (by mistake category)",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Check whether background test frames are predicted as "
                    "their source video's class (possible overtraining)."
    )
    parser.add_argument("--results-dir", type=str, default="results_pareto_imp")
    parser.add_argument("--manifest-dir", type=str, default=".")
    parser.add_argument("--pred-dir", type=str,
                        default="frame_position_plots_imp/predictions")
    parser.add_argument("--out-dir", type=str, default="background_overfit")
    parser.add_argument("--configs", type=str, default="")
    parser.add_argument("--models", type=str, default=",".join(MODELS))
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    manifest_dir = Path(args.manifest_dir)
    pred_dir = Path(args.pred_dir)
    out_dir = Path(args.out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    configs = (
        [c.strip() for c in args.configs.split(",") if c.strip()]
        if args.configs
        else discover_configs(results_dir, models)
    )

    summary = []
    for config in configs:
        manifest = manifest_dir / f"{config}.csv"
        if not manifest.exists():
            print(f"[{config}] manifest not found: {manifest}, skipping.")
            continue
        print(f"\n=== {config} ===")
        analyse(config, manifest, results_dir, pred_dir, out_dir, models, device, summary)

    if summary:
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(summary).to_csv(out_dir / "summary.csv", index=False)
        plot_summary(summary, out_dir / "background_overfit.png")
        print(f"\nSaved summary to: {out_dir / 'summary.csv'}")
        print(f"Saved plot to:    {out_dir / 'background_overfit.png'}")


if __name__ == "__main__":
    main()
