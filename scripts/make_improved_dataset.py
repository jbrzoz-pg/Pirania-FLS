import argparse
import random
import shutil
from pathlib import Path

import cv2
import pandas as pd

# Images requested per class, split into train / val / test.
IMAGES_PER_CLASS = 250
SPLIT_SIZES = {"train": 150, "val": 50, "test": 50}

BACKGROUND_CLASS_NAME = "background"


def load_trimmed_metadata(csv_path: str, altitude: float) -> pd.DataFrame:
    """Read the trimmed CSV, filter by altitude and drop unannotated videos.

    A row with start == 0 and end == 0 means the object was never in frame, so
    there are no object frames to extract from that video. Such videos are
    dropped (which removes the class entirely if it has no other valid video).
    """
    csv_file = Path(csv_path).resolve()
    if not csv_file.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_file}")

    df_raw = pd.read_csv(csv_file)

    for col in ("start", "end"):
        if col not in df_raw.columns:
            raise ValueError(
                f"Input CSV must contain '{col}' column (a trimmed dataset)."
            )

    df_alt = df_raw[df_raw["height_m"] == altitude].copy()
    if df_alt.empty:
        raise ValueError(f"No records found with height_m == {altitude}")

    n_before = len(df_alt)
    invalid = (df_alt["start"] == 0) & (df_alt["end"] == 0)
    for _, row in df_alt[invalid].iterrows():
        print(f"  dropping (start=end=0): {row['filename']} [{row['class_name']}]")
    df_alt = df_alt[~invalid].reset_index(drop=True)

    if df_alt.empty:
        raise ValueError("No valid (annotated) videos left after filtering.")

    # Removing a class leaves a hole in the label ids (e.g. 0,1,2,4,...).
    # Models treat the label as a contiguous class index (0..N-1), so renumber
    # the remaining classes densely, sorted by class name.
    unique_classes = sorted(df_alt["class_name"].unique())
    class_to_id = {name: idx for idx, name in enumerate(unique_classes)}
    df_alt["label"] = df_alt["class_name"].map(class_to_id)

    print(
        f"Found {n_before} videos with height_m == {altitude}; "
        f"kept {len(df_alt)} after removing start=end=0 videos."
    )
    print(f"Classes ({len(unique_classes)}): {', '.join(unique_classes)}")
    return df_alt


def get_fps(video_path: str) -> float:
    """Read the FPS of a video, falling back to 10.0 if unavailable."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 10.0
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not fps or fps <= 0:
        return 10.0
    return float(fps)


def build_frame_pools(df: pd.DataFrame):
    """Build the pool of candidate frames for every class.

    Object pools contain the frame indices inside each video's [start, end)
    window (start/end are in *seconds*, converted to frames via the video FPS).
    The background pool contains every frame index that falls outside *all*
    windows.
    """
    object_pools: dict[str, list[dict]] = {}
    background_pool: list[dict] = []
    fps_cache: dict[str, float] = {}

    for _, row in df.iterrows():
        path = str(row["filepath"])
        num_frames = int(row["num_frames"])
        class_name = str(row["class_name"])
        label = int(row["label"])

        fps = fps_cache.setdefault(path, get_fps(path))
        start = max(0, int(round(float(row["start"]) * fps)))
        end = min(num_frames, int(round(float(row["end"]) * fps)))

        base = {
            "src_path": path,
            "object": str(row["object"]).strip().lower(),
            "angle": int(row["angle"]),
            "height_m": float(row["height_m"]),
            "frequency_mhz": float(row["frequency_mhz"]),
        }

        for frame_idx in range(num_frames):
            entry = dict(
                base,
                frame_idx=frame_idx,
                class_name=class_name,
                label=label,
            )
            if start <= frame_idx < end:
                object_pools.setdefault(class_name, []).append(entry)
            elif frame_idx < start * 0.75 or frame_idx > end * 1.25:
                background_pool.append(
                    dict(
                        entry,
                        class_name=BACKGROUND_CLASS_NAME,
                        label=-1,  # assigned later
                    )
                )

    return object_pools, background_pool


def sample_pool(pool: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Return n entries from pool.

    If the pool is large enough we sample distinct frames. Otherwise, 
    we return the entire pool as is.
    """
    if not pool:
        return []
    if len(pool) >= n:
        return rng.sample(pool, n)
    
    return pool[:]


def linear_indices(length: int, n: int) -> list[int]:
    """n evenly spaced indices across [0, length); repeats when n > length."""
    if length <= 0:
        return []
    if length == 1:
        return [0] * n
    return [round(i * (length - 1) / (n - 1)) for i in range(n)]


def sample_pool_linear(pool: list[dict], n: int) -> list[dict]:
    """Return n entries spread linearly across pool (start -> end of the window)."""
    return [pool[i] for i in linear_indices(len(pool), n)]


def prepare_output_dir(output_dir: Path) -> Path:
    """Resolve the output dir and wipe any previous contents so runs don't mix.

    Refuses to delete the current working directory or one of its parents.
    """
    output_dir = Path(output_dir).resolve()
    cwd = Path.cwd().resolve()

    if output_dir == cwd or cwd.is_relative_to(output_dir):
        raise ValueError(
            f"Refusing to clean unsafe output directory: {output_dir}"
        )

    if output_dir.exists():
        print(f"Cleaning existing output directory: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def create_dataset_and_splits(
    csv_path: str,
    altitude: float,
    output_dir: str,
    output_csv: str,
    random_seed: int = 42,
):
    rng = random.Random(random_seed)

    output_dir = prepare_output_dir(Path(output_dir))
    output_csv = Path(output_csv).resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    df = load_trimmed_metadata(csv_path, altitude)

    object_pools, background_pool = build_frame_pools(df)

    # Give the background class the next free label.
    background_label = max(int(l) for l in df["label"].unique()) + 1

    print(
        f"\nObject classes: {len(object_pools)} | "
        f"background candidates: {len(background_pool)}"
    )

    # --- Sample exactly IMAGES_PER_CLASS images for each class ---
    records: list[dict] = []

    def add_class(class_name: str, pool: list[dict], label: int, linear: bool):
        unique_available = len(pool)
        if linear:
            sampled = sample_pool_linear(pool, IMAGES_PER_CLASS)
        else:
            sampled = sample_pool(pool, IMAGES_PER_CLASS * 10, rng)
        if unique_available < IMAGES_PER_CLASS:
            print(
                f"  {class_name}: only {unique_available} unique frames available "
                f"-> {IMAGES_PER_CLASS} images WITH duplication."
            )
        # Shuffle so train / val / test each get a random mix of frames.
        rng.shuffle(sampled)
        
        # Dynamically calculate split sizes based on the sampled size
        total_base = sum(SPLIT_SIZES.values()) # e.g., 250
        offset = 0
        
        for i, (split_name, base_size) in enumerate(SPLIT_SIZES.items()):
            # If it's the last split, grab whatever is left to avoid rounding errors
            if i == len(SPLIT_SIZES) - 1:
                actual_size = len(sampled) - offset
            else:
                actual_size = int(len(sampled) * (base_size / total_base))
                
            for rec in sampled[offset : offset + actual_size]:
                records.append(dict(rec, split=split_name, class_label=label))
            offset += actual_size

    for class_name, pool in sorted(object_pools.items()):
        label = int(pool[0]["label"])
        add_class(class_name, pool, label, linear=True)

    add_class(BACKGROUND_CLASS_NAME, background_pool, background_label, linear=False)

    # --- Assign unique output paths ---
    for i, rec in enumerate(records):
        rec["label"] = rec.pop("class_label")
        target_dir = output_dir / rec["split"] / rec["object"] / str(rec["angle"])
        target_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(rec["src_path"]).stem
        rec["out_path"] = target_dir / f"{stem}_f{rec['frame_idx']:05d}_s{i:05d}.png"

    # --- Extract only the selected frames (one pass per video) ---
    by_video: dict[str, dict[int, list[dict]]] = {}
    for rec in records:
        by_video.setdefault(rec["src_path"], {}).setdefault(
            rec["frame_idx"], []
        ).append(rec)

    print(f"\nExtracting {len(records)} selected frames from {len(by_video)} videos...")
    for vpath, frame_map in by_video.items():
        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            print(f"  ERROR: could not open {vpath}, skipping its frames.")
            continue
        idx = 0
        saved = 0
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if idx in frame_map:
                for rec in frame_map[idx]:
                    cv2.imwrite(str(rec["out_path"]), frame)
                    saved += 1
            idx += 1
        cap.release()
        print(f"  {Path(vpath).name}: saved {saved} frames")

    # --- Write manifest CSV ---
    manifest = pd.DataFrame(
        [
            {
                "video_source": Path(r["src_path"]).stem,
                "frame_idx": r["frame_idx"],
                "object": r["object"],
                "angle": r["angle"],
                "height_m": r["height_m"],
                "frequency_mhz": r["frequency_mhz"],
                "class_name": r["class_name"],
                "label": r["label"],
                "split": r["split"],
                "image_path": r["out_path"].as_posix(),
            }
            for r in records
        ]
    )
    manifest = manifest.sample(frac=1, random_state=random_seed).reset_index(drop=True)
    manifest.to_csv(output_csv, index=False)

    print("\nFinished!")
    print(f"Altitude:      {altitude:g} m")
    print(f"Classes:       {manifest['label'].nunique()}")
    print(f"Total images:  {len(manifest)}")
    for split_name in SPLIT_SIZES:
        count = (manifest["split"] == split_name).sum()
        print(f"  {split_name:>5}: {count}")
    print(f"Dataset root:  {output_dir}")
    print(f"CSV manifest:  {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Extract object frames from a trimmed CSV (using start/end), add a "
            "random background class, and build balanced 250-image classes."
        )
    )
    parser.add_argument(
        "--csv",
        type=str,
        required=True,
        help="Path to the input trimmed CSV (video metadata + start/end)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Directory to save the extracted image dataset (wiped before writing)",
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        required=True,
        help="Path to write the output manifest CSV",
    )
    parser.add_argument(
        "--alt",
        type=float,
        default=1.5,
        help="Altitude (height_m) to keep",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for repeatable sampling",
    )
    args = parser.parse_args()

    create_dataset_and_splits(
        csv_path=args.csv,
        altitude=args.alt,
        output_dir=args.out_dir,
        output_csv=args.out_csv,
        random_seed=args.seed,
    )
