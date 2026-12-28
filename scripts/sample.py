import argparse
from pathlib import Path
import shutil
import tempfile
import cv2
import numpy as np
import pandas as pd

DEFAULT_CSV = "dataset_trimmed.csv"
TARGET_SIZE = (224, 224)


def get_video_properties(video_path: Path):
    """Retrieves FPS, total frame count, and FOURCC codec from a video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0.0, 0, 0

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    cap.release()

    if fps <= 0 or np.isnan(fps):
        fps = 10.0
    if fourcc == 0:
        fourcc = cv2.VideoWriter_fourcc(*"XVID")

    return fps, total_frames, fourcc


def determine_min_uniform_frames(df: pd.DataFrame) -> int:
    """Finds the smallest available frame count across all intervals:

    min((end - start) * fps).
    """
    min_frames = float("inf")
    limiting_video = ""

    for _, row in df.iterrows():
        vpath = Path(str(row["filepath"]))
        start_sec = float(row["start"])
        end_sec = float(row["end"])
        duration = end_sec - start_sec

        if duration <= 0:
            print(f"Warning: Non-positive duration ({duration}s) in {vpath.name}")
            continue

        fps, _, _ = get_video_properties(vpath)
        available_frames = int(np.floor(duration * fps))

        if available_frames < min_frames:
            min_frames = available_frames
            limiting_video = vpath.name

    if min_frames == float("inf") or min_frames <= 0:
        raise ValueError("Could not determine a valid frame count from the intervals.")

    print(f"Limiting video: '{limiting_video}' ({min_frames} frames).")
    print(f"Every video will be cut to exactly {min_frames} frames.\n")
    return min_frames


def trim_video_in_place(video_path: Path, start_sec: float, end_sec: float, num_samples: int):
    """Samples num_samples frames within [start_sec, end_sec] and overwrites original video."""
    fps, total_frames, fourcc = get_video_properties(video_path)

    start_frame = max(0, int(round(start_sec * fps)))
    end_frame = min(total_frames - 1, int(round(end_sec * fps)))

    if start_frame >= end_frame:
        print(f"Skipping {video_path.name}: Invalid frame interval [{start_frame}, {end_frame}].")
        return False

    # Sample exactly num_samples evenly spaced frames
    target_indices = np.linspace(start_frame, end_frame, num_samples, dtype=int)

    cap = cv2.VideoCapture(str(video_path))
    temp_dir = tempfile.gettempdir()
    temp_file = Path(temp_dir) / f"temp_{video_path.name}"

    out = cv2.VideoWriter(str(temp_file), fourcc, fps, TARGET_SIZE)

    try:
        for frame_idx in target_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            resized = cv2.resize(frame, TARGET_SIZE, interpolation=cv2.INTER_AREA)
            out.write(resized)
    finally:
        cap.release()
        out.release()

    # Safely overwrite original video in place
    shutil.move(str(temp_file), str(video_path))
    return True


def process_dataset_in_place(csv_path: str):
    csv_file = Path(csv_path).resolve()
    if not csv_file.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_file}")

    df = pd.read_csv(csv_file)

    required_cols = {"filepath", "start", "end"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")

    # Step 1: Calculate the uniform target frame count
    uniform_frame_count = determine_min_uniform_frames(df)

    # Step 2: Trim and overwrite each video in place
    total = len(df)
    for idx, row in df.iterrows():
        vpath = Path(str(row["filepath"])).resolve()
        start_sec = float(row["start"])
        end_sec = float(row["end"])

        if not vpath.exists():
            print(f"[{idx+1}/{total}] File missing, skipping: {vpath}")
            continue

        print(f"[{idx+1}/{total}] Trimming in place: {vpath.name} ({start_sec}s to {end_sec}s)...")
        success = trim_video_in_place(vpath, start_sec, end_sec, uniform_frame_count)

        if success:
            print(f"  -> Replaced with {uniform_frame_count} frames at {TARGET_SIZE[0]}x{TARGET_SIZE[1]}")

    print("\nAll videos have been processed and overwritten in place.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Trim and resample videos in place to the maximum possible uniform length."
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=DEFAULT_CSV,
        help="Path to CSV containing 'filepath', 'start', and 'end' columns",
    )
    args = parser.parse_args()

    process_dataset_in_place(args.csv)