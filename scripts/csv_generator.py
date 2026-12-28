import re
from pathlib import Path
import cv2
import pandas as pd

# Root directory containing the video files
DATA_DIR = Path(r"C:\8semestr\zespolowy_projekt_badawczy\classifier\02b_low_freq")

# Regex to parse the filename:
# {name_to_discard}_{frequency as X.XMhz}_20st_{height as X.Xm}_{some_number}.avi
FILENAME_PATTERN = re.compile(
    r"^.*_(?P<frequency>[\d\.]+)Mhz_20st_(?P<height>[\d\.]+)m_\d+\.avi$",
    re.IGNORECASE,
)


def get_video_properties(video_path: Path):
    """Returns a tuple of (num_frames, width, height) for a given video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0, 0, 0

    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    return num_frames, width, height


def create_dataset_csv(data_dir: Path, output_csv: str = "dataset.csv") -> pd.DataFrame:
    records = []

    # Recursively find all .avi files
    video_paths = sorted(list(data_dir.rglob("*.avi")))

    if not video_paths:
        print(f"No .avi files found under {data_dir.resolve()}")
        return pd.DataFrame()

    for path in video_paths:
        try:
            rel_parts = path.relative_to(data_dir).parts
            if len(rel_parts) < 3:
                print(f"Skipping malformed directory structure: {path}")
                continue

            obj_name = rel_parts[0]
            angle_str = rel_parts[1]
            angle = int(angle_str)

            # Match metadata from the filename
            match = FILENAME_PATTERN.match(path.name)
            if not match:
                print(f"Filename does not match pattern, skipping: {path.name}")
                continue

            metadata = match.groupdict()
            freq_mhz = float(metadata["frequency"])
            height_m = float(metadata["height"])

            # Retrieve frame count, width, and height in pixels
            num_frames, width, height_px = get_video_properties(path)

            # Composite class label (e.g., obj1_045)
            class_name = f"{obj_name}_{angle:03d}"

            records.append(
                {
                    "filepath": str(path.as_posix()),
                    "filename": path.name,
                    "object": obj_name,
                    "angle": angle,
                    "frequency_mhz": freq_mhz,
                    "height_m": height_m,
                    "num_frames": num_frames,
                    "width": width,
                    "height_px": height_px,
                    "class_name": class_name,
                }
            )

        except Exception as e:
            print(f"Error processing {path}: {e}")

    df = pd.DataFrame(records)

    if df.empty:
        print("No valid records extracted.")
        return df

    # Map each unique (object, angle) combination to an integer label (0 to N-1)
    unique_classes = sorted(df["class_name"].unique())
    class_to_id = {cls_name: idx for idx, cls_name in enumerate(unique_classes)}
    df["label"] = df["class_name"].map(class_to_id)

    # Save to CSV
    df.to_csv(output_csv, index=False)
    print(f"Successfully saved {len(df)} entries to '{output_csv}'.")
    print(f"Detected classes count: {len(unique_classes)}")
    print("Class mapping:")
    for cls_name, cls_id in class_to_id.items():
        print(f"  {cls_name} -> {cls_id}")

    return df


if __name__ == "__main__":
    create_dataset_csv(DATA_DIR)