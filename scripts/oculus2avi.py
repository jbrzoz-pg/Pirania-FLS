from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


def convert_oculus_to_avi(oculus_file: Path, output_dir: Path) -> Path:
    """
    Convert one Oculus sonar file to AVI and save it in output_dir.
    """
    oculus_file = oculus_file.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    target_avi_file = output_dir / f"{oculus_file.stem}.avi"

    command = [
        "uv",
        "run",
        "bps_oculus_io",
        str(oculus_file),
        "--output",
        "lossless",
        "--param",
        "color=True",
    ]

    print(f"Converting: {oculus_file.name}")

    result = subprocess.run(
        command,
        cwd=output_dir,
        capture_output=True,
        text=True,
    )

    if result.stdout:
        print(result.stdout)

    if result.returncode != 0:
        if result.stderr:
            print(result.stderr)
        raise RuntimeError(f"bps_oculus_io failed for {oculus_file.name}. Command: {command}")

    # If bps_oculus_io created the file in output_dir (due to cwd=output_dir):
    if target_avi_file.exists():
        return target_avi_file

    # Fallback: if bps_oculus_io created it next to the source file instead
    source_avi_file = oculus_file.with_suffix(".avi")
    if source_avi_file.exists():
        shutil.move(str(source_avi_file), str(target_avi_file))
        return target_avi_file

    raise FileNotFoundError(f"Could not find converted video for {oculus_file.name}")


def main():
    parser = argparse.ArgumentParser(
        description="Batch convert all .oculus sonar files in input_dir to AVI in output_dir."
    )
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Directory containing .oculus files.",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory to store converted .avi files.",
    )
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist or is not a directory: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    oculus_files = sorted(
        f for f in input_dir.iterdir() if f.is_file() and f.suffix.lower() == ".oculus"
    )

    if not oculus_files:
        print(f"No .oculus files found in {input_dir}")
        return

    print(f"Found {len(oculus_files)} file(s) to convert.")

    for oculus_file in oculus_files:
        try:
            avi_path = convert_oculus_to_avi(oculus_file, output_dir)
            print(f"Saved: {avi_path}\n")
        except Exception as exc:
            print(f"Error converting {oculus_file.name}: {exc}\n")


if __name__ == "__main__":
    main()