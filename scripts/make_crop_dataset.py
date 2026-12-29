"""Build the object-crop (OC) classification data set from annotated frames.

Every box in `<root>/labels/` yields one crop: a square of fixed side in METRES
(default 3 m) centred on the box and resized to a fixed size in pixels (default
224 px). The fixed metric scale matters because 1.2 MHz frames have about 50 px/m
and 2.1 MHz frames about 90 px/m; cropping tightly to the box would let the model
learn the apparent size instead of the shape. The part of a crop that falls
outside the frame is black, like the area outside the sonar fan.
Frames with an empty label give no crops.

The train/val/test split is made per RECORDING (sequence), not per frame:
  * without --test, one whole recording of each class goes to val (for the Rockan
    the val recordings rotate over the frequency x height conditions);
  * with --test, the recordings of each class are split into train/val/test as
    close as possible to the requested proportions, with both frequencies in train.
    The proportions are not exact, since one Rockan recording is ~25% of its class.

Note: the 5-fold cross-validation reported in the paper
(`train_oc_resnet18.py --split cv`) pools all crops and re-splits them, so the
folder split made here only matters for `--split folders`.

Input  (written by oculus2frames.py and annotate_boxes.py):
    <root>/images/*.png, <root>/labels/*.txt, <root>/manifest.csv, <root>/labels_auto.txt
Output (ImageFolder layout):
    <out>/train/<class>/*.png
    <out>/val/<class>/*.png
    <out>/test/<class>/*.png     only with --test
    <out>/crops_manifest.csv     origin of every crop and who drew its box

Usage (the data set used in the paper):
    python scripts/make_crop_dataset.py --root data/oc_frames \
        --out data/dataset_crops_60_20_20 --val 0.2 --test 0.2
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from itertools import permutations, product
from pathlib import Path

import cv2
import numpy as np

# The 225 deg Rockan class is called "rockan_215" in manifests made from the
# original recording names (transcription error); the real angle is 225 deg.
CLASS_FIX = {"rockan_215": "rockan_225"}


def load_manifest(root: Path) -> dict[str, dict]:
    with open(root / "manifest.csv", newline="") as f:
        rows = {Path(r["file"]).stem: r for r in csv.DictReader(f)}
    for r in rows.values():
        r["class_name"] = CLASS_FIX.get(r["class_name"], r["class_name"])
    return rows


def load_list(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {l.split("\t")[0] for l in path.read_text().splitlines() if l.strip()}


def box_source(stem: str, obj: str, auto: set[str]) -> str:
    if stem in auto:
        return "model"
    # Rockan boxes are a mix of manual and model boxes in an unknown proportion
    # (proposals made before labels_auto.txt existed); Manta boxes outside
    # labels_auto.txt are manual.
    return "manual" if obj == "manta" else "unknown"


def crop(img: np.ndarray, cx: float, cy: float, side: int) -> np.ndarray:
    h, w = img.shape
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    out = np.zeros((side, side), img.dtype)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + side, w), min(y0 + side, h)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def pick_val(manifest: dict[str, dict], boxed: set[str]) -> set[str]:
    """One recording per class; Rockan rotates over conditions, Manta takes the median-sized one."""
    seqs = defaultdict(lambda: defaultdict(int))   # class -> recording -> frames with a box
    info = {}
    for stem, r in manifest.items():
        if stem in boxed:
            seqs[r["class_name"]][r["sequence"]] += 1
            info[r["sequence"]] = (r["freq_mhz"], r["altitude_m"])

    val = set()
    conditions = sorted({info[s] for c in seqs if c != "manta" for s in seqs[c]})
    for i, cls in enumerate(sorted(seqs)):
        cand = seqs[cls]
        if cls == "manta":
            ordered = sorted(cand, key=lambda s: cand[s])
            val.add(ordered[len(ordered) // 2])
            continue
        want = conditions[i % len(conditions)]
        match = [s for s in cand if info[s] == want]
        val.add(match[0] if match else max(cand, key=lambda s: cand[s]))
    return val


def assign_splits(manifest: dict[str, dict], boxes: dict[str, list], val_frac: float,
                  test_frac: float) -> dict[str, str]:
    """Assign whole recordings to train/val/test, as close as possible to the target shares.

    Rockan: every rotation has 4 recordings, one per condition (frequency x height).
    Each class gives one recording to val and one to test, at different frequencies,
    so both frequencies stay in train. The (val, test) condition pairs are spread over
    the classes so that every condition lands in val and in test equally often -
    otherwise the smallest recordings (2.1 MHz, 2.5 m) would all end up in test and the
    test set would measure a single condition. Among such assignments the one closest
    to the target shares is chosen.

    Other classes (Manta, 6 different recordings): exhaustive search over all 3^n
    assignments, choosing the closest to the target; val and test non-empty, both
    frequencies in train.
    """
    per_class = defaultdict(lambda: defaultdict(int))    # class -> recording -> crops
    freq, cond, obj = {}, {}, {}
    for stem, rows in boxes.items():
        r = manifest[stem]
        per_class[r["class_name"]][r["sequence"]] += len(rows)
        freq[r["sequence"]] = r["freq_mhz"]
        cond[r["sequence"]] = (r["freq_mhz"], r["altitude_m"])
        obj[r["class_name"]] = r["object"]

    target = {"train": 1 - val_frac - test_frac, "val": val_frac, "test": test_frac}

    def error(seqs: dict[str, int], chosen: dict[str, str]) -> float:
        total = sum(seqs.values())
        share = defaultdict(int)
        for s, n in seqs.items():
            share[chosen.get(s, "train")] += n
        return sum((share[k] / total - target[k]) ** 2 for k in target)

    splits = {}
    rockan = sorted(c for c in per_class if obj[c] == "rockan")
    if rockan:
        conds = sorted({cond[s] for c in rockan for s in per_class[c]})
        pairs = [(v, t) for v in conds for t in conds if v[0] != t[0]]
        by_cond = {c: {cond[s]: s for s in per_class[c]} for c in rockan}
        best, best_err = None, None
        for perm in permutations(pairs, len(rockan)):
            err = 0.0
            for c, (v, t) in zip(rockan, perm):
                if v not in by_cond[c] or t not in by_cond[c]:
                    break
                err += error(per_class[c], {by_cond[c][v]: "val", by_cond[c][t]: "test"})
            else:
                if best_err is None or err < best_err:
                    best, best_err = perm, err
        if best is None:
            raise SystemExit("rockan: some condition has no recording")
        for c, (v, t) in zip(rockan, best):
            splits[by_cond[c][v]] = "val"
            splits[by_cond[c][t]] = "test"

    for cls, seqs in per_class.items():
        if cls in rockan:
            continue
        names = sorted(seqs)
        freqs = {freq[s] for s in names}
        best, best_err = None, None
        for combo in product(("train", "val", "test"), repeat=len(names)):
            if "val" not in combo or "test" not in combo:
                continue
            if {freq[s] for s, c in zip(names, combo) if c == "train"} != freqs:
                continue
            err = error(seqs, dict(zip(names, combo)))
            if best_err is None or err < best_err:
                best, best_err = combo, err
        if best is None:
            raise SystemExit(f"{cls}: too few recordings for a train/val/test split")
        splits.update(zip(names, best))
    return splits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="annotated frames (images/, labels/, manifest.csv)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size-m", type=float, default=3.0, help="crop side in metres")
    ap.add_argument("--px", type=int, default=224, help="crop side after resizing [px]")
    ap.add_argument("--val", type=float, default=0.2, help="target val share (with --test)")
    ap.add_argument("--test", type=float, default=0.0,
                    help="target test share; 0 = train/val only, one recording per class in val")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out = Path(args.out).resolve()
    if out == root or root in out.parents:
        raise SystemExit("the output directory must not lie inside --root")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty - remove it or choose another --out")

    manifest = load_manifest(root)
    auto = load_list(root / "labels_auto.txt")
    boxes = {}
    for lab in sorted((root / "labels").glob("*.txt")):
        rows = [l.split() for l in lab.read_text().splitlines() if l.strip()]
        if rows:
            boxes[lab.stem] = rows
    if args.test > 0:
        seq_split = assign_splits(manifest, boxes, args.val, args.test)
    else:
        seq_split = {s: "val" for s in pick_val(manifest, set(boxes))}

    rows_out = []
    counts = defaultdict(lambda: defaultdict(int))
    for stem, rows in boxes.items():
        r = manifest[stem]
        img = cv2.imread(str(root / "images" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape
        px_per_m = h / float(r["max_range_m"])
        side = int(round(args.size_m * px_per_m))
        split = seq_split.get(r["sequence"], "train")
        cls = r["class_name"]
        (out / split / cls).mkdir(parents=True, exist_ok=True)

        for k, (cid, xc, yc, bw, bh) in enumerate(rows):
            if int(cid) != int(r["class_id"]):
                raise SystemExit(f"{stem}: class in label {cid} != manifest {r['class_id']}")
            patch = crop(img, float(xc) * w, float(yc) * h, side)
            patch = cv2.resize(patch, (args.px, args.px), interpolation=cv2.INTER_AREA)
            name = f"{stem}_b{k}.png"
            cv2.imwrite(str(out / split / cls / name), patch)
            counts[split][cls] += 1
            rows_out.append({
                "crop": f"{split}/{cls}/{name}", "split": split, "class_name": cls,
                "class_id": r["class_id"], "source_image": f"{stem}.png",
                "sequence": r["sequence"], "box_index": k,
                "box_source": box_source(stem, r["object"], auto),
                "xc": xc, "yc": yc, "w": bw, "h": bh,
                "freq_mhz": r["freq_mhz"], "altitude_m": r["altitude_m"], "tilt_deg": r["tilt_deg"],
                "rotation_deg": r["rotation_deg"], "t_s": r["t_s"],
                "crop_side_px_source": side, "px_per_m": round(px_per_m, 3),
            })

    with open(out / "crops_manifest.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        wr.writeheader()
        wr.writerows(rows_out)

    print(f"wrote {len(rows_out)} crops to {out}")
    splits = [s for s in ("train", "val", "test") if counts[s]]
    print(f"{'class':<12}" + "".join(f"{s:>7}" for s in splits))
    for cls in sorted({c for s in splits for c in counts[s]}):
        print(f"{cls:<12}" + "".join(f"{counts[s][cls]:>7}" for s in splits))
    total = len(rows_out)
    print(f"{'total':<12}" + "".join(f"{sum(counts[s].values()):>7}" for s in splits))
    print(f"{'share':<12}" + "".join(f"{sum(counts[s].values()) / total:>7.0%}" for s in splits))
    for s in splits[1:]:
        print(f"\n{s} recordings:")
        for seq in sorted(q for q, v in seq_split.items() if v == s):
            print(f"  {seq}")


if __name__ == "__main__":
    main()
