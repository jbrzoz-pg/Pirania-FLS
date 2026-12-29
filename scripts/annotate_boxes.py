"""Semi-automatic bounding-box annotation of the exported frames (OC pipeline).

Works on the directory written by `oculus2frames.py`:

    <root>/images/*.png      fan frames
    <root>/manifest.csv      class of every frame
    <root>/labels/*.txt      YOLO labels, created here

Two modes, used in this order (Section 2, "Annotation", of the paper):

1. `manual` - draw boxes with the mouse on part of the frames, e.g. every 4th frame
   (`--stride 4`). A label file is written for every reviewed frame; an EMPTY label
   file means "reviewed, no object", a missing file means "not reviewed yet".

2. `preannotate` - train a single-class YOLO detector ("object on the bottom") on
   all frames that have a box, then let it propose the most confident box on the
   frames that still have no label file. Every proposal is logged in
   `<root>/labels_auto.txt` (name and confidence), so model boxes can later be told
   apart from manual ones. Frames without a detection stay without a label file.

   Review the proposals afterwards with `manual --redo`.

Controls in `manual` mode:
    mouse           drag to draw a box
    ENTER / SPACE   save and go to the next frame
    x               no object in this frame (empty label) and next
    u               undo the last box
    c               clear all boxes
    p               previous frame
    e               contrast-enhanced preview (CLAHE; display only, nothing is saved)
    q / ESC         quit (progress is saved)

Usage:
    python scripts/annotate_boxes.py manual --root data/oc_frames --filter manta --stride 4
    python scripts/annotate_boxes.py preannotate --root data/oc_frames --filter manta
    python scripts/annotate_boxes.py manual --root data/oc_frames --filter manta --redo
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

WIN = "annotation"


def load_manifest(root: Path) -> dict[str, tuple[int, str]]:
    """Frame stem -> (class_id, class_name)."""
    with open(root / "manifest.csv", newline="") as f:
        return {Path(r["file"]).stem: (int(r["class_id"]), r["class_name"])
                for r in csv.DictReader(f)}


def has_boxes(label: Path) -> bool:
    return label.exists() and bool(label.read_text().strip())


# ============================================================================= manual
class State:
    def __init__(self) -> None:
        self.boxes: list[tuple[int, int, int, int]] = []
        self.drag_from: tuple[int, int] | None = None
        self.cursor: tuple[int, int] = (0, 0)
        self.enhance = False


def on_mouse(event, x, y, flags, st: State) -> None:
    st.cursor = (x, y)
    if event == cv2.EVENT_LBUTTONDOWN:
        st.drag_from = (x, y)
    elif event == cv2.EVENT_LBUTTONUP and st.drag_from:
        x0, y0 = st.drag_from
        st.drag_from = None
        if abs(x - x0) > 4 and abs(y - y0) > 4:
            st.boxes.append((min(x0, x), min(y0, y), max(x0, x), max(y0, y)))


def load_labels(path: Path, w: int, h: int) -> list[tuple[int, int, int, int]]:
    if not has_boxes(path):
        return []
    out = []
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) >= 5:
            cx, cy, bw, bh = (float(v) for v in p[1:5])
            out.append((int((cx - bw / 2) * w), int((cy - bh / 2) * h),
                        int((cx + bw / 2) * w), int((cy + bh / 2) * h)))
    return out


def save_labels(path: Path, boxes, w: int, h: int, cls: int) -> None:
    lines = [f"{cls} {(x0+x1)/2/w:.6f} {(y0+y1)/2/h:.6f} {(x1-x0)/w:.6f} {(y1-y0)/h:.6f}"
             for x0, y0, x1, y1 in boxes]
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def render(img: np.ndarray, st: State, title: str, done: int, total: int) -> np.ndarray:
    base = img
    if st.enhance:
        base = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(img)
    vis = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)

    for x0, y0, x1, y1 in st.boxes:
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
    if st.drag_from:
        cv2.rectangle(vis, st.drag_from, st.cursor, (0, 200, 255), 1)

    # Crosshair helps to hit a weak signature.
    cx, cy = st.cursor
    cv2.line(vis, (cx, 0), (cx, vis.shape[0]), (70, 70, 70), 1)
    cv2.line(vis, (0, cy), (vis.shape[1], cy), (70, 70, 70), 1)

    bar = np.zeros((54, vis.shape[1], 3), np.uint8)
    cv2.putText(bar, f"[{done}/{total}] {title}   boxes: {len(st.boxes)}"
                     f"{'   CONTRAST' if st.enhance else ''}",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(bar, "ENTER/SPACE=next  x=no object  u=undo  c=clear  "
                     "p=back  e=contrast  q=quit",
                (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 170, 170), 1)
    return np.vstack([bar, vis])


def run_manual(args) -> None:
    root = Path(args.root)
    class_of = {stem: cid for stem, (cid, _) in load_manifest(root).items()}
    images = sorted(p for p in (root / "images").glob("*.png") if args.filter in p.name)
    labels = root / "labels"
    labels.mkdir(parents=True, exist_ok=True)
    if not images:
        raise SystemExit(f"no matching images in {root / 'images'}")

    def is_done(p: Path) -> bool:
        # Existence of the file, not its size: an empty label is a deliberate
        # "no object in this frame" and also counts as an answer.
        return (labels / f"{p.stem}.txt").exists()

    images = images[::max(args.stride, 1)]
    todo = images if args.redo else [p for p in images if not is_done(p)]
    if not todo:
        print("all frames already have labels (use --redo to review them)")
        return

    st = State()
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WIN, on_mouse, st)

    i = 0
    annotated = 0
    while 0 <= i < len(todo):
        path = todo[i]
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape
        cls = class_of[path.stem]
        st.boxes = load_labels(labels / f"{path.stem}.txt", w, h)
        initial = list(st.boxes)
        st.drag_from = None

        while True:
            cv2.imshow(WIN, render(img, st, f"{path.stem}  (class {cls})", i + 1, len(todo)))
            k = cv2.waitKey(20) & 0xFF
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                k = 27                                   # window closed = ESC
            if k in (13, 32, ord("n")):                 # ENTER / SPACE / n
                save_labels(labels / f"{path.stem}.txt", st.boxes, w, h, cls)
                annotated += 1 if st.boxes else 0
                i += 1
                break
            if k == ord("x"):                            # no object
                save_labels(labels / f"{path.stem}.txt", [], w, h, cls)
                i += 1
                break
            if k == ord("u") and st.boxes:
                st.boxes.pop()
            elif k == ord("c"):
                st.boxes = []
            elif k == ord("e"):
                st.enhance = not st.enhance
            elif k == ord("p"):
                if st.boxes != initial:
                    save_labels(labels / f"{path.stem}.txt", st.boxes, w, h, cls)
                i = max(i - 1, 0)
                break
            elif k in (ord("q"), 27):                    # q / ESC
                # Save only if something was drawn or changed: an untouched frame
                # stays "not reviewed" instead of becoming "no object".
                if st.boxes != initial:
                    save_labels(labels / f"{path.stem}.txt", st.boxes, w, h, cls)
                cv2.destroyAllWindows()
                print(f"stopped at {i + 1}/{len(todo)}; progress saved")
                return

    cv2.destroyAllWindows()
    print(f"done: {len(todo)} frames reviewed, {annotated} with an object")


# ============================================================================= preannotate
def train_detector(args, root: Path, manifest) -> Path:
    import torch
    from ultralytics import YOLO

    work = root / "_yolo"
    images = sorted((root / "images").glob("*.png"))
    labeled = [p for p in images if has_boxes(root / "labels" / f"{p.stem}.txt")]
    # Frames with an empty label are NOT used for training: for the Rockan most of
    # them do contain the mine, so they would teach the model that a mine is background.
    val = [p for p in labeled if args.filter in p.name]
    if len(val) < 5:
        raise SystemExit(f"too few manual boxes for '{args.filter}' ({len(val)}); first run: "
                         f"annotate_boxes.py manual --filter {args.filter} --stride 4")
    print(f"training: {len(labeled)} frames with a box, {len(val)} of them '{args.filter}' (validation)")

    work.mkdir(exist_ok=True)
    (work / "train.txt").write_text("\n".join(str(p.resolve()) for p in labeled) + "\n")
    (work / "val.txt").write_text("\n".join(str(p.resolve()) for p in val) + "\n")
    names = {cid: name for cid, name in set(manifest.values())}
    yaml = work / "dataset.yaml"
    yaml.write_text(
        f"train: {(work / 'train.txt').resolve().as_posix()}\n"
        f"val: {(work / 'val.txt').resolve().as_posix()}\n"
        "names:\n" + "".join(f"  {k}: {names[k]}\n" for k in sorted(names))
    )

    device = 0 if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no CUDA in PyTorch - training on CPU will be slow")
    model = YOLO(args.pretrained)
    model.train(data=str(yaml), epochs=args.epochs, imgsz=args.imgsz, single_cls=True,
                device=device, project=str(work.resolve()), name=args.filter, exist_ok=True,
                fliplr=0.5, mosaic=0.5, patience=30, verbose=False)
    return work / args.filter / "weights" / "best.pt"


def run_preannotate(args) -> None:
    from ultralytics import YOLO

    root = Path(args.root)
    manifest = load_manifest(root)
    weights = Path(args.weights) if args.weights else train_detector(args, root, manifest)

    model = YOLO(str(weights))
    todo = [p for p in sorted((root / "images").glob("*.png"))
            if args.filter in p.name and not (root / "labels" / f"{p.stem}.txt").exists()]
    print(f"frames to propose boxes for: {len(todo)}")

    written = 0
    auto_log = root / "labels_auto.txt"
    with auto_log.open("a") as log:
        for p in todo:
            r = model.predict(str(p), conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
            if not len(r.boxes):
                continue
            best = int(r.boxes.conf.argmax())
            xc, yc, w, h = r.boxes.xywhn[best].tolist()
            conf = float(r.boxes.conf[best])
            cls = manifest[p.stem][0]
            (root / "labels" / f"{p.stem}.txt").write_text(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
            log.write(f"{p.stem}\t{conf:.3f}\n")
            written += 1
    print(f"wrote {written} proposals, {len(todo) - written} frames without detection (no file)")
    print(f"proposal list: {auto_log}")
    print(f"review: python scripts/annotate_boxes.py manual --root {root} --filter {args.filter} --redo")


# ============================================================================= main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    m = sub.add_parser("manual", help="draw boxes by hand")
    m.add_argument("--root", required=True, help="directory with images/, manifest.csv")
    m.add_argument("--filter", default="", help="substring of the frame name")
    m.add_argument("--redo", action="store_true", help="also show frames that already have labels")
    m.add_argument("--stride", type=int, default=1, help="take every n-th frame")

    p = sub.add_parser("preannotate", help="train YOLO on manual boxes and propose the rest")
    p.add_argument("--root", required=True, help="directory with images/, labels/, manifest.csv")
    p.add_argument("--filter", default="manta", help="substring of the frames to pre-annotate")
    p.add_argument("--weights", help="existing detector weights; skips training "
                                     "(e.g. models/results_oc_detector/best.pt)")
    p.add_argument("--pretrained", default="yolov8n.pt", help="starting weights for training")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=896)
    p.add_argument("--conf", type=float, default=0.35)

    args = ap.parse_args()
    run_manual(args) if args.mode == "manual" else run_preannotate(args)


if __name__ == "__main__":
    main()
