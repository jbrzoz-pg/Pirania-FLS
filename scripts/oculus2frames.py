"""Export fan-view frames from raw Oculus recordings for the object-crop (OC) pipeline.

Reads the raw polar sonar data stored in `.oculus` files (no screen-capture video,
no colour map), converts every selected ping to a Cartesian fan image and writes

    <out>/images/<recording>_t<sec>.png
    <out>/manifest.csv          one row per frame: class, timing and sonar settings

Frames are taken every `--every` seconds starting at `--start`. Label files are
NOT created here: in the annotation step the existence of a label file means
"frame reviewed", so an unvisited frame must stay without one.

Only recordings whose names follow the convention

    rockan_<f>MHz_<tilt>st_<h>m_<rotation>.oculus   (Rockan series)
    manta_<f>MHz_<tilt>st_<h>m.oculus               (Manta standing on its base)

are exported; other files (e.g. `manta2_*`, the Manta lying on its side, which is
not part of the OC data set) are skipped with a message. For the recordings used
in the paper this gives 38 recordings (32 Rockan + 6 Manta).

Usage:
    python scripts/oculus2frames.py --recordings /path/to/oculus_files --out data/oc_frames
"""
from __future__ import annotations

import argparse
import csv
import re
import sqlite3
import struct
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# ----------------------------------------------------------------------------- .oculus parser
# A .oculus file is an SQLite database with a `data` table, one row per ping. The
# payload is a binary OculusSimplePingResult message, version 2.
#
# The structure is PACKED (no 8-byte alignment), so doubles sit at odd offsets.
# The offsets below were determined empirically and checked physically: the
# frequency (~1.2 MHz) matches the file name, nRanges * rangeResolution ~ range,
# and imageSize == nRanges * nBeams.

OCULUS_ID = 0x4F53
MSG_SIMPLE_PING_RESULT = 35

# Payload offsets (packed, little-endian)
_OFF = {
    "master_mode": (16, "B"),
    "gamma": (19, "B"),
    "flags": (20, "B"),
    "range_m": (21, "d"),
    "gain_percent": (29, "d"),
    "speed_of_sound": (37, "d"),
    "salinity": (45, "d"),
    "ping_id": (89, "I"),
    "status": (93, "I"),
    "frequency_hz": (97, "d"),
    "temperature_c": (105, "d"),
    "pressure": (113, "d"),
    "heading_deg": (121, "d"),
    "pitch_deg": (129, "d"),
    "roll_deg": (137, "d"),
    "speed_of_sound_used": (145, "d"),
    "ping_start_time": (153, "d"),
    "data_size": (161, "B"),
    "range_resolution_m": (162, "d"),
    "n_ranges": (170, "H"),
    "n_beams": (172, "H"),
    "image_offset": (190, "I"),
    "image_size": (194, "I"),
    "message_size": (198, "I"),
}

_DTYPE = {0: np.uint8, 1: np.uint16, 2: np.uint32}

_HEADER_END = 202  # end of header = offset of messageSize (198) + 4


@dataclass
class Ping:
    """One sonar ping: polar data (n_ranges x n_beams) plus metadata."""

    index: int
    timestamp_ms: int
    fields: dict
    bearings_deg: np.ndarray
    image: np.ndarray  # (n_ranges, n_beams)

    @property
    def max_range_m(self) -> float:
        return self.fields["n_ranges"] * self.fields["range_resolution_m"]


def parse_payload(blob: bytes, index: int, timestamp_ms: int) -> Ping:
    oculus_id, _src, _dst, msg_id, version = struct.unpack_from("<HHHHH", blob, 0)
    if oculus_id != OCULUS_ID:
        raise ValueError(f"bad signature 0x{oculus_id:04x}, expected 0x{OCULUS_ID:04x}")
    if msg_id != MSG_SIMPLE_PING_RESULT:
        raise ValueError(f"unsupported msgId={msg_id} (only 35 is supported)")
    if version != 2:
        raise ValueError(f"unsupported message version {version} (only 2 is supported)")

    f = {name: struct.unpack_from("<" + fmt, blob, off)[0] for name, (off, fmt) in _OFF.items()}
    n_ranges, n_beams = f["n_ranges"], f["n_beams"]
    dtype = _DTYPE[f["data_size"]]

    expected = n_ranges * n_beams * np.dtype(dtype).itemsize
    if f["image_size"] != expected:
        raise ValueError(
            f"image_size={f['image_size']} != n_ranges*n_beams*itemsize={expected} "
            "- header offsets do not match this file"
        )

    # Beam bearings follow the header directly, as int16 in hundredths of a degree.
    # Checked: at 1.2 MHz this gives exactly -65.00..+65.00 deg, i.e. the 130 deg
    # field of view from the datasheet.
    bearings = np.frombuffer(blob, dtype="<i2", count=n_beams, offset=_HEADER_END) / 100.0
    image = np.frombuffer(blob, dtype=dtype, count=n_ranges * n_beams,
                          offset=f["image_offset"]).reshape(n_ranges, n_beams)
    return Ping(index, timestamp_ms, f, bearings, image)


def read_pings(path: str | Path):
    """Iterate over the pings stored in a .oculus file."""
    con = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)
    try:
        sql = "SELECT entryId, timestamp, payload FROM data ORDER BY entryId"
        for entry_id, ts, blob in con.execute(sql):
            yield parse_payload(blob, entry_id, ts)
    finally:
        con.close()


# ----------------------------------------------------------------------------- polar -> fan
def polar_to_fan(image: np.ndarray, bearings_deg: np.ndarray, max_range_m: float,
                 width: int = 900, height: int | None = None) -> np.ndarray:
    """Return the fan (Cartesian) view as uint8, with the sonar at the bottom centre."""
    b_min, b_max = float(bearings_deg[0]), float(bearings_deg[-1])
    half = np.deg2rad(max(abs(b_min), abs(b_max)))

    # Height chosen so that the aspect ratio matches the fan geometry.
    if height is None:
        height = int(round(width / (2.0 * np.sin(half))))

    px_per_m = width / (2.0 * max_range_m * np.sin(half))
    apex_x, apex_y = width / 2.0, float(height)

    cols, rows = np.meshgrid(np.arange(width, dtype=np.float32),
                             np.arange(height, dtype=np.float32))
    dx = (cols - apex_x) / px_per_m
    dy = (apex_y - rows) / px_per_m

    rng = np.sqrt(dx * dx + dy * dy)
    brg = np.rad2deg(np.arctan2(dx, dy))

    n_ranges, n_beams = image.shape
    map_y = (rng / max_range_m) * (n_ranges - 1)
    # Bearings are almost uniform, but we interpolate over the real table.
    map_x = np.interp(brg, bearings_deg, np.arange(n_beams, dtype=np.float32))

    outside = (rng > max_range_m) | (brg < b_min) | (brg > b_max)
    map_x = np.where(outside, -1, map_x).astype(np.float32)
    map_y = np.where(outside, -1, map_y).astype(np.float32)

    return cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# ----------------------------------------------------------------------------- metadata
# Two naming conventions occur in the recordings:
#   rockan_1.2MHz_20st_1.5m_0  -> object rotation at the end
#   manta_1.2MHz_15st_2.0m     -> no rotation (the first Manta series does not change it)
# The rotation is therefore optional; when missing we store None rather than zero.
_NAME_RE = re.compile(
    r"^(?P<object>[a-z]+)_(?P<freq_mhz>[\d.]+)MHz_(?P<tilt_deg>\d+)st_"
    r"(?P<altitude_m>[\d.]+)m(?:_(?P<rotation_deg>\d+))?$", re.IGNORECASE)

# The 225 deg Rockan recordings are named "..._215" in the original data
# (a transcription error made during the recordings); the real angle is 225 deg.
ROTATION_FIX = {215: 225}

ROCKAN_ANGLES = [0, 45, 90, 135, 180, 225, 270, 315]


def metadata_from_name(path: Path) -> dict | None:
    m = _NAME_RE.match(path.stem)
    if not m:
        return None
    d = m.groupdict()
    rot = int(d["rotation_deg"]) if d["rotation_deg"] else None
    rot = ROTATION_FIX.get(rot, rot)
    return {"object": d["object"].lower(), "freq_mhz": float(d["freq_mhz"]),
            "tilt_deg": float(d["tilt_deg"]), "altitude_m": float(d["altitude_m"]),
            "rotation_deg": rot}


def class_of(meta: dict) -> tuple[str, int]:
    """Class name and id: rockan_000..rockan_315 -> 0..7, manta -> 8."""
    if meta["object"] == "rockan":
        return f"rockan_{meta['rotation_deg']:03d}", ROCKAN_ANGLES.index(meta["rotation_deg"])
    if meta["object"] == "manta":
        return "manta", len(ROCKAN_ANGLES)
    raise ValueError(f"unknown object '{meta['object']}'")


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recordings", required=True, help="directory searched recursively for .oculus")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=float, default=1.0, help="seconds between frames")
    ap.add_argument("--start", type=float, default=6.0, help="first frame time [s]")
    ap.add_argument("--end", type=float, default=1e9, help="last frame time [s]")
    ap.add_argument("--width", type=int, default=900, help="fan image width [px]")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    files = sorted(Path(args.recordings).rglob("*.oculus"))
    if not files:
        raise SystemExit(f"no .oculus files in {args.recordings}")

    rows = []
    for src in files:
        meta = metadata_from_name(src)
        if meta is None:
            print(f"  skipped (name does not match the OC convention): {src.name}")
            continue
        cls_name, cls_id = class_of(meta)

        pings = list(read_pings(src))
        t0 = pings[0].timestamp_ms
        stamps = [(p.timestamp_ms - t0) / 1000.0 for p in pings]

        t, n = args.start, 0
        while t <= min(args.end, stamps[-1]):
            i = min(range(len(stamps)), key=lambda k: abs(stamps[k] - t))  # nearest ping
            p = pings[i]
            fan = polar_to_fan(p.image, p.bearings_deg, p.max_range_m, width=args.width)
            name = f"{src.stem}_t{t:05.1f}.png"
            cv2.imwrite(str(out / "images" / name), fan)
            rows.append({
                "file": name, "sequence": src.stem, "class_name": cls_name, "class_id": cls_id,
                "t_s": round(stamps[i], 3), "ping_index": p.index, **meta,
                "n_ranges": p.fields["n_ranges"], "n_beams": p.fields["n_beams"],
                "max_range_m": round(p.max_range_m, 3),
                "range_resolution_m": round(p.fields["range_resolution_m"], 5),
                "gain_percent": p.fields["gain_percent"],
                "frequency_hz": round(p.fields["frequency_hz"]),
                "speed_of_sound": round(p.fields["speed_of_sound"], 2),
                "fov_deg": round(float(p.bearings_deg[-1] - p.bearings_deg[0]), 2),
            })
            n += 1
            t += args.every
        print(f"  {src.stem:36s} {cls_name:11s} {n:4d} frames")

    if not rows:
        raise SystemExit("no recordings matched the OC naming convention")
    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n_seq = len({r["sequence"] for r in rows})
    print(f"\n{len(rows)} frames from {n_seq} recordings -> {out}")
    print("Next: python scripts/annotate_boxes.py manual --root", out)


if __name__ == "__main__":
    main()
