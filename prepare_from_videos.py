import os
import cv2
import csv
from pathlib import Path

# This script extracts frames from *_color.mp4 under train/ val/ test/
# and writes _annotations.csv into each split directory.

SPLITS = [
    {"src": "train"},
    {"src": "val"},
    {"src": "test"},
]
FRAMES_SUBDIR = "frames"
FRAME_RATE = 5          # frames per second to sample
MIN_FRAMES_PER_VIDEO = 5
COLOR_SUFFIX = "_color.mp4"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def extract_frames_from_video(video_path: Path, out_dir: Path, fps: int) -> list:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(int(round(orig_fps / max(1, fps))), 1)
    frame_idx = 0
    saved_paths = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % stride == 0:
            filename = f"{video_path.stem}_{frame_idx:06d}.jpg"
            out_path = out_dir / filename
            cv2.imwrite(str(out_path), frame)
            saved_paths.append(out_path)
        frame_idx += 1
    cap.release()
    return saved_paths


def process_split(split_dir: Path) -> None:
    ensure_dir(split_dir)
    frames_dir = split_dir / FRAMES_SUBDIR
    ensure_dir(frames_dir)
    ann_csv = split_dir / "_annotations.csv"

    rows = []
    video_files = sorted([p for p in split_dir.glob("*.mp4") if p.name.endswith(COLOR_SUFFIX)])
    if not video_files:
        print(f"No color videos found in {split_dir}")

    for vid in video_files:
        # Placeholder class label: use video stem
        class_label = vid.stem
        out_paths = extract_frames_from_video(vid, frames_dir, FRAME_RATE)
        if len(out_paths) < MIN_FRAMES_PER_VIDEO:
            continue
        for img_path in out_paths:
            rel_path = Path(FRAMES_SUBDIR) / img_path.name
            rows.append({"filename": str(rel_path).replace("\\", "/"), "class": class_label})

    if rows:
        with open(ann_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["filename", "class"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} rows -> {ann_csv}")
    else:
        print(f"No frames extracted for {split_dir}")


def main():
    cwd = Path.cwd()
    for s in SPLITS:
        split_dir = cwd / s["src"]
        if not split_dir.exists():
            print(f"Missing split directory: {split_dir}")
            continue
        print(f"Processing: {split_dir}")
        process_split(split_dir)
    print("Done.")


if __name__ == "__main__":
    main()

import os
import cv2
import json
import csv
from pathlib import Path

# Configuration
SPLITS = [
    {"src": "train", "dst": "train"},
    {"src": "val", "dst": "valid"},
    {"src": "test", "dst": "test"},
]
OUTPUT_ROOT = Path("TURK_ISARET_DILI")
FRAMES_SUBDIR = "frames"  # inside each split
FRAME_RATE = 5  # frames per second to sample from videos
MIN_FRAMES_PER_VIDEO = 5
COLOR_SUFFIX = "_color.mp4"

# Optional: provide a JSON file that maps video stem -> class label
# Example: {"signer0_sample1_color": "HELLO", "signer1_sample55_color": "THANKS"}
CLASS_MAP_FILE = "class_map.json"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_class_map(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def extract_frames_from_video(video_path: Path, out_dir: Path, fps: int) -> list:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(int(round(orig_fps / max(1, fps))), 1)
    frame_idx = 0
    saved_paths = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % stride == 0:
            filename = f"{video_path.stem}_{frame_idx:06d}.jpg"
            out_path = out_dir / filename
            cv2.imwrite(str(out_path), frame)
            saved_paths.append(out_path)
        frame_idx += 1

    cap.release()
    return saved_paths


def process_split(src_dir: Path, dst_split_name: str, class_map: dict) -> None:
    dst_root = OUTPUT_ROOT / dst_split_name
    frames_dir = dst_root / FRAMES_SUBDIR
    ensure_dir(frames_dir)

    annotations_csv = dst_root / "_annotations.csv"

    rows = []  # each row: {filename, class}

    video_files = sorted([p for p in src_dir.glob("*.mp4") if p.name.endswith(COLOR_SUFFIX)])
    if not video_files:
        print(f"No color videos found in {src_dir}")

    for vid in video_files:
        class_label = class_map.get(vid.stem)
        if not class_label:
            # Fallback: use video stem as placeholder label
            class_label = vid.stem
        out_paths = extract_frames_from_video(vid, frames_dir, FRAME_RATE)
        if len(out_paths) < MIN_FRAMES_PER_VIDEO:
            # skip too-short videos
            continue
        for img_path in out_paths:
            # store path relative to split root
            rel_path = Path(FRAMES_SUBDIR) / img_path.name
            rows.append({"filename": str(rel_path).replace("\\", "/"), "class": class_label})

    if rows:
        with open(annotations_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["filename", "class"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} rows -> {annotations_csv}")
    else:
        print(f"No frames extracted for split {dst_split_name}")


def main():
    cwd = Path.cwd()
    class_map = load_class_map(cwd / CLASS_MAP_FILE)
    if not class_map:
        print("class_map.json not found or empty. Using video stem as placeholder class labels.")

    for split in SPLITS:
        src_dir = cwd / split["src"]
        if not src_dir.exists():
            print(f"Source split missing: {src_dir}")
            continue
        print(f"Processing split: {split['src']} -> {split['dst']}")
        process_split(src_dir, split["dst"], class_map)

    print("Done. Now run: python rf_train.py")


if __name__ == "__main__":
    main()
