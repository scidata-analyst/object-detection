#!/usr/bin/env python3
"""Tiny object detector for a single picture.

No PyTorch, no TensorFlow, no Ultralytics. Just a 4 MB quantized TFLite
model with three tiny runtime dependencies: tflite-runtime, Pillow, numpy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import tflite_runtime.interpreter as tflite

MODEL_DIR = Path(__file__).resolve().parent / "model"
MODEL_PATH = MODEL_DIR / "detect.tflite"
LABELS_PATH = MODEL_DIR / "labelmap.txt"

PALETTE = [
    (255, 99, 71),
    (46, 139, 87),
    (65, 105, 225),
    (255, 165, 0),
    (138, 43, 226),
    (0, 150, 199),
    (220, 20, 60),
    (32, 178, 170),
    (255, 140, 0),
    (199, 21, 133),
    (0, 191, 255),
    (255, 215, 0),
    (50, 205, 50),
    (255, 105, 180),
    (70, 130, 180),
    (238, 104, 44),
]


def load_labels() -> list[str]:
    """COCO label names; the TFLite file starts with '???' for background."""
    if not LABELS_PATH.is_file():
        raise RuntimeError(f"Label file is missing: {LABELS_PATH}")

    labels = [line.strip() for line in LABELS_PATH.read_text().splitlines()]
    return [label for label in labels if label and label != "???"]


def load_interpreter() -> tflite.Interpreter:
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Model file is missing: {MODEL_PATH}")

    interpreter = tflite.Interpreter(str(MODEL_PATH))
    interpreter.allocate_tensors()
    return interpreter


def _output_indices(interpreter: tflite.Interpreter) -> tuple[int, int, int, int]:
    """Find boxes/classes/scores/count tensors regardless of their order."""
    details = sorted(interpreter.get_output_details(), key=lambda d: d["index"])
    if len(details) != 4:
        raise RuntimeError("Unexpected model output layout")

    boxes = next(d["index"] for d in details if tuple(d["shape"][-1:]) == (4,))
    rest = [d for d in details if d["index"] != boxes]
    names = sorted(rest, key=lambda d: d["index"])

    return boxes, names[0]["index"], names[1]["index"], names[2]["index"]


def _nms(boxes: np.ndarray, scores: np.ndarray, limit: float = 0.5) -> list[int]:
    """Simple greedy non-maximum suppression on pixel-space boxes."""
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(boxes[current, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[current, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[current, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[current, 3], boxes[rest, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        area_a = (boxes[current, 2] - boxes[current, 0]) * (
            boxes[current, 3] - boxes[current, 1]
        )
        area_b = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        union = area_a + area_b - inter
        iou = inter / np.maximum(union, 1e-6)
        order = rest[iou <= limit]

    return keep


def detect(
    image: Image.Image,
    interpreter: tflite.Interpreter,
    conf_threshold: float = 0.4,
    only_classes: set[str] | None = None,
) -> list[dict]:
    """Return {label, confidence, box:[x1,y1,x2,y2]} for objects in the image."""
    labels = load_labels()
    inp = interpreter.get_input_details()[0]
    _, in_h, in_w, _ = inp["shape"]
    rgb = image.convert("RGB").resize((in_w, in_h))
    data = np.expand_dims(np.asarray(rgb, dtype=np.uint8), axis=0)
    interpreter.set_tensor(inp["index"], data)
    interpreter.invoke()

    box_idx, cls_idx, score_idx, count_idx = _output_indices(interpreter)
    raw_boxes = interpreter.get_tensor(box_idx)[0].astype(np.float32)
    raw_classes = interpreter.get_tensor(cls_idx)[0].astype(int)
    raw_scores = interpreter.get_tensor(score_idx)[0].astype(np.float32)
    count = min(int(interpreter.get_tensor(count_idx)[0]), len(raw_scores))

    width, height = image.size
    candidates: list[tuple[float, int, tuple[int, int, int, int]]] = []
    for i in range(count):
        score = float(raw_scores[i])
        if score < conf_threshold:
            continue

        cls = int(raw_classes[i])
        label = labels[cls] if 0 <= cls < len(labels) else f"class_{cls}"
        if only_classes and label not in only_classes:
            continue

        # Model returns normalized [y1, x1, y2, x2].
        y1, x1, y2, x2 = raw_boxes[i]
        bx1 = int(max(0, min(width - 1, x1 * width)))
        by1 = int(max(0, min(height - 1, y1 * height)))
        bx2 = int(max(0, min(width - 1, x2 * width)))
        by2 = int(max(0, min(height - 1, y2 * height)))
        if bx2 <= bx1 or by2 <= by1:
            continue

        candidates.append((score, cls, (bx1, by1, bx2, by2)))

    if not candidates:
        return []

    box_array = np.array([c[2] for c in candidates], dtype=np.float32)
    score_array = np.array([c[0] for c in candidates], dtype=np.float32)
    keep = _nms(box_array, score_array)
    keep = keep[:20]

    return [
        {
            "label": (
                labels[candidates[i][1]]
                if 0 <= candidates[i][1] < len(labels)
                else f"class_{candidates[i][1]}"
            ),
            "confidence": round(candidates[i][0], 4),
            "box": list(candidates[i][2]),
        }
        for i in keep
    ]


def draw(image: Image.Image, objects: list[dict]) -> Image.Image:
    """Draw bounding boxes and labels onto a copy of the picture."""
    out = image.convert("RGB").copy()
    painter = ImageDraw.Draw(out)
    try:
        font = ImageFont.load_default()
    except OSError:
        font = None

    width = out.width

    for obj in objects:
        x1, y1, x2, y2 = obj["box"]
        colour = PALETTE[hash(obj["label"]) % len(PALETTE)]
        painter.rectangle((x1, y1, x2, y2), outline=colour, width=2)
        text = f'{obj["label"]} {obj["confidence"]:.2f}'
        text_w = (
            painter.textlength(text, font=font)
            if hasattr(painter, "textlength")
            else len(text) * 6
        )
        label_h = 16
        ty = y1 - label_h if y1 - label_h > 0 else min(y1 + 2, out.height - label_h)
        tx = min(x1, width - int(text_w) - 6)
        painter.rectangle((tx, ty, tx + int(text_w) + 6, ty + label_h), fill=colour)
        painter.text((tx + 3, ty + 2), text, fill=(20, 20, 20), font=font)

    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect objects in one picture (tiny, CPU only, no heavy ML stack)."
    )
    parser.add_argument("image", type=Path, help="path to the input picture")
    parser.add_argument(
        "-c",
        "--conf",
        type=float,
        default=0.4,
        help="minimum confidence, 0-1 (default: 0.4)",
    )
    parser.add_argument(
        "--class",
        dest="classes",
        action="append",
        default=[],
        metavar="LABEL",
        help="only report this label, repeatable (e.g. --class person)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="annotated image path (default: <name>_detected.<ext>)",
    )
    parser.add_argument(
        "--no-image", action="store_true", help="do not write the annotated image"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not 0.0 <= args.conf <= 1.0:
        print("--conf must be between 0 and 1", file=sys.stderr)
        return 2

    image_path = args.image
    if not image_path.is_file():
        print(f"Image not found: {image_path}", file=sys.stderr)
        return 1

    try:
        image = Image.open(image_path)
        image.load()
    except OSError as exc:
        print(f"Could not read image: {exc}", file=sys.stderr)
        return 1

    try:
        labels = load_labels()
        interpreter = load_interpreter()
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    unknown = sorted(set(args.classes) - set(labels))
    if unknown:
        print(f"Unknown class(es): {', '.join(unknown)}", file=sys.stderr)
        return 2

    objects = detect(
        image,
        interpreter,
        args.conf,
        set(args.classes) or None,
    )

    output_path = None
    if not args.no_image:
        output_path = args.output or image_path.with_name(
            f"{image_path.stem}_detected{image_path.suffix.lower() or '.png'}"
        )
        try:
            draw(image, objects).save(output_path)
        except (OSError, ValueError) as exc:
            print(f"Could not save {output_path}: {exc}", file=sys.stderr)
            return 1

    report = {
        "image": str(image_path),
        "width": image.width,
        "height": image.height,
        "count": len(objects),
        "objects": objects,
        "output": str(output_path) if output_path else None,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
