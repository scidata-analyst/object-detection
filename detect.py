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
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import tflite_runtime.interpreter as tflite

MODEL_DIR   = Path(__file__).resolve().parent / "model"
MODEL_PATH  = MODEL_DIR / "detect.tflite"
LABELS_PATH = MODEL_DIR / "labelmap.txt"

# Exit codes used by the command line interface.
EXIT_OK    = 0
EXIT_ERROR = 1
EXIT_USAGE = 2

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


# --- Small value objects (make multi-value returns self-describing) ----------


class OutputIndices(NamedTuple):
    """Tensor indices for boxes, classes, scores and detection count."""

    boxes: int
    classes: int
    scores: int
    count: int


class RawOutputs(NamedTuple):
    """Raw tensors read from the model, plus the valid detection count."""

    boxes: np.ndarray
    classes: np.ndarray
    scores: np.ndarray
    count: int


class Candidate(NamedTuple):
    """One detection that passed confidence and class filtering."""

    label: str
    confidence: float
    box: tuple[int, int, int, int]


class LabelPosition(NamedTuple):
    """Top-left corner and height of a drawn label background."""

    x: int
    y: int
    height: int


# --- Model loading -----------------------------------------------------------


def _is_real_label(label: str) -> bool:
    """Skip empty lines and the background entry in the label map."""
    return bool(label) and label != "???"


def load_labels() -> list[str]:
    """COCO label names; the TFLite file starts with '???' for background."""
    if not LABELS_PATH.is_file():
        raise RuntimeError(f"Label file is missing: {LABELS_PATH}")

    raw_lines: list[str]   = LABELS_PATH.read_text().splitlines()
    labels: list[str]      = [line.strip() for line in raw_lines]
    real_labels: list[str] = [label for label in labels if _is_real_label(label)]

    return real_labels


def load_interpreter() -> tflite.Interpreter:
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Model file is missing: {MODEL_PATH}")

    interpreter = tflite.Interpreter(str(MODEL_PATH))
    interpreter.allocate_tensors()

    return interpreter


# --- Inference ---------------------------------------------------------------


def _output_indices(interpreter: tflite.Interpreter) -> OutputIndices:
    """Find boxes/classes/scores/count tensors regardless of their order."""
    details: list[dict] = sorted(
        interpreter.get_output_details(), key=lambda detail: detail["index"]
    )
    if len(details) != 4:
        raise RuntimeError("Unexpected model output layout")

    box_index = next(
        detail["index"]
        for detail in details
        if tuple(detail["shape"][-1:]) == (4,)
    )
    other_details: list[dict] = sorted(
        (detail for detail in details if detail["index"] != box_index),
        key=lambda detail: detail["index"],
    )
    class_index, score_index, count_index = (
        detail["index"] for detail in other_details
    )

    indices = OutputIndices(
        boxes=box_index,
        classes=class_index,
        scores=score_index,
        count=count_index,
    )

    return indices


def _prepare_input(image: Image.Image, interpreter: tflite.Interpreter) -> None:
    """Resize the image to the model's input size and load it into the tensor."""
    input_detail: dict        = interpreter.get_input_details()[0]

    _, input_height, input_width, _ = input_detail["shape"]

    resized_image: Image.Image = image.convert("RGB").resize(
        (input_width, input_height)
    )
    image_batch: np.ndarray    = np.expand_dims(
        np.asarray(resized_image, dtype=np.uint8), axis=0
    )

    interpreter.set_tensor(input_detail["index"], image_batch)


def _read_raw_outputs(interpreter: tflite.Interpreter) -> RawOutputs:
    """Read raw model outputs as named tensors."""
    indices: OutputIndices  = _output_indices(interpreter)
    raw_boxes: np.ndarray   = interpreter.get_tensor(indices.boxes)[0].astype(
        np.float32
    )
    raw_classes: np.ndarray = interpreter.get_tensor(indices.classes)[0].astype(int)
    raw_scores: np.ndarray  = interpreter.get_tensor(indices.scores)[0].astype(
        np.float32
    )
    detection_count: int    = min(
        int(interpreter.get_tensor(indices.count)[0]), len(raw_scores)
    )

    outputs = RawOutputs(
        boxes=raw_boxes,
        classes=raw_classes,
        scores=raw_scores,
        count=detection_count,
    )

    return outputs


def _to_pixel_box(
    raw_box: np.ndarray, width: int, height: int
) -> tuple[int, int, int, int] | None:
    """Convert a normalized [y1, x1, y2, x2] box to clamped pixel coordinates."""
    norm_y1, norm_x1, norm_y2, norm_x2 = raw_box

    left: int   = int(max(0, min(width - 1, norm_x1 * width)))
    top: int    = int(max(0, min(height - 1, norm_y1 * height)))
    right: int  = int(max(0, min(width - 1, norm_x2 * width)))
    bottom: int = int(max(0, min(height - 1, norm_y2 * height)))

    if right <= left or bottom <= top:
        return None

    return (left, top, right, bottom)


def _label_for(class_id: int, labels: list[str]) -> str:
    if 0 <= class_id < len(labels):
        return labels[class_id]

    return f"class_{class_id}"


def _collect_candidates(
    image: Image.Image,
    labels: list[str],
    boxes: np.ndarray,
    classes: np.ndarray,
    scores: np.ndarray,
    count: int,
    conf_threshold: float,
    only_classes: set[str] | None,
) -> list[Candidate]:
    """Filter raw detections into valid, in-scope candidates."""
    width, height = image.size

    candidates: list[Candidate] = []

    for detection_index in range(count):
        confidence: float = float(scores[detection_index])
        if confidence < conf_threshold:
            continue

        label: str = _label_for(int(classes[detection_index]), labels)
        if only_classes and label not in only_classes:
            continue

        pixel_box: tuple[int, int, int, int] | None = _to_pixel_box(
            boxes[detection_index], width, height
        )
        if pixel_box is None:
            continue

        candidate = Candidate(label=label, confidence=confidence, box=pixel_box)
        candidates.append(candidate)

    return candidates


def _nms(boxes: np.ndarray, scores: np.ndarray, limit: float = 0.5) -> list[int]:
    """Simple greedy non-maximum suppression on pixel-space boxes."""
    candidate_order         = scores.argsort()[::-1]
    kept_indices: list[int] = []

    while candidate_order.size:
        current_index = int(candidate_order[0])
        kept_indices.append(current_index)
        if candidate_order.size == 1:
            break

        remaining_indices = candidate_order[1:]
        iou_values        = _iou(boxes[current_index], boxes[remaining_indices])
        candidate_order   = remaining_indices[iou_values <= limit]

    return kept_indices


def _iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Compute IoU between one box and an array of boxes."""
    left   = np.maximum(box[0], others[:, 0])
    top    = np.maximum(box[1], others[:, 1])
    right  = np.minimum(box[2], others[:, 2])
    bottom = np.minimum(box[3], others[:, 3])

    intersection_area = np.maximum(0, right - left) * np.maximum(0, bottom - top)
    first_area        = (box[2] - box[0]) * (box[3] - box[1])
    second_area       = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    union_area        = first_area + second_area - intersection_area
    denominator       = np.maximum(union_area, 1e-6)

    iou_values = intersection_area / denominator

    return iou_values


def _as_detection(candidate: Candidate) -> dict:
    """Format one internal candidate as a public result dictionary."""
    detection = {
        "label": candidate.label,
        "confidence": round(candidate.confidence, 4),
        "box": list(candidate.box),
    }

    return detection


def _select_top_detections(
    candidates: list[Candidate], max_results: int = 20
) -> list[dict]:
    """Apply NMS and return the top detections in kept order."""
    if not candidates:
        return []

    box_array = np.array(
        [candidate.box for candidate in candidates], dtype=np.float32
    )
    score_array = np.array(
        [candidate.confidence for candidate in candidates], dtype=np.float32
    )
    kept_indices = _nms(box_array, score_array)[:max_results]

    detections = [_as_detection(candidates[index]) for index in kept_indices]

    return detections


def detect(
    image: Image.Image,
    interpreter: tflite.Interpreter,
    conf_threshold: float         = 0.4,
    only_classes: set[str] | None = None,
) -> list[dict]:
    """Return {label, confidence, box:[x1,y1,x2,y2]} for objects in the image."""
    labels = load_labels()
    _prepare_input(image, interpreter)
    interpreter.invoke()

    raw_outputs = _read_raw_outputs(interpreter)
    candidates  = _collect_candidates(
        image=image,
        labels=labels,
        boxes=raw_outputs.boxes,
        classes=raw_outputs.classes,
        scores=raw_outputs.scores,
        count=raw_outputs.count,
        conf_threshold=conf_threshold,
        only_classes=only_classes,
    )
    detections = _select_top_detections(candidates)

    return detections


# --- Drawing -----------------------------------------------------------------


def _get_font() -> ImageFont.ImageFont | ImageFont.FreeTypeFont | None:
    try:
        font = ImageFont.load_default()
    except OSError:
        return None

    return font


def _text_width(draw_context: ImageDraw.ImageDraw, text: str, font) -> float:
    if not hasattr(draw_context, "textlength"):
        return len(text) * 6

    return draw_context.textlength(text, font=font)


def _label_y(top: int, label_height: int, image_height: int) -> int:
    """Place the label above the box, or just below the top when it does not fit."""
    y_above_box = top - label_height
    if y_above_box > 0:
        return y_above_box

    return min(top + 2, image_height - label_height)


def _label_position(
    box: tuple[int, int, int, int],
    text_width: float,
    image_width: int,
    image_height: int,
) -> LabelPosition:
    """Find the position of the label background for one box."""
    box_left, box_top, _, _ = box

    label_height: int = 16
    label_left: int    = min(box_left, image_width - int(text_width) - 6)
    label_top: int     = _label_y(box_top, label_height, image_height)

    position = LabelPosition(x=label_left, y=label_top, height=label_height)

    return position


def _draw_detection(
    draw_context: ImageDraw.ImageDraw,
    detection: dict,
    font,
    image_width: int,
    image_height: int,
) -> None:
    left, top, right, bottom = detection["box"]

    colour = PALETTE[hash(detection["label"]) % len(PALETTE)]
    draw_context.rectangle((left, top, right, bottom), outline=colour, width=2)

    text       = f'{detection["label"]} {detection["confidence"]:.2f}'
    text_width = _text_width(draw_context, text, font)
    position   = _label_position(
        box=(left, top, right, bottom),
        text_width=text_width,
        image_width=image_width,
        image_height=image_height,
    )

    label_right  = position.x + int(text_width) + 6
    label_bottom = position.y + position.height
    draw_context.rectangle(
        (position.x, position.y, label_right, label_bottom), fill=colour
    )
    draw_context.text(
        (position.x + 3, position.y + 2), text, fill=(20, 20, 20), font=font
    )


def draw(image: Image.Image, objects: list[dict]) -> Image.Image:
    """Draw bounding boxes and labels onto a copy of the picture."""
    annotated    = image.convert("RGB").copy()
    draw_context = ImageDraw.Draw(annotated)
    font         = _get_font()

    for detection in objects:
        _draw_detection(
            draw_context, detection, font, annotated.width, annotated.height
        )

    return annotated


# --- CLI ---------------------------------------------------------------------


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


def _unknown_classes(requested: list[str], labels: list[str]) -> list[str]:
    requested_labels = set(requested)
    available_labels = set(labels)
    unknown_labels   = requested_labels - available_labels

    return sorted(unknown_labels)


def _resolve_output_path(image_path: Path, output: Path | None) -> Path:
    if output is not None:
        return output

    suffix   = image_path.suffix.lower() or ".png"
    filename = f"{image_path.stem}_detected{suffix}"

    return image_path.with_name(filename)


def _save_annotated(
    image: Image.Image, objects: list[dict], output_path: Path
) -> str | None:
    """Save the annotated image. Returns an error message on failure."""
    try:
        annotated = draw(image, objects)
        annotated.save(output_path)
    except (OSError, ValueError) as save_error:
        return f"Could not save {output_path}: {save_error}"

    return None


def _load_image(image_path: Path) -> Image.Image:
    image = Image.open(image_path)
    image.load()

    return image


def _path_string(path: Path | None) -> str | None:
    if path is None:
        return None

    return str(path)


def _build_report(
    image_path: Path, image: Image.Image, objects: list[dict], output_path: Path | None
) -> dict:
    report = {
        "image": str(image_path),
        "width": image.width,
        "height": image.height,
        "count": len(objects),
        "objects": objects,
        "output": _path_string(output_path),
    }

    return report


def _fail(message: str, exit_code: int) -> int:
    """Print an error and return the matching process exit code."""
    print(message, file=sys.stderr)

    return exit_code


def main(argv: list[str] | None = None) -> int:
    parsed_args: argparse.Namespace = parse_args(argv)

    if not 0.0 <= parsed_args.conf <= 1.0:
        return _fail("--conf must be between 0 and 1", EXIT_USAGE)

    image_path: Path = parsed_args.image
    if not image_path.is_file():
        return _fail(f"Image not found: {image_path}", EXIT_ERROR)

    try:
        image = _load_image(image_path)
    except OSError as read_error:
        return _fail(f"Could not read image: {read_error}", EXIT_ERROR)

    try:
        labels      = load_labels()
        interpreter = load_interpreter()
    except RuntimeError as model_error:
        return _fail(str(model_error), EXIT_ERROR)

    unknown_labels = _unknown_classes(parsed_args.classes, labels)
    if unknown_labels:
        return _fail(f"Unknown class(es): {', '.join(unknown_labels)}", EXIT_USAGE)

    detections = detect(
        image=image,
        interpreter=interpreter,
        conf_threshold=parsed_args.conf,
        only_classes=set(parsed_args.classes) or None,
    )

    output_path: Path | None = None
    if not parsed_args.no_image:
        output_path = _resolve_output_path(image_path, parsed_args.output)
        save_error  = _save_annotated(image, detections, output_path)
        if save_error:
            return _fail(save_error, EXIT_ERROR)

    report = _build_report(image_path, image, detections, output_path)
    print(json.dumps(report, indent=2))

    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
