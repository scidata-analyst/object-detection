#!/usr/bin/env python3
"""Smoke test for the detector. Runs anywhere, including inside Docker.

Usage:
    python selftest.py [picture.png]
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

import detect

CONF_THRESHOLD = 0.25
EXIT_OK        = 0
EXIT_ERROR     = 1


def make_sample_image(path: Path) -> None:
    """A tiny synthetic picture so the test never needs external data."""
    sample_image: Image.Image         = Image.new("RGB", (640, 360), (235, 235, 235))
    draw_context: ImageDraw.ImageDraw = ImageDraw.Draw(sample_image)
    draw_context.rectangle((80, 140, 260, 300), fill=(60, 90, 190))
    draw_context.rectangle((330, 90, 560, 300), fill=(190, 120, 60))

    sample_image.save(path)


def check(detection: dict) -> None:
    """Check that one detection has a valid label, score and box."""
    assert isinstance(detection["label"], str) and detection["label"]
    assert 0.0 <= detection["confidence"] <= 1.0

    left, top, right, bottom = detection["box"]

    assert 0 <= left < right
    assert 0 <= top < bottom


def _input_image(command_line_args: list[str], temp_dir: Path) -> Path | None:
    """Use the picture from argv, or create a synthetic one when none is given."""
    if len(command_line_args) < 2:
        sample_path: Path = temp_dir / "sample.png"
        make_sample_image(sample_path)

        return sample_path

    image_path: Path = Path(command_line_args[1])
    if image_path.is_file():
        return image_path

    print(f"Image not found: {image_path}", file=sys.stderr)

    return None


def _verify_drawing(image: Image.Image, detections: list[dict], temp_dir: Path) -> None:
    """Check that annotations can be drawn and saved."""
    annotated: Image.Image = detect.draw(image, detections)
    assert annotated.size == image.size

    annotated_path: Path = temp_dir / "out.png"
    annotated.save(annotated_path)
    assert annotated_path.is_file()


def _verify_library(image: Image.Image, temp_dir: Path) -> list[dict]:
    """Load the model, run detection and check that the results are sane."""
    interpreter            = detect.load_interpreter()
    detections: list[dict] = detect.detect(
        image, interpreter, conf_threshold=CONF_THRESHOLD
    )

    for detection in detections:
        check(detection)

    _verify_drawing(image, detections, temp_dir)

    return detections


def _run_cli(image_path: Path, output_path: Path) -> subprocess.CompletedProcess:
    command = [
        sys.executable,
        str(Path(detect.__file__).resolve()),
        str(image_path),
        "--conf",
        str(CONF_THRESHOLD),
        "-o",
        str(output_path),
    ]

    completed_process: subprocess.CompletedProcess = subprocess.run(
        command, capture_output=True, text=True
    )

    return completed_process


def _verify_cli(
    image: Image.Image, image_path: Path, detections: list[dict], temp_dir: Path
) -> None:
    """Run detect.py as a CLI and check its JSON report and output image."""
    cli_output: Path = temp_dir / "cli_detected.png"

    completed_process: subprocess.CompletedProcess = _run_cli(image_path, cli_output)
    assert completed_process.returncode == 0, completed_process.stderr

    report = json.loads(completed_process.stdout)
    assert report["count"] == len(detections)
    assert report["width"] == image.width
    assert report["height"] == image.height
    assert cli_output.is_file()


def _print_result(image_path: Path, detections: list[dict]) -> None:
    print("PASS: lightweight object detector verified")

    summary = {
        "image": str(image_path),
        "count": len(detections),
        "objects": detections,
    }

    print(json.dumps(summary, indent=2))


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp_dir:
        temp_dir: Path          = Path(tmp_dir)
        image_path: Path | None = _input_image(sys.argv, temp_dir)
        if image_path is None:
            return EXIT_ERROR

        image: Image.Image     = Image.open(image_path)
        detections: list[dict] = _verify_library(image, temp_dir)
        _verify_cli(image, image_path, detections, temp_dir)
        _print_result(image_path, detections)

        return EXIT_OK


def run() -> int:
    """Run the smoke test and turn expected failures into a clean exit code."""
    try:
        return main()
    except (AssertionError, OSError, RuntimeError) as test_error:
        print(f"FAIL: {test_error}", file=sys.stderr)

        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(run())
