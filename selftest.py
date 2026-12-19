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


def make_sample_image(path: Path) -> None:
    """A tiny synthetic picture so the test never needs external data."""
    img = Image.new("RGB", (640, 360), (235, 235, 235))
    pen = ImageDraw.Draw(img)
    pen.rectangle((80, 140, 260, 300), fill=(60, 90, 190))
    pen.rectangle((330, 90, 560, 300), fill=(190, 120, 60))
    img.save(path)


def check(obj: dict) -> None:
    assert isinstance(obj["label"], str) and obj["label"]
    assert 0.0 <= obj["confidence"] <= 1.0
    x1, y1, x2, y2 = obj["box"]
    assert 0 <= x1 < x2
    assert 0 <= y1 < y2


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if len(sys.argv) > 1:
            image_path = Path(sys.argv[1])
            if not image_path.is_file():
                print(f"Image not found: {image_path}", file=sys.stderr)
                return 1
        else:
            image_path = tmp / "sample.png"
            make_sample_image(image_path)

        # Library path: model loads, inference runs, results are sane.
        interpreter = detect.load_interpreter()
        image = Image.open(image_path)
        found = detect.detect(image, interpreter, conf_threshold=0.25)
        for obj in found:
            check(obj)

        annotated = detect.draw(image, found)
        assert annotated.size == image.size
        out = tmp / "out.png"
        annotated.save(out)
        assert out.is_file()

        # CLI path: parse JSON output and confirm the annotated file is written.
        cli_out = tmp / "cli_detected.png"
        proc = subprocess.run(
            [
                sys.executable,
                str(Path(detect.__file__).resolve()),
                str(image_path),
                "--conf",
                "0.25",
                "-o",
                str(cli_out),
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        report = json.loads(proc.stdout)
        assert report["count"] == len(found)
        assert report["width"] == image.width
        assert report["height"] == image.height
        assert cli_out.is_file()

        print("PASS: lightweight object detector verified")
        print(
            json.dumps(
                {"image": str(image_path), "count": len(found), "objects": found},
                indent=2,
            )
        )
        return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (AssertionError, OSError, RuntimeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1)
