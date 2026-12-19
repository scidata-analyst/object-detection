# Tiny Object Detector

Detect objects in a single picture. **No PyTorch, no TensorFlow, no
Ultralytics** — just a 4 MB quantized TFLite model and three small
dependencies (`tflite-runtime`, `Pillow`, `numpy`). The Docker image is
~330 MB instead of the ~2 GB a torch-based setup needs.

The model recognises 80 COCO classes: person, bicycle, car, bus, truck, cat,
dog, bottle, chair, sofa, and many more.

## Run with Docker

Build once:

```powershell
docker build -t tiny-object-detector .
```

Detect objects in a picture (annotated image is written next to the input):

```powershell
docker run --rm -v "${PWD}:/data" tiny-object-detector /data/picture.png
```

Only people, with a lower threshold:

```powershell
docker run --rm -v "${PWD}:/data" tiny-object-detector /data/picture.png --class person --conf 0.25
```

JSON only, no output image:

```powershell
docker run --rm -v "${PWD}:/data" tiny-object-detector /data/picture.png --no-image
```

Self-test inside the image (uses a generated picture, no external data):

```powershell
docker run --rm --entrypoint python tiny-object-detector /app/selftest.py
```

Self-test against your own picture:

```powershell
docker run --rm -v "${PWD}:/data" --entrypoint python tiny-object-detector /app/selftest.py /data/picture.png
```

## Run locally (optional)

```powershell
pip install -r requirements.txt
python detect.py picture.png
python selftest.py picture.png
```

## CLI options

| Option | Meaning |
| --- | --- |
| `--conf FLOAT` | Minimum confidence, 0-1 (default `0.4`) |
| `--class LABEL` | Report only this label; repeat for multiple classes |
| `-o PATH` | Where to save the annotated image |
| `--no-image` | Skip writing the annotated image |

Results are printed as JSON on stdout; status/errors go to stderr.

## Files

- `detect.py` — detector + CLI
- `selftest.py` — smoke test
- `model/detect.tflite` — 4 MB quantized SSD MobileNet V1
- `model/labelmap.txt` — COCO class names
