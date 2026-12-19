# Tiny Object Detector

Detect objects in a picture. **No PyTorch, no TensorFlow, no Ultralytics** —
just a 4 MB quantized TFLite model and three small dependencies
(`tflite-runtime`, `Pillow`, `numpy`). Docker image is ~330 MB.

The model recognises 80 COCO classes: person, bicycle, car, bus, truck, cat,
dog, bottle, chair, sofa, and many more.

## Run with Docker Compose (simple way)

### 1. Build and start the container

```powershell
docker compose up -d --build
```

### 2. Go inside the container with bash

```powershell
docker exec -it objdet bash
```

or:

```powershell
docker compose exec objdet bash
```

### 3. Run detection on your picture

You are in `/data`, which is your project folder (mounted from the host).
So `picture.png` is right there:

```bash
python /app/detect.py picture.png
```

Output JSON prints in the terminal and `picture_detected.png` is saved next
to the original picture (visible on your Windows folder too).

Useful variations inside the container:

```bash
python /app/detect.py /data/picture.png --class person
python /app/detect.py /data/picture.png --conf 0.75
python /app/detect.py /data/picture.png --no-image
python /app/selftest.py
```

Exit the container with `exit`.

### Stop / restart

```powershell
docker compose down
docker compose up -d
```

## CLI options

| Option | Meaning |
| --- | --- |
| `--conf FLOAT` | Minimum confidence, 0-1 (default `0.4`) |
| `--class LABEL` | Report only this label; repeat for multiple classes |
| `-o PATH` | Where to save the annotated image |
| `--no-image` | Skip writing the annotated image |

## Run locally (optional)

```powershell
pip install -r requirements.txt
python detect.py picture.png
python selftest.py picture.png
```

## Files

- `docker-compose.yml` — keeps the container running, mounts this folder at `/data`
- `detect.py` — detector + CLI
- `selftest.py` — smoke test
- `model/detect.tflite` — 4 MB quantized SSD MobileNet V1
- `model/labelmap.txt` — COCO class names
