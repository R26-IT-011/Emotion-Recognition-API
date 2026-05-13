# Emotion Recognition API (SSD Backend)

This service is a Flask-based inference API for facial emotion detection using a custom-trained SSDLite model with a MobileNetV3-Large backbone.

It accepts an uploaded image and returns:

- detected faces/emotion boxes,
- class labels,
- confidence scores,
- and a base64-encoded annotated preview image.

## Overview

The backend in this folder is implemented in `app.py` and loads model artifacts from `./smodel` by default.

Current default class list in `smodel/classes.json`:

- `__background__`
- `angry`
- `fear`
- `happy`
- `neutral`
- `sad`

## Folder Structure

```text
ssd/
|-- app.py
|-- requirements.txt
|-- README.md
|-- model1/
|   |-- best_model.pth
|   `-- classes.json
|-- model2/
|   |-- best_model.pth
|   `-- classes.json
|-- smodel/
|   |-- best_model.pth
|   `-- classes.json
`-- wmodel/
      |-- best_model.pth
      `-- history.json
```

## Runtime Configuration

Set in `app.py`:

- `OUTPUT_DIR = './smodel'` - model artifact directory.
- `IMG_SIZE = 320` - input image resize resolution.
- `DEVICE = 'cuda' if available else 'cpu'` - inference device selection.
- `SCORE_THRESH = 0.4` - minimum confidence threshold for returned detections.

## Requirements

- Python 3.10+
- Optional CUDA-compatible GPU for faster inference

Install dependencies:

```bash
pip install -r requirements.txt
```

`requirements.txt` includes:

- `numpy`
- `torch`
- `torchvision`
- `Pillow`
- `Flask`
- `flask-cors`
- `matplotlib`

## Run the Service

From this `ssd/` directory:

```bash
python app.py
```

Default server:

- Host: `0.0.0.0`
- Port: `5000`
- Debug: enabled

## API Endpoints

### `GET /`

Attempts to render `templates/index.html`.

Note: this repository currently does not include a `templates/` directory in `ssd/`. If you only need API usage, call `POST /predict` directly.

### `POST /predict`

Consumes `multipart/form-data` with a file field named `file`.

Example:

```bash
curl -X POST -F "file=@path/to/image.jpg" http://localhost:5000/predict
```

Success response (JSON):

```json
{
   "image": "<base64_png>",
   "image_mime": "image/png",
   "detections": [
      {
         "box": [34.12, 20.05, 180.77, 220.88],
         "label": "happy",
         "score": 0.91
      }
   ],
   "detection_count": 1,
   "score_threshold": 0.4,
   "image_size": 320
}
```

Error responses:

- `400` if `file` is missing.
- `400` if file name is empty.

## Inference Pipeline

1. Read uploaded image bytes and convert to RGB.
2. Resize to `320 x 320`.
3. Convert to tensor and normalize to `[0, 1]`.
4. Run SSD inference in evaluation mode.
5. Filter detections by `SCORE_THRESH`.
6. Draw boxes/labels using Matplotlib.
7. Return structured JSON plus an annotated image preview.

## Notes for Model Switching

To use a different trained model (`model1` or `model2`):

1. Set `OUTPUT_DIR` to that folder.
2. Ensure `best_model.pth` and `classes.json` match each other.
3. Restart the Flask service.

## Troubleshooting

- `FileNotFoundError` for classes or weights:
   - verify `OUTPUT_DIR` path and required files.
- Label mismatch or wrong predictions:
   - ensure weights and `classes.json` come from the same training run.
- `TemplateNotFound` on `/`:
   - add `templates/index.html`, or skip `/` and use `POST /predict`.
- CUDA memory issues:
   - force CPU by setting `DEVICE = 'cpu'`.

## Intended Use

This backend is intended for research and educational use in emotion recognition workflows.
