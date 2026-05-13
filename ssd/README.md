# SSD MobileNet V3 Object Detection (Flask App)

A Flask web application that serves a fine-tuned **SSDLite320 MobileNet V3 Large** object detection model. Upload an image through the browser and get back the same image annotated with detected bounding boxes, class labels, and confidence scores.

## Features

- Pre-loaded PyTorch / torchvision detection model (`ssdlite320_mobilenet_v3_large`)
- Custom classification head rebuilt for your own class set
- Simple upload form (`/`) and JSON-friendly prediction endpoint (`/predict`)
- Results rendered as a base64-embedded Matplotlib visualization
- Automatic GPU usage when CUDA is available, falls back to CPU

## Project Structure

```
SSd_mobilnet V3/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── model/
│   ├── best_model.pth     # Trained model weights
│   └── classes.json       # List of class names
├── templates/
│   ├── index.html         # Upload form
│   └── results.html       # Detection results page
└── venv/                  # (optional) virtual environment
```

## Requirements

- Python 3.8+
- (Optional) NVIDIA GPU with CUDA for faster inference

Python dependencies (see [requirements.txt](./requirements.txt)):

- numpy
- torch
- torchvision
- Pillow
- Flask
- matplotlib

## Installation

1. Clone or download the repository.

2. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   > For CUDA-enabled PyTorch, install the matching build from https://pytorch.org/ first.

## Required Files

Before running, make sure the `model/` folder contains:

- `best_model.pth` — your trained SSDLite weights
- `classes.json` — a JSON list of class names, e.g.

  ```json
  ["__background__", "cat", "dog", "person"]
  ```

You also need two templates under `templates/`:

- `index.html` — a form that POSTs a file field named `file` to `/predict`
- `results.html` — displays `image_data` (base64 PNG) and `predictions`

## Configuration

Edit the constants at the top of [app.py](./app.py):

| Name           | Default                        | Purpose                                    |
| -------------- | ------------------------------ | ------------------------------------------ |
| `OUTPUT_DIR`   | `./model`                      | Folder containing weights and classes.json |
| `IMG_SIZE`     | `320`                          | Input resolution fed to the model          |
| `DEVICE`       | `cuda` if available else `cpu` | Inference device                           |
| `SCORE_THRESH` | `0.4`                          | Minimum confidence for a detection         |

## Running the App

```bash
python app.py
```

The server starts on `http://0.0.0.0:5000`. Open `http://localhost:5000` in your browser.

## Usage

### Web UI

1. Visit `/`.
2. Choose an image file.
3. Submit the form; the annotated image and per-detection scores are shown on the results page.

### HTTP API

Send a `multipart/form-data` POST to `/predict` with a file field named `file`:

```bash
curl -X POST -F "file=@path/to/image.jpg" http://localhost:5000/predict
```

The response is the rendered `results.html` page (HTML). Error cases return JSON:

```json
{ "error": "No file part" }
```

## How It Works

1. Loads `ssdlite320_mobilenet_v3_large` with no weights, then rebuilds `SSDLiteClassificationHead` for `NUM_CLASSES` derived from `classes.json`.
2. Loads the fine-tuned weights from `best_model.pth` and switches the model to eval mode.
3. On `/predict`, the uploaded image is resized to `IMG_SIZE`, normalized, and converted to a tensor batch.
4. Detections with `score > SCORE_THRESH` are drawn with Matplotlib patches, then the figure is encoded as base64 PNG and rendered inline.

## Troubleshooting

- **`FileNotFoundError: ./model/classes.json`** — create the `model/` folder and add `classes.json` + `best_model.pth`.
- **CUDA out of memory** — run on CPU by setting `DEVICE = 'cpu'`.
- **Template not found** — ensure `templates/index.html` and `templates/results.html` exist.
- **Slow first request** — the model loads at startup; subsequent requests are much faster.

## License

This project is provided as-is for educational and research purposes.
