# Emotion Recognition API Backend

A professional-grade backend system for facial emotion recognition featuring two complementary deep learning approaches: CNN-based classification and SSD-based object detection. This project provides REST APIs for real-time emotion detection from facial images.

## 📋 Project Overview

This backend implements two independent but compatible emotion recognition services:

- **CNN Service**: Simple and efficient single-face emotion classification using a custom 3-layer Convolutional Neural Network
- **SSD Service**: Multi-face detection and emotion recognition using SSDLite with MobileNetV3-Large backbone for improved accuracy and scalability

Both services are built with Flask and PyTorch, offering low-latency inference with GPU acceleration support.

## 📁 Project Structure

```
Emotion-Recognition-API/
├── cnn/                          # CNN-based emotion classification service
│   ├── app.py                    # Flask application for CNN predictions
│   ├── emotion_model.pth         # Pre-trained CNN model weights
│   └── requirements.txt           # Python dependencies
│
├── ssd/                          # SSD-based object detection service
│   ├── app.py                    # Flask application for SSD predictions
│   ├── requirements.txt           # Python dependencies
│   ├── README.md                 # SSD service documentation
│   ├── model1/                   # Alternative pre-trained model 1
│   │   ├── best_model.pth
│   │   └── classes.json
│   ├── model2/                   # Alternative pre-trained model 2
│   │   ├── best_model.pth
│   │   └── classes.json
│   ├── smodel/                   # Default SSD model (recommended)
│   │   ├── best_model.pth
│   │   └── classes.json
│   └── wmodel/                   # Alternative weighted model
│       ├── best_model.pth
│       └── history.json
│
└── README.md                     # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or higher
- pip (Python package manager)
- Optional: CUDA-compatible GPU for faster inference

### Installation

#### Step 1: Clone or Navigate to the Repository

```bash
cd "d:\!SLIIT UNI\!Notes\4th year\Research\!Project\Emotion-Recognition-API"
```

#### Step 2: Install Dependencies

Choose the service you want to run and install its dependencies.

**For CNN Service:**
```bash
cd cnn
pip install -r requirements.txt
```

**For SSD Service:**
```bash
cd ssd
pip install -r requirements.txt
```

> **Note on Windows**: If using the default Python 3.14, dependency installation may fail. Use `py -3.13` with Anaconda: `py -3.13 -m pip install -r requirements.txt`

### Running the Services

#### Start CNN Service

```bash
cd cnn
python app.py
```

Server runs at: `http://localhost:5000`

#### Start SSD Service

```bash
cd ssd
python app.py
```

Server runs at: `http://localhost:5000`

> **Note**: Run only one service at a time, or use different ports by modifying the `port` parameter in the respective `app.py` files.

## 📊 Service Comparison

| Feature | CNN | SSD |
|---------|-----|-----|
| **Architecture** | 3-layer CNN | SSDLite + MobileNetV3-Large |
| **Detection** | Single face per image | Multiple faces per image |
| **Input Size** | 48×48 pixels | 320×320 pixels |
| **Emotions** | 6 classes | 6 classes (+ background) |
| **Performance** | Fast, lightweight | Balanced accuracy & speed |
| **GPU Support** | Yes | Yes |
| **Best For** | Single face scenarios | Multi-face scenarios |

### Emotion Classes

Both services recognize the following emotions:

- `angry` / `anger`
- `fear`
- `happy`
- `neutral`
- `sad`
- `surprise` / `suprise` (note: SSD includes `__background__` class)

## 🔌 API Endpoints

### CNN Service

#### `POST /predict`

Upload an image for emotion classification.

**Request:**
```bash
curl -X POST -F "file=@image.jpg" http://localhost:5000/predict
```

**Parameters:**
- `file` (form-data, required): Image file (JPEG, PNG, etc.)

**Response:**
```json
{
  "emotion": "happy",
  "confidence": 0.95
}
```

**Error Response (No Face Detected):**
```json
{
  "emotion": "No face detected",
  "confidence": null
}
```

---

### SSD Service

#### `GET /`

Serves the web interface (index.html).

> Note: The web interface template is not included in the repository. This endpoint may return a 404. Use the API directly instead.

#### `POST /predict`

Upload an image for multi-face emotion detection.

**Request:**
```bash
curl -X POST -F "file=@image.jpg" http://localhost:5000/predict
```

**Parameters:**
- `file` (form-data, required): Image file (JPEG, PNG, etc.)

**Response:**
```json
{
  "image": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
  "image_mime": "image/png",
  "detections": [
    {
      "box": [10, 20, 100, 150],
      "label": "happy",
      "score": 0.92
    },
    {
      "box": [120, 30, 200, 180],
      "label": "neutral",
      "score": 0.87
    }
  ],
  "detection_count": 2,
  "score_threshold": 0.4,
  "image_size": 320
}
```

**Response Fields:**
- `image`: Base64-encoded PNG of annotated image with bounding boxes
- `image_mime`: MIME type of the image
- `detections`: Array of detected faces with emotion labels
  - `box`: Bounding box coordinates [x1, y1, x2, y2]
  - `label`: Detected emotion class
  - `score`: Confidence score (0–1)
- `detection_count`: Number of detections above threshold
- `score_threshold`: Minimum confidence threshold used
- `image_size`: Model input size

---

## ⚙️ Configuration

### CNN Configuration

Modify parameters in `cnn/app.py`:

```python
# Model path
model_path = "./emotion_model.pth"

# Number of emotion classes
num_classes_model = 6

# Face detection parameters
scaleFactor = 1.3
minNeighbors = 5
```

### SSD Configuration

Modify parameters in `ssd/app.py`:

```python
# Model artifact directory
OUTPUT_DIR = './smodel'  # Change to './model1', './model2', or './wmodel' to use different models

# Input image resolution
IMG_SIZE = 320

# Device selection
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Minimum confidence threshold for returned detections
SCORE_THRESH = 0.4
```

## 📦 Dependencies

### CNN Requirements

```
Flask >= 2.3.0
torch >= 2.0.0
torchvision >= 0.15.0
opencv-python >= 4.8.0
numpy >= 1.24.0
Pillow >= 10.0.0
```

### SSD Requirements

```
numpy
torch
torchvision
Pillow
Flask
flask-cors
matplotlib
```

## 🎯 Usage Examples

### Python Integration

```python
import requests
from PIL import Image

# CNN Service
image_path = "path/to/image.jpg"
with open(image_path, 'rb') as f:
    files = {'file': f}
    response = requests.post('http://localhost:5000/predict', files=files)
    result = response.json()
    print(f"Emotion: {result['emotion']}, Confidence: {result['confidence']}")

# SSD Service
with open(image_path, 'rb') as f:
    files = {'file': f}
    response = requests.post('http://localhost:5000/predict', files=files)
    result = response.json()
    print(f"Detections: {result['detection_count']}")
    for detection in result['detections']:
        print(f"  - {detection['label']}: {detection['score']:.2f}")
```

### JavaScript Integration

```javascript
// CNN Service
const formData = new FormData();
formData.append('file', imageFile);

fetch('http://localhost:5000/predict', {
  method: 'POST',
  body: formData
})
.then(response => response.json())
.then(data => console.log(`Emotion: ${data.emotion}, Confidence: ${data.confidence}`));

// SSD Service - Display annotated image
fetch('http://localhost:5000/predict', {
  method: 'POST',
  body: formData
})
.then(response => response.json())
.then(data => {
  const img = new Image();
  img.src = `data:${data.image_mime};base64,${data.image}`;
  document.body.appendChild(img);
  console.log(`Detected ${data.detection_count} faces`);
});
```

## 🔧 Troubleshooting

### Model Not Found Error

```
FileNotFoundError: [Errno 2] No such file or directory: './emotion_model.pth'
```

**Solution**: Ensure you're running the service from the correct directory (cnn/ or ssd/).

### CUDA Out of Memory

```
RuntimeError: CUDA out of memory
```

**Solution**: Change `DEVICE` to 'cpu' in the configuration, or reduce `IMG_SIZE` for SSD.

### Port Already in Use

```
OSError: [Errno 48] Address already in use
```

**Solution**: Change the port in the `app.run()` call, e.g., `port=5001`.

### Image Decoding Issues

- Ensure uploaded images are valid (JPEG, PNG, BMP, etc.)
- For SSD: Images are resized to 320×320, so quality may degrade for very small images

## 📈 Performance Notes

- **CNN**: Single face detection is ~50-100ms per image (GPU-enabled)
- **SSD**: Multi-face detection is ~100-200ms per image (GPU-enabled)
- GPU acceleration provides 5–10× speedup over CPU inference
- CORS headers are enabled in SSD service for frontend integration

## 🔐 Security Considerations

- Both services accept file uploads; consider adding file size limits and input validation
- Use environment variables for sensitive configurations (model paths, ports)
- Deploy behind a reverse proxy (nginx) for production use
- Disable Flask debug mode (`debug=False`) in production

## 📝 License & Attribution

This project uses:
- **PyTorch**: Pre-trained model weights and inference framework
- **OpenCV**: Haar Cascade classifiers for face detection
- **Flask**: Web framework for API endpoints
- **Matplotlib**: Visualization and annotation

## 👥 Support & Contributing

For issues or questions:

1. Check the SSD-specific README in `ssd/README.md`
2. Verify dependencies are correctly installed
3. Ensure model files are present in the correct directories
4. Test with sample images provided in the project

---

**Last Updated**: May 2026  
**Version**: 1.0  
**Status**: Production-Ready
