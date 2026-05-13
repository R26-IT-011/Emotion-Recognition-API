import io
import json
import os
import numpy as np
import torch
import torchvision
from PIL import Image
from flask import Flask, request, render_template, jsonify
from flask_cors import CORS
from torchvision.models.mobilenetv3 import mobilenet_v3_large
from torchvision.models.detection.ssd import SSD
from torchvision.models.detection.ssdlite import (
    SSDLiteHead,
    SSDLiteClassificationHead,
    _mobilenet_extractor,
)
from torchvision.models.detection.anchor_utils import DefaultBoxGenerator
from torchvision.models.detection import _utils as det_utils
from functools import partial
import matplotlib.patches as patches
import matplotlib.pyplot as plt


# --- Configuration (Copied from Step 4 and 8 for standalone execution) ---
# Ensure these match your training configuration
OUTPUT_DIR    = './smodel'
IMG_SIZE      = 320
DEVICE        = 'cuda' if torch.cuda.is_available() else 'cpu'
SCORE_THRESH  = 0.4 # Minimum score to consider a detection for display

# --- Load Class Names ---
classes_json_path = os.path.join(OUTPUT_DIR, 'classes.json')
with open(classes_json_path, 'r') as f:
    CLASS_NAMES = json.load(f)
NUM_CLASSES = len(CLASS_NAMES)
print(f"Loaded classes: {CLASS_NAMES}")

# --- Load Model ---
# IMPORTANT: The training checkpoint was produced with `reduced_tail=True`
# (the SSDLite variant of MobileNet V3 Large). We must rebuild the exact same
# architecture here, otherwise `load_state_dict` will raise shape mismatches
# (e.g. 80 vs 160, 480 vs 960 channels in the final inverted-residual blocks).
norm_layer = partial(torch.nn.BatchNorm2d, eps=0.001, momentum=0.03)

backbone_net = mobilenet_v3_large(
    weights=None,
    reduced_tail=True,
    norm_layer=norm_layer,
)
backbone = _mobilenet_extractor(
    backbone_net,
    trainable_layers=6,
    norm_layer=norm_layer,
)

anchor_generator = DefaultBoxGenerator(
    [[2, 3] for _ in range(6)], min_ratio=0.2, max_ratio=0.95
)

out_channels = det_utils.retrieve_out_channels(backbone, (IMG_SIZE, IMG_SIZE))
num_anchors = anchor_generator.num_anchors_per_location()
assert len(out_channels) == len(anchor_generator.aspect_ratios)

model = SSD(
    backbone,
    anchor_generator,
    (IMG_SIZE, IMG_SIZE),
    NUM_CLASSES,
    head=SSDLiteHead(out_channels, num_anchors, NUM_CLASSES, norm_layer),
)

# Load the trained weights
model_path = os.path.join(OUTPUT_DIR, 'best_model.pth')
model.load_state_dict(torch.load(model_path, map_location=DEVICE))
model.to(DEVICE)
model.eval() # Set model to evaluation mode
print("Model loaded successfully!")

# --- Flask Application ---
app = Flask(__name__)
CORS(app)

# Preprocessing function for incoming images
def preprocess_image(image_bytes):
    img_pil = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    # Resize directly to IMG_SIZE for consistent input to the model
    img_rs  = img_pil.resize((IMG_SIZE, IMG_SIZE))
    img_np  = np.array(img_rs)
    # Convert to PyTorch tensor and normalize
    tensor  = torch.from_numpy(img_np).permute(2,0,1).float() / 255.0
    return tensor.unsqueeze(0).to(DEVICE) # Add batch dimension and move to device

# Prediction function
def predict_image(image_tensor):
    with torch.no_grad():
        prediction = model(image_tensor)[0] # Get prediction for the single image

    boxes   = prediction['boxes'].cpu().numpy()
    labels  = prediction['labels'].cpu().numpy()
    scores  = prediction['scores'].cpu().numpy()

    results = []
    for box, label, score in zip(boxes, labels, scores):
        if score > SCORE_THRESH:
            results.append({
                'box': box.tolist(), # [x1, y1, x2, y2]
                'label': CLASS_NAMES[label],
                'score': float(score)
            })
    return results

# Home page route: serves the image upload form
@app.route('/')
def home():
    return render_template('index.html')

# Prediction route: handles image upload and returns a JSON response
# containing the annotated image (base64-encoded PNG) plus the raw predictions.
@app.route('/predict', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    image_bytes = file.read()
    tensor_image = preprocess_image(image_bytes)
    predictions  = predict_image(tensor_image)

    # Recreate the resized input image so boxes align with the model's coordinate space
    img_pil = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img_rs  = img_pil.resize((IMG_SIZE, IMG_SIZE))
    img_np  = np.array(img_rs)

    fig, ax = plt.subplots(1, figsize=(7, 6))
    ax.imshow(img_np)
    ax.axis('off')

    COLORS = plt.cm.Set1.colors

    det_count = 0
    for p in predictions:
        det_count += 1
        x1, y1, x2, y2 = p['box']
        label = p['label']
        score = p['score']

        color_idx = CLASS_NAMES.index(label)
        if '__background__' in CLASS_NAMES:
            color_idx -= 1
            if color_idx < 0:
                color_idx = 0
        color = COLORS[color_idx % len(COLORS)]

        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                       linewidth=2, edgecolor=color, facecolor='none'))
        ax.text(x1, max(y1 - 5, 0),
                f'{label}: {score:.2f}',
                color='white', fontsize=10,
                bbox=dict(facecolor=color, alpha=0.75, pad=2))

    plt.title(f'Detected Objects ({det_count})')
    plt.tight_layout()

    # Encode the annotated figure as a base64 PNG string
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    buf.seek(0)
    plt.close(fig)

    import base64
    encoded_image = base64.b64encode(buf.getvalue()).decode('utf-8')

    # Return a single JSON object containing the annotated image and predictions
    return jsonify({
        'image': encoded_image,          # base64-encoded PNG of the annotated image
        'image_mime': 'image/png',
        'detections': predictions,       # list of {box, label, score}
        'detection_count': det_count,
        'score_threshold': SCORE_THRESH,
        'image_size': IMG_SIZE,
    })

# Run the Flask application with ngrok for public access
# 9. Run the Flask app
if __name__ == '__main__':

    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)
