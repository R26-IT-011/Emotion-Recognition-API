import os
from flask import Flask, request, jsonify
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from torchvision import transforms
from PIL import Image
import io

# 1. Define the EmotionCNN model (copied from cell TC4ABZRXH2lG)
class EmotionCNN(nn.Module):
    def __init__(self, num_classes=6): # Adjusted num_classes based on current class_names
        super(EmotionCNN, self).__init__()

        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)

        self.fc1 = nn.Linear(128 * 6 * 6, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))

        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)

        return x

# 2. Define the transformation for inference
inference_transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# 3. Load the pre-trained model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes_model = 6 # Based on the class_names below
model = EmotionCNN(num_classes=num_classes_model).to(device)
model_path = "./emotion_model.pth"
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval() # Set model to evaluation mode

# 4. Define class names (copied from cell in19eJMgqI3E)
class_names = ["anger", "fear", "happy", "neutral", "sad", "suprise"]

# 5. Load Haar Cascade for face detection (copied from cell Rw1gasf5pv4c)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# 6. Define the prediction function (modified for Flask input)
def predict_emotion_from_image_data(image_data):
    try:
        # Decode image data
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            return {"error": "Could not decode image. Ensure it's a valid image file."}, 400

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5
        )

        if len(faces) == 0:
            return {"emotion": "No face detected", "confidence": None}, 200

        (x, y, w, h) = faces[0] # Take the first detected face
        face_roi = gray[y:y+h, x:x+w]

        # Apply transformations for the model
        face_pil = Image.fromarray(face_roi) # Convert numpy array to PIL Image for transforms
        face_tensor = inference_transform(face_pil).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(face_tensor)
            probs = torch.softmax(output, dim=1)
            confidence, label = torch.max(probs, 1)

        predicted_emotion = class_names[label.item()]
        predicted_confidence = float(confidence.item())

        return {"emotion": predicted_emotion, "confidence": predicted_confidence}, 200

    except Exception as e:
        return {"error": str(e)}, 500

# 7. Create Flask app instance
app = Flask(__name__)

# 8. Define a route for emotion prediction
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file part in the request. Please upload an image file under the 'file' key."}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file. Please upload an image file."}), 400
    if file:
        image_data = file.read()
        prediction_result, status_code = predict_emotion_from_image_data(image_data)
        return jsonify(prediction_result), status_code

# 9. Run the Flask app
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)
