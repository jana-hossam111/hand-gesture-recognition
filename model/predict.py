import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from model.preprocess import normalize

model = joblib.load("model/gesture.pkl")
detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    num_hands=1))

def inference(image):
    rgb = np.array(image.convert("RGB"))
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.hand_landmarks:
        return None
    h, w = rgb.shape[:2]
    features = normalize(result.hand_landmarks[0], w, h)
    probs = model.predict_proba([features])[0]
    best = probs.argmax()
    return model.classes_[best], float(probs[best]), result.hand_landmarks[0]