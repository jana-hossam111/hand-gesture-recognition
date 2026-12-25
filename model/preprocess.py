import numpy as np

def normalize(landmarks, width, height):
    pts = np.array([[p.x * width, p.y * height] for p in landmarks])
    pts -= pts[0]
    pts /= np.abs(pts).max()
    return pts.flatten()