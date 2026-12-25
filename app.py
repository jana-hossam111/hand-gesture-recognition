from collections import Counter, deque

import av
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_webrtc import webrtc_streamer

from model.predict import inference, model

# order of the hand points for each finger
FINGERS = [[0,1,2,3,4], [0,5,6,7,8], [5,9,10,11,12],
           [9,13,14,15,16], [13,17,18,19,20], [0,17]]

last_results = deque(maxlen=7)
memory = {"frame": 0, "hand": None}


def draw_hand(img, hand):
    h, w = img.shape[:2]
    points = np.array([(int(p.x * w), int(p.y * h)) for p in hand])
    for finger in FINGERS:
        cv2.polylines(img, [points[finger]], False, (255, 255, 255), 2)
    for x, y in points:
        cv2.circle(img, (int(x), int(y)), 4, (0, 0, 255), -1)


def pick_gesture():
    # show a gesture only if it appears in 4 of the last 7 results
    names = [name for name, _ in last_results]
    if not names:
        return "..."
    name, count = Counter(names).most_common(1)[0]
    if name is None or count < 4:
        return "..."
    score = np.mean([s for n, s in last_results if n == name])
    return f"{name} {score:.0%}"


def process_frame(frame):
    img = frame.to_ndarray(format="bgr24")
    memory["frame"] += 1

    # run the model on every third frame to make the video faster
    if memory["frame"] % 3 == 1:
        small = cv2.resize(img, None, fx=0.5, fy=0.5)
        result = inference(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
        memory["hand"] = result[2] if result else None
        if result and result[1] >= 0.7:
            last_results.append((result[0], result[1]))
        else:
            last_results.append((None, 0))

    if memory["hand"]:
        draw_hand(img, memory["hand"])
    cv2.putText(img, pick_gesture(), (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    return av.VideoFrame.from_ndarray(img, format="bgr24")


st.title("Hand Gesture Recognition")
st.write("Supported gestures: " + ", ".join(model.classes_))

source = st.radio("Input", ["Live", "Camera", "Upload"])
if source == "Live":
    webrtc_streamer(
        key="gesture",
        video_frame_callback=process_frame,
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        media_stream_constraints={
            "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
            "audio": False},
        async_processing=True)
else:
    if source == "Camera":
        file = st.camera_input("Take a photo")
    else:
        file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if file:
        image = Image.open(file)
        st.image(image)
        result = inference(image)
        if result is None:
            st.warning("No hand detected")
        elif result[1] < 0.7:
            st.warning("Not sure, try again")
        else:
            st.success(f"{result[0]} ({result[1]:.1%})")