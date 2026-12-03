import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import urllib.request
from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import mediapipe as mp

MODEL_PATH = Path(__file__).parent / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def ensure_model():
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 0:
        return
    print("[INFO] Downloading hand landmarker model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def create_detector():
    base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def run(hub, stop_event, camera_index=0, frame_width=960, frame_height=540,
        board_width=1280, board_height=720):
    ensure_model()
    detector = create_detector()

    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)

    if not cap.isOpened():
        print("Erreur : impossible d'ouvrir la caméra.")
        hub.push_lost()
        return

    print("MediaPipe : suivi du pointeur démarré.")
    timestamp_ms = 0

    try:
        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                print("Erreur : lecture caméra impossible.")
                hub.push_lost()
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp_ms += 33
            result = detector.detect_for_video(mp_image, timestamp_ms)

            if result.hand_landmarks:
                tip = result.hand_landmarks[0][8]
                x_board = max(0, min(int(tip.x * board_width), board_width - 1))
                y_board = max(0, min(int(tip.y * board_height), board_height - 1))
                hub.push_pointer(x_board, y_board)
            else:
                hub.push_lost()
    finally:
        cap.release()
        detector.close()
        print("MediaPipe : suivi du pointeur arrêté.")