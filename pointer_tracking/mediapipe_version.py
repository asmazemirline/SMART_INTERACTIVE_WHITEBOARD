import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import urllib.request
from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import mediapipe as mp

from camera_source import Camera
from board_mapping import board_point, StatusLog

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
        board_width=1280, board_height=720, flip=True,
        calibrator=None):
    ensure_model()
    detector = create_detector()

    # camera_index : 0 (webcam USB) ou IP / URL d'IP Webcam (voir camera_source.py)
    cap = Camera(camera_index, frame_width, frame_height)

    if not cap.isOpened():
        print("Erreur : impossible d'ouvrir la caméra.")
        hub.push_lost()
        return

    log_status = StatusLog()
    print("MediaPipe : suivi du pointeur démarré.")
    timestamp_ms = 0

    try:
        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                hub.push_lost()      # pas d'image (coupure Wi-Fi...) : on réessaie
                continue

            if flip:
                frame = cv2.flip(frame, 1)
            if calibrator is not None:           # bords de l'écran (voir edge_tracker.py)
                calibrator.update(frame)
                log_status(calibrator)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp_ms += 33
            result = detector.detect_for_video(mp_image, timestamp_ms)

            if result.hand_landmarks:
                tip = result.hand_landmarks[0][8]
                if calibrator is not None:
                    fh, fw = frame.shape[:2]
                    p = board_point(calibrator, tip.x * fw, tip.y * fh, board_width, board_height)
                    if p is None:                # tableau pas encore trouvé
                        hub.push_lost()
                        continue
                    x_board, y_board = p
                else:
                    x_board = max(0, min(int(tip.x * board_width), board_width - 1))
                    y_board = max(0, min(int(tip.y * board_height), board_height - 1))
                hub.push_pointer(x_board, y_board)
            else:
                hub.push_lost()
    finally:
        cap.release()
        detector.close()
        print("MediaPipe : suivi du pointeur arrêté.")