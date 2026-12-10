"""tracker.py - lance le suivi du pointeur (appelé par main.py --source external).

Caméra :  python main.py --source external --camera 192.168.1.20     (téléphone / IP Webcam)
          python main.py --source external --camera 0                (webcam USB)
          ou variable d'environnement  CAMERA=192.168.1.20

Calibration : la caméra retrouve elle-même les 4 bords de l'écran / du tableau (edge_tracker.py)
et le bout du doigt est converti dans le repère 1280 x 720 de la plateforme.
Touche G dans la fenêtre de la plateforme : geler / reprendre la calibration.
"""
import os
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "pointer_tracking")))

from camera_source import resolve_source

BACKEND = "cvzone"        # "cvzone" ou "mediapipe"
CALIBRATE = True          # False = ancien mode (l'image caméra entière = le tableau)
                          # (la calibration se gèle seule dès que 3 mesures concordent ; G = reprendre)
FLIP = None               # None = auto : miroir pour une webcam USB sans calibration, sinon aucun

stop_event = threading.Event()
calibrator = None


def start(hub, camera=None, board_size=(1280, 720)):
    global calibrator
    source = resolve_source(camera)
    if CALIBRATE:
        from edge_tracker import BoardCalibrator
        from board_mapping import CalibrationWorker
        calibrator = CalibrationWorker(BoardCalibrator(board_size=board_size, tolerance=2.0))
    # avec la calibration, la géométrie est corrigée par l'homographie : jamais de miroir
    flip = (isinstance(source, int) and not CALIBRATE) if FLIP is None else FLIP

    if BACKEND == "mediapipe":
        import mediapipe_version as backend
    else:
        import cvzone_version as backend

    threading.Thread(
        target=backend.run,
        args=(hub, stop_event, source, 1280, 720),
        kwargs={"flip": flip, "calibrator": calibrator},
        daemon=True,
    ).start()


def toggle_freeze():
    """Touche G : gèle / reprend la calibration (ex. après avoir déplacé le téléphone)."""
    if calibrator is not None:
        calibrator.toggle_freeze()
        print("Calibration :", calibrator.status()[0])
