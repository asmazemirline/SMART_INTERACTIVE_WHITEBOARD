import sys
import threading
import os
#
HERE = os.path.dirname(os.path.abspath(__file__))
POINTER_PATH = os.path.abspath(
    os.path.join(HERE, "..", "pointer_tracking")
)
sys.path.insert(0, POINTER_PATH)

import cvzone_version #a mettre en com pour tester mediapipe

stop_event = threading.Event()

#enlever ce com pour tester mediapipe
"""
import mediapipe_version as backend 

def start(hub):
    threading.Thread(
        target=backend.run,
        args=(hub, stop_event,0, 1280, 720),
        daemon=True,
    ).start()
"""

#a mettre en com pour tester mediapipe
def start(hub):
    threading.Thread(
        target=cvzone_version.run,
        args=(hub, stop_event, 0, 1280, 720),
        daemon=True,
    ).start()