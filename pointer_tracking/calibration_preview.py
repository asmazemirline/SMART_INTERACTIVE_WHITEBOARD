"""calibration_preview.py - verifier que la camera retrouve bien l'ecran / le tableau.

    python calibration_preview.py 192.168.1.20        (telephone)      q = quitter, g = geler/reprendre

Affiche l'image de la camera avec le cadre detecte (vert = OK) et l'etat de la calibration.
Lancer la plateforme en plein ecran avant (l'image affichee doit remplir tout l'ecran).
"""
import sys

import cv2
import numpy as np

from camera_source import Camera
from edge_tracker import BoardCalibrator

cam = Camera(sys.argv[1] if len(sys.argv) > 1 else None)
cal = BoardCalibrator((1280, 720))
print("Source :", cam.source)
while cam.isOpened():
    ok, frame = cam.read()
    if not ok:
        continue
    cal.update(frame)
    text, color = cal.status()
    if cal.corners is not None:
        cv2.polylines(frame, [cal.corners.astype(np.int32)], True, color, 3)
    cv2.putText(frame, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.imshow("calibration (q = quit, g = freeze)", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("g"):
        cal.toggle_freeze()
cam.release()
cv2.destroyAllWindows()
