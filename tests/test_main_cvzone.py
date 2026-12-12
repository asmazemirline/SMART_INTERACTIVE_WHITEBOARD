"""test_main_cvzone.py - CVZone (le suivi du doigt d'Asma, utilise tel quel) voit-il la main ?
Rien d'autre : ni plateforme, ni calibration. Outil de test, ne modifie aucun fichier du projet.

    python tests/test_main_cvzone.py 192.168.100.6               (IP affichee par DroidCam)
    python tests/test_main_cvzone.py 192.168.100.6 --enregistrer (+ enregistre des images dans
                                                                  tests/enregistrements/ pour analyse_enregistrement.py)

Shows the phone image with the hand box, the index tip (red dot), the share of the last 30 images
where a hand was found, and the images per second. q = quit (in the window).
"""
import os
import sys
import time
from collections import deque

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
TRACKING = os.path.join(HERE, "..", "pointer_tracking")
sys.path.insert(0, TRACKING)
os.chdir(TRACKING)                  # CVZone charge hand_landmarker.task depuis le dossier courant

from cvzone.HandTrackingModule import HandDetector
from camera_source import Camera

arg = sys.argv[1] if len(sys.argv) > 1 else "0"
if arg.count(".") == 3 and ":" not in arg:
    arg = "http://%s:4747/video" % arg                 # DroidCam
cam = Camera(arg)
save_dir = None
if "--enregistrer" in sys.argv:
    save_dir = os.path.join(HERE, "enregistrements", time.strftime("main_%Y-%m-%d_%H%M%S"))
    os.makedirs(save_dir)
    print("Enregistrement de 1 image sur 3 (max 300) dans", save_dir)
n_img = n_saved = 0
last_print = time.perf_counter()
print("Source :", cam.source)
detector = HandDetector(maxHands=1, detectionCon=0.5, minTrackCon=0.5)   # same as cvzone_version.py
seen, times = deque(maxlen=30), deque(maxlen=30)
while cam.isOpened():
    ok, frame = cam.read()
    if not ok:
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        continue
    n_img += 1
    if save_dir and n_img % 3 == 0 and n_saved < 300:
        cv2.imwrite(os.path.join(save_dir, "img_%04d.jpg" % n_img), frame)   # raw image, before drawing
        n_saved += 1
    hands, frame = detector.findHands(frame, draw=True, flipType=False)
    seen.append(bool(hands))
    times.append(time.perf_counter())
    if hands:
        x, y = hands[0]["lmList"][8][:2]                # index fingertip, as in cvzone_version.py
        cv2.circle(frame, (x, y), 9, (0, 0, 255), -1)
        cv2.putText(frame, "index : %d, %d" % (x, y), (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 0
    txt = "main trouvee : %d %% des 30 dernieres images   |   %.0f images/s" % (100 * sum(seen) / len(seen), fps)
    cv2.putText(frame, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if hands else (0, 0, 255), 2)
    if time.perf_counter() - last_print > 2:
        last_print = time.perf_counter()
        print(txt + ("   (%d images enregistrees)" % n_saved if save_dir else ""))
    cv2.imshow("test CVZone (q = quitter)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cam.release()
cv2.destroyAllWindows()
sys.stdout.flush()
os._exit(0)                         # evite le "core dumped" de MediaPipe a la sortie
