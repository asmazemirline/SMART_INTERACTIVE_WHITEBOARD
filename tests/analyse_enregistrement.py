"""analyse_enregistrement.py - analyse HORS LIGNE des images enregistrees par test_main_cvzone.py.

    python tests/analyse_enregistrement.py tests/enregistrements/main_2026-12-12_141021

Pour chaque image : CVZone (reglages de cvzone_version.py) trouve-t-il la main ? Affiche
  - le pourcentage d'images ou la main est trouvee,
  - une frise (# = main trouvee, . = ratee) pour voir A QUEL MOMENT du test ca rate,
  - la taille de la main trouvee en pixels (en dessous de ~40 px, la detection devient difficile).
C'est cette analyse qui a montre, le 12/12, que la main ouverte face au telephone est trouvee
et que le poing ferme avec l'index tendu, vu de cote, ne l'est presque jamais.
"""
import glob
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TRACKING = os.path.join(HERE, "..", "pointer_tracking")
folder = os.path.abspath(sys.argv[1])
os.chdir(TRACKING)                  # hand_landmarker.task
from cvzone.HandTrackingModule import HandDetector

files = sorted(glob.glob(os.path.join(folder, "*.jpg")))
if not files:
    sys.exit("aucune image .jpg dans " + folder)
detector = HandDetector(maxHands=1, detectionCon=0.5, minTrackCon=0.5)   # comme cvzone_version.py
line, sizes = "", []
for f in files:
    hands, _ = detector.findHands(cv2.imread(f), draw=False, flipType=False)
    line += "#" if hands else "."
    if hands:
        _, _, w, h = hands[0]["bbox"]
        sizes.append(max(w, h))
n = len(files)
print("images : %d   main trouvee : %d (%d %%)" % (n, len(sizes), 100 * len(sizes) // n))
print("frise (1 caractere = 1 image enregistree, # = main trouvee) :")
for i in range(0, n, 60):
    print("  %4d %s" % (i, line[i:i + 60]))
if sizes:
    print("taille de la main trouvee (px) : min %d, mediane %d, max %d"
          % (min(sizes), np.median(sizes), max(sizes)))
sys.stdout.flush()
os._exit(0)
