"""tracker.py - lance le suivi du pointeur (appelé par main.py --source external).

Caméra :  python main.py --source external --camera 192.168.1.20     (téléphone / IP Webcam)
          python main.py --source external --camera 0                (webcam USB)
          ou variable d'environnement  CAMERA=192.168.1.20

Calibration : la caméra retrouve elle-même les 4 bords de l'écran / du tableau (edge_tracker.py)
et le bout du doigt est converti dans le repère 1280 x 720 de la plateforme.
Touche G dans la fenêtre de la plateforme : geler / reprendre la calibration.
"""
# -------------------------------------------------------------------------------------------------
# Qui fait quoi :  suivi du doigt = cvzone_version.py (Asma) ; plateforme = Yuba ;
#                  calibration = edge_tracker.py + CalibrationWorker (board_mapping.py) + les reglages
#                  CALIBRATION ci-dessous.
# -------------------------------------------------------------------------------------------------
import importlib
import os
import sys
import threading
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "pointer_tracking")))

from camera_source import resolve_source

# Suivi du doigt utilise : CVZone (version de l'equipe, travail d'Asma), utilise tel quel.
BACKEND = "cvzone"        # "tasks" = hand_tracking.py (defaut) ; "cvzone" / "mediapipe" = versions d'origine
BACKENDS = {"tasks": "hand_tracking", "cvzone": "cvzone_version", "mediapipe": "mediapipe_version"}
SMOOTH = False            # filtre One Euro + perte confirmee (board_mapping.PointerFilter), tous backends
# ================= REGLAGES CALIBRATION =================
# TV_OVERSCAN : beaucoup de teles coupent un peu les bords de l'image ("overscan"). La camera voit
# les bords de ce qui reste : on corrige de cette quantite pour que le pointeur tombe juste.
TV_OVERSCAN = 0.017       # part de l'image que la TELE coupe de CHAQUE cote (overscan) : 1,7 % mesure sur
                          # la tele des essais du 10/12. 0 pour un projecteur, un moniteur, ou une tele
                          # reglee en "Just Scan" / "Screen Fit" / "Pixel pour pixel".

# AUTO_FREEZE = False : calibration TEMPS REEL permanente (suit la camera si on la bouge).
# Touche G dans la fenetre de la plateforme = geler / degeler a la main.
AUTO_FREEZE = False       # False = calibration temps réel en continu ; G = geler / dégeler à la main
CALIBRATE = True          # False = ancien mode (l'image caméra entière = le tableau)
                          # (la calibration se gèle seule dès que 3 mesures concordent ; G = reprendre)
FLIP = None               # None = auto : miroir pour une webcam USB sans calibration, sinon aucun

stop_event = threading.Event()
calibrator = None


# Ou est l'image de la plateforme dans la partie VISIBLE de la tele (en tenant compte de l'overscan).
def visible_rect(image_rect, overscan):
    """image_rect in fractions of the screen SIGNAL -> fractions of the VISIBLE screen (a TV in
    overscan cuts `overscan` of the picture on each side; the camera only sees what is left)."""
    if not overscan:
        return image_rect
    k = 1 - 2 * overscan
    return tuple((v - overscan) / k for v in (image_rect or (0.0, 0.0, 1.0, 1.0)))


# DEMARRAGE (appele par main.py) : cree la calibration, puis lance le suivi du doigt en lui donnant
# la calibration (parametre calibrator=).
def start(hub, camera=None, board_size=(1280, 720), screen_aspect=16 / 9, image_rect=None):
    """screen_aspect: real width / height of the screen; image_rect: where the platform image is
    on the screen, in fractions (x0, y0, x1, y1). Both measured by main.py in full screen."""
    global calibrator
    source = resolve_source(camera)
    if CALIBRATE:
        from edge_tracker import BoardCalibrator
        from board_mapping import CalibrationWorker
        # la calibration : mesure des bords (BoardCalibrator, edge_tracker.py) dans un processus a part
        # (CalibrationWorker, board_mapping.py). tolerance=2.0 : on garde le dernier H 2 s si l'ecran
        # n'est plus vu (ex. bras devant). screen_aspect / image_rect : mesures par main.py en plein ecran.
        calibrator = CalibrationWorker(BoardCalibrator(board_size=board_size, tolerance=2.0,
                                                       screen_aspect=screen_aspect,
                                                       image_rect=visible_rect(image_rect, TV_OVERSCAN)),
                                       auto=AUTO_FREEZE)
    # avec la calibration, la géométrie est corrigée par l'homographie : jamais de miroir
    flip = (isinstance(source, int) and not CALIBRATE) if FLIP is None else FLIP

    backend = importlib.import_module(BACKENDS[BACKEND])
    if SMOOTH:
        from board_mapping import PointerFilter
        hub = PointerFilter(hub)
    print("Suivi du pointeur :", BACKENDS[BACKEND] + ".py", "(filtre One Euro)" if SMOOTH else "")

    threading.Thread(target=_supervise, args=(backend.run, hub, source, flip), daemon=True).start()


def _supervise(run, hub, source, flip):
    """Runs the backend; if it crashes (a bad frame, a library error...), prints why and starts it
    again, instead of leaving the pointer dead until the platform is restarted."""
    while not stop_event.is_set():
        try:
            run(hub, stop_event, source, 1280, 720, flip=flip, calibrator=calibrator)
            return                         # normal end: stop_event, or the camera could not open
        except Exception:
            traceback.print_exc()
            print("Suivi du pointeur : erreur, redemarrage dans 2 s")
            hub.push_lost()
            stop_event.wait(2.0)


# TOUCHE G (appelee par main.py).
def toggle_freeze():
    """Touche G : gèle / reprend la calibration (ex. après avoir déplacé le téléphone)."""
    if calibrator is not None:
        calibrator.toggle_freeze()
        print("Calibration :", calibrator.status()[0])
