# =====================================================================================================
# board_mapping.py  -  le lien entre la CALIBRATION et le SUIVI DU DOIGT
# =====================================================================================================
# Ce fichier contient :
#   - board_point / StatusLog : 2 petites aides appelees par le suivi du doigt (cvzone_version.py,
#     travail d'Asma) : convertir le doigt camera -> plateforme, afficher l'etat de la calibration ;
#   - CalibrationWorker (PARTIE CALIBRATION) : fait tourner la mesure de l'ecran (edge_tracker.py)
#     dans un processus a part, en temps reel, avec la touche G pour geler / degeler ;
#   - debug_view : la fenetre de controle "Camera (controle)" sur le PC (option --vue-camera) ;
#   - OneEuro / PointerFilter : filtre de lissage du pointeur. NON UTILISE en ce moment
#     (SMOOTH = False dans plateforme/tracker.py) : le suivi du doigt d'Asma est utilise tel quel.
# =====================================================================================================
"""board_mapping.py - small helpers shared by the pointer trackers (cvzone / mediapipe)."""


# DOIGT camera -> POINTEUR plateforme. Appele par le suivi du doigt a chaque image ou une main est vue.
# Le doigt hors de l'ecran est ramene sur le bord le plus proche.
def board_point(calibrator, x, y, board_w=1280, board_h=720):
    """Fingertip in camera pixels -> board pixels through the calibration.
    None while the board has not been found yet. A finger outside the board is kept on its edge.
    Floats (sub-pixel): 1 camera pixel is 2-3 board pixels, rounding here made the pointer step."""
    pt = calibrator.to_board([(x, y)])
    if pt is None:
        return None
    return (float(max(0, min(pt[0][0], board_w - 1))),
            float(max(0, min(pt[0][1], board_h - 1))))


# Affiche "Calibration : TRACKING ..." dans le terminal, seulement quand l'etat change.
class StatusLog:
    """Prints the calibration state only when it changes (TRACKING / HELD / FROZEN / LOST ...)."""

    def __init__(self):
        self._last = None

    def __call__(self, calibrator):
        text, _ = calibrator.status()
        key = text.split(" ")[0]
        if key != self._last:
            self._last = key
            print("Calibration :", text)


import multiprocessing
import os
import threading
import time

from edge_tracker import corner_gap


# -------------------------------------------------------------------------------------------------
# PARTIE CALIBRATION EN TEMPS REEL
# -------------------------------------------------------------------------------------------------
# Pourquoi un processus a part ? Mesurer l'ecran prend ~80 ms par image. Si on le faisait dans le
# meme programme que le suivi du doigt, le pointeur ralentirait (Python ne fait vraiment qu'une
# chose a la fois dans un meme processus). Donc :
#    suivi du doigt (rapide, chaque image)  --image-->  processus de calibration (lent)
#    suivi du doigt  <--coins de l'ecran--  processus de calibration
# Le suivi du doigt n'attend jamais : il utilise toujours le dernier H disponible.
#
# Ce qui tourne DANS le processus de calibration : recevoir une image, la mesurer, renvoyer le
# resultat. "reset" = tout oublier (apres un degel). None = arreter.
def _measure_process(conn, method):
    """Child process: measures the screen edges (method = edge_tracker.TrackedEdges) on each frame
    it receives and sends the result back. Its own Python interpreter, so its own CPU core."""
    import cv2
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # Ctrl+C is handled by the platform, not here
    cv2.setNumThreads(2)
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return                                 # the platform closed
        if msg is None:
            return
        if isinstance(msg, str) and msg == "reset":
            method.reset()
            continue
        try:
            # la mesure (edge_tracker.TrackedEdges.measure) et l'envoi du resultat
            conn.send(method.measure(msg))
        except Exception as exc:                   # one bad frame never stops the calibration
            print("Calibration : erreur ignoree (%s: %s)" % (type(exc).__name__, exc))
            method.reset()
            conn.send(None)


# Ce que la plateforme utilise (cree dans plateforme/tracker.py). Utilisation par le suivi du doigt :
#    calibrator.update(frame)        a chaque image camera (instantane : depose juste l'image)
#    calibrator.to_board([(x, y)])   doigt camera -> plateforme
#    calibrator.toggle_freeze()      touche G
# Dans notre version : auto=False => PAS de gel automatique, la calibration suit la camera en
# permanence (le prof peut bouger le telephone). Seule la touche G gele / degele.
class CalibrationWorker:
    """Runs the (slow, ~80 ms) edge measurement in a SEPARATE PROCESS on the latest camera frame,
    so the pointer is never slowed down by it. Same small API as BoardCalibrator
    (update / to_board / status / toggle_freeze), so the trackers use it as a drop-in.

    Why a process: Python runs one thread at a time (GIL). In a thread, the measurement left the
    hand tracking and the platform window about 5 images per second (pointer ~180 ms late).
    If the process cannot start, it falls back to a thread that rests between measurements.

    Auto-freeze: as soon as `agree_n` successful measurements agree within `agree_px` camera px
    (failed frames in between do not matter), the calibration is frozen -> from then on the
    pointer costs nothing extra. G (toggle_freeze) resumes it, e.g. after moving the phone.
    """
    REST = 1.5      # thread fallback only: pause = REST x the measurement time (CPU left to the hand)

    def __init__(self, calibrator, agree_px=3.0, agree_n=3, auto=True):
        self.cal = calibrator
        # agree_px / agree_n : servent seulement au gel automatique (desactive chez nous)
        self.auto = auto              # False = jamais de gel automatique (temps reel permanent)
        self.agree_px, self.agree_n = agree_px, agree_n
        self._frame = None
        self._lock = threading.Lock()
        self._new = threading.Event()
        self._last = None
        self._agree = 0
        self._reset = False
        self._conn = None
        try:
            # lancement du processus de calibration ("spawn" = processus tout neuf, sans copier la plateforme)
            ctx = multiprocessing.get_context("spawn")   # clean child: no copy of Qt / MediaPipe
            for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ.setdefault(var, "1")          # read by the child's NumPy: no spinning threads
            self._conn, child = ctx.Pipe()
            self._proc = ctx.Process(target=_measure_process, args=(child, calibrator.method),
                                     daemon=True, name="calibration")
            self._proc.start()
        except Exception as exc:
            print("Calibration : processus impossible (%s), thread a la place" % exc)
            self._conn = None
        # petit thread qui fait l'aller-retour avec le processus de calibration (voir _run)
        threading.Thread(target=self._run, daemon=True).start()

    # -- called by the pointer thread, every frame (instant) ---------------------------------
    # Appele par le suivi du doigt a CHAQUE image : on garde seulement la derniere image (si la mesure
    # est plus lente que la camera, les images intermediaires sont sautees : on mesure toujours la
    # plus recente). Renvoie le H actuel.
    def update(self, frame):
        with self._lock:
            self._frame = frame
        self._new.set()
        debug_view(frame, self)     # fenetre de controle (--vue-camera) ; ne fait rien sinon.
                                    # Appelee ici pour ne PAS toucher au code du suivi du doigt :
                                    # la vue montre le cadre, mais pas le doigt.
        return self.cal.H

    def to_board(self, pts):
        return self.cal.to_board(pts)

    def status(self):
        return self.cal.status()

    @property
    def frozen(self):
        return self.cal.frozen

    # TOUCHE G : gele / degele. Au degel, le processus repart de zero (recherche complete de l'ecran).
    def toggle_freeze(self):
        with self._lock:
            self._last, self._agree = None, 0
            self.cal.toggle_freeze()
            if not self.cal.frozen:
                self._reset = True                 # the child's tracker restarts from scratch too

    # -- calibration thread --------------------------------------------------------------------
    # Envoie une image au processus de calibration et attend sa reponse (sans bloquer le pointeur).
    def _measure(self, frame):
        if self._conn is None:                     # fallback: measure here, then rest
            t = time.perf_counter()
            result = self.cal.method.measure(frame)
            time.sleep(self.REST * (time.perf_counter() - t))
            return result
        if self._reset:
            self._reset = False
            self._conn.send("reset")
        self._conn.send(frame)
        return self._conn.recv()                   # waits without holding Python's lock (GIL)

    # BOUCLE DE CALIBRATION (thread) : attend une nouvelle image -> la fait mesurer -> applique le
    # resultat (BoardCalibrator.apply : nouveaux coins, nouveau H). Si c'est gele : on ne fait rien.
    def _run(self):
        while True:
            self._new.wait()
            self._new.clear()
            if self.cal.frozen:
                continue
            with self._lock:
                frame = self._frame
            if frame is None:
                continue
            try:
                result = self._measure(frame)
            except (EOFError, OSError, BrokenPipeError):
                print("Calibration : processus arrete, suite dans ce thread")
                self._conn = None
                continue
            except Exception as exc:          # never let one bad frame stop the calibration for good
                print("Calibration : erreur ignoree (%s: %s)" % (type(exc).__name__, exc))
                continue
            with self._lock:
                if self.cal.frozen:           # G pressed during the measurement
                    continue
                # nouveaux coins + nouveau H (lissage, etats TRACKING / HELD... : voir edge_tracker.py)
                self.cal.apply(result)
                if not self.cal.measured:
                    continue
                c = self.cal.corners.copy()
                if self._last is not None and corner_gap(c, self._last) < self.agree_px:
                    self._agree += 1
                else:
                    self._agree = 0
                self._last = c
                # gel automatique : seulement si auto=True (pas chez nous)
                if self.auto and self._agree >= self.agree_n:
                    self.cal.freeze(by="auto")


# ---------------------------------------------------------------- vue de controle (ajout test)
import cv2
import numpy as np

# Partage avec plateforme/main.py : main.py affiche DEBUG["frame"] dans la fenetre "Camera (controle)".
DEBUG = {"frame": None,     # derniere image camera annotee, lue par main.py (--vue-camera)
         "enabled": False,  # main.py --vue-camera ; sinon debug_view ne coute rien (5-10 ms/image avant)
         "seq": 0}          # numero de l'image : main.py ne l'affiche que si elle a change


# FENETRE DE CONTROLE (PC) : a gauche l'image camera avec le cadre trouve (vert = temps reel,
# orange = gele), a droite la "vue redressee" : ce que la camera voit de l'ecran, ramene en 1280 x 720
# grace a H. Si la calibration est bonne, la vue redressee ressemble exactement a la plateforme.
def debug_view(frame, calibrator, tip=None, board_pt=None):
    """Copie de l'image camera avec le cadre detecte (vert = suivi, orange = gele) et le doigt."""
    if not DEBUG["enabled"]:
        return
    now = time.perf_counter()
    if now - DEBUG.get("t", 0.0) < 0.1:  # control window: 10 images/s are enough (~30 ms each)
        return
    DEBUG["t"] = now
    img = frame.copy()
    if calibrator is not None:
        text, color = calibrator.status()
        cal = getattr(calibrator, "cal", calibrator)
        corners = getattr(cal, "corners", None)
        if corners is not None:
            cv2.polylines(img, [np.asarray(corners).astype(np.int32)], True, color, 3)
            inner = getattr(cal, "image_corners", None)      # the platform image inside the screen
            if inner is not None and np.max(np.abs(inner - np.asarray(corners))) > 2:
                cv2.polylines(img, [np.round(inner).astype(np.int32)], True, (255, 255, 255), 1)
        cv2.putText(img, text[:70], (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        if getattr(calibrator, "frozen", False):
            mode, mcol = "GELE - camera supposee fixe (G = reprendre)", (0, 165, 255)
        else:
            mode, mcol = "TEMPS REEL - suit la camera (G = geler)", (0, 255, 0)
        cv2.putText(img, mode, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, mcol, 2)
    if tip is not None:
        cv2.circle(img, (int(tip[0]), int(tip[1])), 10, (0, 0, 255), 3)
        label = "doigt" if board_pt is None else "doigt -> plateforme %d, %d" % tuple(board_pt)
        cv2.putText(img, label, (10, img.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    # a droite : le tableau redresse (ce que la camera voit de l'ecran, ramene en 1280 x 720)
    h = img.shape[0]
    Hm = getattr(getattr(calibrator, "cal", calibrator), "H", None) if calibrator is not None else None
    if Hm is not None:
        board = cv2.warpPerspective(frame, Hm, (1280, 720))
        if board_pt is not None:
            cv2.circle(board, (int(board_pt[0]), int(board_pt[1])), 14, (0, 0, 255), 4)
        cv2.putText(board, "vue redressee (camera -> plateforme)", (10, 705),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    else:
        board = np.zeros((720, 1280, 3), np.uint8)
        cv2.putText(board, "tableau pas encore trouve", (330, 360),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    board = cv2.resize(board, (int(1280 * h / 720), h))
    DEBUG["frame"] = np.hstack([img, board])
    DEBUG["seq"] += 1


# -------------------------------------------------------------------------------------------------
# FILTRE DU POINTEUR : NON UTILISE (SMOOTH = False dans plateforme/tracker.py). Garde pour plus tard.
# -------------------------------------------------------------------------------------------------
# ---------------------------------------------------------------- pointer filtering (all backends)
import math
import time


class OneEuro:
    """One Euro filter (Casiez, Roussel & Vogel, CHI 2012) for a 2-D point.

    An exponential low-pass filter whose cut-off frequency grows with the speed:
        cutoff = min_cutoff + beta * |speed|        alpha = 1 / (1 + 1 / (2 pi cutoff dt))
    A still finger is strongly smoothed (no trembling pointer), a fast finger has almost no lag.
    Units: board pixels and seconds."""

    def __init__(self, min_cutoff=1.2, beta=0.015, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        return 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff * dt))

    def __call__(self, x, y, t):
        if self.t is None:
            self.x, self.dx, self.t = (x, y), (0.0, 0.0), t
            return x, y
        dt = max(t - self.t, 1e-3)
        a_d = self._alpha(self.d_cutoff, dt)
        dx = (a_d * (x - self.x[0]) / dt + (1 - a_d) * self.dx[0],
              a_d * (y - self.x[1]) / dt + (1 - a_d) * self.dx[1])
        a = self._alpha(self.min_cutoff + self.beta * math.hypot(*dx), dt)
        self.x = (a * x + (1 - a) * self.x[0], a * y + (1 - a) * self.x[1])
        self.dx, self.t = dx, t
        return self.x


class PointerFilter:
    """Sits between a hand backend and the platform's InputHub (same push_* API), so the
    backends (cvzone_version.py, mediapipe_version.py, hand_tracking.py) are not modified:

      - One Euro filter on the board position (smooth when still, no lag when fast);
      - 'lost' is only forwarded after LOST_HOLD s without a hand: one missed detection no longer
        hides the pointer and cuts the stroke being drawn (the pointer just waits);
      - an impossible jump (> MAX_JUMP board px within 0.1 s, i.e. > 3000 px/s) is only accepted
        when the next detection confirms it (a false detection elsewhere is ignored).
    """

    LOST_HOLD = 0.25
    MAX_JUMP = 300.0
    CONFIRM_PX = 80.0

    def __init__(self, hub, clock=time.perf_counter):
        self.hub, self.clock = hub, clock
        self.filter = OneEuro()
        self.last = None              # (x, y, t) of the last accepted raw point
        self.pending = None           # jump waiting for confirmation
        self.lost_since = None
        self.lost_sent = False

    def push_pointer(self, x, y):
        t = self.clock()
        self.lost_since = None
        if self.last is not None and not self.lost_sent and t - self.last[2] < 0.1 \
                and math.hypot(x - self.last[0], y - self.last[1]) > self.MAX_JUMP:
            if self.pending is None or math.hypot(x - self.pending[0], y - self.pending[1]) > self.CONFIRM_PX:
                self.pending = (x, y)
                return                                     # wait for a 2nd detection there
            self.filter.reset()                            # confirmed: jump there at once
        self.pending = None
        if self.lost_sent:
            self.filter.reset()                            # back after a loss: start fresh
        self.lost_sent = False
        self.last = (x, y, t)
        fx, fy = self.filter(float(x), float(y), t)
        self.hub.push_pointer(fx, fy)

    def push_lost(self):
        t = self.clock()
        if self.lost_since is None:
            self.lost_since = t
        if not self.lost_sent and t - self.lost_since >= self.LOST_HOLD:
            self.lost_sent = True
            self.pending = None
            self.hub.push_lost()

    def push_click(self, button):
        self.hub.push_click(button)
