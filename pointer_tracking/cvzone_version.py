
import cv2
from cvzone.HandTrackingModule import HandDetector

from camera_source import Camera
from board_mapping import board_point, StatusLog


def run(
    hub,
    stop_event,
    camera_index=0,
    frame_width=960,
    frame_height=540,
    board_width=1280,
    board_height=720,
    flip=True,
    calibrator=None
):
    """
    Détecte l'extrémité de l'index avec CVZone et transmet
    ses coordonnées à InputHub.

    Les coordonnées sont converties vers le repère de la plateforme :
    1280 x 720 pixels.
    """

    # Initialisation du détecteur
    detector = HandDetector(
        maxHands=1,
        detectionCon=0.5,
        minTrackCon=0.5
    )

    # Ouverture de la caméra
    # camera_index : 0 (webcam USB) ou IP / URL d'IP Webcam (voir camera_source.py)
    cap = Camera(camera_index, frame_width, frame_height)

    if not cap.isOpened():
        print("Erreur : impossible d'ouvrir la caméra.")
        hub.push_lost()
        return

    log_status = StatusLog()
    print("CVZone : suivi du pointeur démarré.")

    try:
        while not stop_event.is_set():

            ok, frame = cap.read()

            if not ok:
                hub.push_lost()      # pas d'image (coupure Wi-Fi...) : on réessaie
                continue

            # Inversion horizontale
            if flip:
                frame = cv2.flip(frame, 1)

            # Calibration : retrouve les bords de l'écran dans l'image (voir edge_tracker.py)
            if calibrator is not None:
                calibrator.update(frame)
                log_status(calibrator)

            # Détection de la main
            hands, frame = detector.findHands(
                frame,
                draw=False,
                flipType=False
            )

            if hands:

                # Récupération des landmarks
                lmList = hands[0]["lmList"]

                # Coordonnées du bout de l'index (landmark 8)
                x, y = lmList[8][:2]

                # Dimensions réelles de l'image
                h, w = frame.shape[:2]

                # Conversion vers les coordonnées de la plateforme
                if calibrator is not None:
                    # image caméra -> tableau, grâce aux 4 bords détectés
                    p = board_point(calibrator, x, y, board_width, board_height)
                    if p is None:                  # tableau pas encore trouvé
                        hub.push_lost()
                        continue
                    x_board, y_board = p
                else:
                    x_board = int(x * board_width / w)
                    y_board = int(y * board_height / h)

                # Sécurité : rester dans les limites de la plateforme
                x_board = max(0, min(x_board, board_width - 1))
                y_board = max(0, min(y_board, board_height - 1))

                # Transmission du pointeur à la plateforme
                hub.push_pointer(x_board, y_board)

            else:
                # Aucune main détectée
                hub.push_lost()

    finally:
        # Libération de la caméra
        cap.release()
        print("CVZone : suivi du pointeur arrêté.")
