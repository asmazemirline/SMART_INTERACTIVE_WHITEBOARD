
import cv2
from cvzone.HandTrackingModule import HandDetector

# Initialisation du détecteur
detector = HandDetector(
    maxHands=1,
    detectionCon=0.5,
    minTrackCon=0.5
)

# Ouverture de la caméra
cap = cv2.VideoCapture(0)
cap.set(3, 960)
cap.set(4, 540)

while True:
    ok, frame = cap.read()

    if not ok:
        print("Failed to read camera frame")
        break

    # Inversion horizontale
    frame = cv2.flip(frame, 1)

    # Détection de la main
    hands, frame = detector.findHands(
        frame,
        draw=False,
        flipType=False
    )

    if hands:
        # Récupération des landmarks
        lmList = hands[0]["lmList"]

        # Coordonnées de l'extrémité de l'index (landmark 8)
        x, y = lmList[8][:2]

        # Affichage du pointeur
        cv2.circle(frame, (x, y), 10, (0, 0, 255), 2)

        cv2.putText(
            frame,
            f"Pointer=({x}, {y})",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    else:
        cv2.putText(
            frame,
            "No hand detected",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    cv2.imshow("Pointer Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Libération des ressources
cap.release()
cv2.destroyAllWindows()
