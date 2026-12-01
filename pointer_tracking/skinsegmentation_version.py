import cv2
import numpy as np
from collections import deque

# ---------------- Paramètres ----------------l

CR_MIN, CR_MAX = 133, 173      # plage de peau (Cr), indépendante de la lumière
CB_MIN, CB_MAX = 77, 127       # plage de peau (Cb)

S = 1
GATE = 50
CLOSE_R = 1
OPEN_R = 1

MIN_AREA = 150

# ---------------- 1. Segmentation de la peau (TP1 Ex.9-10, 16-17 ; TP2 partie 10) ----------------
def skin_mask(frame):
    """
    Segmentation de la peau à partir des composantes Cr et Cb.
    Conversion réalisée manuellement.
    """

    f = frame.astype(np.float32)

    B = f[:, :, 0]
    G = f[:, :, 1]
    R = f[:, :, 2]

    # Calcul de la luminosité (TP1 Ex. 9-10)
    Y = 0.299 * R + 0.587 * G + 0.114 * B

    # Calcul des composantes chromatiques
    Cr = 128 + 0.713 * (R - Y)
    Cb = 128 + 0.564 * (B - Y)

    # Segmentation par seuillage
    mask = (
        (Cr >= CR_MIN) & (Cr <= CR_MAX) &
        (Cb >= CB_MIN) & (Cb <= CB_MAX)
    )

    return mask
# ---------------- 2. Morphologie (Cours 3 : érosion = ET, dilatation = OU) ----------------
def dilate(m, r):
    """OU logique des décalages de -r à +r, d'abord en y puis en x (carré)."""
    for ax in (0, 1):
        out = m.copy()
        for s in range(1, r + 1):
            if ax == 0:
                out[s:] |= m[:-s]; out[:-s] |= m[s:]
            else:
                out[:, s:] |= m[:, :-s]; out[:, :-s] |= m[:, s:]
        m = out
    return m


def erode(m, r):
    return ~dilate(~m, r)                          # érosion = dilatation du fond


def clean(m):
    m = erode(dilate(m, CLOSE_R), CLOSE_R)         # fermeture : bouche les trous
    return dilate(erode(m, OPEN_R), OPEN_R)        # ouverture : retire le bruit


# ---------------- 3. Plus grande région connexe (parcours en largeur, 4-connexité) ----------------
def largest_blob(m, near):
    """Région connexe de score max = surface / (1 + distance à la dernière position)."""
    h, w = m.shape
    W = w + 2
    p = np.zeros((h + 2, W), bool)
    p[1:-1, 1:-1] = m
    free = bytearray(p.ravel().tobytes())
    best, best_score = None, 0.0
    for start in np.flatnonzero(p.ravel()).tolist():
        if not free[start]:
            continue
        free[start] = 0
        blob, queue = [start], deque([start])
        while queue:
            i = queue.popleft()
            for j in (i - 1, i + 1, i - W, i + W):
                if free[j]:
                    free[j] = 0
                    blob.append(j)
                    queue.append(j)
        if len(blob) < MIN_AREA:
            continue
        score = float(len(blob))
        if near is not None:                       # préférence pour la région proche du pointeur
            t = min(blob)                          # indice le plus petit = point le plus haut
            d = np.hypot(t % W - 1 - near[0], t // W - 1 - near[1])
            score /= 1 + d / GATE
        if score > best_score:
            best, best_score = blob, score
    if best is None:
        return None
    a = np.array(best)
    return a // W - 1, a % W - 1


# ---------------- 4. Bout du doigt = point le plus haut de la main ----------------
def fingertip(ys, xs):
    top = ys.min()
    x = xs[ys <= top + 1].mean()                   # moyenne des pixels de la rangée du haut
    return int(x * S + S // 2), int(top * S + S // 2)   # retour à l'échelle d'origine


def main():

    cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    while True:

        ok, frame = cap.read()

        if not ok:
            break

        frame = cv2.flip(frame, 1)

        # Réduction éventuelle de la résolution
        small = frame[::S, ::S]

        # 1. Segmentation
        skin = skin_mask(small)

        # 2. Réduction du bruit
        cleaned = clean(skin)

        # 3. Conversion des masques pour affichage
        skin_display = cv2.resize(
            skin.astype(np.uint8) * 255,
            (frame.shape[1], frame.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

        clean_display = cv2.resize(
            cleaned.astype(np.uint8) * 255,
            (frame.shape[1], frame.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

        # 4. Affichage
        cv2.imshow("Original", frame)
        cv2.imshow("Skin Segmentation", skin_display)
        cv2.imshow("Cleaned Segmentation", clean_display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()