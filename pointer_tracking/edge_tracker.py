# =====================================================================================================
# edge_tracker.py  -  CALIBRATION DU TABLEAU (partie calibration du projet)
# =====================================================================================================
# A QUOI SERT CE FICHIER ?
#   La camera (le telephone) filme l'ecran / la tele / le tableau. Le doigt est trouve par le suivi de
#   la main (CVZone, travail d'Asma) en PIXELS DE LA CAMERA. La plateforme (travail de Yuba), elle,
#   travaille en pixels de SON image : 1280 x 720. Il faut donc une "traduction" camera -> plateforme.
#   Cette traduction s'appelle une HOMOGRAPHIE : une matrice 3 x 3, notee H.
#
# COMMENT ON TROUVE H ?
#   On a besoin de 4 points connus des deux cotes. On prend les 4 COINS de l'ecran :
#     - dans la plateforme, on sait ou ils sont : (0, 0), (1280, 0), (1280, 720), (0, 720) ;
#     - dans l'image camera, on les cherche : c'est tout le travail de ce fichier.
#   Pour trouver les coins, on cherche les 4 BORDS de l'ecran (l'ecran est clair, le mur autour est
#   plus sombre : le bord = l'endroit ou la luminosite chute). Coin = croisement de 2 bords.
#
# LES 3 ETAGES (de bas en haut dans ce fichier) :
#   1. EdgeDetectorV2  = RECHERCHE COMPLETE : trouve l'ecran dans une image sans rien savoir avant.
#                        Lent (~80-100 ms). Utilise au demarrage, ou quand on a perdu l'ecran.
#   2. TrackedEdges    = SUIVI : on sait ou etait l'ecran a l'image d'avant ; on predit ou il est
#                        maintenant (flux optique) et on recale chaque bord juste autour. Rapide.
#                        C'est ce qui rend la calibration "TEMPS REEL" : si on bouge le telephone,
#                        le cadre suit.
#   3. BoardCalibrator = ce que la plateforme utilise : lisse les coins d'une image a l'autre, garde
#                        le dernier H un court instant si une image rate, permet de GELER (touche G).
#
# Le calcul lent tourne dans un AUTRE PROCESSUS (voir board_mapping.py, CalibrationWorker) pour ne
# jamais ralentir le pointeur.
#
# VOCABULAIRE :
#   coins (corners) : 4 points dans l'ordre HG, HD, BD, BG (haut-gauche, haut-droit, bas-droit, bas-gauche)
#   "board"         : le repere de la plateforme (1280 x 720)
#   RANSAC          : methode qui trouve LA droite qui passe par le plus de points, en ignorant les
#                     points faux (reflets, texte, main devant l'ecran...)
#   flux optique    : on suit des petits points d'une image a la suivante pour savoir comment
#                     l'image a bouge (Lucas-Kanade, fonction cv2.calcOpticalFlowPyrLK)
# =====================================================================================================
"""edge_tracker.py - real-time board calibration from the EDGES of the displayed image.

INTEGRATION VERSION: no window, no camera, no platform import. OpenCV + NumPy only.

    from board_calibration.edge_tracker import BoardCalibrator

    cal = BoardCalibrator(board_size=(1280, 720))   # size of the platform image (ui.W, ui.H)
    H = cal.update(frame)                           # every camera frame; H maps camera -> board
    if H is not None:
        x, y = cal.to_board([(u, v)])[0]            # e.g. the fingertip seen by the camera
    cal.toggle_freeze()                             # stop / resume the real-time calibration

Principle (same as Djalil's calibrate.py: known board points <-> points seen by the camera ->
homography with his least-squares fit_homography). The known points are the 4 CORNERS of the
displayed/projected image, found from its 4 edges:
  1. full search ("edges v2"): bright quadrilateral (several thresholds, + a "dark screen"
     fallback relative to the room level), then each side is re-fitted on the real brightness
     drop along 48 normal profiles, with a RANSAC line (the screen halo, text or content do not
     form a full straight line), 2 passes;
  2. tracking ("tracked edges"): the corners of the previous frame are predicted with optical
     flow (Lucas-Kanade, forward-backward check), and each side is re-fitted only near the
     prediction (fast). A side outside the camera view is replaced by its predicted line.
     A full search runs every 10 tracked frames to avoid sticking to a wrong rectangle;
  3. BoardCalibrator: temporal smoothing, tolerance before "lost", manual / automatic freeze.

Requirement: the platform must fill the whole display/projection (full screen; main.py enlarges
the image to the screen, OpenCV alone shows it unscaled in the middle). Tested on real
phone recordings of a laptop screen (light and dark theme); NOT yet validated with the projector.

Robustness additions (10/12, after the TV tests recorded with --vue-camera; replayed on the 3
recordings, 2 322 frames, screen found 85 -> 97 %, 88 -> 100 %, 98.5 -> 100 % of the frames):
  - the side measurement is vectorised for the full search too (fit_side): the slowest frames went
    from ~300 ms to ~100 ms, and they happen exactly when the screen must be found again;
  - the full search tries the largest bright regions of every threshold, not only the largest one
    (a lit wall merged with the TV hid the screen), and keeps the first that refines into a frame
    with the real proportions of the screen (implied_aspect, Course 5 camera model, +-20 %);
  - of two frames sharing 3 sides, the inner one is the screen (a white soundbar under the TV);
  - tracking keeps going when a side is hidden by the hand / the body or blurred, as long as the
    optical flow is reliable (the hidden side is the flow prediction), and the flow alone can carry
    the screen for up to 20 frames (~1 s; it was 5);
  - when the flow is lost (fast move), the edges are searched in a wider band before the full search.
"""
# Bibliotheques : seulement OpenCV (cv2) et NumPy. Aucune fenetre, aucune camera ici : ce fichier
# recoit une image et rend des coins / une matrice H.
import time

import cv2
import numpy as np


# =================================================================================================
# PARTIE 0 : OUTILS DE GEOMETRIE (petites fonctions utilisees partout)
# =================================================================================================
# ---------------------------------------------------------------- geometry
# CALCUL DE H a partir de paires de points (camera -> plateforme). Chaque paire donne 2 equations,
# 4 paires (les 4 coins) donnent les 8 inconnues de H. Resolu par moindres carres (np.linalg.lstsq).
# C'est le coeur mathematique de la calibration (cours : homographie / DLT).
def fit_homography(src, dst):
    """Least-squares homography from N >= 4 point pairs (DLT, 8 unknowns, h33 = 1).
    Copied unchanged from Djalil's calibration.py. src: camera points, dst: board points."""
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    h, *_ = np.linalg.lstsq(np.array(A, float), np.array(b, float), rcond=None)
    return np.append(h, 1.0).reshape(3, 3)


# APPLIQUER H a des points : on passe en coordonnees homogenes (x, y, 1), on multiplie par H,
# puis on divise par la 3e coordonnee (c'est la "division perspective").
# Exemple d'usage : position du doigt camera -> position du pointeur sur la plateforme.
def apply_h(H, pts):
    """Apply H to 2D points (perspective division included). From Djalil's calibration.py."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


# Les 4 coins de l'image de la plateforme, en pixels de la plateforme. Le -0.5 vient du fait que le
# BORD d'un pixel est a une demi-case de son centre.
def screen_corners(board_size):
    """Corners of the displayed image, in board pixels (pixel edges): TL, TR, BR, BL."""
    w, h = board_size
    return np.array([(-0.5, -0.5), (w - 0.5, -0.5), (w - 0.5, h - 0.5), (-0.5, h - 0.5)])


# CORRECTION "IMAGE PAS EN PLEIN ECRAN".
# La camera trouve les bords de la TELE. Mais l'image de la plateforme peut ne pas remplir toute la
# tele (bandes noires, ou tele qui coupe un peu l'image : "overscan"). Cette petite matrice A corrige
# ca : on passe des coordonnees "ecran" aux coordonnees "image de la plateforme".
# Si l'image remplit l'ecran : A = matrice identite (aucun effet).
def image_map(board_size, image_rect=None):
    """3x3 map from 'screen board' coordinates (what the edges measure: the visible screen edges
    mapped to the board size) to the platform image's own board coordinates.

    image_rect = (x0, y0, x1, y1): where the platform image is inside the VISIBLE screen, as
    fractions of the screen width / height. None = the image fills the screen (identity).
    TV tests of 10/12: OpenCV shows the 1280 x 720 image unscaled in the middle of the 1920 x 1080
    full-screen window, with the window's light grey background around it; the camera finds the TV
    edges, so without this map every pointer position was pulled towards the centre (~200 px)."""
    if image_rect is None:
        return np.eye(3)
    w, h = board_size
    x0, y0, x1, y1 = image_rect
    inner = np.array([(x0 * w - 0.5, y0 * h - 0.5), (x1 * w - 0.5, y0 * h - 0.5),
                      (x1 * w - 0.5, y1 * h - 0.5), (x0 * w - 0.5, y1 * h - 0.5)])
    return fit_homography(inner, screen_corners(board_size))


# Controle de bon sens : un ecran est un quadrilatere CONVEXE et pas minuscule.
def plausible(corners, frame_shape, min_area=0.02):
    """Quadrilateral convex and large enough (>= 2 % of the camera image)."""
    quad = np.asarray(corners, np.float32).reshape(4, 2)
    if not np.all(np.isfinite(quad)) or not cv2.isContourConvex(quad):
        return False
    return cv2.contourArea(quad) >= min_area * frame_shape[0] * frame_shape[1]


# Distance (en pixels camera) entre deux cadres = le plus grand ecart entre leurs coins.
# Sert a savoir si le cadre a bouge, ou si deux mesures sont d'accord.
def corner_gap(a, b):
    """Largest distance (camera px) between two sets of 4 corners."""
    return float(np.max(np.hypot(*(np.asarray(a, float) - np.asarray(b, float)).reshape(4, 2).T)))


# Combien de cotes deux cadres ont en commun (sur la meme droite) ? Sert pour inner_of juste dessous.
def shared_sides(a, b, tol=6.0):
    """Number of sides of the quads a and b (TL, TR, BR, BL) lying on the same straight line (the 2
    ends of each side within tol px of the other side's line, both ways)."""
    a = np.asarray(a, float).reshape(4, 2)
    b = np.asarray(b, float).reshape(4, 2)

    def dist(p, q, r):                                   # distance from p to the line (q, r)
        v = r - q
        return abs(v[0] * (p[1] - q[1]) - v[1] * (p[0] - q[0])) / max(np.hypot(*v), 1e-9)

    n = 0
    for k in range(4):
        p, q, r, s = a[k], a[(k + 1) % 4], b[k], b[(k + 1) % 4]
        n += max(dist(r, p, q), dist(s, p, q), dist(p, r, s), dist(q, r, s)) <= tol
    return n


# Cas reel vu pendant les essais : une barre de son blanche sous la tele formait UNE seule zone claire
# avec l'ecran. Deux cadres qui partagent 3 cotes : le plus petit (interieur) est le vrai ecran.
def inner_of(a, b):
    """True if a is the INNER one of two frames that share 3 sides (e.g. a = the screen,
    b = screen + soundbar / shelf below it): the screen is the first frame met from inside."""
    return shared_sides(a, b) >= 3 and cv2.contourArea(np.float32(a)) < cv2.contourArea(np.float32(b))


# Croisement de deux droites = un COIN de l'ecran. Une droite est donnee par (direction vx, vy ; point x0, y0).
def _intersect(l1, l2):
    """Intersection of two lines (vx, vy, x0, y0)."""
    (vx1, vy1, x1, y1), (vx2, vy2, x2, y2) = l1, l2
    det = vx1 * (-vy2) - vy1 * (-vx2)
    if abs(det) < 1e-9:
        return None
    t = ((x2 - x1) * (-vy2) - (y2 - y1) * (-vx2)) / det
    return np.array([x1 + t * vx1, y1 + t * vy1])


# Remet 4 points dans l'ordre HG, HD, BD, BG (tri par angle autour du centre).
def order_corners(quad):
    """TL, TR, BR, BL (image y axis points down)."""
    quad = np.asarray(quad, float).reshape(4, 2)
    centre = quad.mean(axis=0)
    angles = np.arctan2(quad[:, 1] - centre[1], quad[:, 0] - centre[0])
    quad = quad[np.argsort(angles)]
    start = int(np.argmin(quad.sum(axis=1)))
    return np.roll(quad, -start, axis=0)


# VERIFICATION DE LA FORME REELLE (modele de camera "pinhole", cours 5).
# Vu en biais, un ecran 16:9 ne parait pas 16:9 dans l'image. Cette fonction "defait" la perspective
# pour retrouver la VRAIE proportion largeur / hauteur du rectangle filme. Si ca ne donne pas ~1,78
# (16:9), ce n'est pas l'ecran (ex. tele + mur eclaire = 1,37) : on refuse ce candidat.
def implied_aspect(corners, image_shape):
    """Real width / height of the rectangle whose image is `corners` (TL, TR, BR, BL).

    Course 5 (pinhole model): p ~ K [r1 r2 t] P with K = [[f, 0, cx], [0, f, cy], [0, 0, 1]], principal
    point at the image centre. For the plane of the rectangle, the homography unit square -> image is
    H = lambda K [w r1, h r2, t]; r1 . r2 = 0 gives the focal length f, then w / h = |K^-1 h1| / |K^-1 h2|.
    Without visible perspective (f undetermined) the affine estimate (mean side lengths) is returned.
    """
    q = np.asarray(corners, float).reshape(4, 2)
    hh, ww = image_shape[:2]
    cx, cy = ww / 2.0, hh / 2.0
    unit = np.float32([(0, 0), (1, 0), (1, 1), (0, 1)])
    try:
        Hm = cv2.getPerspectiveTransform(unit, q.astype(np.float32))
    except cv2.error:
        return None
    h1, h2 = Hm[:, 0], Hm[:, 1]
    u1, v1, z1 = h1[0] - cx * h1[2], h1[1] - cy * h1[2], h1[2]
    u2, v2, z2 = h2[0] - cx * h2[2], h2[1] - cy * h2[2], h2[2]
    width = (np.hypot(*(q[1] - q[0])) + np.hypot(*(q[2] - q[3]))) / 2
    height = (np.hypot(*(q[3] - q[0])) + np.hypot(*(q[2] - q[1]))) / 2
    affine = width / max(height, 1e-9)
    if abs(z1 * z2) < 1e-12:
        return affine
    f2 = -(u1 * u2 + v1 * v2) / (z1 * z2)
    if not (0.3 * ww) ** 2 <= f2 <= (5.0 * ww) ** 2:             # weak perspective: f unreliable
        return affine
    n1 = np.sqrt((u1 * u1 + v1 * v1) / f2 + z1 * z1)
    n2 = np.sqrt((u2 * u2 + v2 * v2) / f2 + z2 * z2)
    return float(n1 / max(n2, 1e-12))


# MESURE D'UN BORD (la fonction la plus importante pour la precision).
# Idee simple : on trace 48 petits segments perpendiculaires au bord suppose (des "normales"), de
# l'interieur de l'ecran vers l'exterieur. Le long de chacun, on cherche ou la luminosite CHUTE
# fortement (ecran clair -> cadre / mur sombre). Ca donne des points candidats.
# Puis RANSAC : on essaie 150 droites au hasard et on garde celle qui passe par le plus de normales.
# Le vrai bord traverse tout le cote ; un reflet, du texte ou la main ne donnent que des points epars.
# Enfin, ajustement fin (cv2.fitLine, methode Huber, peu sensible aux points faux).
# Tout est "vectorise" (NumPy, sans boucle Python) pour aller vite.
def fit_side(gray, a, b, centre, radius, rng, ratio, samples=48, span=4, min_step=10.0, tol=1.5):
    """One side of the screen measured in the image (shared by the full search and the tracking).

    Along `samples` normals to the segment [a, b] (inside -> outside), keep the strong brightness DROPS
    (screen -> border / room): up to 12 local peaks per profile, sub-pixel by a parabola. The side is the
    straight line supported by the most normals (RANSAC, 150 random pairs; the halo, text or content do
    not form a full straight line), refitted with a robust Huber line. Vectorised (NumPy, no Python loop).
    gray: float32 image (out of image = -1, ignored). Returns ((vx, vy, x0, y0), residuals) or None.
    """
    side = b - a
    length = float(np.hypot(*side))
    if length < 40:
        return None
    # direction perpendiculaire au cote, orientee vers l'EXTERIEUR de l'ecran
    normal = np.array([-side[1], side[0]]) / length
    if np.dot((a + b) / 2 - centre, normal) < 0:
        normal = -normal
    ts = np.linspace(0.1, 0.9, samples)
    offsets = np.arange(-radius, radius + 1, 1.0)
    base = a[None, :] + ts[:, None] * side[None, :]
    xs = (base[:, None, 0] + offsets[None, :] * normal[0]).astype(np.float32)
    ys = (base[:, None, 1] + offsets[None, :] * normal[1]).astype(np.float32)
    # lit la luminosite le long de toutes les normales en une seule fois (une ligne = une normale)
    prof = cv2.remap(gray, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
    # d = chute de luminosite sur SPAN pixels (grand d = passage clair -> sombre = bord probable)
    d = prof[:, :-span] - prof[:, span:]
    d[(prof[:, :-span] < 0) | (prof[:, span:] < 0)] = 0
    peak = d.max(axis=1, keepdims=True)
    left = np.pad(d, ((0, 0), (1, 0)), constant_values=-np.inf)[:, :-1]
    right = np.pad(d, ((0, 0), (0, 1)), constant_values=-np.inf)[:, 1:]
    # on garde les chutes fortes ET qui sont des maximums locaux (pics)
    ok = (d >= np.maximum(min_step, ratio * peak)) & (d >= left) & (d >= right)
    score = np.where(ok, d, -np.inf)
    top = np.argsort(score, axis=1)[:, -12:]                 # 12 plus forts par profil
    rr = np.repeat(np.arange(samples), top.shape[1])
    jj = top.ravel()
    keep = np.isfinite(score[rr, jj])
    rr, jj = rr[keep], jj[keep]
    frac = np.full(len(jj), span / 2.0)
    inner = (jj > 0) & (jj < d.shape[1] - 1)
    # precision "sous-pixel" : une parabole passee par 3 valeurs voisines donne le sommet exact du pic
    dm, d0, dp = d[rr[inner], jj[inner] - 1], d[rr[inner], jj[inner]], d[rr[inner], jj[inner] + 1]
    den = dm - 2 * d0 + dp
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(den < 0, 0.5 * (dm - dp) / den, 0.0)
    frac[inner] += corr
    pos = base[rr] + (offsets[jj] + frac)[:, None] * normal[None, :]
    h_img, w_img = gray.shape
    inside = (pos[:, 0] > 3) & (pos[:, 0] < w_img - 4) & (pos[:, 1] > 3) & (pos[:, 1] < h_img - 4)
    cand, rows = pos[inside], rr[inside]
    if len(cand) < 2 or len(np.unique(rows)) < 0.4 * samples:
        return None
    # RANSAC : 150 paires de points au hasard = 150 droites candidates
    i = rng.integers(0, len(cand), 150)
    k = rng.integers(0, len(cand), 150)
    valid = rows[i] != rows[k]
    i, k = i[valid], k[valid]
    if len(i) == 0:
        return None
    p, v = cand[i], cand[k] - cand[i]
    nv = np.hypot(v[:, 0], v[:, 1])
    good = nv > 1e-6
    p, v, nv = p[good], v[good], nv[good]
    if len(p) == 0:
        return None
    dist = np.abs((cand[None, :, 0] - p[:, None, 0]) * v[:, None, 1]
                  - (cand[None, :, 1] - p[:, None, 1]) * v[:, None, 0]) / nv[:, None]
    inl = dist < tol                                          # hypotheses x candidats
    hit = np.zeros((len(p), samples), bool)                  # profils distincts par hypothese
    hi, ci = np.nonzero(inl)
    hit[hi, rows[ci]] = True                                  # (pas de produit matriciel : BLAS lancait
    support = hit.sum(axis=1)                                 #  des threads sur tous les coeurs, ~45 % CPU)
    # la droite gagnante = celle soutenue par le plus de normales differentes (au moins 40 %)
    best = int(np.argmax(support))
    if support[best] < 0.4 * samples:
        return None
    points = cand[inl[best]].astype(np.float32)
    # ajustement final de la droite sur les points de la gagnante
    line = cv2.fitLine(points, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    vx, vy, x0, y0 = line
    residual = np.abs((points[:, 0] - x0) * vy - (points[:, 1] - y0) * vx)
    return line, residual


# =================================================================================================
# PARTIE 1 : RECHERCHE COMPLETE (on ne sait pas ou est l'ecran)
# =================================================================================================
# ---------------------------------------------------------------- 1. full search
class EdgeDetectorV2:
    """Bords v2 (apres l'essai reel du 4/12 21 h 45) : dans une piece sombre, l'ecran fait un HALO
    lumineux ; le seuil global (v1) prenait le halo pour le bord -> rectangle trop grand.
    v2 : (1) contour grossier (seuils multiples) ; (2) le long de la normale de chaque bord, on
    releve les fortes baisses de luminosite (interieur -> exterieur) ; (3) le vrai bord est la
    DROITE qui passe par le plus de ces points (RANSAC) : le bord de l'ecran traverse tout le
    cote, alors que le halo (progressif), le texte ou le contenu ne donnent que des points epars
    ou des segments courts ; (4) ajustement fin, 2 passes."""

    name = "edges v2"

    def __init__(self, board_size=(1280, 720)):
        self.screen_corners = screen_corners(board_size)
    # Reglages de la recherche complete :
    #   THRESHOLDS : seuils de luminosite essayes pour isoler les zones claires (None = Otsu, automatique)
    #   SAMPLES    : nombre de normales par cote ; TOL : distance max (px) d'un point a la droite
    THRESHOLDS = (None, 200, 225, 170, 140)          # None = Otsu
    SAMPLES = 48
    MIN_STEP = 10.0                                  # niveaux de gris sur SPAN px
    SPAN = 4
    TOL = 1.5                                        # px : point sur la droite
    PEAK_RATIO = 0.3                                 # candidat : baisse >= 30 % de la plus forte du profil
    # Ecran en THEME SOMBRE : fond de l'ecran a peine plus clair que la piece ; les seuils fixes
    # ne le voient pas. Seulement si les seuils normaux ne trouvent rien (le resultat en theme
    # clair ne change pas) : seuils relatifs au fond (5e centile) et, le long des normales, les
    # baisses faibles sont gardees meme si le texte de l'ecran fait des baisses bien plus fortes.
    DARK_OFFSETS = (12, 20, 35)
    DARK_PEAK_RATIO = 0.0

    # ETAPE 1 : cadre GROSSIER. On garde les pixels plus clairs qu'un seuil, on cherche les grandes
    # zones claires et on les simplifie en quadrilatere (4 coins approximatifs).
    def _rough(self, gray, thresholds=None):
        """Rough quadrilaterals of the bright regions, LARGEST first (one list for all thresholds).

        Before: only the largest one was kept. In a bright room (wall lit, see the TV tests of 10/12)
        the largest bright region is 'TV + wall': its refinement fails or gives a wrong frame, and the
        screen was not found at all. Now the 3 largest regions of every threshold are candidates; the
        caller keeps the largest one that refines into a plausible screen."""
        found = []
        for t in (self.THRESHOLDS if thresholds is None else thresholds):
            if t is None:
                _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            else:
                _, mask = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
                area = cv2.contourArea(contour)
                if area < 0.02 * gray.size or area > 0.9 * gray.size:
                    continue                                  # trop petit, ou seuil sous le fond
                hull = cv2.convexHull(contour)
                peri = cv2.arcLength(hull, True)
                for eps in (0.02, 0.03, 0.05):
                    approx = cv2.approxPolyDP(hull, eps * peri, True)
                    if len(approx) == 4:
                        if cv2.contourArea(approx) > 0.85 * area:
                            quad = order_corners(approx)
                            if all(corner_gap(quad, q) > 8 for _, q in found):
                                found.append((area, quad))
                        break
        found.sort(key=lambda item: -item[0])
        return [quad for _, quad in found]

    def _refine_side(self, gray, a, b, centre, radius, rng, ratio=PEAK_RATIO):
        """Same measure as before (strong drops along the normals, RANSAC line, Huber fit), now
        vectorised (fit_side): the full search was the slow part (Python loops, ~10x slower) and it
        runs exactly when the screen is lost, i.e. when it must be fast."""
        return fit_side(gray, a, b, centre, radius, rng, ratio, self.SAMPLES, self.SPAN,
                        self.MIN_STEP, self.TOL)

    MAX_CANDIDATES = 6

    # ETAPE 2 : pour chaque cadre grossier (du plus grand au plus petit), on mesure finement ses 4 bords
    # (_solve). Le premier qui donne un ecran valable gagne.
    def measure(self, frame, previous=None, accept=None):
        """Full search. accept(corners) -> bool: optional test of a refined candidate (shape of the
        screen); the largest candidate that refines AND passes it wins."""
        gray8 = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        gray = gray8.astype(np.float32)                   # hors image = -1 (ignore), pas 0 (faux bord)
        # Essai sombre du 4/12 22 h 35 : le seuil normal (Otsu ~53) coupait DANS l'ecran sombre
        # (contour grossier faux -> un cote introuvable -> rien). Le repli 'ecran sombre' est donc
        # tente aussi quand le chemin normal echoue, pas seulement quand il ne trouve pas de contour.
        # Un resultat du chemin normal n'est jamais remplace : le theme clair ne change pas.
        # essai normal (ecran clair)
        roughs = self._rough(gray8)[:self.MAX_CANDIDATES]
        for k, rough in enumerate(roughs):
            result = self._solve(gray, rough, self.PEAK_RATIO, "", frame.shape)
            if result is not None and (accept is None or accept(result[1]["points"])):
                # TV tests 10/12: a white soundbar under the TV made one bright region with it.
                # A smaller candidate sharing 3 sides with the winner is the screen itself.
                for inner in roughs[k + 1:]:
                    if inner_of(inner, result[1]["points"]):
                        better = self._solve(gray, inner, self.PEAK_RATIO, "", frame.shape)
                        if better is not None and (accept is None or accept(better[1]["points"])) \
                                and inner_of(better[1]["points"], result[1]["points"]):
                            return better
                return result
        # repli "ecran sombre" : seuils calcules par rapport au niveau du fond de la piece
        floor = float(np.percentile(gray8, 5))
        dark = [floor + k for k in self.DARK_OFFSETS if floor + k < 255]
        for rough in self._rough(gray8, dark)[:self.MAX_CANDIDATES]:
            result = self._solve(gray, rough, self.DARK_PEAK_RATIO, ", dark screen", frame.shape)
            if result is not None and (accept is None or accept(result[1]["points"])):
                return result
        return None

    # Mesure fine des 4 bords autour d'un cadre grossier, en 2 passes (large puis serree), puis coins =
    # croisements des bords, puis H. "qualite" = ecart moyen des points a leur droite (petit = bon).
    def _solve(self, gray, corners, ratio, mode, shape):
        if corners is None:
            return None
        rng = np.random.default_rng(0)
        # 1re passe : rayon large (halo), limite a 30 % de la taille du tableau pour ne pas
        # atteindre le bord oppose ; 2e passe fine autour des droites trouvees.
        size = min(np.hypot(*(corners[2] - corners[1])), np.hypot(*(corners[1] - corners[0])))
        # passe 1 : bande large (le cadre grossier peut etre loin) ; passe 2 : bande de 6 px
        for radius in (int(min(80, max(15, 0.3 * size))), 6):
            centre = corners.mean(axis=0)
            lines, residuals = [], []
            for k in range(4):
                out = self._refine_side(gray, corners[k], corners[(k + 1) % 4], centre, radius, rng,
                                        ratio)
                if out is None:
                    return None
                lines.append(out[0])
                residuals.append(out[1])
            new = []
            for k in range(4):
                c = _intersect(lines[k - 1], lines[k])
                if c is None:
                    return None
                new.append(c)
            corners = np.array(new)
        Hm = fit_homography(corners, self.screen_corners)
        if not plausible(corners, shape):
            return None
        rms = float(np.sqrt(np.mean(np.concatenate(residuals) ** 2)))
        return Hm, {"points": corners, "qualite": rms, "detail": "4 edges (full search%s), gap %.2f px" % (mode, rms)}



# =================================================================================================
# PARTIE 2 : SUIVI EN TEMPS REEL (on sait ou etait l'ecran a l'image precedente)
# =================================================================================================
# A chaque image : 1) PREDICTION avec le flux optique (comment l'image a bouge depuis la derniere fois)
#                  2) RECALAGE : on re-mesure chaque bord, seulement pres de la prediction (rapide)
#                  3) si ca echoue : RECHERCHE COMPLETE (partie 1)
#                  4) si tout echoue mais que le flux est fiable : on garde la prediction (max ~1 s)
# ---------------------------------------------------------------- 2. tracking
class TrackedEdges:
    name = "tracked edges"
    # Reglages du suivi (tous en pixels de la camera sauf indication) :
    SCALE = 0.5                 # flux optique calcule sur l'image reduite de moitie (vitesse)
    RADIUS = 24                 # px camera : recherche du bord autour de la prediction
    MIN_FLOW = 12               # points suivis minimum pour faire confiance au flux
    FB_MAX = 1.0                # px (image reduite) : ecart aller-retour max d'un point suivi
    MAX_FLOW_ONLY = 20          # images de suite sans bord mesure, flux seul (~1 s ; c'etait 5)
    OUT_MARGIN = 6              # px : un cote "hors champ" a au moins 30 % de sa longueur a moins de 6 px du bord
    CHECK_EVERY = 10            # toutes les 10 images suivies : recherche complete de controle
    CHECK_GAP = 15.0            # px camera : si elle trouve un AUTRE cadre, on la croit
    ASPECT = (1.0, 3.5)         # largeur / hauteur moyennes du cadre camera (ecran 16:9 = 1,78)
    WIDE_RADIUS = 60            # px camera : bande de recherche quand le flux est perdu (mouvement rapide)
    MAX_HIDDEN = 2              # cotes visibles mais caches (main, bras, flou) remplaces par le flux
    ASPECT_TOL = 0.2            # vraie largeur / hauteur de l'ecran (implied_aspect) : +- 20 %

    def __init__(self, board_size=(1280, 720), screen_aspect=16 / 9):
        self.v2 = EdgeDetectorV2(board_size)
        self.screen_corners = self.v2.screen_corners
        self.screen_aspect = screen_aspect    # None = pas de controle de la forme reelle
        self.lk = dict(winSize=(21, 21), maxLevel=3,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        self.reset()

    # Demarrer le suivi a partir de coins deja connus (pas utilise par la plateforme).
    def seed(self, frame, corners):
        """Start tracking from corners found by another method (e.g. feature matching)."""
        gray8 = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        self.corners = np.asarray(corners, float).reshape(4, 2)
        self.prev_small = cv2.resize(gray8, None, fx=self.SCALE, fy=self.SCALE, interpolation=cv2.INTER_AREA)
        self.flow_only = self.tracked = 0

    # Oublie tout : la prochaine image fera une recherche complete.
    def reset(self):
        self.corners = None     # 4 coins camera (HG, HD, BD, BG) de la derniere image
        self.prev_small = None
        self.flow_only = 0
        self.tracked = 0        # images suivies depuis la derniere recherche complete

    # ---------------------------------------------------------------- 1. prediction
    # Points faciles a suivre (coins, textures) sur l'ecran et ses bords : on suivra ces points.
    def _features(self, small, corners):
        mask = np.zeros(small.shape, np.uint8)
        quad = (corners * self.SCALE).astype(np.int32)
        cv2.fillConvexPoly(mask, quad, 255)
        mask = cv2.dilate(mask, np.ones((15, 15), np.uint8))       # bords et coins de l'ecran inclus
        return cv2.goodFeaturesToTrack(small, 300, 0.01, 6, mask=mask, blockSize=5)

    # PREDICTION par flux optique : on suit les points d'une image a l'autre (aller ET retour, pour
    # eliminer les points mal suivis), on en deduit le mouvement global de l'image (une homographie
    # "motion"), et on deplace les 4 coins de la meme facon.
    def _predict(self, small):
        """(coins predits, flux fiable ?). Sans flux fiable : coins precedents (camera immobile)."""
        p0 = self._features(self.prev_small, self.corners)
        if p0 is None or len(p0) < self.MIN_FLOW:
            return self.corners.copy(), False
        p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_small, small, p0, None, **self.lk)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(small, self.prev_small, p1, None, **self.lk)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & \
            (np.linalg.norm((back - p0).reshape(-1, 2), axis=1) < self.FB_MAX)
        if good.sum() < self.MIN_FLOW:
            return self.corners.copy(), False
        a, b = p0.reshape(-1, 2)[good] / self.SCALE, p1.reshape(-1, 2)[good] / self.SCALE
        motion, inl = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
        if motion is None or inl.sum() < self.MIN_FLOW:
            return self.corners.copy(), False
        pred = cv2.perspectiveTransform(self.corners.reshape(-1, 1, 2), motion).reshape(4, 2)
        return pred, True

    # ---------------------------------------------------------------- 2. recalage local
    # Mesure d'un bord : la meme fonction fit_side que la recherche complete.
    def _side(self, gray, a, b, centre, radius, rng, ratio):
        """Meme mesure que EdgeDetectorV2._refine_side (fit_side, vectorisee)."""
        v2 = self.v2
        return fit_side(gray, a, b, centre, radius, rng, ratio, v2.SAMPLES, v2.SPAN, v2.MIN_STEP, v2.TOL)

    # Le cote sort-il de l'image camera ? (telephone trop pres : un bord de la tele est hors champ)
    def _out_of_view(self, a, b, shape):
        """Le cote [a, b] sort-il (au moins 30 %) de l'image camera ? Seul cas ou on accepte de
        le remplacer par la droite predite : sinon le suivi peut s'accrocher a un faux cadre
        (vu sur ton essai en fenetre : 3 bords d'une fenetre blanche + 1 predit)."""
        h, w = shape[:2]
        pts = a[None, :] + np.linspace(0, 1, 20)[:, None] * (b - a)[None, :]
        m_ = self.OUT_MARGIN
        out = (pts[:, 0] < m_) | (pts[:, 0] > w - 1 - m_) | (pts[:, 1] < m_) | (pts[:, 1] > h - 1 - m_)
        return out.mean() >= 0.3

    # Controle rapide de forme : largeur / hauteur entre 1 et 3,5 dans l'image.
    def _shape_ok(self, corners):
        """Refuse un cadre aux proportions impossibles pour l'ecran (vu sur ton essai en fenetre :
        une bande blanche de fenetre, 5 fois plus large que haute, prise pour l'ecran)."""
        c = np.asarray(corners, float).reshape(4, 2)
        width = (np.hypot(*(c[1] - c[0])) + np.hypot(*(c[2] - c[3]))) / 2
        height = (np.hypot(*(c[3] - c[0])) + np.hypot(*(c[2] - c[1]))) / 2
        return height > 1 and self.ASPECT[0] <= width / height <= self.ASPECT[1]

    # Controle precis de forme : vraie proportion (implied_aspect) a +-20 % de celle de l'ecran.
    def _real_shape_ok(self, corners, shape):
        """Candidate of a FULL search: its real proportions (camera model, implied_aspect) must be
        those of the screen. On the TV tests the true screen gave 1.75-1.93 (16:9 = 1.78) and the
        wrong frames 1.37 (TV + lit wall) or > 2.5."""
        if not self._shape_ok(corners):
            return False
        if not self.screen_aspect:
            return True
        aspect = implied_aspect(corners, shape)
        return aspect is not None and abs(aspect / self.screen_aspect - 1) <= self.ASPECT_TOL

    # Recherche complete (partie 1) + controle de la vraie forme de l'ecran.
    def _full(self, frame, label="full search"):
        full = self.v2.measure(frame, accept=lambda c: self._real_shape_ok(c, frame.shape))
        if full is None:
            return None
        info = dict(full[1], detail="%s: %s" % (label, full[1]["detail"]))
        return full[0], np.asarray(full[1]["points"], float), info

    @staticmethod
    def _line(a, b):
        v = (b - a) / max(np.hypot(*(b - a)), 1e-9)
        return np.array([v[0], v[1], a[0], a[1]])

    # RECALAGE : re-mesure des 4 bords pres des coins predits. Si un bord est cache (main, bras) ou
    # hors champ, on garde sa droite predite, tant que les autres bords sont bien mesures.
    def _refine(self, gray, corners, shape, hidden_ok=False, radius=None):
        """Recale les 4 bords pres de 'corners'. Un cote hors champ est remplace par sa droite
        predite. Nouveau : si le flux optique est fiable (hidden_ok), jusqu'a MAX_HIDDEN cotes VISIBLES
        mais introuvables (caches par la main / le corps, flous) sont aussi remplaces par leur droite
        predite : les cotes mesures continuent de recaler les coins. Avant, le suivi s'arretait des
        qu'un bras passait devant un bord."""
        rng = np.random.default_rng(0)
        first = self.RADIUS if radius is None else radius
        max_missing = self.MAX_HIDDEN if hidden_ok else 1
        # essai theme clair, puis theme sombre
        for ratio in (self.v2.PEAK_RATIO, self.v2.DARK_PEAK_RATIO):      # theme clair, puis sombre
            c, missing, hidden, residuals = corners.copy(), set(), set(), []
            for rad in (first, 6):
                centre = c.mean(axis=0)
                lines, residuals, missing, hidden = [], [], set(), set()
                for k in range(4):
                    a, b = c[k], c[(k + 1) % 4]
                    out = self._side(gray, a, b, centre, rad, rng, ratio)
                    if out is None:
                        if not self._out_of_view(a, b, gray.shape):
                            if not hidden_ok:
                                missing = {0, 1, 2, 3}           # cote visible mais introuvable
                                break
                            hidden.add(k)
                        missing.add(k)
                        lines.append(self._line(a, b))
                    else:
                        lines.append(out[0])
                        residuals.append(out[1])
                if len(missing) > max_missing:
                    break
                new = [_intersect(lines[k - 1], lines[k]) for k in range(4)]
                if any(p is None for p in new):
                    missing = {0, 1, 2, 3}
                    break
                c = np.array(new)
            if len(missing) > max_missing or not residuals:
                continue
            Hm = fit_homography(c, self.screen_corners)
            if not plausible(c, shape) or not self._shape_ok(c):
                continue
            rms = float(np.sqrt(np.mean(np.concatenate(residuals) ** 2)))
            mode = "" if ratio == self.v2.PEAK_RATIO else ", dark screen"
            out_view = len(missing) - len(hidden)
            detail = "%d edges tracked" % (4 - len(missing))
            if out_view:
                detail += " + %d out of view" % out_view
            if hidden:
                detail += " + %d hidden (flow)" % len(hidden)
            info = {"points": c, "qualite": rms, "hidden": len(hidden),
                    "detail": "%s%s, gap %.2f px" % (detail, mode, rms)}
            return Hm, c, info
        return None

    # ---------------------------------------------------------------- mesure
    # MESURE D'UNE IMAGE (appelee pour chaque image camera, dans le processus de calibration).
    # Renvoie (H, infos) ou None si l'ecran n'est pas trouve.
    def measure(self, frame, previous=None):
        gray8 = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        # image reduite de moitie pour le flux optique (plus rapide)
        small = cv2.resize(gray8, None, fx=self.SCALE, fy=self.SCALE, interpolation=cv2.INTER_AREA)
        grayf = gray8.astype(np.float32)
        pred, flow_ok = (None, False)
        if self.corners is not None and self.prev_small is not None:
            # 1. prediction par flux optique
            pred, flow_ok = self._predict(small)
        out = None
        if pred is not None:
            # 2. recalage des bords pres de la prediction
            found = self._refine(grayf, pred, frame.shape, hidden_ok=flow_ok)
            if found is None and not flow_ok:
                # flux perdu (mouvement rapide, flou) : bande plus large autour de la derniere position
                found = self._refine(grayf, pred, frame.shape, radius=self.WIDE_RADIUS)
                if found is not None and not self._real_shape_ok(found[1], frame.shape):
                    found = None
            if found is not None:
                out = found
                self.tracked += 1
                # de temps en temps, recherche complete de controle : evite de rester accroche a un faux cadre
                if self.tracked >= self.CHECK_EVERY:                    # controle anti-accrochage
                    self.tracked = 0
                    full = self._full(frame, "full search (check)")
                    if full is not None and corner_gap(full[1], found[1]) > self.CHECK_GAP \
                            and not inner_of(found[1], full[1]):
                        out = full
        if out is None:
            out = self._full(frame)                                     # 3. recherche complete
        if out is None and flow_ok and self.flow_only < self.MAX_FLOW_ONLY:   # 4. flux seul
            Hm = fit_homography(pred, self.screen_corners)
            if plausible(pred, frame.shape) and self._shape_ok(pred):
                self.flow_only += 1
                self.corners, self.prev_small = pred, small
                return Hm, {"points": pred, "qualite": float("nan"),
                            "detail": "optical flow only (%d/%d)" % (self.flow_only, self.MAX_FLOW_ONLY)}
        if out is None:
            self.reset()
            return None
        # succes : on memorise les coins et l'image pour la prochaine fois
        Hm, corners, info = out
        self.corners, self.prev_small, self.flow_only = corners, small, 0
        return Hm, info


# =================================================================================================
# PARTIE 3 : CE QUE LA PLATEFORME UTILISE (BoardCalibrator)
# =================================================================================================
# Etats affiches dans le terminal / la vue camera :
#   TRACKING : l'ecran est mesure sur cette image (vert)
#   HELD     : l'image n'a pas donne de mesure, on garde le dernier H pendant `tolerance` secondes
#   FROZEN   : calibration GELEE (touche G) : H ne change plus, meme si la camera bouge
#   LOST     : plus de mesure depuis trop longtemps (le dernier H est garde, peut etre faux)
# ---------------------------------------------------------------- 3. integration API
class BoardCalibrator:
    """What the platform needs: call update(frame) on every camera frame, read H.

    tolerance  seconds during which the last H is kept after a failed frame ("HELD")
    smoothing  0..1, exponential smoothing of the corners when the camera is still
               (a move larger than big_move camera px is followed immediately)
    auto_freeze  None (default) or N seconds: freeze automatically when the corners have not
               moved by more than 1.5 px for N seconds (the teacher stopped moving the camera).
               Off by default: once frozen, a camera move is NOT followed until unfreeze().
    screen_aspect  real width / height of the display (16/9 for a TV); a full search only accepts
               a frame with these proportions (+- 20 %). None = no check.
    image_rect where the platform image is inside the visible screen (fractions, see image_map);
               None = it fills the screen. H then maps the camera to the IMAGE, not to the screen.
    """

    # (gel automatique, non utilise ici : la plateforme met AUTO_FREEZE = False dans tracker.py)
    STILL_PX = 1.5

    def __init__(self, board_size=(1280, 720), tolerance=0.3, smoothing=0.5, big_move=6.0,
                 auto_freeze=None, screen_aspect=16 / 9, image_rect=None):
        # la methode de mesure (parties 1 + 2)
        self.method = TrackedEdges(board_size, screen_aspect)
        self.board_size = tuple(board_size)
        self.A = image_map(board_size, image_rect)     # screen board -> platform image board
        self.tolerance, self.smoothing, self.big_move = tolerance, smoothing, big_move
        self.auto_freeze = auto_freeze
        # H = LA matrice camera -> plateforme (None tant que l'ecran n'a pas ete trouve)
        self.H = None                  # camera -> board
        self.corners = None            # board corners in the camera image (TL, TR, BR, BL)
        self.measured = self.live = self.frozen = False
        self.frozen_by = None          # "manual" / "auto"
        self.info = {}
        self.last_ok = None
        self._still_since = None

    # -- control -----------------------------------------------------------------
    # GELER (touche G) : la camera est supposee fixe, on ne recalcule plus rien.
    def freeze(self, by="manual"):
        """Stop the real-time calibration: H stays as it is (camera assumed fixed)."""
        if self.H is not None:
            self.frozen, self.frozen_by = True, by

    # DEGELER (touche G a nouveau) : la calibration repart en temps reel, depuis zero.
    def unfreeze(self):
        self.frozen, self.frozen_by = False, None
        self._still_since = None
        self.method.reset()

    def toggle_freeze(self):
        self.unfreeze() if self.frozen else self.freeze()

    # -- every frame ---------------------------------------------------------------
    # Version "tout dans le meme thread" (mesure + application). La plateforme utilise plutot
    # CalibrationWorker (board_mapping.py), qui fait la mesure ailleurs et appelle apply().
    def update(self, frame, now=None):
        """Returns H (camera -> board) when it can be trusted, else None."""
        now = time.perf_counter() if now is None else now
        if self.frozen:
            self.measured, self.live = False, True
            return self.H
        return self.apply(self.method.measure(frame), now)

    # APPLIQUER UNE MESURE : met a jour les coins et H. Instantane.
    def apply(self, result, now=None):
        """Takes the result of self.method.measure(frame) (which may run in another process, see
        board_mapping.CalibrationWorker) and updates corners / H / state. Instant."""
        now = time.perf_counter() if now is None else now
        if self.frozen:
            return self.H
        if result is None:
            self.measured, self.info = False, {}
            self.live = (self.H is not None and self.last_ok is not None
                         and now - self.last_ok <= self.tolerance)
            self._still_since = None
            return self.H if self.live else None
        _, self.info = result
        new = np.asarray(self.info["points"], float).reshape(4, 2)
        moved = None if self.corners is None else corner_gap(new, self.corners)
        # LISSAGE : si le cadre a peu bouge (< big_move px), on fait la moyenne avec l'ancien cadre (moins
        # de tremblement). S'il a beaucoup bouge (telephone deplace), on prend directement le nouveau.
        if self.smoothing > 0 and self.live and moved is not None and moved < self.big_move:
            self.corners = self.smoothing * self.corners + (1 - self.smoothing) * new
        else:
            self.corners = new
        # H final = (correction image / ecran A) x (homographie coins camera -> coins ecran)
        self.H = self.A @ fit_homography(self.corners, screen_corners(self.board_size))
        self.measured = self.live = True
        self.last_ok = now
        if self.auto_freeze:
            if moved is not None and moved < self.STILL_PX:
                self._still_since = self._still_since or now
                if now - self._still_since >= self.auto_freeze:
                    self.freeze(by="auto")
            else:
                self._still_since = None
        return self.H

    # UTILISE POUR LE DOIGT : pixels camera -> pixels plateforme.
    def to_board(self, camera_points):
        """Camera pixels -> board (platform) pixels. None if there is no H yet."""
        return None if self.H is None else apply_h(self.H, camera_points)

    @property
    def image_corners(self):
        """Corners of the platform image in the camera image (= corners when it fills the screen)."""
        if self.H is None:
            return None
        return apply_h(np.linalg.inv(self.H), screen_corners(self.board_size))

    # Texte + couleur de l'etat (TRACKING / HELD / FROZEN / LOST), pour le terminal et la vue camera.
    def status(self):
        """(text, BGR colour) for display."""
        name = self.method.name
        if self.frozen:
            return "FROZEN (%s, %s) - press G to resume" % (name, self.frozen_by), (255, 200, 0)
        if self.measured:
            return "TRACKING (%s): %s" % (name, self.info.get("detail", "")), (0, 255, 0)
        if self.live:
            return "HELD (%s, < %.1f s)" % (name, self.tolerance), (0, 200, 255)
        if self.H is None:
            return "NO CALIBRATION YET (%s)" % name, (0, 0, 255)
        return "LOST (%s): last H kept, may be wrong" % name, (0, 0, 255)
