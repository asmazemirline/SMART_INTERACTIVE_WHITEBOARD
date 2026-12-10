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

Requirement: the platform must fill the whole display/projection (full screen). Tested on real
phone recordings of a laptop screen (light and dark theme); NOT yet validated with the projector.
"""
import time

import cv2
import numpy as np


# ---------------------------------------------------------------- geometry
def fit_homography(src, dst):
    """Least-squares homography from N >= 4 point pairs (DLT, 8 unknowns, h33 = 1).
    Copied unchanged from Djalil's calibration.py. src: camera points, dst: board points."""
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    h, *_ = np.linalg.lstsq(np.array(A, float), np.array(b, float), rcond=None)
    return np.append(h, 1.0).reshape(3, 3)


def apply_h(H, pts):
    """Apply H to 2D points (perspective division included). From Djalil's calibration.py."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def screen_corners(board_size):
    """Corners of the displayed image, in board pixels (pixel edges): TL, TR, BR, BL."""
    w, h = board_size
    return np.array([(-0.5, -0.5), (w - 0.5, -0.5), (w - 0.5, h - 0.5), (-0.5, h - 0.5)])


def plausible(corners, frame_shape, min_area=0.02):
    """Quadrilateral convex and large enough (>= 2 % of the camera image)."""
    quad = np.asarray(corners, np.float32).reshape(4, 2)
    if not np.all(np.isfinite(quad)) or not cv2.isContourConvex(quad):
        return False
    return cv2.contourArea(quad) >= min_area * frame_shape[0] * frame_shape[1]


def corner_gap(a, b):
    """Largest distance (camera px) between two sets of 4 corners."""
    return float(np.max(np.hypot(*(np.asarray(a, float) - np.asarray(b, float)).reshape(4, 2).T)))


def _intersect(l1, l2):
    """Intersection of two lines (vx, vy, x0, y0)."""
    (vx1, vy1, x1, y1), (vx2, vy2, x2, y2) = l1, l2
    det = vx1 * (-vy2) - vy1 * (-vx2)
    if abs(det) < 1e-9:
        return None
    t = ((x2 - x1) * (-vy2) - (y2 - y1) * (-vx2)) / det
    return np.array([x1 + t * vx1, y1 + t * vy1])


def order_corners(quad):
    """TL, TR, BR, BL (image y axis points down)."""
    quad = np.asarray(quad, float).reshape(4, 2)
    centre = quad.mean(axis=0)
    angles = np.arctan2(quad[:, 1] - centre[1], quad[:, 0] - centre[0])
    quad = quad[np.argsort(angles)]
    start = int(np.argmin(quad.sum(axis=1)))
    return np.roll(quad, -start, axis=0)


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

    def _rough(self, gray, thresholds=None):
        best = None
        for t in (self.THRESHOLDS if thresholds is None else thresholds):
            if t is None:
                _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            else:
                _, mask = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(contour)
            if area < 0.02 * gray.size or area > 0.9 * gray.size:
                continue                                  # trop petit, ou seuil sous le fond
            hull = cv2.convexHull(contour)
            peri = cv2.arcLength(hull, True)
            for eps in (0.02, 0.03, 0.05):
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4:
                    if cv2.contourArea(approx) > 0.85 * area and (best is None or area > best[0]):
                        best = (area, order_corners(approx))
                    break
        return None if best is None else best[1]

    def _refine_side(self, gray, a, b, centre, radius, rng, ratio=PEAK_RATIO):
        side = b - a
        length = float(np.hypot(*side))
        if length < 40:
            return None
        normal = np.array([-side[1], side[0]]) / length
        if np.dot((a + b) / 2 - centre, normal) < 0:
            normal = -normal                              # normale vers l'exterieur
        ts = np.linspace(0.1, 0.9, self.SAMPLES)
        offsets = np.arange(-radius, radius + 1, 1.0)
        base = a[None, :] + ts[:, None] * side[None, :]
        xs = (base[:, None, 0] + offsets[None, :] * normal[0]).astype(np.float32)
        ys = (base[:, None, 1] + offsets[None, :] * normal[1]).astype(np.float32)
        prof = cv2.remap(gray, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=-1)
        span = self.SPAN
        drop = prof[:, :-span] - prof[:, span:]
        drop[(prof[:, :-span] < 0) | (prof[:, span:] < 0)] = 0
        h_img, w_img = gray.shape
        cand, rows = [], []
        for row in range(drop.shape[0]):                  # candidats : sommets forts de chaque profil
            d = drop[row]
            peak = float(d.max())
            if peak < self.MIN_STEP:
                continue
            for j in np.argsort(d)[::-1][:12]:
                if d[j] < max(self.MIN_STEP, ratio * peak):
                    break
                if 0 < j < len(d) - 1 and (d[j] < d[j - 1] or d[j] < d[j + 1]):
                    continue                              # pas un sommet local
                frac = span / 2.0
                if 0 < j < len(d) - 1:
                    den = d[j - 1] - 2 * d[j] + d[j + 1]
                    if den < 0:
                        frac += 0.5 * (d[j - 1] - d[j + 1]) / den
                pos = base[row] + (offsets[j] + frac) * normal
                if 3 < pos[0] < w_img - 4 and 3 < pos[1] < h_img - 4:
                    cand.append(pos)
                    rows.append(row)
        if len(set(rows)) < 0.4 * self.SAMPLES:
            return None
        cand, rows = np.array(cand), np.array(rows)
        best = None
        for _ in range(150):                              # RANSAC : la droite la plus soutenue
            i, k = rng.choice(len(cand), 2, replace=False)
            if rows[i] == rows[k]:
                continue
            p, q = cand[i], cand[k]
            v = q - p
            nv = np.hypot(*v)
            if nv < 1e-6:
                continue
            dist = np.abs((cand[:, 0] - p[0]) * v[1] - (cand[:, 1] - p[1]) * v[0]) / nv
            inl = dist < self.TOL
            support = len(set(rows[inl]))                 # nb de profils (pas de points) soutenant
            if best is None or support > best[0]:
                best = (support, inl)
        if best is None or best[0] < 0.4 * self.SAMPLES:
            return None
        points = cand[best[1]].astype(np.float32)
        line = cv2.fitLine(points, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        vx, vy, x0, y0 = line
        residual = np.abs((points[:, 0] - x0) * vy - (points[:, 1] - y0) * vx)
        return line, residual

    def measure(self, frame, previous=None):
        gray8 = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        gray = gray8.astype(np.float32)                   # hors image = -1 (ignore), pas 0 (faux bord)
        # Essai sombre du 4/12 22 h 35 : le seuil normal (Otsu ~53) coupait DANS l'ecran sombre
        # (contour grossier faux -> un cote introuvable -> rien). Le repli 'ecran sombre' est donc
        # tente aussi quand le chemin normal echoue, pas seulement quand il ne trouve pas de contour.
        # Un resultat du chemin normal n'est jamais remplace : le theme clair ne change pas.
        result = self._solve(gray, self._rough(gray8), self.PEAK_RATIO, "", frame.shape)
        if result is None:
            floor = float(np.percentile(gray8, 5))
            rough = self._rough(gray8, [floor + k for k in self.DARK_OFFSETS if floor + k < 255])
            result = self._solve(gray, rough, self.DARK_PEAK_RATIO, ", dark screen", frame.shape)
        return result

    def _solve(self, gray, corners, ratio, mode, shape):
        if corners is None:
            return None
        rng = np.random.default_rng(0)
        # 1re passe : rayon large (halo), limite a 30 % de la taille du tableau pour ne pas
        # atteindre le bord oppose ; 2e passe fine autour des droites trouvees.
        size = min(np.hypot(*(corners[2] - corners[1])), np.hypot(*(corners[1] - corners[0])))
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



# ---------------------------------------------------------------- 2. tracking
class TrackedEdges:
    name = "tracked edges"
    SCALE = 0.5                 # flux optique calcule sur l'image reduite de moitie (vitesse)
    RADIUS = 24                 # px camera : recherche du bord autour de la prediction
    MIN_FLOW = 12               # points suivis minimum pour faire confiance au flux
    FB_MAX = 1.0                # px (image reduite) : ecart aller-retour max d'un point suivi
    MAX_FLOW_ONLY = 5           # images de suite sans bord mesure, flux seul
    OUT_MARGIN = 6              # px : un cote "hors champ" a au moins 30 % de sa longueur a moins de 6 px du bord
    CHECK_EVERY = 10            # toutes les 10 images suivies : recherche complete de controle
    CHECK_GAP = 15.0            # px camera : si elle trouve un AUTRE cadre, on la croit
    ASPECT = (1.0, 3.5)         # largeur / hauteur moyennes du cadre camera (ecran 16:9 = 1,78)

    def __init__(self, board_size=(1280, 720)):
        self.v2 = EdgeDetectorV2(board_size)
        self.screen_corners = self.v2.screen_corners
        self.lk = dict(winSize=(21, 21), maxLevel=3,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        self.reset()

    def reset(self):
        self.corners = None     # 4 coins camera (HG, HD, BD, BG) de la derniere image
        self.prev_small = None
        self.flow_only = 0
        self.tracked = 0        # images suivies depuis la derniere recherche complete

    # ---------------------------------------------------------------- 1. prediction
    def _features(self, small, corners):
        mask = np.zeros(small.shape, np.uint8)
        quad = (corners * self.SCALE).astype(np.int32)
        cv2.fillConvexPoly(mask, quad, 255)
        mask = cv2.dilate(mask, np.ones((15, 15), np.uint8))       # bords et coins de l'ecran inclus
        return cv2.goodFeaturesToTrack(small, 300, 0.01, 6, mask=mask, blockSize=5)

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
    def _side(self, gray, a, b, centre, radius, rng, ratio):
        """Meme mesure que EdgeDetectorV2._refine_side (candidats = fortes baisses de luminosite
        le long des normales, droite RANSAC soutenue par le plus de profils, ajustement Huber),
        mais VECTORISEE (numpy, sans boucle Python) : ~10 fois plus rapide."""
        v2 = self.v2
        side = b - a
        length = float(np.hypot(*side))
        if length < 40:
            return None
        normal = np.array([-side[1], side[0]]) / length
        if np.dot((a + b) / 2 - centre, normal) < 0:
            normal = -normal
        n_rows = v2.SAMPLES
        ts = np.linspace(0.1, 0.9, n_rows)
        offsets = np.arange(-radius, radius + 1, 1.0)
        base = a[None, :] + ts[:, None] * side[None, :]
        xs = (base[:, None, 0] + offsets[None, :] * normal[0]).astype(np.float32)
        ys = (base[:, None, 1] + offsets[None, :] * normal[1]).astype(np.float32)
        prof = cv2.remap(gray, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
        span = v2.SPAN
        d = prof[:, :-span] - prof[:, span:]
        d[(prof[:, :-span] < 0) | (prof[:, span:] < 0)] = 0
        peak = d.max(axis=1, keepdims=True)
        left = np.pad(d, ((0, 0), (1, 0)), constant_values=-np.inf)[:, :-1]
        right = np.pad(d, ((0, 0), (0, 1)), constant_values=-np.inf)[:, 1:]
        ok = (d >= np.maximum(v2.MIN_STEP, ratio * peak)) & (d >= left) & (d >= right)
        score = np.where(ok, d, -np.inf)
        top = np.argsort(score, axis=1)[:, -12:]                 # 12 plus forts par profil
        rr = np.repeat(np.arange(n_rows), top.shape[1])
        jj = top.ravel()
        keep = np.isfinite(score[rr, jj])
        rr, jj = rr[keep], jj[keep]
        frac = np.full(len(jj), span / 2.0)
        inner = (jj > 0) & (jj < d.shape[1] - 1)
        dm, d0, dp = d[rr[inner], jj[inner] - 1], d[rr[inner], jj[inner]], d[rr[inner], jj[inner] + 1]
        den = dm - 2 * d0 + dp
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.where(den < 0, 0.5 * (dm - dp) / den, 0.0)
        frac[inner] += corr
        pos = base[rr] + (offsets[jj] + frac)[:, None] * normal[None, :]
        h_img, w_img = gray.shape
        inside = (pos[:, 0] > 3) & (pos[:, 0] < w_img - 4) & (pos[:, 1] > 3) & (pos[:, 1] < h_img - 4)
        cand, rows = pos[inside], rr[inside]
        if len(cand) < 2 or len(np.unique(rows)) < 0.4 * n_rows:
            return None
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
        inl = dist < v2.TOL                                       # hypotheses x candidats
        onehot = np.zeros((len(cand), n_rows), np.float32)
        onehot[np.arange(len(cand)), rows] = 1
        support = ((inl.astype(np.float32) @ onehot) > 0).sum(axis=1)   # profils distincts
        best = int(np.argmax(support))
        if support[best] < 0.4 * n_rows:
            return None
        points = cand[inl[best]].astype(np.float32)
        line = cv2.fitLine(points, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        vx, vy, x0, y0 = line
        residual = np.abs((points[:, 0] - x0) * vy - (points[:, 1] - y0) * vx)
        return line, residual

    def _out_of_view(self, a, b, shape):
        """Le cote [a, b] sort-il (au moins 30 %) de l'image camera ? Seul cas ou on accepte de
        le remplacer par la droite predite : sinon le suivi peut s'accrocher a un faux cadre
        (vu sur ton essai en fenetre : 3 bords d'une fenetre blanche + 1 predit)."""
        h, w = shape[:2]
        pts = a[None, :] + np.linspace(0, 1, 20)[:, None] * (b - a)[None, :]
        m_ = self.OUT_MARGIN
        out = (pts[:, 0] < m_) | (pts[:, 0] > w - 1 - m_) | (pts[:, 1] < m_) | (pts[:, 1] > h - 1 - m_)
        return out.mean() >= 0.3

    def _shape_ok(self, corners):
        """Refuse un cadre aux proportions impossibles pour l'ecran (vu sur ton essai en fenetre :
        une bande blanche de fenetre, 5 fois plus large que haute, prise pour l'ecran)."""
        c = np.asarray(corners, float).reshape(4, 2)
        width = (np.hypot(*(c[1] - c[0])) + np.hypot(*(c[2] - c[3]))) / 2
        height = (np.hypot(*(c[3] - c[0])) + np.hypot(*(c[2] - c[1]))) / 2
        return height > 1 and self.ASPECT[0] <= width / height <= self.ASPECT[1]

    @staticmethod
    def _line(a, b):
        v = (b - a) / max(np.hypot(*(b - a)), 1e-9)
        return np.array([v[0], v[1], a[0], a[1]])

    def _refine(self, gray, corners, shape):
        """Recale les 4 bords pres de 'corners' ; 1 cote manquant toleré (droite predite)."""
        rng = np.random.default_rng(0)
        for ratio in (self.v2.PEAK_RATIO, self.v2.DARK_PEAK_RATIO):      # theme clair, puis sombre
            c, missing, residuals = corners.copy(), set(), []
            for radius in (self.RADIUS, 6):
                centre = c.mean(axis=0)
                lines, residuals, missing = [], [], set()
                for k in range(4):
                    out = self._side(gray, c[k], c[(k + 1) % 4], centre, radius, rng, ratio)
                    if out is None:
                        if not self._out_of_view(c[k], c[(k + 1) % 4], gray.shape):
                            missing = {0, 1, 2, 3}                   # cote visible mais introuvable
                            break
                        missing.add(k)
                        lines.append(self._line(c[k], c[(k + 1) % 4]))
                    else:
                        lines.append(out[0])
                        residuals.append(out[1])
                if len(missing) > 1:
                    break
                new = [_intersect(lines[k - 1], lines[k]) for k in range(4)]
                if any(p is None for p in new):
                    missing = {0, 1, 2, 3}
                    break
                c = np.array(new)
            if len(missing) > 1:
                continue
            Hm = fit_homography(c, self.screen_corners)
            if not plausible(c, shape) or not self._shape_ok(c):
                continue
            rms = float(np.sqrt(np.mean(np.concatenate(residuals) ** 2)))
            mode = "" if ratio == self.v2.PEAK_RATIO else ", dark screen"
            detail = "4 edges tracked%s" % mode if not missing else "3 edges tracked + 1 out of view%s" % mode
            return Hm, c, {"points": c, "qualite": rms, "detail": "%s, gap %.2f px" % (detail, rms)}
        return None

    # ---------------------------------------------------------------- mesure
    def measure(self, frame, previous=None):
        gray8 = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        small = cv2.resize(gray8, None, fx=self.SCALE, fy=self.SCALE, interpolation=cv2.INTER_AREA)
        pred, flow_ok = (None, False)
        if self.corners is not None and self.prev_small is not None:
            pred, flow_ok = self._predict(small)
        out = None
        if pred is not None:
            found = self._refine(gray8.astype(np.float32), pred, frame.shape)
            if found is not None:
                out = found
                self.tracked += 1
                if self.tracked >= self.CHECK_EVERY:                    # controle anti-accrochage
                    self.tracked = 0
                    full = self.v2.measure(frame)
                    if full is not None and self._shape_ok(full[1]["points"]) and corner_gap(full[1]["points"], found[1]) > self.CHECK_GAP:
                        info = dict(full[1], detail="full search (check): " + full[1]["detail"])
                        out = (full[0], np.asarray(full[1]["points"], float), info)
        if out is None:
            full = self.v2.measure(frame)                                # 3. recherche complete
            if full is not None and self._shape_ok(full[1]["points"]):
                info = dict(full[1], detail="full search: " + full[1]["detail"])
                out = (full[0], np.asarray(full[1]["points"], float), info)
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
        Hm, corners, info = out
        self.corners, self.prev_small, self.flow_only = corners, small, 0
        return Hm, info




# ---------------------------------------------------------------- 3. integration API
class BoardCalibrator:
    """What the platform needs: call update(frame) on every camera frame, read H.

    tolerance  seconds during which the last H is kept after a failed frame ("HELD")
    smoothing  0..1, exponential smoothing of the corners when the camera is still
               (a move larger than big_move camera px is followed immediately)
    auto_freeze  None (default) or N seconds: freeze automatically when the corners have not
               moved by more than 1.5 px for N seconds (the teacher stopped moving the camera).
               Off by default: once frozen, a camera move is NOT followed until unfreeze().
    """

    STILL_PX = 1.5

    def __init__(self, board_size=(1280, 720), tolerance=0.3, smoothing=0.5, big_move=6.0,
                 auto_freeze=None):
        self.method = TrackedEdges(board_size)
        self.board_size = tuple(board_size)
        self.tolerance, self.smoothing, self.big_move = tolerance, smoothing, big_move
        self.auto_freeze = auto_freeze
        self.H = None                  # camera -> board
        self.corners = None            # board corners in the camera image (TL, TR, BR, BL)
        self.measured = self.live = self.frozen = False
        self.frozen_by = None          # "manual" / "auto"
        self.info = {}
        self.last_ok = None
        self._still_since = None

    # -- control -----------------------------------------------------------------
    def freeze(self, by="manual"):
        """Stop the real-time calibration: H stays as it is (camera assumed fixed)."""
        if self.H is not None:
            self.frozen, self.frozen_by = True, by

    def unfreeze(self):
        self.frozen, self.frozen_by = False, None
        self._still_since = None
        self.method.reset()

    def toggle_freeze(self):
        self.unfreeze() if self.frozen else self.freeze()

    # -- every frame ---------------------------------------------------------------
    def update(self, frame, now=None):
        """Returns H (camera -> board) when it can be trusted, else None."""
        now = time.perf_counter() if now is None else now
        if self.frozen:
            self.measured, self.live = False, True
            return self.H
        result = self.method.measure(frame)
        if result is None:
            self.measured, self.info = False, {}
            self.live = (self.H is not None and self.last_ok is not None
                         and now - self.last_ok <= self.tolerance)
            self._still_since = None
            return self.H if self.live else None
        _, self.info = result
        new = np.asarray(self.info["points"], float).reshape(4, 2)
        moved = None if self.corners is None else corner_gap(new, self.corners)
        if self.smoothing > 0 and self.live and moved is not None and moved < self.big_move:
            self.corners = self.smoothing * self.corners + (1 - self.smoothing) * new
        else:
            self.corners = new
        self.H = fit_homography(self.corners, screen_corners(self.board_size))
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

    def to_board(self, camera_points):
        """Camera pixels -> board (platform) pixels. None if there is no H yet."""
        return None if self.H is None else apply_h(self.H, camera_points)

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
