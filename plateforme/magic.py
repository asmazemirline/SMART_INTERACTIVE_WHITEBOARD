"""magic.py - "Magic Ink": clean up a hand-drawn stroke the moment the pen is lifted.

A shaky finger-drawn line / circle / ellipse / rectangle / triangle becomes the perfect shape, and a
zig-zag scribble over existing ink erases it. Pure geometry on the stroke points (NumPy only, a few
milliseconds): no model, no network, works offline.

    analyse(pts) -> None | {"kind": "line"|"circle"|"ellipse"|"rect"|"triangle", "pts": [...]}
                         | {"kind": "scribble", "bbox": (x0, y0, x1, y1)}
"""
import numpy as np


def _arr(pts):
    return np.asarray(pts, np.float64)


def _smooth(a, k=5):
    """Moving average (keeps both end points) - removes finger jitter before the analysis."""
    if len(a) < k + 2:
        return a
    pad = k // 2
    p = np.vstack([np.repeat(a[:1], pad, axis=0), a, np.repeat(a[-1:], pad, axis=0)])
    ker = np.ones(k) / k
    out = np.c_[np.convolve(p[:, 0], ker, "valid"), np.convolve(p[:, 1], ker, "valid")]
    out[0], out[-1] = a[0], a[-1]
    return out


def path_length(a):
    return float(np.sum(np.hypot(*np.diff(a, axis=0).T))) if len(a) > 1 else 0.0


def resample(a, n):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(a, axis=0).T))]
    if d[-1] < 1e-9:
        return np.repeat(a[:1], n, axis=0)
    t = np.linspace(0, d[-1], n)
    return np.c_[np.interp(t, d, a[:, 0]), np.interp(t, d, a[:, 1])]


def _rdp(a, eps):
    """Douglas-Peucker: indices of the kept vertices."""
    keep = np.zeros(len(a), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(a) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        p, q = a[i], a[j]
        d = q - p
        n = np.hypot(*d)
        seg = a[i + 1:j]
        dist = (np.hypot(*(seg - p).T) if n < 1e-9
                else np.abs(d[0] * (seg[:, 1] - p[1]) - d[1] * (seg[:, 0] - p[0])) / n)
        k = int(np.argmax(dist))
        if dist[k] > eps:
            m = i + 1 + k
            keep[m] = True
            stack += [(i, m), (m, j)]
    return np.flatnonzero(keep)


def _line(a, L):
    chord = float(np.hypot(*(a[-1] - a[0])))
    if L < 50 or chord / L < 0.93:
        return None
    d = a[-1] - a[0]
    dev = np.abs(d[0] * (a[:, 1] - a[0, 1]) - d[1] * (a[:, 0] - a[0, 0])) / chord
    if dev.max() > max(0.07 * chord, 9.0):
        return None
    p0, p1 = a[0].copy(), a[-1].copy()
    ang = np.degrees(np.arctan2(d[1], d[0])) % 180
    if min(ang, 180 - ang) < 7:                      # nearly horizontal -> horizontal
        p1[1] = p0[1]
    elif abs(ang - 90) < 7:                          # nearly vertical -> vertical
        p1[0] = p0[0]
    return {"kind": "line", "pts": [tuple(p0), tuple(p1)]}


def _ellipse(a):
    c0 = a.mean(axis=0)
    w, v = np.linalg.eigh(np.cov((a - c0).T))
    u = (a - c0) @ v                                  # principal-axes coordinates
    lo, hi = u.min(axis=0), u.max(axis=0)
    ctr, half = (lo + hi) / 2, (hi - lo) / 2
    if half.min() < 12:
        return None
    r = np.hypot(*((u - ctr) / half).T)
    err = float(np.mean(np.abs(r - 1)))
    if err > 0.10 or r.max() > 1.45:
        return None
    centre = c0 + v @ ctr
    if half.min() / half.max() > 0.85:                # circle
        rad = float(half.mean())
        t = np.linspace(0, 2 * np.pi, 73)
        pts = np.c_[centre[0] + rad * np.cos(t), centre[1] + rad * np.sin(t)]
        return {"kind": "circle", "pts": [tuple(p) for p in pts], "err": err}
    ang = np.arctan2(v[1, 0], v[0, 0])                # direction of the first axis
    deg = np.degrees(ang) % 180
    if min(deg, 180 - deg) < 10:
        ang = 0.0
    elif abs(deg - 90) < 10:
        ang = np.pi / 2
    ca, sa = np.cos(ang), np.sin(ang)
    t = np.linspace(0, 2 * np.pi, 73)
    ex, ey = half[0] * np.cos(t), half[1] * np.sin(t)
    if ang in (0.0, np.pi / 2):                       # snapped: axis-aligned ellipse
        ex, ey = (half[0] * np.cos(t), half[1] * np.sin(t)) if ang == 0.0 else (half[1] * np.cos(t), half[0] * np.sin(t))
        pts = np.c_[centre[0] + ex, centre[1] + ey]
    else:
        R = np.array([[ca, -sa], [sa, ca]])
        pts = centre + np.c_[ex, ey] @ R.T
    return {"kind": "ellipse", "pts": [tuple(p) for p in pts], "err": err}


def _outline_error(a, q):
    """Mean distance from the stroke points `a` to the closed outline `q`, relative to the half-size."""
    q = np.asarray(q, np.float64)
    best = np.full(len(a), np.inf)
    for p0, p1 in zip(q[:-1], q[1:]):
        d = p1 - p0
        n2 = max(float(d @ d), 1e-9)
        t = np.clip(((a - p0) @ d) / n2, 0, 1)
        best = np.minimum(best, np.hypot(*(a - (p0 + t[:, None] * d)).T))
    half = float(np.mean(a.max(axis=0) - a.min(axis=0))) / 2
    return float(best.mean() / max(half, 1.0))


def _refine(closed, idx, v, L):
    """Corners = intersections of the best-fit lines of the sides (smoothing rounds the real corners)."""
    m = len(v)
    lines = []
    for i in range(m):
        seg = closed[idx[i]:idx[i + 1] + 1]
        part = seg[int(0.2 * len(seg)):int(np.ceil(0.8 * len(seg)))]
        if len(part) < 3:
            return v
        c = part.mean(axis=0)
        lines.append((c, np.linalg.eigh(np.cov((part - c).T))[1][:, 1]))
    out = []
    for i in range(m):
        (c1, d1), (c2, d2) = lines[i - 1], lines[i]
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 0.2:                  # nearly parallel sides: keep the vertex
            out.append(v[i])
            continue
        p = c1 + np.linalg.solve(A, c2 - c1)[0] * d1
        out.append(p if np.hypot(*(p - v[i])) < 0.25 * L else v[i])
    return np.array(out)


def _polygon(a, L):
    closed = np.vstack([a, a[:1]])
    idx = _rdp(closed, 0.045 * L)
    v = closed[idx][:-1] if idx[-1] == len(closed) - 1 else closed[idx]
    if idx[-1] == len(closed) - 1 and len(v) in (3, 4):
        v = _refine(closed, idx, v, L)
    if len(v) == 3:
        q = np.vstack([v, v[:1]])
        return {"kind": "triangle", "pts": [tuple(p) for p in q], "err": _outline_error(a, q)}
    if len(v) == 4:
        e = np.roll(v, -1, axis=0) - v
        n = np.hypot(*e.T)
        if n.min() < 0.12 * n.max():
            return None
        cosang = np.abs(np.sum(e * np.roll(e, -1, axis=0), axis=1) / (n * np.roll(n, -1)))
        if cosang.max() > 0.42:                       # every corner within ~65-115 degrees
            return None
        ang = np.degrees(np.arctan2(e[:, 1], e[:, 0])) % 90
        if np.all((ang < 12) | (ang > 78)):           # axis-aligned rectangle
            x0, y0 = v.min(axis=0)
            x1, y1 = v.max(axis=0)
            q = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])
        else:
            q = np.vstack([v, v[:1]])
        return {"kind": "rect", "pts": [tuple(p) for p in q], "err": _outline_error(a, q)}
    return None


def _closed_ok(a, L):
    diag = float(np.hypot(*(a.max(axis=0) - a.min(axis=0))))
    return L >= 120 and diag >= 60 and float(np.hypot(*(a[-1] - a[0]))) < 0.15 * L   # small loops = letters


def _scribble(a, L):
    x0, y0 = a.min(axis=0)
    x1, y1 = a.max(axis=0)
    diag = float(np.hypot(x1 - x0, y1 - y0))
    if diag < 25 or diag > 380 or L / diag < 4.5:
        return None
    r = resample(a, 90)
    d = np.diff(r, axis=0)
    h = np.arctan2(d[:, 1], d[:, 0])
    turn = np.abs((np.diff(h) + np.pi) % (2 * np.pi) - np.pi)
    sharp = int(np.sum(turn > np.radians(100)))
    if sharp < 5:
        return None
    return {"kind": "scribble", "bbox": (float(x0), float(y0), float(x1), float(y1))}


def analyse(pts):
    if len(pts) < 8:
        return None
    raw = _arr(pts)
    a = _smooth(raw)
    L = path_length(a)
    res = _line(a, L)
    if res:
        return res
    if _closed_ok(a, L):
        sm = resample(_smooth(raw, 9), 72)
        cands = [c for c in (_ellipse(resample(a, 72)), _polygon(sm, path_length(sm))) if c]
        if cands:                                    # the better fit wins (square vs circle...)
            return min(cands, key=lambda c: c["err"])
    return _scribble(raw, path_length(raw))


def covered(pts, bbox, frac=0.3):
    """True when at least `frac` of the points of a stroke fall inside bbox (grown by 12 px)."""
    a = _arr(pts)
    x0, y0, x1, y1 = bbox
    inside = (a[:, 0] >= x0 - 12) & (a[:, 0] <= x1 + 12) & (a[:, 1] >= y0 - 12) & (a[:, 1] <= y1 + 12)
    return float(inside.mean()) >= frac
