"""font.py - a small TrueType engine written with NumPy only (no FreeType, no cv2.putText).

    parse .ttf (glyf outlines, composite glyphs, cmap, hmtx)
      -> flatten quadratic Beziers into polygons
      -> scan-convert with non-zero winding: 5 sub-scanlines per pixel, exact horizontal coverage
      -> cached coverage masks per glyph / per string, blended by gfx.text

Fonts live in assets/fonts (Poppins, SIL Open Font License - see OFL.txt).
"""
import os
import struct
from functools import lru_cache

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = os.path.join(HERE, "assets", "fonts")
SS = 5                                           # vertical sub-scanlines per pixel


class TTF:
    def __init__(self, path):
        with open(path, "rb") as fh:
            self.d = d = fh.read()
        n = struct.unpack(">H", d[4:6])[0]
        self.tab = {}
        for i in range(n):
            tag, _, off, ln = struct.unpack(">4sIII", d[12 + 16 * i:28 + 16 * i])
            self.tab[tag.decode()] = (off, ln)
        t = self.tab
        self.upem = struct.unpack(">H", d[t["head"][0] + 18:t["head"][0] + 20])[0]
        self.loc_fmt = struct.unpack(">h", d[t["head"][0] + 50:t["head"][0] + 52])[0]
        self.nglyphs = struct.unpack(">H", d[t["maxp"][0] + 4:t["maxp"][0] + 6])[0]
        self.nhm = struct.unpack(">H", d[t["hhea"][0] + 34:t["hhea"][0] + 36])[0]
        o = t["loca"][0]
        if self.loc_fmt == 0:
            self.loca = np.frombuffer(d[o:o + 2 * (self.nglyphs + 1)], ">u2").astype(np.int64) * 2
        else:
            self.loca = np.frombuffer(d[o:o + 4 * (self.nglyphs + 1)], ">u4").astype(np.int64)
        self.cmap = self._cmap()
        self._poly_cache = {}
        self.cap = self._cap_height()

    # -- tables -------------------------------------------------------------------------
    def _cmap(self):
        d, (o, _) = self.d, self.tab["cmap"]
        n = struct.unpack(">H", d[o + 2:o + 4])[0]
        best = None
        for i in range(n):
            pid, eid, off = struct.unpack(">HHI", d[o + 4 + 8 * i:o + 12 + 8 * i])
            if (pid, eid) in ((3, 1), (0, 3), (0, 4), (3, 10)) and struct.unpack(">H", d[o + off:o + off + 2])[0] == 4:
                best = o + off
        m = {}
        s = best
        segx2 = struct.unpack(">H", d[s + 6:s + 8])[0]
        sc = segx2 // 2
        end = struct.unpack(f">{sc}H", d[s + 14:s + 14 + segx2])
        st = struct.unpack(f">{sc}H", d[s + 16 + segx2:s + 16 + 2 * segx2])
        dl = struct.unpack(f">{sc}h", d[s + 16 + 2 * segx2:s + 16 + 3 * segx2])
        ro_pos = s + 16 + 3 * segx2
        ro = struct.unpack(f">{sc}H", d[ro_pos:ro_pos + segx2])
        for i in range(sc):
            for c in range(st[i], end[i] + 1):
                if c == 0xFFFF:
                    continue
                if ro[i] == 0:
                    g = (c + dl[i]) & 0xFFFF
                else:
                    p = ro_pos + 2 * i + ro[i] + 2 * (c - st[i])
                    g = struct.unpack(">H", d[p:p + 2])[0]
                    g = (g + dl[i]) & 0xFFFF if g else 0
                m[c] = g
        return m

    def advance(self, gid):
        o = self.tab["hmtx"][0]
        i = min(gid, self.nhm - 1)
        return struct.unpack(">H", self.d[o + 4 * i:o + 4 * i + 2])[0]

    def _cap_height(self):
        pts = self.polys(self.cmap.get(ord("H"), 0))
        return max(p[:, 1].max() for p in pts) if pts else 0.7 * self.upem

    # -- outlines ---------------------------------------------------------------------------
    def polys(self, gid, depth=0):
        """Glyph outline -> list of Nx2 float arrays (font units, y up), curves flattened."""
        if gid in self._poly_cache:
            return self._poly_cache[gid]
        d = self.d
        base = self.tab["glyf"][0]
        a, b = self.loca[gid], self.loca[gid + 1]
        out = []
        if b > a and depth < 6:
            o = base + a
            nc = struct.unpack(">h", d[o:o + 2])[0]
            o += 10
            if nc >= 0:
                ends = struct.unpack(f">{nc}H", d[o:o + 2 * nc]); o += 2 * nc
                il = struct.unpack(">H", d[o:o + 2])[0]; o += 2 + il
                npt = ends[-1] + 1 if nc else 0
                flags = []
                while len(flags) < npt:
                    f = d[o]; o += 1
                    flags.append(f)
                    if f & 8:
                        r = d[o]; o += 1
                        flags += [f] * r
                flags = flags[:npt]
                xs, ys = [], []
                for vals, sb, same in ((xs, 2, 16), (ys, 4, 32)):
                    v = 0
                    for f in flags:
                        if f & sb:
                            dv = d[o]; o += 1
                            v += dv if f & same else -dv
                        elif not f & same:
                            v += struct.unpack(">h", d[o:o + 2])[0]; o += 2
                        vals.append(v)
                s = 0
                for e in ends:
                    out.append(_flatten(xs[s:e + 1], ys[s:e + 1], [f & 1 for f in flags[s:e + 1]]))
                    s = e + 1
            else:                                                     # composite glyph
                while True:
                    fl, gi = struct.unpack(">HH", d[o:o + 4]); o += 4
                    if fl & 1:
                        dx, dy = struct.unpack(">hh", d[o:o + 4]); o += 4
                    else:
                        dx, dy = struct.unpack(">bb", d[o:o + 2]); o += 2
                    if not fl & 2:
                        dx = dy = 0
                    m = np.eye(2)
                    if fl & 8:
                        m = np.eye(2) * (struct.unpack(">h", d[o:o + 2])[0] / 16384); o += 2
                    elif fl & 0x40:
                        sx, sy = struct.unpack(">hh", d[o:o + 4]); o += 4
                        m = np.diag([sx / 16384, sy / 16384])
                    elif fl & 0x80:
                        a1, b1, c1, d1 = struct.unpack(">hhhh", d[o:o + 8]); o += 8
                        m = np.array([[a1, b1], [c1, d1]]) / 16384
                    for p in self.polys(gi, depth + 1):
                        out.append(p @ m + (dx, dy))
                    if not fl & 0x20:
                        break
        out = [np.asarray(p, np.float64) for p in out if len(p) > 2]
        self._poly_cache[gid] = out
        return out


def _flatten(xs, ys, on):
    """TrueType contour (on/off-curve points) -> polyline."""
    pts = list(zip(xs, ys, on))
    n = len(pts)
    if n == 0:
        return []
    # make sure we start on an on-curve point
    k = next((i for i, p in enumerate(pts) if p[2]), None)
    if k is None:
        mx = ((pts[0][0] + pts[-1][0]) / 2, (pts[0][1] + pts[-1][1]) / 2, 1)
        pts = [mx] + pts
    else:
        pts = pts[k:] + pts[:k]
    pts.append(pts[0])
    out = [pts[0][:2]]
    i = 1
    cur = pts[0][:2]
    while i < len(pts):
        x, y, o = pts[i]
        if o:
            out.append((x, y)); cur = (x, y); i += 1
        else:
            nx, ny, no = pts[i + 1] if i + 1 < len(pts) else pts[0]
            if no:
                end = (nx, ny); i += 2
            else:
                end = ((x + nx) / 2, (y + ny) / 2); i += 1
            t = np.linspace(0, 1, 9)[1:, None]
            c0, c1, c2 = np.array(cur), np.array([x, y]), np.array(end)
            out += list(((1 - t) ** 2) * c0 + 2 * (1 - t) * t * c1 + t * t * c2)
            cur = end
    return out


# -- rasteriser ------------------------------------------------------------------------------
def _raster(polys, k):
    """polys in font units (y up); k = px per unit. -> (coverage HxW float32, left, top_above_baseline)."""
    if not polys:
        return np.zeros((0, 0), np.float32), 0, 0
    allp = np.vstack(polys) * k
    x0, x1 = int(np.floor(allp[:, 0].min())) - 1, int(np.ceil(allp[:, 0].max())) + 1
    y0, y1 = int(np.floor(allp[:, 1].min())) - 1, int(np.ceil(allp[:, 1].max())) + 1   # y up
    w, h = x1 - x0, y1 - y0
    ex0, ey0, ex1, ey1 = [], [], [], []
    for p in polys:
        q = p * k
        q = np.column_stack([q[:, 0] - x0, y1 - q[:, 1]])                # y down, origin top-left
        r = np.roll(q, -1, axis=0)
        ex0.append(q[:, 0]); ey0.append(q[:, 1]); ex1.append(r[:, 0]); ey1.append(r[:, 1])
    ex0, ey0, ex1, ey1 = map(np.concatenate, (ex0, ey0, ex1, ey1))
    keep = ey0 != ey1
    ex0, ey0, ex1, ey1 = ex0[keep], ey0[keep], ex1[keep], ey1[keep]
    dirs = np.where(ey1 > ey0, 1, -1)
    lo, hi = np.minimum(ey0, ey1), np.maximum(ey0, ey1)
    slope = (ex1 - ex0) / (ey1 - ey0)
    cov = np.zeros((h, w + 2), np.float32)
    for r in range(h):
        row = np.zeros(w + 3, np.float64)
        for s in range(SS):
            y = r + (s + 0.5) / SS
            m = (lo <= y) & (y < hi)
            if not m.any():
                continue
            xs = ex0[m] + (y - ey0[m]) * slope[m]
            o = np.argsort(xs)
            xs, dv = xs[o], dirs[m][o]
            wn = np.cumsum(dv)
            ins = wn[:-1] != 0
            a, b = xs[:-1][ins], xs[1:][ins]
            for pos, sg in ((a, 1.0), (b, -1.0)):
                ix = np.clip(np.floor(pos).astype(int), 0, w)
                fr = np.clip(pos - ix, 0, 1)
                np.add.at(row, ix, sg * (1 - fr))
                np.add.at(row, ix + 1, sg * fr)
        cov[r] = (np.cumsum(row)[:w + 2] / SS).astype(np.float32)
    return np.clip(cov[:, :w], 0, 1), x0, y1                              # y1 = rows above baseline


# -- public API ------------------------------------------------------------------------------------
_FILES = {"regular": "Poppins-Regular.ttf", "medium": "Poppins-Medium.ttf", "bold": "Poppins-Bold.ttf"}
_HAND = "PatrickHand-Regular.ttf"           # handwriting (sticky notes, titles) - optional, OFL
_loaded = {}


def get(weight):
    if weight not in _loaded:
        _loaded[weight] = TTF(os.path.join(FONT_DIR, _HAND if weight == "hand" else _FILES[weight]))
    return _loaded[weight]


def has_hand():
    return os.path.exists(os.path.join(FONT_DIR, _HAND))


def available():
    return all(os.path.exists(os.path.join(FONT_DIR, f)) for f in _FILES.values())


@lru_cache(maxsize=4096)
def _glyph(weight, gid, px):
    f = get(weight)
    return _raster(f.polys(gid), px / f.upem)


@lru_cache(maxsize=2048)
def string_mask(s, px, weight):
    """-> (mask HxW float32, x_offset, ascent_rows_above_baseline, advance_width)"""
    f = get(weight)
    k = px / f.upem
    items, x = [], 0.0
    for ch in s:
        gid = f.cmap.get(ord(ch), 0)
        if ch not in "  ":
            cov, gx, gy = _glyph(weight, gid, px)
            if cov.size:
                items.append((cov, int(round(x)) + gx, gy))
        x += f.advance(gid) * k
    width = x
    if not items:
        return np.zeros((1, 1), np.float32), 0, 0, width
    left = min(i[1] for i in items)
    right = max(i[1] + i[0].shape[1] for i in items)
    top = max(i[2] for i in items)
    bot = max(i[0].shape[0] - i[2] for i in items)
    m = np.zeros((top + bot, right - left), np.float32)
    for cov, gx, gy in items:
        r0, c0 = top - gy, gx - left
        sub = m[r0:r0 + cov.shape[0], c0:c0 + cov.shape[1]]
        np.maximum(sub, cov, out=sub)
    return m, left, top, width
