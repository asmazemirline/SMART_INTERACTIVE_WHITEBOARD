"""boards.py - files: the inbox of screenshots, saving / opening boards, image I/O.

    inbox/                    drop course screenshots here (drag them in with the file manager)
    saves/<name>/board.png    flattened picture of the board (for reports / sharing)
    saves/<name>/board.json   editable state: strokes + objects (+ images/obj_N.png)

OpenCV is used here only to decode / encode files. Paths go through numpy fromfile/tofile so
names with accents or spaces work on Windows too.
"""
import json
import os
import time

import cv2
import numpy as np

import gfx
from theme import T
from ui import W, H, HEADER, dots

HERE = os.path.dirname(os.path.abspath(__file__))
INBOX = os.path.join(HERE, "inbox")
SAVES = os.path.join(HERE, "saves")
EXTS = (".png", ".jpg", ".jpeg", ".bmp")
MAX_WIDTH = 2000                                  # bigger screenshots are shrunk (box filter) on import


def ensure_dirs():
    os.makedirs(INBOX, exist_ok=True)
    os.makedirs(SAVES, exist_ok=True)


# -- image I/O ---------------------------------------------------------------------------
def load_image(path):
    try:
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    except OSError:
        return None
    if img is None:
        return None
    k = img.shape[1] // MAX_WIDTH
    return gfx.box_downscale(img, k + 1) if k >= 1 else img


def write_png(path, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(path)


def inbox_files():
    """Image files in the inbox, newest first -> [(path, mtime)]."""
    ensure_dirs()
    out = []
    for fn in os.listdir(INBOX):
        if fn.lower().endswith(EXTS):
            p = os.path.join(INBOX, fn)
            out.append((p, os.path.getmtime(p)))
    return sorted(out, key=lambda t: -t[1])


# -- saving ----------------------------------------------------------------------------------
def render_export(app):
    """The board without any interface: background dots + objects + ink."""
    f = np.empty((H - HEADER, W, 3), np.uint8)
    f[:] = T.bg
    dots(f, 0)
    app.scene.draw(f, 0, show_selection=False)
    app.layer("board", W, H - HEADER).composite(f, 0, 0)
    return f


def save_board(app, name=None):
    ensure_dirs()
    name = name or time.strftime("board_%Y-%m-%d_%H-%M-%S")
    folder = os.path.join(SAVES, name)
    imgdir = os.path.join(folder, "images")
    os.makedirs(imgdir, exist_ok=True)
    for fn in os.listdir(imgdir):                                  # overwriting: drop stale images
        os.remove(os.path.join(imgdir, fn))
    objs = []
    for i, o in enumerate(app.scene.objects):
        rel = f"images/obj_{i}.png"
        write_png(os.path.join(folder, rel), o.src)
        objs.append(dict(file=rel, name=o.name, kind=o.kind, x=round(float(o.x), 1), y=round(float(o.y), 1), w=int(o.w)))
    layer = app.layer("board", W, H - HEADER)
    strokes = [dict(pts=[[round(float(x), 1), round(float(y), 1)] for x, y in s["pts"]], key=s["key"],
                    w=int(s["w"]), erase=bool(s["erase"])) for s in layer.strokes]
    with open(os.path.join(folder, "board.json"), "w") as fh:
        json.dump(dict(version=1, objects=objs, strokes=strokes), fh)
    write_png(os.path.join(folder, "board.png"), render_export(app))
    return folder


def list_boards():
    """Saved boards, newest first -> [(folder, label, mtime)]."""
    ensure_dirs()
    out = []
    for d in os.listdir(SAVES):
        js = os.path.join(SAVES, d, "board.json")
        if os.path.exists(js):
            mt = os.path.getmtime(js)
            out.append((os.path.join(SAVES, d), "Autosave" if d == "_autosave" else time.strftime("Board %H:%M:%S", time.localtime(mt)), mt))
    return sorted(out, key=lambda t: -t[2])


def load_board(app, folder):
    """Replace the current board by a saved one (the current one is autosaved first)."""
    from scene import BoardObject
    with open(os.path.join(folder, "board.json")) as fh:
        data = json.load(fh)
    layer = app.layer("board", W, H - HEADER)
    if os.path.basename(folder) != "_autosave" and (layer.strokes or not app.scene.is_empty):
        save_board(app, "_autosave")
    app.scene.clear()
    for o in data["objects"]:
        img = load_image(os.path.join(folder, o["file"]))
        if img is not None:
            app.scene.objects.append(BoardObject(o["name"], o["kind"], img, o["x"], o["y"], o["w"]))
    layer.cur = None
    layer.strokes = [dict(pts=[tuple(p) for p in s["pts"]], key=s["key"], w=s["w"], erase=s["erase"])
                     for s in data["strokes"]]
    layer.rerender()
