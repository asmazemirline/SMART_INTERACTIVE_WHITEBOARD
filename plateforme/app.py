"""app.py - application core: navigation stack, pointer, clicks, chrome (header/footer), rendering.

The core is independent from any window: feed it input and call render().

    app.feed_pointer(x, y)   pointer position in BOARD pixels (0..1279, 0..719)
    app.feed_lost()          pointer not detected
    app.click("left"|"right") click at the current pointer position
    app.on_key(code)         raw key code (maps the remote buttons to clicks)
"""
import json
import os

import numpy as np

import gfx
import media
import screens
import theme
from drawing import DrawingLayer, PenState
from icons import draw_icon
from theme import T, mix
from ui import Button, key_chip, W, H, HEADER, FOOTER
import time
from remote import RemoteListener

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CFG = {
    "theme": "dark",
    "smoothing": 0.6,                    # 1.0 = off, smaller = steadier pointer
    # OpenCV waitKeyEx codes: [Linux, Windows, Windows, Linux, dev key]. Use Settings > "Learn" to override.
    # NEXT = Page Down / Right arrow  (left click)   |   PREVIOUS = Page Up / Left arrow  (right click)
    "keys": {"left": [65366, 2228224, 2555904, 65363, 100],
             "right": [65365, 2162688, 2424832, 65361, 97]},

    "remote_vk" : {"left": [34], "right": [33]},
    "remote_global": True,
    "debounce": 0.25,
}


class App:
    def __init__(self, cfg_path=None):
        self.cfg_path = cfg_path or os.path.join(HERE, "config.json")
        self.cfg = self._load_cfg()
        theme.set_theme(self.cfg["theme"])
        self.frame = np.zeros((H, W, 3), np.uint8)
        self.target = np.array([W / 2, H / 2], np.float32)
        self.pointer = self.target.copy()
        self.pointer_visible = True
        self.pointer_tint = None
        self.source_name = "mouse"
        self.ripples = []
        self.t = 0.0
        self.pen = PenState()
        self.layers = {}
        self._gallery = None
        self.last_key, self.learning, self.quit = None, None, False
        self.last_vk, self._laste_remote, self._learn_t = None, -9.0,-9.0
        self.remote = RemoteListener() if self.cfg["remote_global"] else None
        self._build_bg()
        self.stack = []
        self.go("home")
        self.chrome = [Button((W - 32 - 100, 12, 100, 40), "Home", icon="home", on_click=self.home),
                       Button((W - 32 - 100 - 112, 12, 100, 40), "Back", icon="back", on_click=self.back)]

    # -- config -----------------------------------------------------------------
    def _load_cfg(self):
        cfg = json.loads(json.dumps(DEFAULT_CFG))
        try:
            with open(self.cfg_path) as fh:
                user = json.load(fh)
            cfg.update({k: v for k, v in user.items() if k != "keys"})
            cfg["keys"].update(user.get("keys", {}))
        except (OSError, ValueError):
            pass
        return cfg

    def save_cfg(self):
        try:
            with open(self.cfg_path, "w") as fh:
                json.dump(self.cfg, fh, indent=2)
        except OSError:
            pass

    # -- navigation ---------------------------------------------------------------
    @property
    def screen(self):
        return self.stack[-1]

    def go(self, name, **kw):
        self.stack.append(screens.REGISTRY[name](self, **kw))

    def replace(self, name, **kw):
        self.stack[-1] = screens.REGISTRY[name](self, **kw)

    def back(self):
        if len(self.stack) > 1:
            self.screen_leave()
            self.stack.pop()

    def home(self):
        self.screen_leave()
        del self.stack[1:]

    def screen_leave(self):
        for lay in self.layers.values():
            lay.end()                      # never leave a pen stuck down

    def reset(self):
        """Clear every drawing and return to the main menu."""
        for lay in self.layers.values():
            lay.clear()
        self.pen = PenState()
        self.home()
        self.stack[0] = screens.REGISTRY["home"](self)

    def request_quit(self):
        self.quit = True

    # -- shared resources -----------------------------------------------------------
    def layer(self, key, w, h):
        if key not in self.layers:
            self.layers[key] = DrawingLayer(w, h)
        return self.layers[key]

    def gallery(self):
        if self._gallery is None:
            self._gallery = media.build_gallery(os.path.join(HERE, "assets", "images"))
        return self._gallery

    def set_theme(self, name):
        theme.set_theme(name)
        self.cfg["theme"] = name
        self._build_bg()
        for lay in self.layers.values():
            lay.rerender()
        self.save_cfg()

    def set_smoothing(self, k):
        self.cfg["smoothing"] = k
        self.save_cfg()

    def _build_bg(self):
        self.bg = gfx.make_background(W, H, T.bg, T.bg2, T.accent, 0.10 if T.name == "dark" else 0.06)

    # -- input ----------------------------------------------------------------------------
    def feed_pointer(self, x, y):
        self.target[:] = (min(max(x, 0), W - 1), min(max(y, 0), H - 1))
        self.pointer_visible = True

    def feed_lost(self):
        self.pointer_visible = False

    def click(self, button):
        pos = (float(self.pointer[0]), float(self.pointer[1]))
        self.ripples.append((pos, self.t, button))
        if button == "left" and len(self.stack) > 1:
            for w in self.chrome:
                if w.hit(pos):
                    w.on_click()
                    return
        self.screen.click(button, pos)

    def action_for(self, code):
        if code is None:
            return None
        for action in ("left", "right"):
            if code in self.cfg["keys"][action]:
                return action
        return None

    def learn(self, action):
        self.learning = action

    def on_key(self, code):
        if code is None or code < 0:
            return
        if code == 27:                                   # Esc
            if self.learning:
                self.learning = None
                self._learn_t = time.perf_counter()
            else:
                self.quit = True
            return
        self.last_key = code
        if self.learning:
            self.cfg["keys"][self.learning] = [code]
            self.learning = None
            self.save_cfg()
            return
        action = self.action_for(code)
        if action:
            self.remote_click(action)

    # -- frame ------------------------------------------------------------------------------
    def remote_click(self, action):
        now = time.perf_counter()
        if now - self._laste_remote < self.cfg.get("debounce", 0.25):
            return
        self._laste_remote = now
        self.click(action)

    def _poll_remote(self):

        if not self.remote:
            return
        for vk, t in self.remote.poll():
            self.last_vk = vk
            if self.learning or abs(t - self._learn_t) < 0.2:
                continue
            for action in ("left", "right"):
                if vk in self.cfg["remote_vk"][action]:
                    self.remote_click(action)

    def close(self):
        if self.remote:
            self.remote.stop()
        

    def tick(self, dt):
        self._poll_remote()
        dt = min(dt, 0.1)
        self.t += dt
        k = float(self.cfg["smoothing"])
        if k >= 0.99:
            self.pointer[:] = self.target
        else:
            self.pointer += (self.target - self.pointer) * (1 - (1 - k) ** (dt * 60))
        self.screen.update(dt)

    def render(self):
        f = self.frame
        f[:] = self.bg
        self.pointer_tint = None
        self._draw_header(f)
        self.screen.draw(f)
        self._draw_footer(f)
        self._draw_ripples(f)
        self._draw_pointer(f)
        return f

    def _draw_header(self, f):
        gfx.fill_circle(f, 44, 32, 11, T.accent)
        gfx.fill_circle(f, 44, 32, 4, T.bg)
        x = 66 + gfx.text(f, "EduBoard", 66, 32, 0.75, T.text, bold=True) + 22
        crumbs = [s.crumb for s in self.stack]
        for i, c in enumerate(crumbs):
            last = i == len(crumbs) - 1
            if i:
                draw_icon(f, "next", x + 6, 32, 5, T.muted, 2)
                x += 22
            x += gfx.text(f, c, x, 32, 0.6, T.text if last else T.muted) + 12
        gfx.fill_rect(f, 0, HEADER - 1, W, 1, T.border, 0.7)
        if len(self.stack) > 1:
            for w in self.chrome:
                w.hover = w.hit(self.pointer)
                w.draw(f)

    def _draw_footer(self, f):
        y = H - FOOTER // 2 - 2
        gfx.fill_rect(f, 0, H - FOOTER, W, 1, T.border, 0.7)
        left, right = self.screen.hints()
        x = key_chip(f, 32, y, "LEFT CLICK", left)
        if right:
            key_chip(f, x, y, "RIGHT CLICK", right)
        px, py = self.pointer
        status = f"x {int(px):4d}   y {int(py):4d}" + ("" if self.pointer_visible else "   pointer lost")
        gfx.text(f, f"{self.source_name}   |   {status}", W - 32, y, 0.46,
                 T.muted if self.pointer_visible else T.danger, "r")

    def _draw_ripples(self, f):
        keep = []
        for (pos, t0, button) in self.ripples:
            e = (self.t - t0) / 0.5
            if e >= 1:
                continue
            keep.append((pos, t0, button))
            col = T.accent if button == "left" else T.accent2
            gfx.ring(f, pos[0], pos[1], 12 + 46 * e, 3, col, (1 - e) ** 1.5)
        self.ripples = keep

    def _draw_pointer(self, f):
        if not self.pointer_visible:
            return
        x, y = float(self.pointer[0]), float(self.pointer[1])
        tint = self.pointer_tint
        gfx.fill_circle(f, x, y, 22, tint or T.accent2, 0.16)
        gfx.ring(f, x, y, 15, 3, tint or T.accent2)
        gfx.fill_circle(f, x, y, 4.5, tint or T.accent2)
