
import queue
import time

try:
    from pynput import keyboard
except Exception:                                   # pynput missing: the app falls back to cv2.waitKeyEx
    keyboard = None


class RemoteListener:
    def __init__(self):
        self.q = queue.SimpleQueue()
        self._down = set()
        self._listener = None
        self.available = False
        if keyboard is None:
            return
        try:
            self._listener = keyboard.Listener(on_press=self._press, on_release=self._release)
            self._listener.daemon = True
            self._listener.start()
            self.available = True
        except Exception:
            pass

    @staticmethod
    def _vk(key):
        if isinstance(key, keyboard.Key):
            return getattr(key.value, "vk", None)
        return getattr(key, "vk", None)

    def _press(self, key):
        vk = self._vk(key)
        if vk is None or vk in self._down:          # ignore the auto-repeat of a held button
            return
        self._down.add(vk)
        self.q.put((vk, time.perf_counter()))

    def _release(self, key):
        self._down.discard(self._vk(key))

    def poll(self):
        """All (vk, time) events received since the last call."""
        out = []
        while True:
            try:
                out.append(self.q.get_nowait())
            except queue.Empty:
                return out

    def stop(self):
        if self._listener:
            self._listener.stop()