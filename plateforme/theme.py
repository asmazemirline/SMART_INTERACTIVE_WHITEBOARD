"""theme.py - colour palettes (BGR tuples, as OpenCV expects) and a global theme object `T`.

Usage:  from theme import T ;  T.accent, T.text, T.pen["red"] ...
Switch palette at runtime with set_theme("dark" | "light").
"""


def _c(hexstr):
    """'#RRGGBB' -> (B, G, R)"""
    h = hexstr.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


def mix(a, b, t):
    """Linear mix of two colours: t=0 -> a, t=1 -> b."""
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


PALETTES = {
    # Dark: light "glows" on the board, good contrast when projected.
    "dark": dict(
        bg=_c("0E1217"), bg2=_c("151C25"),
        surface=_c("171E27"), surface2=_c("212B38"), border=_c("2D3948"),
        text=_c("EAEFF5"), muted=_c("8794A5"),
        accent=_c("2DD4BF"), on_accent=_c("06201D"),
        accent2=_c("FFB020"), danger=_c("FF6B6B"),
        canvas=_c("10151C"), shadow=0.45,
        pen=dict(ink=_c("F2F5F9"), red=_c("FF5C5C"), blue=_c("5AA2FF"),
                 green=_c("3DD68C"), amber=_c("FFB020")),
        note=dict(yellow=_c("FFE680"), pink=_c("FFB8C6"), mint=_c("B5EBC9"), blue=_c("B8D8FF")),
    ),
    # Light = "paper and ink" (default): warm paper canvas, ink-navy text, ONE gold accent (the logo gold),
    # white floating cards with soft shadows.
    "light": dict(
        bg=_c("FAF6EE"), bg2=_c("F4EEE2"),
        surface=_c("FFFEFB"), surface2=_c("F1EADC"), border=_c("E2D8C4"),
        text=_c("1F2A44"), muted=_c("7A7566"),
        accent=_c("C2831F"), on_accent=_c("FFFFFF"),
        accent2=_c("2F6FDE"), danger=_c("D6453D"),
        canvas=_c("FAF6EE"), shadow=0.12,
        pen=dict(ink=_c("1F2A44"), red=_c("D6453D"), blue=_c("2F6FDE"),
                 green=_c("2E9E5B"), amber=_c("E8A317")),
        note=dict(yellow=_c("FFE680"), pink=_c("FFB8C6"), mint=_c("B5EBC9"), blue=_c("B8D8FF")),
    ),
}


class _Theme:
    pass


T = _Theme()


def set_theme(name):
    for k, v in PALETTES[name].items():
        setattr(T, k, v)
    T.name = name


set_theme("dark")
