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
        canvas=_c("10151C"),
        pen=dict(ink=_c("F2F5F9"), red=_c("FF5C5C"), blue=_c("5AA2FF"),
                 green=_c("3DD68C"), amber=_c("FFB020")),
    ),
    # Light: paper-like, for bright rooms.
    "light": dict(
        bg=_c("F6F3EC"), bg2=_c("ECE8DD"),
        surface=_c("FFFFFF"), surface2=_c("F1EDE3"), border=_c("DCD6C8"),
        text=_c("1B2430"), muted=_c("6B7685"),
        accent=_c("0E9F8E"), on_accent=_c("FFFFFF"),
        accent2=_c("E08A00"), danger=_c("D64545"),
        canvas=_c("FFFFFF"),
        pen=dict(ink=_c("1B2430"), red=_c("E5484D"), blue=_c("2F6FED"),
                 green=_c("1F9D63"), amber=_c("E08A00")),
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
