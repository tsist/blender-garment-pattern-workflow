"""Screen-space vertex glyphs and matching pick geometry for the paper canvas."""

from dataclasses import dataclass
from math import cos, sin, tau

import gpu
from gpu_extras.batch import batch_for_shader


_DARK = (0.035, 0.060, 0.082, 1.0)
_POINT = (0.70, 0.92, 0.99, 1.0)
_AMBER = (1.0, 0.69, 0.26, 1.0)
_TEAL = (0.34, 1.0, 0.93, 1.0)
_BLUE = (0.53, 0.80, 1.0, 1.0)
_WHITE = (0.99, 0.99, 1.0, 1.0)
PIN_COLOR = (1.0, 0.27, 0.76, 1.0)
_CIRCLE = tuple((cos(tau * i / 16), sin(tau * i / 16)) for i in range(16))
_DIAMOND = ((1, 0), (0, 1), (-1, 0), (0, -1))
_SHAPES = {
    'point-idle': (_CIRCLE, ((5.5, _DARK), (4.2, (0.56, 0.78, 0.86, 1.0)), (1.6, _DARK))),
    'point': (_CIRCLE, ((7, _DARK), (5.5, _POINT), (2.6, _DARK))),
    'hover': (_CIRCLE, ((7, _DARK), (6.0, _AMBER), (1.7, _DARK))),
    'selected': (_CIRCLE, ((7, _DARK), (6.1, _AMBER), (2.3, _WHITE))),
    'pinned': (_CIRCLE, ((12, _DARK), (10.8, PIN_COLOR), (8.5, _DARK),
                         (5.8, PIN_COLOR), (2.0, _WHITE))),
    'handle': (_DIAMOND, ((8, _DARK), (6.6, _BLUE), (2.5, _DARK))),
    'handle-hover': (_DIAMOND, ((8, _DARK), (7.3, _WHITE), (2.5, _AMBER))),
    'draft': (_CIRCLE, ((7, _DARK), (5.5, _TEAL), (2.0, _DARK))),
    'start': (_CIRCLE, ((9, _DARK), (7.5, _TEAL), (4.5, _DARK), (2.3, _TEAL))),
    'invalid': (_CIRCLE, ((8, _DARK), (6.5, (1.0, 0.44, 0.41, 1.0)), (2.0, _WHITE))),
}
_shader = None


@dataclass(frozen=True)
class Target:
    piece: str
    index: int
    pixel: tuple
    handle: str = ''

    @property
    def key(self):
        return self.piece, self.index, self.handle

    def contains(self, pixel):
        dx = abs(pixel[0] - self.pixel[0])
        dy = abs(pixel[1] - self.pixel[1])
        if self.handle:
            return dx + dy <= _SHAPES['handle'][1][0][0]
        radius = _SHAPES['point'][1][0][0]
        return dx * dx + dy * dy <= radius * radius

    def distance_squared(self, pixel):
        return (pixel[0] - self.pixel[0]) ** 2 + (pixel[1] - self.pixel[1]) ** 2


def batch(glyphs):
    global _shader
    if not glyphs:
        return None
    if _shader is None:
        _shader = gpu.shader.from_builtin('SMOOTH_COLOR')
    positions, colors, indices = [], [], []
    for pixel, style in glyphs:
        outline, layers = _SHAPES[style]
        x, y = pixel
        count = len(outline)
        for radius, color in layers:
            start = len(positions)
            positions.append((x, y, 0.0))
            positions.extend((x + radius * dx, y + radius * dy, 0.0) for dx, dy in outline)
            colors.extend((color,) * (count + 1))
            indices.extend((start, start + 1 + i, start + 1 + (i + 1) % count) for i in range(count))
    return batch_for_shader(_shader, 'TRIS', {'pos': positions, 'color': colors}, indices=indices)


def draw(glyph_batch):
    if glyph_batch is not None:
        _shader.bind()
        glyph_batch.draw(_shader)


def reset():
    global _shader
    _shader = None
