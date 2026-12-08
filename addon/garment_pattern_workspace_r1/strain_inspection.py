"""Read-only principal stretch on the published material triangles."""
from dataclasses import dataclass

import numpy as np


# The 20% display boundary matches the fitting audit's paper-area diagnostic.
# It is not a solver limit or a material failure criterion.
BANDS = (
    ('≤0%', (.10, .34, .78, 1.)),
    ('0–10%', (.09, .68, .58, 1.)),
    ('10–20%', (.90, .79, .18, 1.)),
    ('20–50%', (.96, .36, .08, 1.)),
    ('>50%', (.78, .06, .24, 1.)),
    ('无效', (.46, .45, .49, 1.)),
)


@dataclass
class Reading:
    stretch: np.ndarray
    bands: np.ndarray
    area_mm2: float
    over_mm2: float
    invalid: int


class Chart:
    def __init__(self, paper_mm, triangles):
        self.triangles = np.asarray(triangles, dtype=np.intp).reshape(-1, 3)
        uv = np.asarray(paper_mm, dtype=np.float64).reshape(-1, 2)
        count = len(self.triangles)
        self.good = np.zeros(count, dtype=bool)
        self.area = np.zeros(count)
        self.inverse = np.empty((0, 2, 2))
        if not count or not len(uv):
            return
        patches = uv[self.triangles] * .001
        edges = (patches[:, 1:] - patches[:, :1]).transpose(0, 2, 1)
        determinant = edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]
        # Same paper-area cutoff as the independent offline fit audit, in m².
        self.good = np.isfinite(determinant) & (np.abs(determinant) / 2 > 1e-14)
        self.area[self.good] = np.abs(determinant[self.good]) * 500000.
        self.inverse = np.linalg.inv(edges[self.good])

    def measure(self, points_m):
        xyz = np.asarray(points_m, dtype=np.float64)[self.triangles[self.good]]
        gradients = (xyz[:, 1:] - xyz[:, :1]).transpose(0, 2, 1) @ self.inverse
        valid = np.isfinite(gradients).all(axis=(1, 2))
        stretch = np.full(len(self.triangles), np.nan)
        indexes = np.flatnonzero(self.good)[valid]
        # Principal material stretch is the maximum singular value of the
        # 3-by-2 deformation gradient; its two columns define a 2-by-2 Gram matrix.
        a, b = gradients[valid].transpose(2, 0, 1)
        aa, bb = (a * a).sum(axis=1), (b * b).sum(axis=1)
        ab = (a * b).sum(axis=1)
        stretch[indexes] = np.sqrt((aa + bb + np.hypot(aa - bb, 2. * ab)) * .5)
        bands = np.full(len(stretch), len(BANDS) - 1, dtype=np.uint8)
        bands[indexes] = np.searchsorted((1., 1.1, 1.2, 1.5), stretch[indexes])
        return Reading(stretch, bands, float(self.area[indexes].sum()),
                       float(self.area[stretch > 1.2].sum()), len(stretch) - len(indexes))


class Piece:
    def __init__(self, paper, triangles):
        self.paper, self.triangles = paper, triangles
        self.chart = Chart(paper, triangles)
        self.points = self.reading = None

    def measure(self, points):
        if self.points is not points:
            self.reading = self.chart.measure(points)
            self.points = points
        return self.reading


def percent(over, area):
    return f'{100. * over / area:.1f}%' if area > 0 else '无有效面积'

