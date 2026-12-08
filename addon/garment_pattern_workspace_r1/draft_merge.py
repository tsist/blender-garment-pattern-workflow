"""Preview and merge one pair of coincident neighbours in an open stroke."""

from dataclasses import dataclass
from math import dist

from .gestures import Knot


_COINCIDENT = 1e-6


@dataclass(frozen=True)
class MergePreview:
    indices: tuple
    positions: tuple
    source: tuple


def _pairs(knots):
    for remove in range(1, len(knots)):
        keep = remove - 1
        if dist(knots[keep].point, knots[remove].point) <= _COINCIDENT:
            yield keep, remove
    if len(knots) >= 3 and dist(knots[0].point, knots[-1].point) <= _COINCIDENT:
        yield 0, len(knots) - 1


def prepare(draft, pointer=None):
    """Choose a pair for display without changing the stroke or its history."""
    if draft.held is not None or draft.repair is not None:
        raise ValueError('松开当前画笔后再预览合并。')
    knots = tuple(draft.vertices)
    pairs = list(_pairs(knots))
    if not pairs:
        raise ValueError('当前笔画没有相邻的重合点。')

    def priority(pair):
        failure_hits = sum(f'{draft.id}-p{index + 1}' in draft.failure_points for index in pair)
        pointer_gap = 0.0 if pointer is None else dist(knots[pair[0]].point, pointer)
        return -failure_hits, pointer_gap, pair

    picked = min(pairs, key=priority)
    result = MergePreview(picked, tuple(knots[index].point for index in picked), knots)
    draft.merge_preview = result
    return result


def cancel(draft):
    previewed = draft.merge_preview is not None
    draft.merge_preview = None
    return previewed


def confirm(draft, before_change):
    """Merge the previewed pair and record one undo step in the open stroke."""
    preview = draft.merge_preview
    if preview is None:
        raise ValueError('请先预览需要合并的两点。')
    if tuple(draft.vertices) != preview.source or draft.held is not None or draft.repair is not None:
        cancel(draft)
        raise ValueError('笔画已修改，请重新预览。')
    keep, remove = preview.indices
    retained, discarded = draft.vertices[keep], draft.vertices[remove]
    handle = retained.handle if any(retained.handle) else discarded.handle
    merged = Knot(retained.point, retained.through or discarded.through, handle)
    before_change(draft)
    draft.vertices[keep] = merged
    del draft.vertices[remove]
    cancel(draft)
    return preview
