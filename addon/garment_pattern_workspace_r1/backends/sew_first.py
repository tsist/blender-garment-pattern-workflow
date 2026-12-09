"""Per-piece gravity-free sewing state machine (sew_first) and GarmentHold.

Pure NumPy (zero bpy / zero warp dependencies) so it can be unit-tested standalone
and shared cleanly between Pure-Warp NeDO batch and live solvers.

Lifecycle:
1. Initial classification on frame 0:
   - Pieces with no active seams are immediately marked sewn.
   - Connected components whose internal active seams are all closed (< gap_mm)
     are marked sewn.
   - If NO seamed piece starts sewn -> mode = 'together' (fresh from-scratch try-on):
     all seamed pieces float with zero gravity until every active seam closes
     (widest < gap_mm, or p99 < gap_mm and widest stalled, or max_frames reached),
     then all pieces transition to gravity together to prevent half-sewn sag.
   - If SOME seamed pieces already start sewn while others float -> mode = 'per_piece'
     (refit / re-placed single piece onto an already dressed garment):
     GarmentHold temporarily freezes the already-sewn pieces (without touching any
     user-frozen pieces) so seams pull the floating piece to the dressed garment
     instead of lifting or distorting the garment. Once the floating piece closes
     (or stalls), GarmentHold releases automatically.
"""
from __future__ import annotations

import numpy as np


class PieceSewing:
    """Track per-piece sewing closure state over interpolated sewing stations or vertex pairs."""

    def __init__(
        self,
        piece_of_vertex: np.ndarray,
        n_pieces: int,
        *,
        station_a_idx: np.ndarray | None = None,
        station_a_w: np.ndarray | None = None,
        station_b_idx: np.ndarray | None = None,
        station_b_w: np.ndarray | None = None,
        station_stage: np.ndarray | None = None,
        stitches: np.ndarray | None = None,
        gap_mm: float = 3.5,
        max_frames: int = 72,
        stall_frames: int = 16,
        stall_mm: float = 0.5,
    ):
        self.vp = np.asarray(piece_of_vertex, dtype=np.int64)
        self.n = int(n_pieces)
        self.gap_mm = float(gap_mm)
        self.max_frames = max(1, int(max_frames))
        self.stall_frames = max(2, int(stall_frames))
        self.stall_mm = float(stall_mm)

        if station_a_idx is not None and station_b_idx is not None:
            a_idx = np.asarray(station_a_idx, dtype=np.int64).reshape(-1, 2)
            b_idx = np.asarray(station_b_idx, dtype=np.int64).reshape(-1, 2)
            a_w = (
                np.asarray(station_a_w, dtype=np.float64).reshape(-1, 2)
                if station_a_w is not None
                else np.tile(np.array([1.0, 0.0]), (len(a_idx), 1))
            )
            b_w = (
                np.asarray(station_b_w, dtype=np.float64).reshape(-1, 2)
                if station_b_w is not None
                else np.tile(np.array([1.0, 0.0]), (len(b_idx), 1))
            )
            if station_stage is not None and len(station_stage) == len(a_idx):
                stg = np.asarray(station_stage, dtype=np.int64)
                active_mask = stg <= 0
                if not np.any(active_mask) and len(a_idx) > 0:
                    active_mask = stg == int(stg.min())
                a_idx = a_idx[active_mask]
                b_idx = b_idx[active_mask]
                a_w = a_w[active_mask]
                b_w = b_w[active_mask]
            self._use_stations = True
            self.a_idx = a_idx
            self.a_w = a_w
            self.b_idx = b_idx
            self.b_w = b_w
            self.E = np.zeros((0, 2), dtype=np.int64)
            self.pa = self.vp[a_idx[:, 0]] if len(a_idx) else np.zeros(0, dtype=np.int64)
            self.pb = self.vp[b_idx[:, 0]] if len(b_idx) else np.zeros(0, dtype=np.int64)
        else:
            self._use_stations = False
            self.E = np.asarray(stitches if stitches is not None else [], dtype=np.int64).reshape(-1, 2)
            self.a_idx = np.zeros((0, 2), dtype=np.int64)
            self.a_w = np.zeros((0, 2), dtype=np.float64)
            self.b_idx = np.zeros((0, 2), dtype=np.int64)
            self.b_w = np.zeros((0, 2), dtype=np.float64)
            self.pa = self.vp[self.E[:, 0]] if len(self.E) else np.zeros(0, dtype=np.int64)
            self.pb = self.vp[self.E[:, 1]] if len(self.E) else np.zeros(0, dtype=np.int64)

        self.n_links = len(self.pa)
        self.sewn_frame = np.full(self.n, -1, dtype=np.int64)
        self.first: int | None = None
        self.hist: dict[int, float] = {}
        self.all_closed_by: str | None = None
        self.mode: str | None = None
        self.last_widest_mm: float = 0.0
        self.last_p99_mm: float = 0.0
        self.last_med_mm: float = 0.0
        self.closed_at_frame: int | None = None

    def _groups(self, closed: np.ndarray) -> np.ndarray:
        parent = list(range(self.n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for a, b in zip(self.pa[closed], self.pb[closed]):
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[ra] = rb
        return np.array([find(i) for i in range(self.n)], dtype=np.int64)

    def _measure_gaps_mm(self, positions_m: np.ndarray) -> np.ndarray:
        if self.n_links == 0:
            return np.zeros(0, dtype=np.float64)
        x = np.asarray(positions_m, dtype=np.float64)
        if self._use_stations:
            pa = self.a_w[:, 0:1] * x[self.a_idx[:, 0]] + self.a_w[:, 1:2] * x[self.a_idx[:, 1]]
            pb = self.b_w[:, 0:1] * x[self.b_idx[:, 0]] + self.b_w[:, 1:2] * x[self.b_idx[:, 1]]
            return np.linalg.norm(pa - pb, axis=1) * 1000.0
        return np.linalg.norm(x[self.E[:, 0]] - x[self.E[:, 1]], axis=1) * 1000.0

    def step(self, frame: int, positions_m: np.ndarray) -> np.ndarray:
        """Advance state at `frame` using vertex coordinates in metres.

        Returns array of piece indices that transitioned from floating -> sewn at this frame.
        """
        f = int(frame)
        if self.first is None:
            self.first = f
        if self.n_links == 0:
            new = np.nonzero(self.sewn_frame < 0)[0]
            self.sewn_frame[new] = f
            self.mode = self.mode or "together"
            if self.closed_at_frame is None:
                self.closed_at_frame = f
                self.all_closed_by = self.all_closed_by or "no_seams"
            return new

        gap = self._measure_gaps_mm(positions_m)
        closed = gap < self.gap_mm
        widest = float(gap.max())
        p99 = float(np.percentile(gap, 99))
        med = float(np.median(gap))
        self.last_widest_mm = widest
        self.last_p99_mm = p99
        self.last_med_mm = med
        self.hist[f] = widest
        self.hist.pop(f - self.stall_frames - 1, None)

        forced = None
        if widest < self.gap_mm:
            forced = "widest"
        elif (
            (f - self.stall_frames) in self.hist
            and (self.hist[f - self.stall_frames] - widest) < self.stall_mm
            and p99 < max(self.gap_mm * 1.45, 5.0)
            and med < self.gap_mm * 0.75
        ):
            forced = "stalled"
        elif (f - self.first) >= self.max_frames:
            forced = "max_frames"

        if forced:
            closed[:] = True
            self.all_closed_by = self.all_closed_by or forced

        if self.mode == "together" and not forced:
            return np.zeros(0, dtype=np.int64)

        root = self._groups(closed)
        sewn = np.zeros(self.n, dtype=bool)
        has_stitch = np.zeros(self.n, dtype=bool)
        has_stitch[self.pa] = True
        has_stitch[self.pb] = True
        sewn[~has_stitch] = True

        for r in np.unique(root):
            members = root == r
            inside = members[self.pa] & members[self.pb]
            touching = members[self.pa] | members[self.pb]
            has_cross_open = bool(np.any((touching & ~inside) & ~closed))
            is_multi = int(np.count_nonzero(members)) >= 2
            # A 1-piece tube (e.g. pre-wrapped sleeve with closed underarm self-seam) MUST NOT
            # mark itself sewn & freeze via GarmentHold while its cross-piece armscye seams are open!
            if inside.any() and closed[inside].all() and (is_multi or not has_cross_open):
                sewn |= members

        if self.mode is None:
            if (sewn & has_stitch).any():
                self.mode = "per_piece"
            else:
                self.mode = "together"
                sewn &= ~has_stitch

        new = np.nonzero(sewn & (self.sewn_frame < 0))[0]
        self.sewn_frame[new] = f
        if not np.any(self.sewn_frame < 0) and self.closed_at_frame is None:
            self.closed_at_frame = f
            self.all_closed_by = self.all_closed_by or "initial"
        return new

    def floating(self) -> np.ndarray:
        """Boolean array (n_pieces,): True where piece is still floating (zero gravity)."""
        return self.sewn_frame < 0

    def all_sewn(self) -> bool:
        return not bool(np.any(self.sewn_frame < 0))

    def summary(self) -> dict:
        return {
            "mode": self.mode or "disabled",
            "all_sewn": self.all_sewn(),
            "closed_at_frame": int(self.closed_at_frame) if self.closed_at_frame is not None else None,
            "all_closed_by": self.all_closed_by,
            "last_widest_mm": round(float(self.last_widest_mm), 3),
            "last_p99_mm": round(float(self.last_p99_mm), 3),
            "last_med_mm": round(float(self.last_med_mm), 3),
            "floating_pieces": int(np.count_nonzero(self.sewn_frame < 0)),
        }


class GarmentHold:
    """Temporarily freeze already-sewn pieces while a newly placed piece floats to its seam.

    Never hijacks pieces frozen explicitly by the user: user-frozen pieces are excluded
    from `held` and are never released when the hold ends.
    """

    def __init__(self, n_vertices: int, *, stall_frames: int = 20, stall_mm: float = 0.5):
        self.mask = np.zeros(int(n_vertices), dtype=bool)
        self.last_held_pieces: np.ndarray | None = None
        self.off = False
        self.stalled_at: int | None = None
        self.stall_frames = max(0, int(stall_frames))
        self.stall_mm = float(stall_mm)
        self.hist: dict[int, float] = {}
        self.hold_events = 0

    def update(
        self,
        frame: int,
        floating_pieces: np.ndarray,
        user_frozen_pieces: np.ndarray,
        piece_of_vertex: np.ndarray,
        widest_mm: float | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Return (held_pieces, held_vertex_mask, released_vertex_mask) on state change, else None."""
        f = int(frame)
        floating = np.asarray(floating_pieces, dtype=bool)
        user_frozen = np.asarray(user_frozen_pieces, dtype=bool)
        vp = np.asarray(piece_of_vertex, dtype=np.int64)

        held = (~floating) & bool(floating.any())
        sf = self.stall_frames
        if sf > 0 and held.any() and not self.off and widest_mm is not None:
            self.hist[f] = float(widest_mm)
            self.hist.pop(f - sf - 1, None)
            if (f - sf) in self.hist and (self.hist[f - sf] - self.hist[f]) < self.stall_mm:
                self.off = True
                self.stalled_at = f
        if self.off:
            held = np.zeros_like(held)
        held &= ~user_frozen

        if self.last_held_pieces is not None and np.array_equal(held, self.last_held_pieces):
            return None

        on = held[vp] if len(vp) else np.zeros(0, dtype=bool)
        user_v = user_frozen[vp] if len(vp) else np.zeros(0, dtype=bool)
        on = on & ~user_v
        back = self.mask & ~on & ~user_v
        self.mask = on
        self.last_held_pieces = held.copy()
        if on.any():
            self.hold_events += 1
        return held, on, back

    def summary(self) -> dict:
        return {
            "active_held_verts": int(np.count_nonzero(self.mask)),
            "hold_events": int(self.hold_events),
            "stalled_at": self.stalled_at,
        }
