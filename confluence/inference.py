"""Collect matched-noise probes and apply the fitted Confluence maps."""

import numpy as np

from . import _fit


def collect_probes(streams, direct, second):
    """Return direct (B, C) rows and replayed (new C, new B) rows.

    streams contains 32 complete noise streams in eight (U, V, -U, -V)
    quartets. direct(stream) returns a pair of one-dimensional blocks.
    second(order, reveal, stream) returns the one-dimensional missing block.
    The callbacks must reuse the supplied stream without modifying it.
    """
    streams = tuple(streams)
    if len(streams) != 32:
        raise ValueError("Eight complete noise quartets are required")

    draws = [(np.asarray(b, dtype=float).copy(), np.asarray(c, dtype=float).copy())
             for b, c in map(direct, streams)]
    if any(b.ndim != 1 or c.ndim != 1 for b, c in draws):
        raise ValueError("Direct draws must contain one-dimensional blocks")

    replays = []
    for index, stream in enumerate(streams):
        b, c = draws[index ^ 1]
        new_c = np.asarray(second("BC", b.copy(), stream), dtype=float).copy()
        new_b = np.asarray(second("CB", c.copy(), stream), dtype=float)
        if new_c.shape != c.shape or new_b.shape != b.shape:
            raise ValueError("A replay must have the shape of the second block")
        replays.append(np.concatenate((new_c, new_b)))

    return np.stack([np.concatenate(pair) for pair in draws]), np.stack(replays)


class Confluence:
    """Fit a correction once for an observed context and two missing blocks."""

    def __init__(self, direct, replay, b_times, c_times):
        q = np.asarray(direct, dtype=float)
        z = np.asarray(replay, dtype=float)
        b = np.asarray(b_times, dtype=int)
        c = np.asarray(c_times, dtype=int)
        if b.ndim != 1 or c.ndim != 1 or min(len(b), len(c)) == 0:
            raise ValueError("Time labels must be one-dimensional nonempty arrays")
        self.sizes = (len(b), len(c))
        nb, nc = self.sizes
        if q.shape != (32, nb + nc) or z.shape != q.shape:
            raise ValueError("Expected 32 probe rows with columns for both blocks")
        if not np.isfinite(q).all() or not np.isfinite(z).all():
            raise ValueError("Probe values must be finite")
        blocks = (q[:, :nb], q[:, nb:], z[:, :nc], z[:, nc:])
        if any(block.var(axis=0).sum() <= 0 for block in blocks):
            raise ValueError("Each probe block must have nonzero spread")

        ref = np.concatenate((q[:, nb:], q[:, :nb]), axis=1)
        ref_groups = ref.reshape(8, 4, -1)
        replay_groups = z.reshape(8, 4, -1)
        ref_centres = ((ref_groups[:, 0] + ref_groups[:, 2])
                       + (ref_groups[:, 1] + ref_groups[:, 3])) * 0.25
        replay_centres = ((replay_groups[:, 0] + replay_groups[:, 2])
                          + (replay_groups[:, 1] + replay_groups[:, 3])) * 0.25
        radius = np.linalg.norm((ref_centres - replay_centres).mean(axis=0))
        tolerance = (64 * np.finfo(float).eps * max(np.linalg.norm(ref), np.linalg.norm(z))
                     / np.sqrt(32))
        self.radius = 0.0 if radius <= tolerance else float(radius)
        self._state, _ = _fit.fit(q, z, b, c, ["Integrated"])

    def correct(self, order, first, second):
        """Return rows in (B, C) order, preserving the first reveal in each row."""
        if order not in ("BC", "CB"):
            raise ValueError("Use BC or CB")
        direction = int(order == "CB")
        reveal = np.asarray(first, dtype=float)
        raw = np.asarray(second, dtype=float)
        if raw.ndim != 2 or raw.shape[1] != self.sizes[1 - direction]:
            raise ValueError("Second block dimension mismatch")
        if reveal.ndim == 1:
            reveal = np.broadcast_to(reveal, (len(raw), len(reveal)))
        if (reveal.shape != (len(raw), self.sizes[direction])
                or not np.isfinite(reveal).all() or not np.isfinite(raw).all()):
            raise ValueError("Invalid first block shape or nonfinite sample values")

        corrected = raw.copy()
        if self.radius > 0 and len(raw):
            corrected = _fit.apply(self._state[direction], raw, reveal)["Integrated"]
            displacement = corrected - raw
            lengths = np.linalg.norm(displacement, axis=1)
            outside = lengths > self.radius
            corrected[outside] = (raw[outside]
                                  + displacement[outside] * (self.radius / lengths[outside])[:, None])
        blocks = (corrected, reveal) if direction else (reveal, corrected)
        return np.concatenate(blocks, axis=1)
