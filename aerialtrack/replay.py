"""Identity recovery after frames that never arrived.

For every gap, take the objects that were tracked on the last frame before it
and see whether they come back under the same track id, under a new one, or not
at all within ``window`` frames.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd


@dataclass
class RecoveryStats:
    gaps: int
    tracks_before_gaps: int
    recovered_same_id: int
    recovered_new_id: int
    not_recovered: int
    mean_frames_to_recover: float

    def as_dict(self) -> dict:
        return asdict(self)


def gaps_from_frames(delivered: list[int]) -> list[tuple[int, int]]:
    """(last frame before, first frame after) for every run of missing frames."""
    return [(a, b) for a, b in zip(delivered, delivered[1:], strict=False) if b > a + 1]


def identity_recovery(events: pd.DataFrame, gaps: list[tuple[int, int]], window: int = 30) -> RecoveryStats:
    matched = events[events["Type"].isin(["MATCH", "SWITCH"])]
    by_frame: dict[int, dict[int, int]] = {}
    for f, oid, hid in zip(matched["FrameId"], matched["OId"], matched["HId"], strict=True):
        by_frame.setdefault(f, {})[oid] = hid
    n_tracks = same = new = lost = 0
    delays: list[int] = []
    for before, after in gaps:
        prev = by_frame.get(before, {})
        n_tracks += len(prev)
        for oid, hid in prev.items():
            back = next((f for f in range(after, after + window) if oid in by_frame.get(f, {})), None)
            if back is None:
                lost += 1
                continue
            delays.append(back - after)
            if by_frame[back][oid] == hid:
                same += 1
            else:
                new += 1
    return RecoveryStats(
        gaps=len(gaps),
        tracks_before_gaps=n_tracks,
        recovered_same_id=same,
        recovered_new_id=new,
        not_recovered=lost,
        mean_frames_to_recover=(sum(delays) / len(delays)) if delays else float("nan"),
    )
