"""A small head tracker, so one worker is not counted once per frame."""
from .detectors import iou

FORGET_AFTER = 1.0      # seconds without a match before a track is closed
CONFIRM_HITS = 3        # sightings needed before a head counts at all
BARE_SHARE = 0.6        # share of sightings without helmet that makes a violation


def _similarity(a, b):
    """Overlap, with a fallback on centre distance for fast or skipped frames."""
    overlap = iou(a, b)
    if overlap >= 0.2:
        return 1 + overlap
    size = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
    dist = ((a[0] + a[2] - b[0] - b[2]) ** 2 + (a[1] + a[3] - b[1] - b[3]) ** 2) ** 0.5 / 2
    return 1 - dist / size if dist < size else 0.0


class Tracker:
    def __init__(self):
        self.tracks = []

    def update(self, detections, t):
        """Match this frame's counted detections. Returns tracks that just became violations."""
        live = [tr for tr in self.tracks if t - tr["last"] <= FORGET_AFTER]
        pairs = sorted(
            ((_similarity(tr["box"], d["box"]), i, j)
             for i, tr in enumerate(live) for j, d in enumerate(detections)),
            reverse=True)
        used_tracks, used_dets, matched = set(), set(), {}
        for score, i, j in pairs:
            if score <= 0:
                break
            if i not in used_tracks and j not in used_dets:
                used_tracks.add(i)
                used_dets.add(j)
                matched[j] = live[i]

        new_violations = []
        for j, det in enumerate(detections):
            track = matched.get(j)
            if track is None:
                track = {"id": len(self.tracks) + 1, "hits": 0, "bare": 0,
                         "first": t, "flagged": False}
                self.tracks.append(track)
            track["box"], track["last"] = det["box"], t
            track["hits"] += 1
            track["bare"] += det["status"] == "violation"
            if not track["flagged"] and det["status"] == "violation" and self._is_violation(track):
                track["flagged"] = True
                new_violations.append((track, det))
        return new_violations

    @staticmethod
    def _is_violation(track):
        return track["hits"] >= CONFIRM_HITS and track["bare"] / track["hits"] >= BARE_SHARE

    def counts(self):
        """(helmet heads, violating heads) among confirmed tracks."""
        confirmed = [t for t in self.tracks if t["hits"] >= CONFIRM_HITS]
        violations = sum(t["flagged"] for t in confirmed)
        return len(confirmed) - violations, violations
