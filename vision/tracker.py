"""
tracker.py
----------
Simple object tracker: gives every detected object a stable id number.

The detector only says "there is a person here" for each frame. The tracker
links detections between frames: if a box in the new frame overlaps a box
from the previous frame (same label), it is the same object and keeps its id.
So the robot can tell "person #3 is still there" from "a new person came in".

Method: IoU (Intersection over Union) matching, greedy, best overlap first.
No extra libraries, fast enough for Raspberry Pi.
"""


def iou(box_a, box_b):
    """
    Overlap between two boxes [x, y, width, height], from 0.0 (none) to 1.0 (same box).
    """
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    inter_w = min(ax + aw, bx + bw) - max(ax, bx)
    inter_h = min(ay + ah, by + bh) - max(ay, by)
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    inter = inter_w * inter_h
    union = aw * ah + bw * bh - inter
    return inter / float(union) if union > 0 else 0.0


class _Track:
    __slots__ = ("id", "label", "bbox", "confidence", "missed", "hits")

    def __init__(self, track_id, det):
        self.id = track_id
        self.label = det["label"]
        self.bbox = list(det["bbox"])
        self.confidence = det["confidence"]
        self.missed = 0   # detection rounds in a row without a match
        self.hits = 1     # how many times it was matched


class ObjectTracker:
    """
    Usage:
        tracker = ObjectTracker()
        tracked = tracker.update(detections)   # call after every detection
    Each returned detection is a copy of the input with an extra "id" key.
    """

    def __init__(self, iou_threshold=0.3, max_missed=5):
        """
        iou_threshold: minimum overlap to say "same object" (0.3 is a good start).
        max_missed:    forget an object after this many detection rounds without it
                       (it survives short gaps, e.g. one missed detection).
        """
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self._tracks = []
        self._next_id = 1

    def reset(self):
        self._tracks = []
        self._next_id = 1

    @property
    def active_count(self):
        return len(self._tracks)

    def update(self, detections):
        """Match new detections to known objects. Returns the detections with ids."""
        # All (overlap, track, detection) pairs that are good enough, best first.
        pairs = []
        for t_index, track in enumerate(self._tracks):
            for d_index, det in enumerate(detections):
                if det["label"] != track.label:
                    continue
                overlap = iou(track.bbox, det["bbox"])
                if overlap >= self.iou_threshold:
                    pairs.append((overlap, t_index, d_index))
        pairs.sort(key=lambda p: p[0], reverse=True)

        used_tracks, used_dets = set(), set()
        det_ids = [None] * len(detections)
        for _overlap, t_index, d_index in pairs:
            if t_index in used_tracks or d_index in used_dets:
                continue
            used_tracks.add(t_index)
            used_dets.add(d_index)
            track = self._tracks[t_index]
            det = detections[d_index]
            track.bbox = list(det["bbox"])
            track.confidence = det["confidence"]
            track.missed = 0
            track.hits += 1
            det_ids[d_index] = track.id

        # Objects that were not seen this time: count the miss, forget old ones.
        for t_index, track in enumerate(self._tracks):
            if t_index not in used_tracks:
                track.missed += 1
        self._tracks = [t for t in self._tracks if t.missed <= self.max_missed]

        # New objects get a new id.
        for d_index, det in enumerate(detections):
            if d_index not in used_dets:
                track = _Track(self._next_id, det)
                self._next_id += 1
                self._tracks.append(track)
                det_ids[d_index] = track.id

        result = []
        for det, track_id in zip(detections, det_ids):
            tracked = dict(det)
            tracked["id"] = track_id
            result.append(tracked)
        return result
