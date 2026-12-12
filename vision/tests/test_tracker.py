import unittest

from tracker import ObjectTracker, iou


def det(label, bbox, confidence=0.9):
    return {"label": label, "confidence": confidence, "bbox": bbox}


class IoUTest(unittest.TestCase):
    def test_same_box_is_one(self):
        self.assertAlmostEqual(iou([10, 10, 50, 50], [10, 10, 50, 50]), 1.0)

    def test_far_boxes_are_zero(self):
        self.assertEqual(iou([0, 0, 10, 10], [100, 100, 10, 10]), 0.0)

    def test_touching_boxes_are_zero(self):
        self.assertEqual(iou([0, 0, 10, 10], [10, 0, 10, 10]), 0.0)

    def test_half_overlap(self):
        # 10x10 boxes shifted by 5: overlap 50, union 150.
        self.assertAlmostEqual(iou([0, 0, 10, 10], [5, 0, 10, 10]), 50 / 150)


class TrackerTest(unittest.TestCase):
    def test_moving_object_keeps_its_id(self):
        tracker = ObjectTracker()
        first = tracker.update([det("person", [100, 100, 50, 100])])
        second = tracker.update([det("person", [105, 102, 50, 100])])
        self.assertEqual(first[0]["id"], 1)
        self.assertEqual(second[0]["id"], 1)

    def test_new_object_gets_new_id(self):
        tracker = ObjectTracker()
        tracker.update([det("person", [0, 0, 50, 100])])
        result = tracker.update([det("person", [0, 0, 50, 100]), det("person", [400, 0, 50, 100])])
        self.assertEqual(sorted(d["id"] for d in result), [1, 2])

    def test_different_label_is_not_the_same_object(self):
        tracker = ObjectTracker()
        tracker.update([det("person", [0, 0, 50, 50])])
        result = tracker.update([det("dog", [0, 0, 50, 50])])
        self.assertEqual(result[0]["id"], 2)

    def test_two_objects_swap_order_but_keep_ids(self):
        tracker = ObjectTracker()
        a, b = [0, 0, 50, 100], [300, 0, 50, 100]
        first = tracker.update([det("person", a), det("person", b)])
        second = tracker.update([det("person", b), det("person", a)])
        ids_first = {tuple(d["bbox"]): d["id"] for d in first}
        ids_second = {tuple(d["bbox"]): d["id"] for d in second}
        self.assertEqual(ids_first, ids_second)

    def test_short_gap_keeps_id(self):
        tracker = ObjectTracker(max_missed=2)
        tracker.update([det("person", [0, 0, 50, 100])])
        tracker.update([])  # missed once
        result = tracker.update([det("person", [2, 0, 50, 100])])
        self.assertEqual(result[0]["id"], 1)

    def test_long_gap_forgets_object(self):
        tracker = ObjectTracker(max_missed=2)
        tracker.update([det("person", [0, 0, 50, 100])])
        for _ in range(3):
            tracker.update([])
        self.assertEqual(tracker.active_count, 0)
        result = tracker.update([det("person", [0, 0, 50, 100])])
        self.assertEqual(result[0]["id"], 2)

    def test_keeps_extra_fields_from_alert_logic(self):
        tracker = ObjectTracker()
        d = dict(det("person", [0, 0, 50, 100]), classification="AUTHORIZED_PERSON",
                 identity="Authorized Operator", severity="CLEAR")
        result = tracker.update([d])[0]
        self.assertEqual(result["identity"], "Authorized Operator")
        self.assertEqual(result["id"], 1)

    def test_input_is_not_changed(self):
        tracker = ObjectTracker()
        detections = [det("person", [0, 0, 10, 10])]
        tracker.update(detections)
        self.assertNotIn("id", detections[0])


if __name__ == "__main__":
    unittest.main()
