import json
import os
import tempfile
import time
import unittest

from data_sender import DataSender, build_payload

PERSON = {"label": "person", "confidence": 0.9, "bbox": [1, 2, 3, 4]}


class PayloadTest(unittest.TestCase):
    def test_basic_fields(self):
        payload = build_payload([PERSON])
        self.assertIn("timestamp", payload)
        obj = payload["objects"][0]
        self.assertEqual({k: obj[k] for k in PERSON}, PERSON)
        # Security defaults when alert_logic is off.
        self.assertEqual((obj["classification"], obj["identity"], obj["severity"]),
                         ("NEUTRAL_OBJECT", "person", "CLEAR"))
        self.assertNotIn("frame", payload)
        self.assertNotIn("security_status", payload)

    def test_security_summary(self):
        det = dict(PERSON, classification="UNKNOWN_PERSON_ALERT", identity="Unknown", severity="HIGH")
        summary = {"security_status": "ALERT_TRIGGERED", "alerts": [{"label": "person"}]}
        payload = build_payload([det], security_summary=summary)
        self.assertEqual(payload["security_status"], "ALERT_TRIGGERED")
        self.assertEqual(payload["alerts"], [{"label": "person"}])
        self.assertEqual(payload["objects"][0]["severity"], "HIGH")

    def test_frame_size_and_id(self):
        payload = build_payload([dict(PERSON, id=7)], frame_size=(640, 480))
        self.assertEqual(payload["frame"], {"width": 640, "height": 480})
        self.assertEqual(payload["objects"][0]["id"], 7)


class SenderTest(unittest.TestCase):
    def test_file_mode_writes_json_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "out", "detections.jsonl")
            sender = DataSender(mode="file", file_path=path)
            sender.send([PERSON])
            sender.send([PERSON])
            sender.close()
            with open(path, encoding="utf-8") as f:
                lines = [json.loads(line) for line in f]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]["objects"][0]["label"], "person")

    def test_nothing_sent_when_empty(self):
        sender = DataSender(mode="console", only_when_detected=True)
        self.assertIsNone(sender.send([]))
        sender.close()

    def test_unknown_mode_becomes_none(self):
        sender = DataSender(mode="pigeon")
        self.assertEqual(sender.mode, "none")
        self.assertIsNone(sender.send([PERSON]))
        sender.close()

    def test_slow_http_does_not_block_the_caller(self):
        # Port 9 on localhost has no server: every POST fails or times out.
        sender = DataSender(mode="http", http_url="http://127.0.0.1:9/x", http_timeout=0.5)
        start = time.monotonic()
        for _ in range(20):
            sender.send([PERSON])
        elapsed = time.monotonic() - start
        sender.close(timeout=0.1)
        self.assertLess(elapsed, 0.2, "send() must return at once, not wait for the network")

    def test_full_queue_drops_oldest(self):
        sender = DataSender(mode="http", http_url="http://127.0.0.1:9/x",
                            http_timeout=0.5, queue_size=2)
        for _ in range(10):
            sender.send([PERSON])
        self.assertGreater(sender.dropped, 0)
        sender.close(timeout=0.1)


if __name__ == "__main__":
    unittest.main()
