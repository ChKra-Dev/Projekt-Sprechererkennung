import json
import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class TestDataCollector:
    def __init__(self, output_path: str):
        self.output_path = output_path
        self.events = []
        self.active_events: Dict[int, float] = {}  # FaceID -> Start time (float sec)
        self.last_seen_speaking_ids = set()

    def update(self, timestamp: float, face_id: int, is_speaking: bool):
        self.last_seen_speaking_ids.add(face_id)

        if is_speaking and face_id not in self.active_events:
            self.active_events[face_id] = timestamp

        elif not is_speaking and face_id in self.active_events:
            self._close_event(face_id, timestamp)

    def frame_done(self, timestamp: float, current_visible_ids: set):
        disappeared_ids = set(self.active_events.keys()) - current_visible_ids

        for face_id in disappeared_ids:
            self._close_event(face_id, timestamp)

    def _close_event(self, face_id: int, end_time: float):
        start_time = self.active_events.pop(face_id)
        self.events.append({
            "face_id": int(face_id),
            "start_ms": int(start_time * 1000),
            "end_ms": int(end_time * 1000)
        })

    def save(self):
        if not self.output_path: return
        data = {"prediction_events": self.events}
        try:
            with open(self.output_path, "w") as f:
                json.dump(data, f, indent=2)
            logger.info(f"Testdaten ({len(self.events)} Events) gespeichert: {self.output_path}")
        except IOError as e:
            logger.error(f"Fehler beim Speichern der Testdaten: {e}")