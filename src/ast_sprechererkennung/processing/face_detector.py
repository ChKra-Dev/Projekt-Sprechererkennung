import mediapipe as mp
import cv2
import logging
from typing import List, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class BoundingBox:
    x: int
    y: int
    w: int
    h: int

    @property
    def xyxy(self) -> Tuple[int, int, int, int]:
        """Gibt (x1, y1, x2, y2) zurück für einfaches Slicing."""
        return self.x, self.y, self.x + self.w, self.y + self.h


class FaceDetector:
    def __init__(self, model_selection: int = 1, min_confidence: float = 0.5):
        # model_selection=1 ist das "Long Range" Modell (bis 5 Meter)
        # model_selection=0 ist für "Short Range" (Selfie, < 2 Meter)
        self.mp_face_detection = mp.solutions.face_detection
        self.detector = self.mp_face_detection.FaceDetection(
            model_selection=model_selection,
            min_detection_confidence=min_confidence
        )
        logger.info(f"FaceDetector initialized (Mode: {'Long Range' if model_selection == 1 else 'Short Range'}).")

    def detect(self, frame) -> List[BoundingBox]:
        h, w, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.detector.process(frame_rgb)

        boxes = []
        if results.detections:
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box

                # Umrechnung von Relativ (0.0-1.0) in Pixel
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                bw = int(bbox.width * w)
                bh = int(bbox.height * h)

                # Sicherstellen, dass Box im Bild bleibt
                x = max(0, x)
                y = max(0, y)
                bw = min(bw, w - x)
                bh = min(bh, h - y)

                boxes.append(BoundingBox(x, y, bw, bh))

        return boxes