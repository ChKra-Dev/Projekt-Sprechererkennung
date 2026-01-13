import cv2
import logging
from dataclasses import dataclass, field
from typing import Tuple, Optional, List
from ast_sprechererkennung.processing.geometry import GlobalLandmarks, Point

logger = logging.getLogger(__name__)

@dataclass
class VisualizerConfig:
    # Farben (BGR)
    color_speaking: Tuple[int, int, int] = (0, 255, 0)  # Green
    color_idle: Tuple[int, int, int] = (0, 0, 255)  # Red
    color_text: Tuple[int, int, int] = (255, 255, 255)  # White
    color_landmarks: Tuple[int, int, int] = (255, 255, 0)  # Cyan

    # Layout
    font_face: int = cv2.FONT_HERSHEY_SIMPLEX
    font_scale: float = 0.6
    thickness: int = 2
    padding: int = 10  # bounding box


@dataclass
class VisualizationData:
    face_id: int
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    is_speaking: bool
    confidence: float
    landmarks: Optional[GlobalLandmarks] = None  # Optional -> debug=True


class Visualizer:
    def __init__(self, config: VisualizerConfig = VisualizerConfig()):
        self.config = config
        self.window_name = "Speaker Identification"

    def draw_scene(self, frame, faces: List[VisualizationData]):
        for face in faces:
            self._draw_single_face(frame, face)

        # Optional: draw an overlay for mode or fps?
        # self._draw_overlay(frame)
        return frame

    def _draw_single_face(self, frame, data: VisualizationData):
        x, y, w, h = data.bbox

        color = self.config.color_speaking if data.is_speaking else self.config.color_idle
        status_text = "SPEAKING" if data.is_speaking else "IDLE"

        pad = self.config.padding
        cv2.rectangle(frame, (x - pad, y - pad), (x + w + pad, y + h + pad), color, self.config.thickness)

        label = f"ID {data.face_id}: {status_text} ({data.confidence:.2f})"
        (text_w, text_h), baseline = cv2.getTextSize(label, self.config.font_face, self.config.font_scale, 1)

        # Text Background
        cv2.rectangle(frame,
                      (x - pad, y - pad - text_h - 10),
                      (x - pad + text_w, y - pad),
                      color, -1)

        cv2.putText(frame, label,
                    (x - pad, y - pad - 5),
                    self.config.font_face, self.config.font_scale,
                    self.config.color_text, 1)

        # Optional, draw landmarks zeichnen for debugging
        if data.landmarks:
            for point in data.landmarks.landmark:
                cv2.circle(frame, (int(point.x), int(point.y)), 1, self.config.color_landmarks, -1)

    def show(self, frame):
        cv2.imshow(self.window_name, frame)

    def stop(self):
        cv2.destroyAllWindows()