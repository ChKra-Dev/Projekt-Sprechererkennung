import cv2
import logging
import mediapipe as mp
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class FaceMeshConfig:
    static_image_mode: bool = False
    max_num_faces: int = 5
    refine_landmarks: bool = True
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

class FaceLandmarkDetector:
    def __init__(self, settings: FaceMeshConfig):
        self.config = settings
        logger.info(f"Initializing FaceMesh (Max Faces: {settings.max_num_faces})...")

        self._mp_face_mesh = mp.solutions.face_mesh
        self.detector = self._mp_face_mesh.FaceMesh(
            static_image_mode=settings.static_image_mode,
            max_num_faces=settings.max_num_faces,
            refine_landmarks=settings.refine_landmarks,
            min_detection_confidence=settings.min_detection_confidence,
            min_tracking_confidence=settings.min_tracking_confidence
        )

    def process(self, frame):
        # Mediapipe needs RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # pass by reference, mp optimization
        frame_rgb.flags.writeable = False
        results = self.detector.process(frame_rgb)

        if not results.multi_face_landmarks:
            return None
        return results.multi_face_landmarks[0]

    def stop(self):
        if hasattr(self, "detector") and self.detector:
            self.detector.close()
            self.detector = None
            logger.info("FaceMesh stopped.")