import time
import logging
import threading
import cv2
from typing import Optional
from dataclasses import dataclass

# IO
from ast_sprechererkennung.io_devices import AudioProvider, VideoProvider

# Processing / Math
from ast_sprechererkennung.processing import (
    FaceDetector, FaceLandmarkDetector, FaceTracker, FaceEncoder,
    TestDataCollector, VoiceActivityDetector, Visualizer, VisualizationData
)
from ast_sprechererkennung.processing import geometry
from ast_sprechererkennung.utility import Benchmark

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    vad_window_duration: float = 0.032  # VAD gets 200ms instead of previous 32ms
    analyzer_frame_rate: int = 30
    debug_mode: bool = False


class Pipeline:
    def __init__(self,
                 audio: Optional[AudioProvider],
                 video: VideoProvider,
                 face_detector: FaceDetector,
                 landmark_detector: FaceLandmarkDetector,
                 face_encoder: FaceEncoder,
                 face_tracker: FaceTracker,
                 vad: VoiceActivityDetector,
                 speech_analyzer_factory,
                 test_data_collector: TestDataCollector = None,
                 visualizer: Visualizer = None,
                 config: PipelineConfig = PipelineConfig(),
                 benchmark: Benchmark = None):

        self.cfg = config
        self.benchmark = benchmark or Benchmark()

        # IO
        self.audio = audio
        self.video = video

        # Components
        self.face_detector = face_detector
        self.landmark_detector = landmark_detector
        self.face_encoder = face_encoder
        self.face_tracker = face_tracker
        self.test_data_collector = test_data_collector
        self.vad = vad
        self.visualizer = visualizer

        # State
        self.is_running = threading.Event()
        # Unique speech analyser per face id
        self.analyzers = {}
        self.speech_analyzer_factory = speech_analyzer_factory

    def start(self):
        if self.is_running.is_set(): return
        logger.info("Starting Pipeline...")

        if self.audio:
            self.audio.start()
        self.video.start()
        self.is_running.set()

        self._main_loop()

    def stop(self):
        self.is_running.clear()

        if self.audio:
            self.audio.stop()

        self.video.stop()

        if self.visualizer:
            self.visualizer.stop()
        if self.test_data_collector:
            self.test_data_collector.save()
        self.benchmark.save()
        logger.info("Pipeline stopped.")

    def _main_loop(self):
        frame_counter = 0
        t_last_log = time.time()

        is_audio_active = None  # default None for audio-less system

        while self.is_running.is_set():
            loop_start = time.time()

            data = self.video.read()
            if data is None:
                logger.info("Video Stream end.")
                break

            video_ts, frame = data
            h, w, _ = frame.shape

            if self.audio and self.vad:
                with self.benchmark.measure("VAD"):
                    audio_chunk = self.audio.get_window(video_ts, self.cfg.vad_window_duration)
                    is_audio_active = self.vad.process(audio_chunk)

            vis_data_list = []
            with self.benchmark.measure("FaceDetector"):
                boxes = self.face_detector.detect(frame)

            for bbox in boxes:
                x, y, x2, y2 = bbox.xyxy
                face_crop = frame[y:y2, x:x2]

                with self.benchmark.measure("FaceEncoder"):
                    embedding = self.face_encoder.get_embedding(face_crop)
                if embedding is None: continue

                with self.benchmark.measure("FaceTracker"):
                    face_id = self.face_tracker.get_id(embedding)

                with self.benchmark.measure("LandmarkDetector"):
                    local_landmarks = self.landmark_detector.process(face_crop)

                is_speaking = False
                confidence = 0.0
                global_lm = None

                if local_landmarks:

                    global_lm = geometry.map_landmarks_to_global(local_landmarks, bbox)
                    nmo = geometry.calculate_normalized_mouth_opening(global_lm)
                    inner_outer_ratio = geometry.calculate_inner_outer_lip_ratio(global_lm)

                    if face_id not in self.analyzers:
                        self.analyzers[face_id] = self.speech_analyzer_factory()
                        logger.info(f"New Analyser for ID {face_id}")

                    with self.benchmark.measure("SpeechAnalyzer"):
                        is_speaking, confidence, _ = self.analyzers[face_id].process_sample(
                            audio_detected=is_audio_active,
                            mouth_ratio=nmo,
                            inner_outer_ratio=inner_outer_ratio
                        )
                else:  # removes landmark flickering, if bbox was detected but no face mesh
                    if face_id in self.analyzers:
                        analyser = self.analyzers[face_id]
                        confidence = analyser.smoothed_confidence
                        is_speaking = analyser.is_speaking_state

                        logger.debug(f"Mesh drop on ID {face_id} at {video_ts:.2f}s."
                                     f"Holding last confidence value: {confidence:.2f}")

                vis_data_list.append(VisualizationData(
                    face_id=face_id,
                    bbox=(bbox.x, bbox.y, bbox.w, bbox.h),
                    is_speaking=is_speaking,
                    confidence=confidence,
                    landmarks=global_lm if self.cfg.debug_mode else None
                ))

            current_frame_ids = set()
            for vis_data in vis_data_list:
                current_frame_ids.add(vis_data.face_id)
                if self.test_data_collector:
                    self.test_data_collector.update(video_ts, vis_data.face_id, vis_data.is_speaking)

            if self.test_data_collector:
                self.test_data_collector.frame_done(video_ts, current_frame_ids)

            if self.visualizer:
                self.visualizer.draw_scene(frame, vis_data_list)
                self.visualizer.show(frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self.stop()

            frame_counter += 1
            if loop_start - t_last_log > 5.0:
                fps = frame_counter / (loop_start - t_last_log)
                logger.info(f"Pipeline running with {fps:.1f} FPS")
                frame_counter = 0
                t_last_log = loop_start

                self.face_tracker.cleanup()
