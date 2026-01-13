from typing import Protocol, Tuple, Optional, runtime_checkable
from queue import Queue, Empty, Full
import cv2
import logging
import numpy as np
import threading
import time
import sys

logger = logging.getLogger(__name__)


@runtime_checkable
class VideoProvider(Protocol):
    def start(self) -> None: ...

    def stop(self) -> None: ...

    def read(self) -> Optional[Tuple[float, np.ndarray]]: ...

    @property
    def fps(self) -> float: ...


class FileVideoProvider:
    def __init__(self, video_path: str):
        self.filepath = video_path

        logger.info(f"Initializing camera in File mode for: {video_path}")
        self.cap = cv2.VideoCapture(self.filepath)
        if not self.cap.isOpened():
            raise IOError(f"Opening Video failed: {self.filepath}")

        self._fps = self.cap.get(cv2.CAP_PROP_FPS)
        if self._fps <= 0:
            self._fps = 30.0
            logger.warning("Could not get video FPS. Defaulting to 30 FPS.")

        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration_seconds = self.frame_count / self._fps if self._fps else 0

    @property
    def fps(self) -> float:
        return self._fps

    def start(self):
        # video file is opened at this point. no further initialization needed.
        pass

    def stop(self):
        if self.cap.isOpened():
            self.cap.release()
        logger.info("Video-File closed.")

    def read(self) -> Optional[Tuple[float, np.ndarray]]:
        if not self.cap.isOpened():
            return None

        success, frame = self.cap.read()

        if not success or frame is None:
            return None

        timestamp = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        return timestamp, frame


class LiveVideoProvider:
    def __init__(self, device_index: int = 0, width: int = 640, height: int = 480, fps: float = 30.0):
        self.device_index = device_index
        self.resolution = (width, height)
        self.cap = None
        self._fps = fps

        # Threading
        self.running = threading.Event()
        self.thread = threading.Thread(target=self._reader_thread, daemon=True)

        # Queue - in the live environment we only need the newest frame
        self.queue = Queue(maxsize=1)

    @property
    def fps(self) -> float:
        return self._fps

    def _open_camera(self):
        if sys.platform == "win32":
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        elif sys.platform == "linux":
            backends = [cv2.CAP_V4L2, cv2.CAP_ANY]
        elif sys.platform == "darwin":
            backends = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
        else:
            backends = [cv2.CAP_ANY]

        for backend in backends:
            cap = cv2.VideoCapture(self.device_index, backend)
            if cap.isOpened():
                # set Settings if needed
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])

            success, _ = cap.read()
            if success:
                self.cap = cap
                actual_fps = cap.get(cv2.CAP_PROP_FPS)
                if actual_fps > 0: self._fps = actual_fps
                logger.info(f"Camera opened with Backend: {backend}, FPS:{self._fps}")
                return
            cap.release()
        raise IOError("Camera not found.")

    def start(self):
        if self.running.is_set(): return
        self._open_camera()
        self.running.set()
        self.thread.start()
        logger.info("Live-Video started.")

    def stop(self):
        self.running.clear()
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
        if self.cap:
            self.cap.release()
        logger.info("Live-Video stopped.")

    def _reader_thread(self):
        while self.running.is_set() and self.cap.isOpened():
            success, frame = self.cap.read()
            if not success:
                logger.warning("Video Frame error.")
                time.sleep(0.1)
                continue

            timestamp = time.time()

            # clear queue
            try:
                self.queue.get_nowait()
            except Empty:
                pass

            self.queue.put((timestamp, frame))
        logger.info("Reader thread stopped.")

    def read(self) -> Optional[Tuple[float, np.ndarray]]:
        try:
            return self.queue.get(timeout=3.0)
        except Empty:
            logger.warning("Video timeout.")
            return None


class SimulatedLiveVideoProvider:
    def __init__(self, video_path: str):
        self.cap = cv2.VideoCapture(video_path)
        self._fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.queue = Queue(maxsize=1)  # Drop old frames
        self.running = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)

    @property
    def fps(self) -> float:
        return self._fps

    def start(self):
        self.running.set()
        self.thread.start()

    def stop(self):
        self.running.clear()
        self.thread.join()
        self.cap.release()

    def _worker(self):

        prev_time = time.time()
        frame_delay = 1.0 / self._fps

        while self.running.is_set() and self.cap.isOpened():
            now = time.time()
            time_to_wait = frame_delay - (now - prev_time)
            if time_to_wait > 0:
                time.sleep(time_to_wait)

            prev_time = time.time()

            success, frame = self.cap.read()
            if not success: break  # End of video

            timestamp = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

            # clear queue
            try:
                self.queue.get_nowait()
            except Empty:
                pass

            self.queue.put((timestamp, frame))

    def read(self):
        try:
            return self.queue.get(timeout=3.0)
        except Empty:
            return None