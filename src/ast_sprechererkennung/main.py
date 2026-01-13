import argparse
import logging
import signal
import sys
from argparse import Namespace
from pathlib import Path
from typing import Sequence

from ast_sprechererkennung import Pipeline
from ast_sprechererkennung.io_devices import (
    FileAudioProvider, LiveAudioProvider,
    FileVideoProvider, LiveVideoProvider, SimulatedLiveVideoProvider
)
from ast_sprechererkennung.pipeline import PipelineConfig
from ast_sprechererkennung.processing import (
    FaceDetector, FaceLandmarkDetector, FaceMeshConfig, FaceNetEncoder,
    FaceTracker, SpeechAnalyzer, SpeechAnalyserConfig,
    VoiceActivityDetector, VADConfig,
    Visualizer, VisualizerConfig, TestDataCollector
)
from ast_sprechererkennung.utility import setup_logging, get_optimal_device, Benchmark


def parse_arguments(args: Sequence[str] | None = None) -> Namespace:
    """
    Parsing commandline arguments. If no args are provided sys.argv is used.
    Args:
        args: Providing commandline arguments as a string sequence or None.

    Returns: commandline arguments as a string representation
    """
    parser = argparse.ArgumentParser(description="Speaker identification")
    parser.add_argument(
        "-f", "--file",
        type=valid_file,
        help="Loading a Video instead of a Live-Feed")
    parser.add_argument(
        "-d", "--debug",
        action="store_true",
        help="Activating additional Logging")
    parser.add_argument(
        "-v", "--visualizer",
        action="store_true",
        help="Activates Visualizer")
    parser.add_argument(
        "-t", "--test-output",
        type=str,
        help="Save speaker activity to a specified file")
    parser.add_argument(
        "-s", "--simulation",
        action="store_true",
        help="Loading a Video running it in simulation mode. Tossing frames if the pipeline is slow")
    parser.add_argument(
        "-ng", "--no-gpu",
        action="store_true",
        help="Deactivating gpu features"
    )
    parser.add_argument(
        "-a", "--audio",
        action="store_true",
        help="Enables audio features (VAD)"
    )
    parser.add_argument(
        "-b", "--benchmark",
        type=str,
        help="Path to save benchmark JSON data (enables benchmarking)"
    )
    return parser.parse_args(args)


def valid_file(path: str) -> Path | None:
    """
    Validates the path that the user provided as a commandline argument.
    Checking the path existence and if it is a file.

    Args:
        path: Path of a file that needs to be validated.

    Returns: Path if valid, otherwise None.
    """
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        raise argparse.ArgumentTypeError(f"File '{path}' does not exist.")
    if not p.is_file():
        raise argparse.ArgumentTypeError(f"Path '{path}' is not a File.")
    return p


def main():
    """
    Main entry point of the application. Reads the Commandline for additional Options.
    Initializes camera, audio, and various processing modules, then starts the processing pipeline.
    """
    # Logging
    setup_logging()
    logger = logging.getLogger(__name__)
    logger.info("Program starting...")

    # Cmdline
    args = parse_arguments()

    # Settings
    vad_config = VADConfig()
    analyzer_config = SpeechAnalyserConfig()
    pipeline_config = PipelineConfig()
    face_mesh_config = FaceMeshConfig()
    visualizer_config = VisualizerConfig()

    device = get_optimal_device(args.no_gpu)
    logger.info(f"Device used by pytorch: {device}")
    pipeline = None

    try:
        benchmark = Benchmark(output_path=args.benchmark)
        face_detector = FaceDetector(model_selection=1)
        landmark_detector = FaceLandmarkDetector(face_mesh_config)
        face_encoder = FaceNetEncoder(device=device)
        face_tracker = FaceTracker(similarity_threshold=0.9, id_expiry_seconds=20)
        test_data_collector = TestDataCollector(args.test_output)

        if args.file:
            if args.simulation:
                logger.info(f"Starting in Simulation-Mode: {args.file}")
                video_source = SimulatedLiveVideoProvider(str(args.file))
            else:
                logger.info(f"Starting in File-Mode: {args.file}")
                video_source = FileVideoProvider(str(args.file))
        else:
            logger.info(f"Starting in Live-Mode")
            video_source = LiveVideoProvider()

        audio_source = None
        vad = None
        if args.audio:
            audio_source = FileAudioProvider(str(args.file)) if args.file else LiveAudioProvider()
            vad = VoiceActivityDetector(vad_config)

        visualizer = Visualizer(visualizer_config) if args.visualizer else None

        def analyzer_factory():
            return SpeechAnalyzer(analyzer_config)

        pipeline = Pipeline(
            audio=audio_source,
            video=video_source,
            face_detector=face_detector,
            landmark_detector=landmark_detector,
            face_encoder=face_encoder,
            face_tracker=face_tracker,
            vad=vad,
            speech_analyzer_factory=analyzer_factory,
            visualizer=visualizer,
            config=pipeline_config,
            test_data_collector=test_data_collector,
            benchmark=benchmark
        )

        def signal_handler(sig, frame):
            logger.info("Shutdown signal received! Stopping pipeline...")
            pipeline.stop()
            sys.exit(0)

        signal.signal(signal.SIGINT, signal_handler)

        try:
            pipeline.start()
        except KeyboardInterrupt:
            pipeline.stop()
    except Exception as e:
        logger.critical("Initialization Error", exc_info=True)
        sys.exit(1)
    finally:
        if pipeline:
            pipeline.stop()
        logger.info("Program finished.")


if __name__ == "__main__":
    main()
