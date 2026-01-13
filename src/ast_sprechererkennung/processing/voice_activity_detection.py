import torch
import numpy as np
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class VADConfig:
    sample_rate: int = 16000
    threshold: float = 0.5
    min_rms_threshold: float = 0.005
    use_history: bool = True


class VoiceActivityDetector:
    def __init__(self, config: VADConfig):
        self.config = config
        logger.info("Initializing Silero VAD...")
        torch.set_num_threads(1)

        try:
            self.model, _ = torch.hub.load(
                repo_or_dir='snakers4/silero-vad',
                model='silero_vad',
                trust_repo=True,
                verbose=False
            )
            self.model.eval()
        except Exception as e:
            logger.error(f"Loading Silero VAD failed: {e}")
            raise e

        logger.info("VAD initialized.")

    def process(self, audio_chunk: np.ndarray) -> bool:
        if len(audio_chunk) == 0:
            return False

        # Silero supports only specific audio chunk length
        target_length = 512
        chunk_length = len(audio_chunk)

        if chunk_length > target_length:
            audio_chunk = audio_chunk[-target_length:]
        elif chunk_length < target_length:
            pad_length = target_length - chunk_length
            audio_chunk = np.pad(audio_chunk, (0, pad_length), "constant")

        rms = np.sqrt(np.mean(audio_chunk ** 2))
        if rms < self.config.min_rms_threshold:
            return False

        tensor = torch.from_numpy(audio_chunk).unsqueeze(0)
        with torch.no_grad():
            speech_prob = self.model(tensor, self.config.sample_rate).item()

        return speech_prob > self.config.threshold
