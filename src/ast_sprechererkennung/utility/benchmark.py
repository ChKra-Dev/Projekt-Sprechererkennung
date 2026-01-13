import time
import json
import logging
from collections import defaultdict
from typing import Dict, List, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

class Benchmark:
    def __init__(self, output_path: Optional[str] = None):
        self.output_path = output_path
        self.active = output_path is not None
        # Stores measurements in ms for each component
        self._measurements: Dict[str, List[float]] = defaultdict(list)
        self._starts: Dict[str, float] = {}

    def start(self, name: str):
        if not self.active:
            return
        self._starts[name] = time.perf_counter()

    def stop(self, name: str):
        if not self.active or name not in self._starts:
            return
        
        duration_ms = (time.perf_counter() - self._starts.pop(name)) * 1000.0
        self._measurements[name].append(duration_ms)

    def measure(self, name: str):
        """Context manager for 'with' statements"""
        return BenchmarkContext(self, name)

    def save(self):
        """Saves raw data to JSON if output_path is set"""
        if not self.active or not self._measurements:
            return

        try:
            path = Path(self.output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(self._measurements, f, indent=4)
            logger.info(f"Benchmark data saved to: {self.output_path}")
        except Exception as e:
            logger.error(f"Failed to save benchmark data: {e}")

class BenchmarkContext:
    def __init__(self, benchmark: Benchmark, name: str):
        self.benchmark = benchmark
        self.name = name

    def __enter__(self):
        self.benchmark.start(self.name)

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.benchmark.stop(self.name)
