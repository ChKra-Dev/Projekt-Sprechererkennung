import time
import numpy as np
from collections import deque
from scipy.spatial.distance import euclidean
import logging
from dataclasses import dataclass, field
from typing import Dict, List

logger = logging.getLogger(__name__)


@dataclass
class FaceIdentity:
    id: int
    embedding: np.ndarray
    last_seen: float
    history: deque = field(default_factory=lambda: deque(maxlen=5))


class FaceTracker:
    def __init__(self, similarity_threshold: float = 0.8, id_expiry_seconds: float = 20.0):
        self.threshold = similarity_threshold
        self.expiry = id_expiry_seconds

        self.next_id = 0
        self.known_faces: Dict[int, FaceIdentity] = {}

    def get_id(self, embedding: np.ndarray) -> int:
        now = time.time()
        best_match_id = None
        min_dist = float('inf')

        for face_id, identity in self.known_faces.items():
            # compare embedding with mean embedding history
            avg_hist_embedding = np.mean(identity.history, axis=0)
            dist = euclidean(embedding, avg_hist_embedding)

            if dist < self.threshold and dist < min_dist:
                min_dist = dist
                best_match_id = face_id

        if best_match_id is not None:
            # known face
            identity = self.known_faces[best_match_id]
            identity.embedding = embedding
            identity.last_seen = now
            identity.history.append(embedding)
            return best_match_id
        else:
            # new face
            new_id = self.next_id
            self.next_id += 1 # possible todo, system does not reuse cleaned ids

            new_identity = FaceIdentity(
                id=new_id,
                embedding=embedding,
                last_seen=now
            )
            new_identity.history.append(embedding)
            self.known_faces[new_id] = new_identity

            logger.info(f"New Person: ID {new_id}")
            return new_id

    def cleanup(self):
        now = time.time()

        expired_ids = [
            fid for fid, data in self.known_faces.items()
            if (now - data.last_seen) > self.expiry
        ]

        for fid in expired_ids:
            logger.info(f"ID {fid} expired (Timeout).")
            del self.known_faces[fid]