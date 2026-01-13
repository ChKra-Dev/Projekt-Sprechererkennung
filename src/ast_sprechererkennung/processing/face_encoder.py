from typing import Protocol, Optional, Union
import numpy as np
import torch
import cv2
from facenet_pytorch import InceptionResnetV1


class FaceEncoder(Protocol):
    def get_embedding(self, face_crop: np.ndarray) -> Optional[np.ndarray]:
        ...


class FaceNetEncoder:
    def __init__(self, device: Union[str, torch.device] = 'cpu'):
        self.device = device
        self.resnet = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)

    def get_embedding(self, face_crop: np.ndarray) -> Optional[np.ndarray]:
        if face_crop.size == 0:
            return None

        # Preprocessing for FaceNet (160x160, normalized)
        try:
            face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)

            face_resized = cv2.resize(face_rgb, (160, 160))
            face_tensor = torch.from_numpy(face_resized).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            face_tensor = face_tensor.to(self.device)

            with torch.no_grad():
                embedding = self.resnet(face_tensor).cpu().numpy().flatten()
            return embedding

        except Exception as e:
            return None
