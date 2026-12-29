from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import numpy as np


@dataclass
class Detection:
    label: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def center(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)


class ObjectDetector:
    """Wrapper otimizado para modelo YOLO (FP16 na GPU quando disponível)."""

    def __init__(self, model_path: Optional[Path] = None, conf_threshold: float = 0.45, imgsz: int = 640) -> None:
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self._model = None
        self._device: int | str = "cpu"
        self._half = False

        if model_path and model_path.exists():
            import torch
            from ultralytics import YOLO

            self._model = YOLO(str(model_path))
            if torch.cuda.is_available():
                self._device = 0
                self._half = True

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self._model is None:
            return []

        results = self._model.predict(
            frame,
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            device=self._device,
            half=self._half,
            verbose=False,
        )
        detections: list[Detection] = []
        for result in results:
            names = result.names
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                detections.append(
                    Detection(
                        label=names[cls_id],
                        confidence=conf,
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                    )
                )
        return detections
