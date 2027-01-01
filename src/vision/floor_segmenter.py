"""Segmentação do chão andável: classifica cada ponto da faixa jogável em parede, chão, espinhos ou portão.

Usa as primeiras camadas do YOLO11n, que o best.pt já ajustou às imagens do jogo, com uma saída por pixel. O
YOLO-seg comum descreve objetos por polígonos, e o chão é uma área só, cheia de buracos.
"""

import copy
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from src.vision.floor import STRIP_BOTTOM, STRIP_TOP

CLASSES = 4  # parede, chão, espinhos e portão, na ordem das máscaras do dataset
# Tamanho em que a rede recebe a faixa jogável
INPUT_W, INPUT_H = 640, 288
OUTPUT_W, OUTPUT_H = INPUT_W // 2, INPUT_H // 2


def crop_strip(frame: np.ndarray) -> np.ndarray:
    height = frame.shape[0]
    return frame[round(height * STRIP_TOP) : round(height * STRIP_BOTTOM)]


class FloorNet(nn.Module):
    TAPS = (2, 4, 6, 10)  # camadas do YOLO11 com 1/4, 1/8, 1/16 e 1/32 da resolução
    WIDTH = 64

    def __init__(self, backbone: nn.Sequential) -> None:
        super().__init__()
        self.backbone = backbone
        with torch.no_grad():
            channels = [f.shape[1] for f in self._features(torch.zeros(1, 3, 64, 64))]
        self.lateral = nn.ModuleList(nn.Conv2d(c, self.WIDTH, 1) for c in channels)
        self.smooth = nn.ModuleList(self._block() for _ in channels)
        self.head = nn.Conv2d(self.WIDTH, CLASSES, 1)

    @classmethod
    def _block(cls) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(cls.WIDTH, cls.WIDTH, 3, padding=1, bias=False), nn.BatchNorm2d(cls.WIDTH), nn.SiLU()
        )

    @classmethod
    def create(cls, weights: Path | None = None) -> "FloorNet":
        """Rede nova. Com weights, um YOLO11n treinado, parte do que ele já aprendeu."""
        from ultralytics import YOLO

        layers = YOLO(str(weights) if weights else "yolo11n.yaml").model.model
        backbone = copy.deepcopy(nn.Sequential(*list(layers)[: cls.TAPS[-1] + 1])).float()
        return cls(backbone.eval())

    def _features(self, x: torch.Tensor) -> list[torch.Tensor]:
        found = []
        for index, layer in enumerate(self.backbone):
            x = layer(x)
            if index in self.TAPS:
                found.append(x)
        return found

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        merged: torch.Tensor | None = None
        for feature, lateral, smooth in reversed(list(zip(self._features(x), self.lateral, self.smooth))):
            current = lateral(feature)
            if merged is not None:
                current = current + F.interpolate(merged, size=current.shape[2:], mode="nearest")
            merged = smooth(current)
        return F.interpolate(self.head(merged), scale_factor=2, mode="bilinear", align_corners=False)


class FloorSegmenter:
    """Roda a rede em um frame do jogo."""

    def __init__(self, model: FloorNet, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._dtype = torch.float16 if self.device == "cuda" else torch.float32
        model = model.eval().to(self.device, self._dtype)
        # Compilada, a rede leva quase metade do tempo: o custo era o Python chamando camada por camada
        sample = torch.zeros(1, 3, INPUT_H, INPUT_W, device=self.device, dtype=self._dtype)
        with torch.inference_mode():
            self._model = torch.jit.freeze(torch.jit.trace(model, sample))
            for _ in range(3):  # as primeiras execuções ainda otimizam, e não devem cair no meio da fase
                self._model(sample)

    @classmethod
    def load(cls, path: Path) -> "FloorSegmenter":
        model = FloorNet.create()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return cls(model)

    @torch.inference_mode()
    def predict(self, frame: np.ndarray) -> np.ndarray:
        """Classe de cada ponto da faixa jogável, em OUTPUT_W x OUTPUT_H."""
        strip = cv2.resize(crop_strip(frame), (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(strip, cv2.COLOR_BGR2RGB)
        batch = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None].to(self._dtype) / 255
        return self._model(batch)[0].argmax(0).byte().cpu().numpy()
