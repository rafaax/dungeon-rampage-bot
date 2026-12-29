from enum import Enum, auto
from pathlib import Path
from typing import Optional
import cv2
import numpy as np


class GameScreen(Enum):
    UNKNOWN = auto()
    TOWN = auto()
    WORLD_MAP = auto()
    DUNGEON_CONFIRM = auto()
    IN_DUNGEON = auto()
    KNOCKED_OUT = auto()
    VICTORY = auto()


class ScreenDetector:
    """Identifica a tela atual do jogo por template matching em resolução canônica."""

    def __init__(
        self,
        templates_dir: Path,
        threshold: float = 0.80,
        canonical_size: tuple[int, int] = (1280, 720),
    ) -> None:
        self.templates_dir = templates_dir
        self.threshold = threshold
        self.canonical_size = canonical_size
        self._templates: dict[str, np.ndarray] = {}
        self._load_templates()

    def _load_templates(self) -> None:
        if not self.templates_dir.exists():
            return
        for img_path in self.templates_dir.glob("*.png"):
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is not None:
                self._templates[img_path.stem] = img

    def _normalize_frame(self, frame: np.ndarray) -> tuple[np.ndarray, float, float]:
        orig_h, orig_w = frame.shape[:2]
        target_w, target_h = self.canonical_size
        if (orig_w, orig_h) == (target_w, target_h):
            return frame, 1.0, 1.0
        resized = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
        return resized, orig_w / target_w, orig_h / target_h

    def find_template(
        self,
        frame: np.ndarray,
        name: str,
        threshold: Optional[float] = None,
        anchor: tuple[float, float] = (0.5, 0.5),
    ) -> Optional[tuple[int, int, float]]:
        """Retorna (x, y, score) na resolução original do frame, ou None."""
        template = self._templates.get(name)
        if template is None:
            return None

        norm_frame, scale_x, scale_y = self._normalize_frame(frame)
        res = cv2.matchTemplate(norm_frame, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        min_score = self.threshold if threshold is None else threshold
        if max_val < min_score:
            return None

        th, tw = template.shape[:2]
        px = int((max_loc[0] + tw * anchor[0]) * scale_x)
        py = int((max_loc[1] + th * anchor[1]) * scale_y)
        return (px, py, float(max_val))

    def detect_screen(self, frame: np.ndarray) -> GameScreen:
        """Detecta a tela atual por ordem de prioridade."""
        checks = [
            ("victory_banner", GameScreen.VICTORY),
            ("knocked_out_panel", GameScreen.KNOCKED_OUT),
            ("dungeon_confirm_battle", GameScreen.DUNGEON_CONFIRM),
            ("world_map_header", GameScreen.WORLD_MAP),
            ("town_header", GameScreen.TOWN),
            ("in_dungeon_hud", GameScreen.IN_DUNGEON),
        ]
        for template_name, screen in checks:
            if self.find_template(frame, template_name) is not None:
                return screen
        return GameScreen.UNKNOWN
