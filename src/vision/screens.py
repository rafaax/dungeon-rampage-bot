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
    """Identifica a tela atual do jogo por template matching."""

    def __init__(self, templates_dir: Path, threshold: float = 0.80) -> None:
        self.templates_dir = templates_dir
        self.threshold = threshold
        self._templates: dict[str, np.ndarray] = {}
        self._load_templates()

    def _load_templates(self) -> None:
        if not self.templates_dir.exists():
            return
        for img_path in self.templates_dir.glob("*.png"):
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is not None:
                self._templates[img_path.stem] = img

    def find_template(self, frame: np.ndarray, name: str) -> Optional[tuple[int, int, float]]:
        """Retorna (cx, cy, score) do centro do template encontrado, ou None."""
        template = self._templates.get(name)
        if template is None:
            return None
        res = cv2.matchTemplate(frame, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < self.threshold:
            return None
        th, tw = template.shape[:2]
        return (max_loc[0] + tw // 2, max_loc[1] + th // 2, float(max_val))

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
