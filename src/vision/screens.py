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


# Regiões normalizadas [x1, y1, x2, y2] onde cada template fixo aparece (com folga)
TEMPLATE_SEARCH_ROIS: dict[str, tuple[float, float, float, float]] = {
    "victory_banner": (0.25, 0.35, 0.75, 0.62),
    "victory_summary_header": (0.36, 0.00, 0.62, 0.09),
    "victory_continue_btn": (0.80, 0.55, 1.00, 0.74),
    "knocked_out_panel": (0.74, 0.38, 1.00, 0.58),
    "exit_to_town_btn": (0.74, 0.72, 1.00, 0.88),
    "dungeon_confirm_battle": (0.46, 0.60, 0.72, 0.80),
    "friends_only_unchecked": (0.45, 0.46, 0.72, 0.58),
    "world_map_header": (0.14, 0.00, 0.40, 0.11),
    "town_header": (0.14, 0.00, 0.34, 0.11),
    "town_battle_btn": (0.38, 0.20, 0.66, 0.40),
    "in_dungeon_hud": (0.04, 0.01, 0.15, 0.15),
}

# O jogo aumenta os botões em 10% com o mouse em cima, e não se sabe em qual dos dois estados cada template foi
# recortado (o do BATTLE! da cidade foi com o mouse em cima). Estes são procurados nos dois tamanhos.
HOVER_GROWTH = 1.1
CLICKABLE = {
    "town_battle_btn", "dungeon_confirm_battle", "friends_only_unchecked", "exit_to_town_btn", "victory_continue_btn",
}

# Procurados na tela toda sem as cores, o que é bem mais rápido. Quem usa confere depois com score_near, em cores.
GRAY_SEARCH = {"crate", "barrel", "explosive_barrel"}


class ScreenDetector:
    """Identifica a tela atual do jogo por template matching em resolução canônica."""

    def __init__(
        self,
        templates_dir: Path,
        threshold: float = 0.80,
        canonical_size: tuple[int, int] = (1280, 720),
        match_scale: float = 0.5,
    ) -> None:
        self.templates_dir = templates_dir
        self.threshold = threshold
        self.canonical_size = (
            int(canonical_size[0] * match_scale),
            int(canonical_size[1] * match_scale),
        )
        self.match_scale = match_scale
        self._templates: dict[str, np.ndarray] = {}
        self._resized: dict[str, list[np.ndarray]] = {}  # os CLICKABLE nos outros tamanhos possíveis
        self._full_templates: dict[str, np.ndarray] = {}  # sem reduzir, para leituras locais precisas
        self._load_templates()

    def _load_templates(self) -> None:
        if not self.templates_dir.exists():
            return
        for img_path in self.templates_dir.glob("*.png"):
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            self._full_templates[img_path.stem] = img
            if img_path.stem in CLICKABLE:
                self._resized[img_path.stem] = [
                    cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    for scale in (self.match_scale / HOVER_GROWTH, self.match_scale * HOVER_GROWTH)
                ]
            if self.match_scale != 1.0:
                new_w = max(1, int(img.shape[1] * self.match_scale))
                new_h = max(1, int(img.shape[0] * self.match_scale))
                img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            self._templates[img_path.stem] = img

    def _match_in_frame(
        self,
        frame: np.ndarray,
        name: str,
        threshold: Optional[float] = None,
        anchor: tuple[float, float] = (0.5, 0.5),
    ) -> Optional[tuple[int, int, float]]:
        template = self._templates.get(name)
        if template is None:
            return None

        orig_h, orig_w = frame.shape[:2]
        target_w, target_h = self.canonical_size
        scale_x = orig_w / target_w
        scale_y = orig_h / target_h

        roi = TEMPLATE_SEARCH_ROIS.get(name)
        if roi is not None:
            ox1, oy1 = int(roi[0] * orig_w), int(roi[1] * orig_h)
            ox2, oy2 = int(roi[2] * orig_w), int(roi[3] * orig_h)
            rx1, ry1 = int(roi[0] * target_w), int(roi[1] * target_h)
            rx2, ry2 = int(roi[2] * target_w), int(roi[3] * target_h)
            crop = frame[oy1:oy2, ox1:ox2]
            if (orig_w, orig_h) != (target_w, target_h):
                search_area = cv2.resize(crop, (rx2 - rx1, ry2 - ry1), interpolation=cv2.INTER_AREA)
            else:
                search_area = crop
        else:
            rx1, ry1 = 0, 0
            if (orig_w, orig_h) != (target_w, target_h):
                search_area = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            else:
                search_area = frame

        best = None
        for candidate in (template, *self._resized.get(name, ())):
            if search_area.shape[0] < candidate.shape[0] or search_area.shape[1] < candidate.shape[1]:
                continue
            res = cv2.matchTemplate(search_area, candidate, cv2.TM_CCOEFF_NORMED)
            _, score, _, location = cv2.minMaxLoc(res)
            if best is None or score > best[0]:
                best = score, location, candidate.shape[:2]
        min_score = self.threshold if threshold is None else threshold
        if best is None or best[0] < min_score:
            return None
        max_val, max_loc, (th, tw) = best

        px = int((rx1 + max_loc[0] + tw * anchor[0]) * scale_x)
        py = int((ry1 + max_loc[1] + th * anchor[1]) * scale_y)
        return (px, py, float(max_val))

    def find_template(
        self,
        frame: np.ndarray,
        name: str,
        threshold: Optional[float] = None,
        anchor: tuple[float, float] = (0.5, 0.5),
    ) -> Optional[tuple[int, int, float]]:
        """Retorna (x, y, score) na resolução original do frame, ou None."""
        return self._match_in_frame(frame, name, threshold, anchor)

    def find_all(self, frame: np.ndarray, name: str, threshold: float) -> list[tuple[float, float, float]]:
        """Todas as ocorrências do template: centro (x, y) na resolução dos templates e semelhança."""
        template = self._templates.get(name)
        if template is None:
            return []
        search_area = cv2.resize(frame, self.canonical_size, interpolation=cv2.INTER_AREA)
        if name in GRAY_SEARCH:
            search_area, template = (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (search_area, template))
        scores = cv2.matchTemplate(search_area, template, cv2.TM_CCOEFF_NORMED)
        th, tw = template.shape[:2]
        found = []
        while True:
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if not score >= threshold:
                return found
            found.append(((x + tw / 2) / self.match_scale, (y + th / 2) / self.match_scale, float(score)))
            # Apaga a vizinhança para a próxima volta achar outra ocorrência
            top, left = max(0, y - th // 3), max(0, x - tw // 2)
            scores[top : y + th // 3 + 1, left : x + tw // 2 + 1] = -1.0

    def score_near(self, frame: np.ndarray, name: str, center: tuple[float, float], radius: int) -> float:
        """Melhor semelhança do template perto de um ponto, em resolução cheia, ou -1 fora da tela."""
        template = self._full_templates.get(name)
        if template is None:
            return -1.0
        th, tw = template.shape[:2]
        width, height = self.canonical_size[0] / self.match_scale, self.canonical_size[1] / self.match_scale
        x1, y1 = max(0, round(center[0] - tw / 2) - radius), max(0, round(center[1] - th / 2) - radius)
        x2 = min(int(width), round(center[0] + tw / 2) + radius)
        y2 = min(int(height), round(center[1] + th / 2) + radius)
        if x2 - x1 < tw or y2 - y1 < th:
            return -1.0
        scale_x, scale_y = frame.shape[1] / width, frame.shape[0] / height
        crop = frame[round(y1 * scale_y) : round(y2 * scale_y), round(x1 * scale_x) : round(x2 * scale_x)]
        if crop.shape[:2] != (y2 - y1, x2 - x1):
            crop = cv2.resize(crop, (x2 - x1, y2 - y1), interpolation=cv2.INTER_AREA)
        return float(cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED).max())

    def detect_screen(self, frame: np.ndarray) -> GameScreen:
        """Detecta a tela atual recortando e redimensionando apenas as ROIs pequenas."""
        checks = [
            ("victory_banner", GameScreen.VICTORY),
            ("victory_summary_header", GameScreen.VICTORY),
            ("knocked_out_panel", GameScreen.KNOCKED_OUT),
            ("dungeon_confirm_battle", GameScreen.DUNGEON_CONFIRM),
            ("world_map_header", GameScreen.WORLD_MAP),
            ("town_header", GameScreen.TOWN),
            ("in_dungeon_hud", GameScreen.IN_DUNGEON),
        ]
        for template_name, screen in checks:
            if self._match_in_frame(frame, template_name) is not None:
                return screen
        return GameScreen.UNKNOWN
