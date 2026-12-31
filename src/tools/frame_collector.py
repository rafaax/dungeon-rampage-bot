"""Guarda frames limpos das partidas em dataset/raw_auto/, para treinar os modelos de visão.

Os snapshots de logs/stuck/ têm a grade, o caminho e o painel desenhados por cima, e um modelo treinado
com eles aprenderia esses desenhos. Aqui vai a imagem como o jogo a mostrou, com os dados do momento em
um JSON de mesmo nome. A sequência de posições de uma partida diz onde o personagem andou, ou seja, chão.
"""

from datetime import datetime
import json
import logging
import math
from pathlib import Path

import cv2

from src.tools.stuck_recorder import StuckSnapshot

logger = logging.getLogger(__name__)

FRAMES_DIR = Path(__file__).resolve().parents[2] / "dataset" / "raw_auto"
FRAME_SIZE = (1280, 720)


class FrameCollector:
    """Salva um frame a cada trecho andado e em todo travamento, até o limite de arquivos."""

    def __init__(
        self,
        enabled: bool = True,
        interval_seconds: float = 5.0,
        min_distance: float = 200.0,
        max_files: int = 1500,
        directory: Path | None = None,
    ) -> None:
        self.enabled = enabled
        self.interval_seconds = interval_seconds
        self.min_distance = min_distance
        self.max_files = max_files
        self.directory = directory or FRAMES_DIR
        self._count: int | None = None  # contado só na primeira gravação
        self._saved_at = -math.inf
        self.reset()

    def reset(self) -> None:
        """Começa uma partida nova: as posições anteriores não valem para ela."""
        self._run = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._saved_position: tuple[float, float] | None = None

    def observe(self, snapshot: StuckSnapshot, now: float, stuck: bool = False) -> Path | None:
        """Chamado uma vez por frame. Devolve a imagem salva, se este frame gerou uma."""
        if not self.enabled:
            return None
        position = (snapshot.memory.world_x, snapshot.memory.world_y)
        # Parado no mesmo lugar, as imagens seriam quase iguais e não ensinariam nada
        moved = self._saved_position is None or math.dist(self._saved_position, position) >= self.min_distance
        if not stuck and not (moved and now - self._saved_at >= self.interval_seconds):
            return None
        self._saved_at = now  # vale também para falha de gravação, que não deve se repetir a cada frame
        self._saved_position = position
        return self._save(snapshot, position, stuck)

    def _save(self, snapshot: StuckSnapshot, position: tuple[float, float], stuck: bool) -> Path | None:
        # Coletar imagens nunca pode derrubar o bot no meio de uma fase
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            if self._count is None:
                self._count = sum(1 for _ in self.directory.glob("*.jpg"))
            if self._count >= self.max_files:
                # Para em vez de apagar: as imagens antigas podem já estar anotadas
                self.enabled = False
                logger.warning("Coleta de imagens parada: %s já tem %d arquivos.", self.directory, self._count)
                return None

            height, width = snapshot.frame.shape[:2]
            frame = snapshot.frame
            if (width, height) != FRAME_SIZE:
                frame = cv2.resize(frame, FRAME_SIZE, interpolation=cv2.INTER_AREA)
            # imencode + write_bytes: o imwrite falha no Windows em caminhos com acento
            ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise OSError("falha ao codificar o JPEG")
            name = f"auto_{datetime.now():%Y%m%d_%H%M%S_%f}{'_stuck' if stuck else ''}"
            path = self.directory / f"{name}.jpg"
            path.write_bytes(data.tobytes())
            path.with_suffix(".json").write_text(
                json.dumps(self._describe(snapshot, position, stuck, (width, height)), ensure_ascii=False),
                encoding="utf-8",
            )
        except (OSError, cv2.error) as error:
            logger.warning("Não foi possível guardar o frame para treino: %s", error)
            return None
        self._count += 1
        return path

    def _describe(
        self, snapshot: StuckSnapshot, position: tuple[float, float], stuck: bool, size: tuple[int, int]
    ) -> dict:
        """Dados do momento, com as caixas já na escala da imagem salva."""
        scale_x, scale_y = FRAME_SIZE[0] / size[0], FRAME_SIZE[1] / size[1]
        return {
            "run": self._run,
            "stuck": stuck,
            "state": snapshot.state.name,
            "position": [round(v, 1) for v in position],
            "direction": [round(float(v), 3) for v in snapshot.direction],
            "hp_ratio": round(snapshot.hud.hp_ratio, 3),
            "detections": [
                {
                    "label": d.label,
                    "confidence": round(float(d.confidence), 3),
                    "box": [
                        round(d.x1 * scale_x), round(d.y1 * scale_y), round(d.x2 * scale_x), round(d.y2 * scale_y)
                    ],
                }
                for d in snapshot.detections
            ],
        }
