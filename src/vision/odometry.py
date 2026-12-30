"""Odometria visual e memória de exploração.

A câmera segue o personagem, então o cenário desliza na tela no sentido oposto ao do movimento.
Somar esse deslocamento quadro a quadro dá a posição do personagem no mapa da fase.
"""

from dataclasses import dataclass
import math
import cv2
import numpy as np

from src.vision.wall_memory import WallMemory

# Unidade do espaço global: pixels de um frame 1280x720, seja qual for a resolução capturada
VIEW_W, VIEW_H = 1280, 720


@dataclass(frozen=True)
class CameraShift:
    """Deslocamento do cenário entre dois frames, em pixels da imagem reduzida."""

    dx: float
    dy: float
    response: float  # confiança da correlação: perto de 1.0 em frames iguais, perto de 0.0 em cenas distintas

    @property
    def magnitude(self) -> float:
        return math.hypot(self.dx, self.dy)


class CameraTracker:
    """Mede o deslocamento global da câmera. É o único ponto que roda phaseCorrelate, uma vez por frame."""

    # Área de jogo (fração do frame), sem a HUD superior e a barra de chat inferior
    X1, X2 = 0.05, 0.95
    Y1, Y2 = 0.12, 0.86
    SIZE = (160, 90)
    PLAYER_RADIUS = 100  # área do personagem ignorada, na unidade do espaço global

    def __init__(self) -> None:
        self._prev: np.ndarray | None = None
        self._window = self._build_window()

    def _build_window(self) -> np.ndarray:
        """Janela de Hann com um buraco suave no personagem.

        Ele fica fixo no centro enquanto o cenário anda e puxa a medida para zero: sem o buraco, o
        deslocamento sai de 10% a 20% menor em prints reais e até 60% menor em chão liso.
        """
        cols, rows = self.SIZE
        x = (self.X1 + (np.arange(cols) + 0.5) / cols * (self.X2 - self.X1) - 0.5) * VIEW_W
        y = (self.Y1 + (np.arange(rows) + 0.5) / rows * (self.Y2 - self.Y1) - 0.5) * VIEW_H
        distance = np.hypot(x[None, :], y[:, None]) / self.PLAYER_RADIUS
        hole = 1.0 - np.exp(-(distance**4))
        return (cv2.createHanningWindow(self.SIZE, cv2.CV_32F) * hole).astype(np.float32)

    def reset(self) -> None:
        self._prev = None

    def update(self, frame: np.ndarray) -> CameraShift | None:
        """Deslocamento desde o frame anterior, ou None no primeiro frame."""
        h, w = frame.shape[:2]
        play_area = frame[int(self.Y1 * h):int(self.Y2 * h), int(self.X1 * w):int(self.X2 * w)]
        gray = cv2.cvtColor(play_area, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, self.SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
        small -= small.mean()  # sem isso o brilho médio imprime a própria janela, que é fixa, na correlação

        prev, self._prev = self._prev, small
        if prev is None:
            return None
        (dx, dy), response = cv2.phaseCorrelate(prev, small, self._window)
        return CameraShift(dx, dy, response)


class ExplorationMemory:
    """Posição estimada do personagem e contagem de visitas por bloco do mapa da fase.

    A origem (0, 0) é o ponto onde a fase começou, com x para a direita e y para baixo.
    """

    TILE = 80  # lado do bloco (4 células da grade de navegação)
    VISIT_RADIUS = 240  # alcance ao redor do personagem considerado visitado
    TILES = 512  # lado do mapa em blocos: 16 telas para cada lado a partir da origem
    # Travamentos perto do mesmo destino até ele valer como uma visita. Um só pode ser um esbarrão.
    FAILURES_PER_VISIT = 2
    FAILURE_RADIUS = 120

    def __init__(self) -> None:
        self._visits = np.zeros((self.TILES, self.TILES), dtype=np.uint16)
        self._failures = np.zeros_like(self._visits)
        self.reset()

    def reset(self) -> None:
        self.world_x = 0.0
        self.world_y = 0.0
        self._visits.fill(0)
        self._failures.fill(0)
        self._footprint: set[tuple[int, int]] = set()
        self._marked_at: tuple[float, float] | None = None
        self.discovered = 0  # blocos visitados pela primeira vez na fase
        self.goal: tuple[float, float] | None = None  # destino inexplorado em curso, em coordenadas globais

    def move(self, dx: float, dy: float) -> None:
        """Desloca o personagem e marca os blocos que entraram no alcance dele."""
        self.world_x += dx
        self.world_y += dy
        # Só remarca após andar um bloco: ruído ou combate parado não inflam a contagem
        if self._marked_at is not None and math.dist(self._marked_at, (self.world_x, self.world_y)) < self.TILE:
            return
        self._marked_at = (self.world_x, self.world_y)
        footprint = self._tiles_around(self.world_x, self.world_y, self.VISIT_RADIUS)
        # Bloco que já estava no alcance faz parte da mesma passagem e não conta de novo
        for tile in footprint - self._footprint:
            self.discovered += int(self._visits[tile] == 0)
            self._visits[tile] += 1
        self._footprint = footprint

    def report_failure(self, offset_x: float, offset_y: float, count: int = 1) -> None:
        """Registra que o personagem não conseguiu chegar a este ponto, relativo a ele.

        Sem isso, um destino que só parece alcançável seria escolhido para sempre por nunca ser visitado.
        """
        for tile in self._tiles_around(self.world_x + offset_x, self.world_y + offset_y, self.FAILURE_RADIUS):
            self._failures[tile] += count

    def visits_at(self, offsets_x: np.ndarray, offsets_y: np.ndarray) -> np.ndarray:
        """Número de visitas em cada ponto, dado em deslocamento relativo ao personagem."""
        cols = np.floor((self.world_x + offsets_x) / self.TILE).astype(np.int32) + self.TILES // 2
        rows = np.floor((self.world_y + offsets_y) / self.TILE).astype(np.int32) + self.TILES // 2
        inside = (cols >= 0) & (cols < self.TILES) & (rows >= 0) & (rows < self.TILES)
        cols, rows = np.where(inside, cols, 0), np.where(inside, rows, 0)
        counts = self._visits[rows, cols].astype(np.int32) + self._failures[rows, cols] // self.FAILURES_PER_VISIT
        return np.where(inside, counts, 0)

    def _tiles_around(self, x: float, y: float, radius: int) -> set[tuple[int, int]]:
        """Blocos (linha, coluna) cujo centro está a até radius do ponto."""
        reach = radius // self.TILE + 1
        col, row = math.floor(x / self.TILE), math.floor(y / self.TILE)
        half = self.TILES // 2
        return {
            (r + half, c + half)
            for r in range(row - reach, row + reach + 1)
            for c in range(col - reach, col + reach + 1)
            if math.hypot((c + 0.5) * self.TILE - x, (r + 0.5) * self.TILE - y) <= radius
            and 0 <= r + half < self.TILES
            and 0 <= c + half < self.TILES
        }


class VisualOdometry:
    """Acumula o deslocamento da câmera nas memórias da fase, descartando medidas não confiáveis."""

    # Limiares medidos em prints reais do jogo. Câmera parada com animação local: até 0.09 px na imagem
    # reduzida. Resposta entre cenas sem relação: até 0.15. Com deslocamento de 80 px: acima de 0.6.
    MIN_SHIFT = 0.2
    MIN_RESPONSE = 0.25
    MAX_STEP = 160.0  # maior passo plausível entre dois frames, na unidade do espaço global

    # Pixels do espaço global por pixel da imagem reduzida
    SCALE_X = (CameraTracker.X2 - CameraTracker.X1) * VIEW_W / CameraTracker.SIZE[0]
    SCALE_Y = (CameraTracker.Y2 - CameraTracker.Y1) * VIEW_H / CameraTracker.SIZE[1]

    def __init__(self) -> None:
        self.tracker = CameraTracker()
        self.memory = ExplorationMemory()
        self.walls = WallMemory((VIEW_W, VIEW_H))

    def reset(self) -> None:
        self.tracker.reset()
        self.memory.reset()
        self.walls.reset()

    def update(self, frame: np.ndarray) -> CameraShift | None:
        """Atualiza a posição e devolve o deslocamento bruto, para o StuckDetector reaproveitar."""
        shift = self.tracker.update(frame)
        step = self._player_step(shift)
        if step is None:
            # Sem saber quanto a câmera andou, as paredes lembradas ficariam no lugar errado
            self.walls.reset()
            step = (0.0, 0.0)
        self.memory.move(*step)
        self.walls.move(*step)
        return shift

    def _player_step(self, shift: CameraShift | None) -> tuple[float, float] | None:
        """Passo do personagem desde o frame anterior, ou None se a medida não é confiável."""
        # Comparação na forma positiva para também descartar NaN de frames uniformes
        if shift is None or not shift.response >= self.MIN_RESPONSE:
            return None
        if shift.magnitude < self.MIN_SHIFT:
            return 0.0, 0.0
        dx, dy = -shift.dx * self.SCALE_X, -shift.dy * self.SCALE_Y
        return (dx, dy) if math.hypot(dx, dy) <= self.MAX_STEP else None
