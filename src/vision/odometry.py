"""Odometria visual e memória de exploração.

A câmera segue o personagem, então o cenário desliza na tela no sentido oposto ao do movimento.
Somar esse deslocamento quadro a quadro dá a posição do personagem no mapa da fase.
"""

from dataclasses import dataclass
import math
import cv2
import numpy as np

from src.vision.trail import Trail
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
    BUMP_REACH = 45  # distância do centro do personagem ao obstáculo em que ele bateu
    MAX_BUMPS = 40
    # Frames seguidos com acesso livre até um bloco deixar de contar como atrás de espinhos
    MIN_FREE_FRAMES = 5
    # Com o atrator, cada pixel que ainda faltará até ele pesa mais que um pixel a andar agora. Assim, voltar por um
    # caminho longo até uma área perto dele ganha de entrar em outra sala que fica mais à mão.
    REMAINING_WEIGHT = 3.0
    SPIKES_COST = 800.0  # cruzar espinhos vale um desvio deste tamanho: uns 5 s andando
    KEEP_LEAD = 300.0

    def __init__(self) -> None:
        self._visits = np.zeros((self.TILES, self.TILES), dtype=np.uint16)
        self._failures = np.zeros_like(self._visits)
        self._seen = np.zeros(self._visits.shape, dtype=bool)
        self.trail = Trail()
        self.reset()

    def reset(self) -> None:
        self.world_x = 0.0
        self.world_y = 0.0
        self._visits.fill(0)
        self._failures.fill(0)
        self._seen.fill(False)
        # Blocos atrás de espinhos ainda não cruzados, e há quantos frames seguidos parecem ter acesso livre
        self._behind_spikes: dict[tuple[int, int], int] = {}
        self.trail.reset()
        self._footprint: set[tuple[int, int]] = set()
        self._marked_at: tuple[float, float] | None = None
        self.discovered = 0  # blocos visitados pela primeira vez na fase
        self.attractor: tuple[float, float] | None = None  # ponto do mapa de que vale se aproximar
        self.attractor_wall: tuple[float, float, float] | None = None  # muro acima dele, a contornar: x1, x2, y
        self.lead_route: list[tuple[float, float]] = []  # último caminho direto até ela, em pontos do mapa
        self.lead_lost_frames = 0  # frames seguidos sem vê-la depois disso
        self.lead_cost = math.inf  # custo da área nova escolhida rumo a ele, ou infinito se não há nenhuma
        self.bumps: list[tuple[float, float]] = []  # pontos do mapa em que ele bateu e não passou
        self.goal_lost_frames = 0  # frames seguidos em que o destino abaixo não apareceu
        self.goal: tuple[float, float] | None = None  # destino inexplorado em curso, em coordenadas globais

    def move(self, dx: float, dy: float) -> None:
        """Desloca o personagem e marca os blocos que entraram no alcance dele."""
        self.world_x += dx
        self.world_y += dy
        self.trail.walk_to(self.world_x, self.world_y)
        # Só remarca após andar um bloco: ruído ou combate parado não inflam a contagem
        if self._marked_at is not None and math.dist(self._marked_at, (self.world_x, self.world_y)) < self.TILE:
            return
        self._marked_at = (self.world_x, self.world_y)
        footprint = self._tiles_around(self.world_x, self.world_y, self.VISIT_RADIUS)
        for tile in footprint:
            self._seen[tile] = True
        # Ver o outro lado dos espinhos não é ter ido lá
        footprint -= self._behind_spikes.keys()
        # Bloco que já estava no alcance faz parte da mesma passagem e não conta de novo
        for tile in footprint - self._footprint:
            self.discovered += int(self._visits[tile] == 0)
            self._visits[tile] += 1
        self._footprint = footprint

    @property
    def has_spikes_ahead(self) -> bool:
        """Há área conhecida só por cima de espinhos ainda não cruzados?"""
        return bool(self._behind_spikes)

    def note_access(
        self, free: tuple[np.ndarray, np.ndarray], behind: tuple[np.ndarray, np.ndarray], landed: bool = False
    ) -> None:
        """Separa os blocos com acesso livre dos que só se alcançam cruzando espinhos.

        Recebe a posição das células de cada tipo, relativa ao personagem. Um bloco é do tipo que tem mais células.
        Com landed, que é logo depois de uma travessia, o acesso livre vale na hora.
        """
        free_cells, behind_cells = self._cells_per_tile(*free), self._cells_per_tile(*behind)
        for tile, count in behind_cells.items():
            if count > free_cells.get(tile, 0):
                self._behind_spikes[tile] = 0
        # Uma falha de poucos frames no reconhecimento das placas não abre o caminho
        for tile in [t for t in self._behind_spikes if free_cells.get(t, 0) >= max(1, behind_cells.get(t, 0))]:
            self._behind_spikes[tile] += 1
            if landed or self._behind_spikes[tile] >= self.MIN_FREE_FRAMES:
                del self._behind_spikes[tile]
        if landed:
            self._marked_at = None
            self.move(0.0, 0.0)

    def _cells_per_tile(self, offsets_x: np.ndarray, offsets_y: np.ndarray) -> dict[tuple[int, int], int]:
        half = self.TILES // 2
        cols = np.floor((self.world_x + offsets_x) / self.TILE).astype(np.int64) + half
        rows = np.floor((self.world_y + offsets_y) / self.TILE).astype(np.int64) + half
        inside = (cols >= 0) & (cols < self.TILES) & (rows >= 0) & (rows < self.TILES)
        tiles, counts = np.unique(rows[inside] * self.TILES + cols[inside], return_counts=True)
        return {divmod(tile, self.TILES): count for tile, count in zip(tiles.tolist(), counts.tolist())}

    def report_failure(self, offset_x: float, offset_y: float, count: int = 1) -> None:
        """Registra que o personagem não conseguiu chegar a este ponto, relativo a ele.

        Sem isso, um destino que só parece alcançável seria escolhido para sempre por nunca ser visitado.
        """
        for tile in self._tiles_around(self.world_x + offset_x, self.world_y + offset_y, self.FAILURE_RADIUS):
            self._failures[tile] += count

    def approach(self, offsets_x: np.ndarray, offsets_y: np.ndarray) -> np.ndarray:
        """Quanto cada ponto aproxima do atrator, de -1 (afasta) a 1 (vai direto). Zero sem atrator."""
        if self.attractor is None:
            return np.zeros(np.shape(offsets_x))
        x, y = self.attractor[0] - self.world_x, self.attractor[1] - self.world_y
        gained = math.hypot(x, y) - np.hypot(offsets_x - x, offsets_y - y)
        return gained / np.maximum(np.hypot(offsets_x, offsets_y), 1.0)

    def remaining(self, x: float, y: float) -> float:
        """Distância deste ponto do mapa até o atrator, contornando o muro dele para quem está atrás."""
        if self.attractor is None:
            return 0.0
        goal_x, goal_y = self.attractor
        direct = math.hypot(goal_x - x, goal_y - y)
        if self.attractor_wall is None:
            return direct
        left, right, wall_y = self.attractor_wall
        if y >= wall_y or goal_y <= wall_y:
            return direct
        crossing = x + (goal_x - x) * (wall_y - y) / (goal_y - y)
        if not left < crossing < right:
            return direct
        return min(
            math.hypot(side - x, wall_y - y) + math.hypot(goal_x - side, goal_y - wall_y) for side in (left, right)
        )

    def cost_through(self, walk: float, x: float, y: float) -> float:
        """Custo de andar tanto até este ponto do mapa e seguir dele ao atrator, na escala do lead_cost."""
        return walk + self.REMAINING_WEIGHT * self.remaining(x, y)

    def leads(self) -> dict[tuple[int, int], float]:
        """Blocos inexplorados e confirmados, e quanto falta de cada um até o atrator."""
        tiles = [tile for tile in self.trail.frontiers if self.trail.is_confirmed(tile)]
        if not tiles:
            return {}
        centers = (np.array(tiles) + 0.5) * self.TILE
        visits = self.visits_at(centers[:, 0] - self.world_x, centers[:, 1] - self.world_y)
        return {
            tile: self.remaining(x, y) for tile, (x, y), count in zip(tiles, centers.tolist(), visits.tolist()) if not count
        }

    def choose_lead(self) -> tuple[int, int] | None:
        """Área nova por onde seguir até o atrator. None se não há atrator ou se nada mais pode levar a ele."""
        found = None
        if self.attractor is not None:
            found = self.trail.best_lead(
                self.leads(), self.TILE, self.REMAINING_WEIGHT, self.SPIKES_COST, self.KEEP_LEAD
            )
        else:
            self.trail.lead = None
        self.lead_cost = math.inf if found is None else found[1]
        return None if found is None else found[0]

    def note_bump(self, direction: tuple[float, float]) -> None:
        """Guarda o ponto logo à frente, em que o personagem ficou travado."""
        norm = math.hypot(*direction) or 1.0
        reach = self.BUMP_REACH / norm
        self.bumps.append((self.world_x + direction[0] * reach, self.world_y + direction[1] * reach))
        del self.bumps[: -self.MAX_BUMPS]

    def rule_out_closed(self) -> None:
        """Dá por exploradas as saídas que, já dentro da tela, se mostraram sem acesso."""
        tiles = list(self.trail.frontiers)
        if not tiles:
            return
        centers = (np.array(tiles) + 0.5) * self.TILE - (self.world_x, self.world_y)
        inside = (np.abs(centers) < (VIEW_W * 0.4, VIEW_H * 0.35)).all(axis=1)
        for col, row in self.trail.find_closed({tile for tile, visible in zip(tiles, inside) if visible}):
            self.rule_out((col + 0.5) * self.TILE, (row + 0.5) * self.TILE)

    def rule_out(self, x: float, y: float) -> None:
        """Dá um ponto do mapa por explorado: de perto, viu-se que não dá para chegar nele."""
        tile = self._index(math.floor(x / self.TILE), math.floor(y / self.TILE))
        if tile is not None:
            self._failures[tile] = max(int(self._failures[tile]), self.FAILURES_PER_VISIT)

    def was_seen(self, offsets_x: np.ndarray, offsets_y: np.ndarray) -> np.ndarray:
        """Quais destes pontos já estiveram no alcance do personagem. Ao contrário do visits_at, não conta os
        que só foram descartados por falta de acesso."""
        found = [
            (index := self._index(col, row)) is not None and bool(self._seen[index])
            for col, row in self._tiles_of(offsets_x, offsets_y)
        ]
        return np.array(found, dtype=bool)

    def forgive(self, x: float, y: float) -> None:
        """Esquece as tentativas frustradas em volta de um ponto do mapa, porque o caminho até ele se abriu."""
        for tile in self._tiles_around(x, y, self.VISIT_RADIUS):
            self._failures[tile] = 0

    def _index(self, col: int, row: int) -> tuple[int, int] | None:
        half = self.TILES // 2
        inside = 0 <= row + half < self.TILES and 0 <= col + half < self.TILES
        return (row + half, col + half) if inside else None

    def give_up_route(self) -> None:
        """Descarta o ponto de retorno e a área que se esperava ver a partir dele."""
        for col, row in self.trail.forget_target():
            self.rule_out((col + 0.5) * self.TILE, (row + 0.5) * self.TILE)

    def visits_at(self, offsets_x: np.ndarray, offsets_y: np.ndarray) -> np.ndarray:
        """Número de visitas em cada ponto, dado em deslocamento relativo ao personagem."""
        cols = np.floor((self.world_x + offsets_x) / self.TILE).astype(np.int32) + self.TILES // 2
        rows = np.floor((self.world_y + offsets_y) / self.TILE).astype(np.int32) + self.TILES // 2
        inside = (cols >= 0) & (cols < self.TILES) & (rows >= 0) & (rows < self.TILES)
        cols, rows = np.where(inside, cols, 0), np.where(inside, rows, 0)
        counts = self._visits[rows, cols].astype(np.int32) + self._failures[rows, cols] // self.FAILURES_PER_VISIT
        return np.where(inside, counts, 0)

    def note_frontiers(self, offsets_x: np.ndarray, offsets_y: np.ndarray, behind_hazard: bool = False) -> None:
        """Guarda no rastro os blocos inexplorados vistos nestes pontos, relativos ao personagem."""
        tiles = set(self._tiles_of(offsets_x, offsets_y))
        self.trail.note_frontiers(tiles, behind_hazard, self.TILE, closest=self.attractor is not None)

    def confirmed_at(self, offsets_x: np.ndarray, offsets_y: np.ndarray, steady: bool) -> np.ndarray:
        """Quais destes pontos ficam em área nova vista por frames suficientes, ou seguidos se steady."""
        check = self.trail.is_steady if steady else self.trail.is_confirmed
        return np.array([check(tile) for tile in self._tiles_of(offsets_x, offsets_y)], dtype=bool)

    def _tiles_of(self, offsets_x: np.ndarray, offsets_y: np.ndarray) -> list[tuple[int, int]]:
        cols = np.floor((self.world_x + offsets_x) / self.TILE).astype(int)
        rows = np.floor((self.world_y + offsets_y) / self.TILE).astype(int)
        return list(zip(cols.tolist(), rows.tolist()))

    def route_back(self) -> tuple[list[tuple[float, float]], bool] | None:
        """Caminho de volta até onde ainda há área nova, em pontos relativos ao personagem."""
        frontiers = self.trail.frontiers
        if frontiers:
            tiles = list(frontiers)
            centers = (np.array(tiles) + 0.5) * self.TILE - (self.world_x, self.world_y)
            for tile, visits in zip(tiles, self.visits_at(centers[:, 0], centers[:, 1]).tolist()):
                if visits:
                    self.trail.drop(tile)
        found = self.trail.route_back(self.attractor, self.TILE)
        if found is None and self._revive_crossings():
            found = self.trail.route_back(self.attractor, self.TILE)
        if found is None:
            return None
        route, behind_hazard = found
        return [(x - self.world_x, y - self.world_y) for x, y in route], behind_hazard

    def _revive_crossings(self) -> bool:
        """Sem mais nada a explorar, volta a valer a área atrás de espinhos de que se tinha desistido."""
        revived = False
        for col, row in self.trail.take_shelved():
            tile = self._index(col, row)
            if tile is not None and not self._visits[tile]:
                self._failures[tile] = 0
                revived = True
            else:
                del self.trail.frontiers[col, row]
        return revived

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
