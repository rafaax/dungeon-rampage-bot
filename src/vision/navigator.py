from dataclasses import dataclass, replace
from functools import partial
import heapq
import math
from typing import Callable, Sequence
import cv2
import numpy as np

from src.vision.detector import Detection
from src.vision.floor import FLOOR, SPIKES
from src.vision.odometry import VIEW_H, VIEW_W, ExplorationMemory
from src.vision.trail import Trail
from src.vision.wall_memory import WallMemory

# 8 direções unitárias (N, NE, L, SE, S, SO, O, NO)
RAY_DIRECTIONS: list[tuple[float, float]] = [
    (0.0, -1.0),
    (0.7071, -0.7071),
    (1.0, 0.0),
    (0.7071, 0.7071),
    (0.0, 1.0),
    (-0.7071, 0.7071),
    (-1.0, 0.0),
    (-0.7071, -0.7071),
]


@dataclass
class RayResult:
    dx: float
    dy: float
    clearance: float  # 0.0 (parede imediata) a 1.0 (caminho totalmente livre)


Cell = tuple[int, int]  # (coluna, linha) na grade de navegação


@dataclass
class NavGrid:
    """Grade 2D de navegação. As matrizes são indexadas por [linha, coluna]."""

    walls: np.ndarray  # True onde há parede detectada (sem margem) ou HUD
    blocked: np.ndarray  # walls + margem do personagem
    openness: np.ndarray  # distância, em células, até a parede mais próxima
    start: Cell  # célula do personagem
    # True onde só há obstáculos soltos (rachadura, escudo, caixote): evita-se, mas dá para tentar passar
    loose: np.ndarray | None = None
    blocked_solid: np.ndarray | None = None  # blocked sem contar os obstáculos soltos
    density: np.ndarray | None = None  # fração da célula coberta por contornos, de 0 a 1
    bumps: np.ndarray | None = None  # True onde o personagem já bateu e não passou
    hazard: np.ndarray | None = None  # True onde pisar é possível, mas arriscado (placas de espinhos)
    danger: np.ndarray | None = None  # True na faixa de um lançador de fogo
    unseen: np.ndarray | None = None  # True onde o personagem encobre um trecho que nunca foi visto
    holes: np.ndarray | None = None  # True onde um inimigo ou loot encostado na parede a apagou da máscara
    route: np.ndarray | None = None  # True em volta do caminho que o personagem já vinha seguindo

    @property
    def cols(self) -> int:
        return self.blocked.shape[1]

    @property
    def rows(self) -> int:
        return self.blocked.shape[0]


@dataclass
class NavPath:
    """Caminho A* do personagem até o objetivo."""

    cells: list[Cell]
    waypoint: Cell  # ponto mais distante do trecho inicial alcançável em linha reta
    direction: tuple[float, float]  # uma das 8 direções que o WASD consegue executar

    @property
    def goal(self) -> Cell:
        return self.cells[-1]


class VisualNavigator:
    """Navegação visual em OpenCV: A* local em grade 2D, com LIDAR de 8 raios como reserva."""

    # Faixas da HUD superior e do chat inferior (fração da altura)
    HUD_TOP = 0.11
    HUD_BOTTOM = 0.89
    # Alcance a partir do centro, em pixels da imagem de trabalho. BODY é a área onde corpo, arma e nome
    # desenham contornos que não são parede. Sem memória de paredes para repor o que há atrás dela,
    # apaga só o quadrado PLAYER_GAP.
    PLAYER_GAP = 10
    BODY_SIDE, BODY_ABOVE, BODY_BELOW = 20, 26, 16
    # Valores da máscara: parede e obstáculo solto, que é um contorno isolado de até LOOSE_SPAN pixels
    WALL, LOOSE = 255, 128
    LOOSE_SPAN = 36
    # Dragão pet: verde vivo, com esta área mínima e no máximo este tamanho, para não ser uma floresta
    PET_MIN_AREA, PET_MAX_SPAN = 40, 60
    # Ponto onde o personagem está pisando, livre por definição. Maior que isto, apagaria a parede encostada
    FOOTING = 1
    # Custos inteiros do A*: passo reto, extra da diagonal e penalidade por raspar na parede
    STRAIGHT_COST = 10
    DIAGONAL_EXTRA = 4
    NEAR_WALL_COST = 8
    # Por célula de armadilha: vale um desvio longo, mas não impede a travessia quando é o único caminho
    HAZARD_COST = 100
    # Atravessar contornos em direção a um inimigo: custo por célula conforme a densidade, e o máximo de
    # contorno aceito no caminho todo. Em prints do jogo, passagens reais somam até 1.4, e muros, 5 ou mais.
    CONTOUR_COST = 120
    MAX_CONTOUR = 1.6
    BUMP_RADIUS = 35
    DANGER_COST = 60  # por célula na faixa de fogo
    LOOSE_COST = 40  # por célula de obstáculo solto, que pode ser um enfeite do chão ou um caixote
    # Por célula fora do caminho em curso. Sem isso, duas rotas de custo parecido em volta de um obstáculo
    # se alternam a cada passo e o personagem fica indo e voltando no lugar.
    OFF_ROUTE_COST = 4
    # Penalidade de destino já visitado na exploração. Supera a soma dos outros critérios, então uma
    # área nova ganha mesmo no sentido oposto; entre visitadas, ganha a de menos passagens.
    VISITED_PENALTY = 5.0
    REVISIT_PENALTY = 1.0
    MAX_REVISITS = 5
    # Mantém o destino inexplorado em curso. Sem isso, dois cantos novos em lados opostos de uma porta
    # se alternam como melhor opção a cada frame e o personagem fica indo e voltando.
    GOAL_BONUS = 5.0
    # Preferência pela área nova que aproxima do portão de saída, quando ele já foi visto
    ATTRACTOR_WEIGHT = 1.5
    # Quanto depois da borda da tela fica o ponto que diz se uma saída leva a área nova
    BEYOND_BORDER = 60
    HOLD_GOAL_FRAMES = 5
    HOLD_LEAD_FRAMES = 18  # idem, na ida ao portão: na borda da tela, ela aparece e some a cada passo
    # A grade fica na altura do centro da tela, que é o tronco. Os pés pisam este tanto abaixo (de 720 px).
    FEET_BELOW = 25
    # Folga acima e abaixo de uma peça quebrável, em pixels de uma tela 1280x720: o contorno, a sombra e o erro do
    # modelo de chão. Menor que isto, sobra uma linha de parede que fecha a passagem.
    PIECE_MARGIN = 18
    SPIKE_TIPS = 24
    # Frames sem caminho até o outro lado dos espinhos antes de desistir de atravessar
    MAX_CROSSING_LOST = 10
    NODE_REACHED = 30  # distância em que ele já está no ponto de onde viu a passagem
    CROSSING_STEP = 80  # quanto empurra o destino que caiu em cima deles, em pixels de uma tela 1280x720
    # Falha do modelo de chão, menor que qualquer obstáculo de verdade (em pixels da imagem de trabalho)
    MIN_WALL_AREA = 25
    FEET_CLEAR = 5
    # Encostado em um muro abaixo dele, os pés ficam atrás do desenho: até onde procurar o chão à vista
    MAX_FEET_HIDDEN = 20

    def __init__(
        self,
        work_size: tuple[int, int] = (320, 180),
        start_radius: int = 20,
        max_radius: int = 78,
        grid_size: tuple[int, int] = (64, 36),
        wall_fill_ratio: float = 0.25,
        inflate_cells: int = 1,
        lookahead_cells: int = 6,
        min_obstacle_area: int = 190,
        min_obstacle_span: int = 20,
    ) -> None:
        self.work_w, self.work_h = work_size
        self.start_radius = start_radius
        self.max_radius = max_radius
        self.grid_w, self.grid_h = grid_size
        self.wall_fill_ratio = wall_fill_ratio
        self.lookahead_cells = lookahead_cells
        self.min_obstacle_area = min_obstacle_area
        self.min_obstacle_span = min_obstacle_span
        size = 2 * inflate_cells + 1
        self._inflate_kernel = np.ones((size, size), dtype=np.uint8)

    def build_obstacle_mask(
        self,
        frame: np.ndarray,
        detections: Sequence[Detection] = (),
        wall_memory: WallMemory | None = None,
        passages: Sequence[tuple[int, int, int, int]] = (),
    ) -> np.ndarray:
        """Máscara com WALL onde há parede e LOOSE onde há um obstáculo solto, que talvez seja só enfeite.

        O personagem esconde as paredes coladas nele. Com wall_memory, que deve receber o passo do
        personagem a cada frame, elas são repostas pelo que foi visto antes de ele encostar.
        passages são áreas (x1, y1, x2, y2) do frame que têm contornos, mas são chão, como uma ponte.
        """
        orig_h, orig_w = frame.shape[:2]
        small = cv2.resize(frame, (self.work_w, self.work_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Contornos estruturais fortes (muros, pilares, portões fechados, cercas, árvores)
        edges = cv2.Canny(blurred, 75, 175)
        kernel = np.ones((3, 3), dtype=np.uint8)
        mask = cv2.dilate(edges, kernel, iterations=1)

        # Descarta detalhes isolados pequenos no chão (rachaduras, caveirinhas, flechas, capacetes)
        # preservando estruturas contínuas (muros, pilares, cercas e portões)
        if self.min_obstacle_area > 0:
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for lbl in range(1, num_labels):
                area = stats[lbl, cv2.CC_STAT_AREA]
                bw = stats[lbl, cv2.CC_STAT_WIDTH]
                bh = stats[lbl, cv2.CC_STAT_HEIGHT]
                if area < self.min_obstacle_area and max(bw, bh) < self.min_obstacle_span:
                    mask[labels == lbl] = 0

        # Remove o dragão pet verde da máscara (dilatação curta para não abrir buraco em muros atrás dele)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        pet_green = cv2.inRange(hsv, np.array((40, 130, 80)), np.array((85, 255, 255)))
        pet_green = cv2.dilate(pet_green, np.ones((5, 5), dtype=np.uint8), iterations=1)
        pet = (pet_green > 0) | self._pet_area(hsv)
        mask[pet] = 0

        # Inimigos, loot e passagens saem do mapa de obstáculos (queremos ir até eles)
        sx = self.work_w / orig_w
        sy = self.work_h / orig_h
        targets = np.zeros(mask.shape, dtype=bool)
        for left, up, right, down in [(d.x1, d.y1, d.x2, d.y2) for d in detections] + list(passages):
            x1 = max(0, int(left * sx) - 2)
            y1 = max(0, int(up * sy) - 2)
            x2 = min(self.work_w, int(right * sx) + 2)
            y2 = min(self.work_h, int(down * sy) + 2)
            targets[y1:y2, x1:x2] = True

        # Apaga o próprio personagem. Com memória, troca a área inteira do corpo e do nome pelas paredes
        # já vistas ali: em um corredor, o nome emenda com os objetos ao lado e fecha a passagem.
        if wall_memory is None:
            mask[self._around_player(self.PLAYER_GAP, self.PLAYER_GAP, self.PLAYER_GAP)] = 0
            self._mark_loose(mask)
        else:
            body = self._around_player(self.BODY_SIDE, self.BODY_ABOVE, self.BODY_BELOW)
            covered = np.zeros(mask.shape, dtype=bool)
            # Só está escondido o que fica perto de um contorno do corpo ou na coluna dele. Chão à vista
            # desmente a memória, que pode ter guardado o dragão ou um inimigo que passou por ali.
            covered[body] = cv2.dilate(mask, np.ones((5, 5), dtype=np.uint8))[body] > 0
            covered[self._around_player(self.PLAYER_GAP, self.BODY_ABOVE, self.PLAYER_GAP)] = True
            # Sem o corpo no meio, um enfeite do chão que ele toca não se junta à parede do outro lado
            mask[body] = 0
            self._mark_loose(mask)
            solid = np.where(mask == self.WALL, self.WALL, 0).astype(np.uint8)
            wall_memory.observe(solid, covered | targets | pet, covered & ~targets)
            wall_memory.clear(self._around_player(self.FOOTING, self.FOOTING, self.FOOTING))
            remembered = np.where(wall_memory.walls(), self.WALL, 0).astype(np.uint8)
            mask[body] = remembered[body]
            # Atrás do dragão a lembrança é menos certa, porque ele encosta em tudo: evita, mas não proíbe
            behind_pet = pet & (remembered > 0)
            behind_pet[body] = False
            mask[behind_pet] = self.LOOSE
        mask[targets] = 0

        # Marca a HUD superior e a barra de chat inferior como bloqueadas
        mask[: int(self.HUD_TOP * self.work_h), :] = 255
        mask[int(self.HUD_BOTTOM * self.work_h) :, :] = 255

        return mask

    def grid_for(
        self,
        frame: np.ndarray,
        detections: Sequence[Detection],
        passages: Sequence[tuple[int, int, int, int]],
        plates: Sequence[tuple[int, int, int, int]],
        classes: np.ndarray | None,
        wall_memory: WallMemory | None = None,
        solids: Sequence[tuple[int, int, int, int]] = (),
    ) -> tuple[np.ndarray, NavGrid]:
        """Máscara e grade do frame, com os espinhos marcados: por classes, se houver, ou pelos contornos.

        solids são áreas do chão que valem como parede, mesmo que pareçam livres.
        """
        height, width = frame.shape[:2]
        if classes is None:
            mask = self.build_obstacle_mask(frame, detections, wall_memory, passages)
        else:
            # As placas estão no chão, e a grade, na altura do tronco
            rise = round(self.FEET_BELOW * height / VIEW_H)
            plates = [(x1, max(0, y1 - rise), x2, max(0, y2 - rise)) for x1, y1, x2, y2 in plates]
            # Levantados, os espinhos cobrem uma faixa acima da placa, que também é chão
            tips = round(self.SPIKE_TIPS * height / VIEW_H)
            free = [(x1, max(0, y1 - tips), x2, y2) for x1, y1, x2, y2 in plates]
            mask = self.build_floor_mask(classes, (width, height), [*passages, *free])
            solids = [(x1, max(0, y1 - rise), x2, max(0, y2 - rise)) for x1, y1, x2, y2 in solids]
        scale_x, scale_y = self.work_w / width, self.work_h / height
        for x1, y1, x2, y2 in solids:
            mask[int(y1 * scale_y) : math.ceil(y2 * scale_y), int(x1 * scale_x) : math.ceil(x2 * scale_x)] = self.WALL
        grid = self.build_grid(mask)
        self.mark_hazards(grid, plates, (width, height))
        if classes is not None:
            self.mark_spike_cells(grid, classes)
        if solids and grid.hazard is not None:
            # Um perigo pode ser atravessado, e estas áreas não
            grid.hazard &= ~self._cells_under(grid, solids, (width, height))
        return mask, grid

    def build_floor_mask(
        self, classes: np.ndarray, frame_size: tuple[int, int], passages: Sequence[tuple[int, int, int, int]] = ()
    ) -> np.ndarray:
        """Mesma máscara do build_obstacle_mask, a partir das classes do modelo de chão na faixa jogável.

        O modelo já vê o chão por baixo do personagem, do dragão, dos inimigos e do loot, então não precisa
        da memória de paredes. O portão de saída conta como parede: quem vai até ele é o _go_to_exit.
        """
        top, bottom = int(self.HUD_TOP * self.work_h) + 1, int(self.HUD_BOTTOM * self.work_h)
        walls = (~np.isin(classes, (FLOOR, SPIKES))).astype(np.uint8)
        walls = cv2.resize(walls, (self.work_w, bottom - top), interpolation=cv2.INTER_NEAREST)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(walls, connectivity=8)
        specks = stats[:, cv2.CC_STAT_AREA] < self.MIN_WALL_AREA
        specks[0] = False
        walls[specks[labels]] = 0

        # Do chão para a altura do tronco. As últimas linhas repetem a borda, que é o que há de mais próximo.
        rise = round(self.FEET_BELOW * self.work_h / VIEW_H)
        walls = np.vstack([walls[rise:], np.repeat(walls[-1:], rise, axis=0)])
        mask = np.zeros((self.work_h, self.work_w), dtype=np.uint8)
        mask[top:bottom] = walls * self.WALL
        self._mark_loose(mask)

        scale_x, scale_y = self.work_w / frame_size[0], self.work_h / frame_size[1]
        for x1, y1, x2, y2 in passages:
            mask[int(y1 * scale_y) : math.ceil(y2 * scale_y), int(x1 * scale_x) : math.ceil(x2 * scale_x)] = 0
        self._open_to_nearest_floor(mask)
        mask[:top] = mask[bottom:] = self.WALL
        return mask

    def _open_to_nearest_floor(self, mask: np.ndarray) -> None:
        """Libera o ponto onde o personagem está e, se ele cai em um muro, a ligação até o chão mais próximo."""
        cx, cy = self.work_w // 2, self.work_h // 2
        reach = self.MAX_FEET_HIDDEN
        ys, xs = np.nonzero(mask[cy - reach : cy + reach + 1, cx - reach : cx + reach + 1] == 0)
        mask[self._around_player(self.FEET_CLEAR, self.FEET_CLEAR, self.FEET_CLEAR)] = 0
        if xs.size:
            nearest = int(np.argmin(np.hypot(xs - reach, ys - reach)))
            end = cx - reach + int(xs[nearest]), cy - reach + int(ys[nearest])
            cv2.line(mask, (cx, cy), end, 0, 2 * self.FEET_CLEAR)

    def mark_spike_cells(self, grid: NavGrid, classes: np.ndarray) -> None:
        """Soma aos perigos os espinhos que o modelo viu e nenhum template reconheceu."""
        first, last = self._playable_rows(grid)
        rows = last - first + 1
        spikes = cv2.resize((classes == SPIKES).astype(np.float32), (grid.cols, rows), interpolation=cv2.INTER_AREA)
        cells = np.zeros(grid.blocked.shape, dtype=bool)
        rise = round(self.FEET_BELOW * grid.rows / VIEW_H)
        cells[first : last + 1 - rise] = spikes[rise:] >= 0.5
        cells[grid.start[1], grid.start[0]] = False
        grid.hazard = cells if grid.hazard is None else grid.hazard | cells

    def _pet_area(self, hsv: np.ndarray) -> np.ndarray:
        """Corpo inteiro do dragão pet, com o dorso marrom, o contorno e a barra de vida.

        Ele voa ao lado do personagem o tempo todo. Só com as partes verdes apagadas, o resto virava uma
        parede móvel que fechava a passagem.
        """
        green = cv2.inRange(hsv, np.array((50, 190, 90)), np.array((72, 255, 255)))
        joined = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((13, 13), dtype=np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
        area = np.zeros(green.shape, dtype=np.uint8)
        for label in range(1, count):
            if max(stats[label, cv2.CC_STAT_WIDTH], stats[label, cv2.CC_STAT_HEIGHT]) > self.PET_MAX_SPAN:
                continue
            pixels = ((labels == label) & (green > 0)).astype(np.uint8)
            if cv2.countNonZero(pixels) >= self.PET_MIN_AREA:
                cv2.fillConvexPoly(area, cv2.convexHull(cv2.findNonZero(pixels)), 1)
        return cv2.dilate(area, np.ones((11, 11), dtype=np.uint8)) > 0

    def _mark_loose(self, mask: np.ndarray) -> None:
        """Rebaixa para LOOSE os contornos pequenos que não encostam em nenhuma parede."""
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        spans = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
        is_loose = spans <= self.LOOSE_SPAN
        is_loose[0] = False
        mask[is_loose[labels]] = self.LOOSE

    def _around_player(self, side: int, above: int, below: int) -> tuple[slice, slice]:
        cx, cy = self.work_w // 2, self.work_h // 2
        return (
            slice(max(0, cy - above), min(self.work_h, cy + below)),
            slice(max(0, cx - side), min(self.work_w, cx + side)),
        )

    def build_grid(self, mask: np.ndarray) -> NavGrid:
        """Reduz a máscara de obstáculos a uma grade compacta com margem ao redor das paredes."""
        size = (self.grid_w, self.grid_h)
        fill = cv2.resize((mask > 0).astype(np.float32), size, interpolation=cv2.INTER_AREA)
        solid_fill = cv2.resize((mask == self.WALL).astype(np.float32), size, interpolation=cv2.INTER_AREA)
        walls = (fill >= self.wall_fill_ratio).astype(np.uint8)
        solid = (solid_fill >= self.wall_fill_ratio).astype(np.uint8)

        # A HUD não é parede: bloqueia as próprias linhas, mas não recebe margem. Assim uma saída
        # colada na borda visível da tela continua alcançável.
        top = math.ceil(self.HUD_TOP * self.grid_h)
        bottom = int(self.HUD_BOTTOM * self.grid_h)
        for layer in (walls, solid):
            layer[:top] = 0
            layer[bottom:] = 0
        blocked = cv2.dilate(walls, self._inflate_kernel)
        blocked_solid = cv2.dilate(solid, self._inflate_kernel)
        loose = (walls > 0) & (solid == 0)
        openness = cv2.distanceTransform(1 - walls, cv2.DIST_L2, 3)
        for layer in (walls, blocked, blocked_solid):
            layer[:top] = 1
            layer[bottom:] = 1

        # A célula onde o personagem está em pé nunca é parede; vizinhos que não são parede
        # real também ficam livres para evitar que a margem de inflação/partículas prenda o start.
        sx, sy = self._start_cell(fill)
        blocked[sy, sx] = blocked_solid[sy, sx] = 0
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = sx + dx, sy + dy
            if 0 <= nx < self.grid_w and top <= ny < bottom and not walls[ny, nx]:
                blocked[ny, nx] = blocked_solid[ny, nx] = 0

        return NavGrid(
            walls=walls.astype(bool),
            blocked=blocked.astype(bool),
            openness=openness,
            start=(sx, sy),
            loose=loose,
            blocked_solid=blocked_solid.astype(bool),
            density=fill,
        )

    @staticmethod
    def mark_hazards(grid: NavGrid, boxes: Sequence[tuple[int, int, int, int]], frame_size: tuple[int, int]) -> None:
        """Marca áreas (x1, y1, x2, y2) do frame que o A* só deve cruzar se não houver outro caminho."""
        grid.hazard = VisualNavigator._cells_under(grid, boxes, frame_size)
        # Uma fileira logo depois da borda, já debaixo da HUD, ainda está no caminho de quem sai por ali. Sem
        # isto, a saída parece livre de longe e perigosa de perto, e o personagem vai e volta entre as duas.
        first, last = VisualNavigator._playable_rows(grid)
        reach = math.ceil(VisualNavigator.BEYOND_BORDER * grid.rows / VIEW_H)
        grid.hazard[first] |= grid.hazard[max(0, first - reach) : first].any(axis=0)
        grid.hazard[last] |= grid.hazard[last + 1 : last + 1 + reach].any(axis=0)

    @staticmethod
    def mark_danger(grid: NavGrid, boxes: Sequence[tuple[int, int, int, int]], frame_size: tuple[int, int]) -> None:
        """Marca as faixas de fogo: atravessáveis a qualquer momento, mas evitadas se houver outro caminho."""
        grid.danger = VisualNavigator._cells_under(grid, boxes, frame_size)

    @staticmethod
    def _cells_under(
        grid: NavGrid, boxes: Sequence[tuple[int, int, int, int]], frame_size: tuple[int, int]
    ) -> np.ndarray:
        cells = np.zeros(grid.blocked.shape, dtype=bool)
        scale_x, scale_y = grid.cols / frame_size[0], grid.rows / frame_size[1]
        for x1, y1, x2, y2 in boxes:
            rows = slice(int(y1 * scale_y), math.ceil(y2 * scale_y))
            cells[rows, int(x1 * scale_x) : math.ceil(x2 * scale_x)] = True
        return cells

    def mark_doubtful(
        self,
        grid: NavGrid,
        wall_memory: WallMemory,
        detections: Sequence[Detection],
        frame_size: tuple[int, int],
    ) -> None:
        """Marca onde a célula parece livre, mas pode esconder uma parede: atrás do corpo ou de uma detecção.

        A caixa de uma detecção é apagada da máscara. Um loot encostado no muro abre um buraco nele.
        """
        unseen = wall_memory.unseen().astype(np.float32)
        grid.unseen = cv2.resize(unseen, (grid.cols, grid.rows), interpolation=cv2.INTER_AREA) >= 0.5
        grid.unseen[self._window(*grid.start, 1)] = False

        covered = np.zeros(grid.blocked.shape, dtype=bool)
        scale_x, scale_y = grid.cols / frame_size[0], grid.rows / frame_size[1]
        for det in detections:
            rows = slice(max(0, int(det.y1 * scale_y)), math.ceil(det.y2 * scale_y))
            covered[rows, max(0, int(det.x1 * scale_x)) : math.ceil(det.x2 * scale_x)] = True
        near_wall = cv2.dilate(grid.walls.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
        grid.holes = covered & near_wall
        grid.holes[self._window(*grid.start, 1)] = False

    def mark_bumps(self, grid: NavGrid, points: Sequence[tuple[float, float]]) -> None:
        """Marca onde ele já bateu, em pontos relativos ao personagem. Fecha o caminho do plan_through."""
        grid.bumps = np.zeros(grid.blocked.shape, dtype=bool)
        if points:
            ys, xs = np.indices(grid.blocked.shape)
            x, y = self.cell_offset(grid, xs, ys)
            for bump_x, bump_y in points:
                grid.bumps |= np.hypot(x - bump_x, y - bump_y) <= self.BUMP_RADIUS

    @staticmethod
    def mark_route(grid: NavGrid, offsets: np.ndarray) -> None:
        """Marca o caminho em curso, em pontos (x, y) relativos ao personagem, para o A* preferi-lo."""
        cells = np.round(offsets / (VIEW_W / grid.cols, VIEW_H / grid.rows)).astype(int) + grid.start
        inside = ((cells >= 0) & (cells < (grid.cols, grid.rows))).all(axis=1)
        route = np.zeros(grid.blocked.shape, dtype=np.uint8)
        route[cells[inside, 1], cells[inside, 0]] = 1
        # A folga absorve o arredondamento e o erro da odometria entre um frame e outro
        grid.route = cv2.dilate(route, np.ones((5, 5), dtype=np.uint8)) > 0

    def _start_cell(self, fill: np.ndarray) -> Cell:
        """Célula do personagem, sem ficar em cima de uma parede encostada nele.

        O centro da tela é a quina entre quatro células. A padrão é a de baixo à direita, e uma parede
        logo abaixo ou à direita do personagem cai dentro dela. Partir dali abriria um buraco na
        parede, então o caminho começa em uma vizinha livre, que fica do lado certo.
        """
        x, y = self.grid_w // 2, self.grid_h // 2
        if fill[y, x] < self.wall_fill_ratio:
            return x, y
        best = min(((x, y - 1), (x - 1, y), (x - 1, y - 1)), key=lambda cell: fill[cell[1], cell[0]])
        return best if fill[best[1], best[0]] < self.wall_fill_ratio else (x, y)

    def plan_to(
        self,
        grid: NavGrid,
        target: tuple[float, float],
        clear_radius: int = 0,
    ) -> NavPath | None:
        """Caminho até um alvo em coordenadas normalizadas [0..1], ou None se estiver isolado.

        clear_radius libera as células ao redor do alvo quando o próprio alvo desenha contornos
        na máscara (caso do botão de chão, que não vem do YOLO).
        """
        found = self._layer_to(grid, target, clear_radius)
        return None if found is None else self._make_path(grid, *found)

    def _layer_to(
        self, grid: NavGrid, target: tuple[float, float], clear_radius: int = 0
    ) -> tuple[np.ndarray, Cell] | None:
        """As células bloqueadas da tentativa mais segura que alcança o alvo, e a célula dele."""
        first_row, last_row = self._playable_rows(grid)
        gx = min(max(int(target[0] * grid.cols), 0), grid.cols - 1)
        gy = min(max(int(target[1] * grid.rows), first_row), last_row)

        # Do caminho mais folgado ao mais apertado. Corredores e portas estreitas podem ser fechados pela
        # margem de inflação, e enfeites do chão podem parecer obstáculos: o custo no A* já os evita.
        near = self._window(gx, gy, 2)
        for blocked, walls in self._layers(grid):
            blocked = blocked.copy()
            # Perto do alvo vale a parede real, sem margem: loot encostado no muro é alcançável
            blocked[near] = walls[near]
            if clear_radius > 0:
                blocked[self._window(gx, gy, clear_radius)] = False
            # As janelas podem ter invadido as linhas da HUD
            blocked[:first_row] = True
            blocked[last_row + 1 :] = True
            blocked[grid.start[1], grid.start[0]] = False
            if self._reachable_from(blocked, grid.start)[gy, gx]:
                return blocked, (gx, gy)
        return None

    def plan_through(self, grid: NavGrid, target: tuple[float, float]) -> NavPath | None:
        """Caminho até um inimigo passando pelo ponto mais fraco dos contornos, quando não há caminho livre.

        Se há um inimigo ali, existe chão ali. O que parece fechar a passagem pode ser só um enfeite, e
        quem bate de fato em algo aprende com isso (ver mark_bumps). Só vale para inimigos e para a saída:
        para explorar, metade das rotas em prints reais atravessaria muros de verdade.
        """
        if grid.density is None:
            return None
        first_row, last_row = self._playable_rows(grid)
        goal = (
            min(max(int(target[0] * grid.cols), 0), grid.cols - 1),
            min(max(int(target[1] * grid.rows), first_row), last_row),
        )
        blocked = np.zeros(grid.blocked.shape, dtype=bool)
        if grid.bumps is not None:
            blocked |= grid.bumps
        blocked[:first_row] = True
        blocked[last_row + 1 :] = True
        blocked[grid.start[1], grid.start[0]] = blocked[goal[1], goal[0]] = False
        contour = np.where(grid.walls, grid.density, 0.0)
        penalty = np.minimum(contour * self.CONTOUR_COST, 200).astype(np.uint8)
        path = self._make_path(grid, blocked, goal, penalty)
        if path is None or sum(contour[y, x] for x, y in path.cells[1:-2]) > self.MAX_CONTOUR:
            return None
        return path

    def without(self, grid: NavGrid, boxes: Sequence[tuple[int, int, int, int]], feet: bool) -> NavGrid:
        """A mesma grade como se as peças quebráveis destas áreas (em pixels de 1280x720) não existissem.

        Passar por onde elas estão sai caro, para preferir o vão já aberto. feet indica a grade do modelo de chão.
        """
        pieces = self._piece_cells(grid, boxes, feet)
        pieces |= self._slivers(grid.walls, pieces)
        walls = grid.walls & ~pieces
        first_row, last_row = self._playable_rows(grid)
        hud = np.ones(walls.shape, dtype=bool)
        hud[first_row : last_row + 1] = False
        openness = cv2.distanceTransform((~walls | hud).astype(np.uint8), cv2.DIST_L2, 3)
        solid = self._solid_walls(grid) & ~pieces

        def inflated(layer: np.ndarray) -> np.ndarray:
            blocked = cv2.dilate((layer & ~hud).astype(np.uint8), self._inflate_kernel) > 0
            blocked |= hud
            blocked[grid.start[1], grid.start[0]] = False
            return blocked

        return replace(
            grid,
            walls=walls,
            blocked=inflated(walls),
            blocked_solid=inflated(solid),
            openness=openness,
            loose=pieces & grid.walls if grid.loose is None else (grid.loose | pieces) & grid.walls,
        )

    @staticmethod
    def _slivers(walls: np.ndarray, pieces: np.ndarray) -> np.ndarray:
        """Colunas de uma célula que sobram ao lado das peças, com chão logo depois, quando a borda delas cai no meio
        de uma célula. Fechariam o vão de uma barreira em pé. Um muro de verdade é mais grosso que isso."""
        found = np.zeros_like(pieces)
        rest = walls & ~pieces
        found[:, 1:-1] |= rest[:, 1:-1] & pieces[:, 2:] & ~walls[:, :-2]
        found[:, 1:-1] |= rest[:, 1:-1] & pieces[:, :-2] & ~walls[:, 2:]
        return found

    def closes_way_to(
        self,
        grid: NavGrid,
        boxes: Sequence[tuple[int, int, int, int]],
        feet: bool,
        target: tuple[float, float],
    ) -> bool:
        """Só se chega a este ponto, em coordenadas normalizadas, quebrando as peças?"""
        if not boxes or self._layer_to(self.without(grid, boxes, feet), target) is None:
            return False
        return not self.reaches_around(grid, boxes, feet, target)

    def reaches_around(
        self,
        grid: NavGrid,
        boxes: Sequence[tuple[int, int, int, int]],
        feet: bool,
        target: tuple[float, float],
    ) -> bool:
        """Há caminho até este ponto sem quebrar nada?

        As peças contam como parede inteira: quem está encostado nelas as encobre e faz a grade parecer aberta.
        """
        pieces = self._piece_cells(grid, boxes, feet, margin=0)
        pieces[grid.start[1], grid.start[0]] = False
        solid = self._solid_walls(grid) | pieces
        closed = replace(
            grid,
            walls=grid.walls | pieces,
            blocked=grid.blocked | pieces,
            blocked_solid=pieces | (grid.blocked if grid.blocked_solid is None else grid.blocked_solid),
            loose=grid.walls & ~solid,
            density=None if grid.density is None else np.where(pieces, 1.0, grid.density),
        )
        return self._layer_to(closed, target) is not None or self.plan_through(closed, target) is not None

    def looks_solid(self, grid: NavGrid, box: tuple[int, int, int, int], feet: bool) -> bool:
        """A maior parte da área desta peça ainda é parede na grade?"""
        cells = self._piece_cells(grid, [box], feet, margin=0)
        return not cells.any() or bool(grid.walls[cells].mean() >= 0.5)

    def _piece_cells(
        self, grid: NavGrid, boxes: Sequence[tuple[int, int, int, int]], feet: bool, margin: int = PIECE_MARGIN
    ) -> np.ndarray:
        """Células das peças. Na vertical sobra folga, para não restar uma linha de contorno; dos lados não, para
        não abrir a parede em que a última peça encosta."""
        cells = np.zeros(grid.blocked.shape, dtype=bool)
        for box in boxes:
            x1, y1, x2, y2 = self.piece_area(box, feet)
            top = max(0, int((y1 - margin) * grid.rows / VIEW_H))
            bottom = max(0, math.ceil((y2 + margin) * grid.rows / VIEW_H))
            left, right = (max(0, round(x * grid.cols / VIEW_W)) for x in (x1, x2))
            cells[top:bottom, left:right] = True
        return cells

    def piece_area(self, box: tuple[int, int, int, int], feet: bool) -> tuple[int, int, int, int]:
        """Área da peça na altura da grade, que é a do tronco do personagem quando vem do modelo de chão."""
        rise = self.FEET_BELOW if feet else 0
        return box[0], box[1] - rise, box[2], box[3] - rise

    def find_breach(
        self,
        grid: NavGrid,
        boxes: Sequence[tuple[int, int, int, int]],
        feet: bool,
        memory: ExplorationMemory,
        min_distance: float = 7.0,
    ) -> tuple[float, float] | None:
        """Área nunca vista que só se alcança quebrando estas peças, em posição relativa ao personagem.

        None se elas não fecham nada: a maioria é enfeite encostado em uma parede.
        """
        if not boxes:
            return None
        # A camada mais permissiva: se há uma passagem, mesmo estreita, não é preciso quebrar nada
        solid = self._solid_walls(grid).copy()
        solid[grid.start[1], grid.start[0]] = False
        reachable = self._reachable_from(solid, grid.start)
        opened = self.without(grid, boxes, feet)
        assert opened.blocked_solid is not None
        ys, xs, dist = self._far_cells(grid, opened.blocked_solid, min_distance)
        # O lugar da própria peça não conta: retirar um enfeite sempre libera o chão embaixo dele. Na borda da tela
        # conta, porque o que vem depois ainda não está à vista. Quem chama confere de novo ao chegar perto.
        pieces = cv2.dilate(self._piece_cells(grid, boxes, feet).astype(np.uint8), self._inflate_kernel) > 0
        outside = ~pieces[ys, xs] | self._on_border(grid, xs, ys)
        new = ~reachable[ys, xs] & outside & ~memory.was_seen(*self._beyond(grid, xs, ys))
        if not new.any():
            return None
        xs, ys, dist = xs[new], ys[new], dist[new]
        score = np.minimum(opened.openness[ys, xs], 3.0) + self._on_border(grid, xs, ys) - dist / grid.rows
        best = int(np.argmax(score))
        x, y = self.cell_offset(grid, int(xs[best]), int(ys[best]))
        return float(x), float(y)

    @staticmethod
    def _solid_walls(grid: NavGrid) -> np.ndarray:
        """Paredes sem contar os obstáculos soltos."""
        return grid.walls if grid.loose is None else grid.walls & ~grid.loose

    def _layers(self, grid: NavGrid) -> list[tuple[np.ndarray, np.ndarray]]:
        """Células bloqueadas e paredes de cada tentativa, da mais segura à mais permissiva."""
        solid = self._solid_walls(grid)
        blocked_solid = grid.blocked if grid.blocked_solid is None else grid.blocked_solid
        return [(grid.blocked, grid.walls), (blocked_solid, solid), (grid.walls, grid.walls), (solid, solid)]

    def plan_explore(
        self,
        grid: NavGrid,
        preferred: tuple[float, float] = (0.3, -0.95),
        current_heading: tuple[float, float] | None = None,
        min_distance: float = 7.0,
        memory: ExplorationMemory | None = None,
    ) -> NavPath | None:
        """Caminho até a borda ou área aberta alcançável que melhor segue a direção de exploração.

        min_distance descarta destinos na área em volta do personagem, que é apagada da máscara
        e por isso sempre parece livre. Com memory, a ordem de preferência é: área nova na tela,
        área nova por uma porta estreita, volta até onde ficou área nova, e só então o já visitado.
        """
        # Sem a margem de inflação, que fecha corredores e portas estreitas
        wide, wide_loose, _, narrow = (blocked.copy() for blocked, _ in self._layers(grid))
        if grid.unseen is not None:
            narrow |= grid.unseen
        if grid.holes is not None:
            for layer in (wide, wide_loose, narrow):
                layer |= grid.holes
        for layer in (wide, wide_loose, narrow):
            layer[grid.start[1], grid.start[0]] = False
        choose = partial(self._explore_in, grid, preferred, current_heading, min_distance)
        if memory is None:
            return choose(wide) or choose(wide_loose) or choose(narrow)

        hazard = np.zeros_like(grid.blocked) if grid.hazard is None else grid.hazard.copy()
        hazard[grid.start[1], grid.start[0]] = False
        # Sem margem, uma falha da máscara abre buracos nos muros: só vale o que persiste por alguns frames
        crossing = self._open_beyond_hazard(grid, hazard, grid.blocked)
        # A passagem até as placas também pode ser uma porta estreita, que a margem fecha
        narrow_crossing = self._open_beyond_hazard(grid, hazard, narrow)
        path = self._keep_crossing(grid, memory, partial(self._choose_beyond, grid, narrow_crossing, memory, choose))
        if path is not None:
            return path
        for blocked in (wide | hazard, wide_loose | hazard, narrow | hazard):
            self._note_new_cells(grid, blocked, min_distance, memory)
        if hazard.any():
            for blocked in (crossing, narrow_crossing):
                self._note_new_cells(grid, blocked, min_distance, memory, behind_hazard=True)
        memory.rule_out_closed()

        lead = memory.choose_lead()
        if lead is not None:
            layers = (wide | hazard, wide_loose | hazard, narrow | hazard)
            return self._follow_lead(grid, lead, layers, (crossing, narrow_crossing), memory, choose)

        returning = memory.trail.target is not None  # não muda de plano por algo visto em um só frame
        for blocked, confirmed in (
            (wide | hazard, returning),
            (wide_loose | hazard, True),
            (narrow | hazard, True),
        ):
            path = choose(blocked, memory, only_new=True, confirmed=confirmed, steady=returning)
            if path is not None:
                memory.trail.target = None
                memory.goal_lost_frames = 0
                return path
        return (
            self._hold_goal(grid, memory)
            or self._plan_back(grid, (crossing, narrow_crossing), memory, choose)
            or choose(wide | hazard, memory)
            or choose(wide_loose | hazard, memory)
            or choose(narrow | hazard, memory)
        )

    def _follow_lead(
        self,
        grid: NavGrid,
        lead: tuple[int, int],
        layers: Sequence[np.ndarray],
        crossings: tuple[np.ndarray, np.ndarray],
        memory: ExplorationMemory,
        choose: Callable[..., NavPath | None],
    ) -> NavPath | None:
        """Caminho até a área nova que mais aproxima do portão já visto: direto, se ela está na tela, ou pelo rastro."""
        trail = memory.trail
        if trail.is_reachable_now(lead):
            for blocked in layers:
                path = choose(blocked, memory, only_new=True, near=lead)
                if path is not None:
                    trail.target = None
                    offsets = (self.cell_offset(grid, *cell) for cell in path.cells)
                    memory.lead_route = [(memory.world_x + x, memory.world_y + y) for x, y in offsets]
                    memory.lead_lost_frames = memory.goal_lost_frames = 0
                    return path
        elif memory.lead_route:
            memory.lead_lost_frames += 1
            route = [(x - memory.world_x, y - memory.world_y) for x, y in memory.lead_route]
            path = self.follow_route(grid, route)
            if path is not None and memory.lead_lost_frames <= self.HOLD_LEAD_FRAMES:
                return path
            memory.lead_route = []
        frontier = trail.frontiers[lead]
        target = frontier.node, frontier.behind_hazard
        if trail.target != target:
            trail.target, trail.arrived_frames = target, 0
        path = self._plan_back(grid, crossings, memory, choose)
        for blocked in layers:
            path = path or choose(blocked, memory)
        return path

    def _explore_in(
        self,
        grid: NavGrid,
        preferred: tuple[float, float],
        current_heading: tuple[float, float] | None,
        min_distance: float,
        blocked: np.ndarray,
        memory: ExplorationMemory | None = None,
        only_new: bool = False,
        confirmed: bool = False,
        steady: bool = False,
        avoid: np.ndarray | None = None,
        near: tuple[int, int] | None = None,
    ) -> NavPath | None:
        """Melhor destino entre as células alcançáveis, ou None. O inexplorado fica guardado em memory.

        Com near, considera só as que levam a este bloco do mapa.
        """
        ys, xs, dist = self._far_cells(grid, blocked, min_distance)
        if avoid is not None:
            allowed = ~avoid[ys, xs]
            ys, xs, dist = ys[allowed], xs[allowed], dist[allowed]
        visits = np.zeros(xs.shape, dtype=np.int32)
        if memory is not None:
            visits = memory.visits_at(*self._points_of_interest(grid, xs, ys, memory))
            if only_new:
                new = visits == 0
                if confirmed:
                    new &= memory.confirmed_at(*self._points_of_interest(grid, xs, ys, memory), steady)
                if near is not None:
                    x, y = self._points_of_interest(grid, xs, ys, memory)
                    new &= np.floor((memory.world_x + x) / memory.TILE) == near[0]
                    new &= np.floor((memory.world_y + y) / memory.TILE) == near[1]
                xs, ys, dist, visits = xs[new], ys[new], dist[new], visits[new]
        if xs.size == 0:
            return None
        ux, uy = (xs - grid.start[0]) / dist, (ys - grid.start[1]) / dist

        pn = math.hypot(*preferred) or 1.0
        pref_dot = (ux * preferred[0] + uy * preferred[1]) / pn
        heading = current_heading if current_heading is not None else preferred
        hn = math.hypot(*heading) or 1.0
        head_dot = (ux * heading[0] + uy * heading[1]) / hn

        # Sair pela borda da tela revela mapa novo; dentro da sala, prefere o ponto mais aberto
        border = self._on_border(grid, xs, ys)
        # Satura na meia altura visível para não favorecer diagonais e laterais, que são mais longas
        first_row, last_row = self._playable_rows(grid)
        half_height = (last_row - first_row + 1) / 2
        score = (
            1.2 * np.minimum(dist / half_height, 1.0)
            + 0.30 * pref_dot
            + 0.65 * head_dot
            - 0.85 * (head_dot < -0.5)
            + 0.40 * border
            + 0.25 * np.minimum(grid.openness[ys, xs] / 5.0, 1.0)
        )
        if memory is not None:
            revisits = np.clip(visits - 1, 0, self.MAX_REVISITS)
            score -= (visits > 0) * (self.VISITED_PENALTY + self.REVISIT_PENALTY * revisits)
            score += self.ATTRACTOR_WEIGHT * memory.approach(*self.cell_offset(grid, xs, ys))
            if memory.goal is not None:
                interest_x, interest_y = self._points_of_interest(grid, xs, ys, memory)
                to_goal_x = memory.world_x + interest_x - memory.goal[0]
                to_goal_y = memory.world_y + interest_y - memory.goal[1]
                score += self.GOAL_BONUS * ((visits == 0) & (np.hypot(to_goal_x, to_goal_y) <= memory.TILE))
        best = int(np.argmax(score))
        if memory is not None:
            interest_x, interest_y = self._points_of_interest(grid, xs[best : best + 1], ys[best : best + 1], memory)
            goal = (memory.world_x + float(interest_x[0]), memory.world_y + float(interest_y[0]))
            memory.goal = goal if visits[best] == 0 else None
        return self._make_path(grid, blocked, (int(xs[best]), int(ys[best])))

    def _plan_back(
        self,
        grid: NavGrid,
        crossings: tuple[np.ndarray, np.ndarray],
        memory: ExplorationMemory,
        choose: Callable[..., NavPath | None],
    ) -> NavPath | None:
        """Volta pelo rastro até onde ainda há área nova, ou cruza os espinhos se ela está atrás deles."""
        found = memory.route_back()
        if found is None:
            return None
        route, behind_hazard = found
        trail = memory.trail
        if math.hypot(*route[-1]) <= trail.ARRIVAL_RADIUS:
            path = None
            if behind_hazard:
                wide, narrow = crossings
                path = self._choose_beyond(grid, wide, memory, choose) or self._choose_beyond(
                    grid, narrow, memory, choose, confirmed=True
                )
                x, y = route[-1]
                if path is None and math.hypot(x, y) > self.NODE_REACHED:
                    # Vistos da borda da tela, os espinhos só aparecem de novo no mesmo ponto
                    path = self.plan_to(grid, (0.5 + x / VIEW_W, 0.5 + y / VIEW_H))
                    if path is not None and len(path.cells) > 1:
                        return path
                    path = None
            if path is not None:
                trail.crossing = memory.goal
                trail.crossing_from = memory.world_x, memory.world_y
                trail.crossing_lost, trail.crossing_stepped = 0, False
                return path
            trail.arrived_frames += 1
            if trail.arrived_frames > trail.MAX_ARRIVED_FRAMES:
                memory.give_up_route()
            return None

        memory.goal = None
        return self.follow_route(grid, route)

    def follow_route(self, grid: NavGrid, route: Sequence[tuple[float, float]]) -> NavPath | None:
        """Caminho até um ponto adiante desta rota do rastro, relativa ao personagem."""
        # O rastro pode dar uma volta e passar de novo por onde ele está. Sem cortá-la, ele iria e voltaria no lugar.
        here = [i for i, point in enumerate(route) if math.hypot(*point) <= Trail.MERGE_RADIUS]
        route = route[here[-1] :] if here else route
        # Mira longe no rastro para não seguir cada curva dele, e perto se o ponto não tem caminho
        for ahead in (6, 3, 1):
            x, y = route[min(ahead, len(route) - 1)]
            target = (0.5 + x / VIEW_W, 0.5 + y / VIEW_H)
            if 0.0 < target[0] < 1.0 and self.HUD_TOP < target[1] < self.HUD_BOTTOM:
                path = self.plan_to(grid, target)
                if path is not None and len(path.cells) > 1:
                    return path
        return None

    @staticmethod
    def _choose_beyond(
        grid: NavGrid,
        blocked: np.ndarray,
        memory: ExplorationMemory,
        choose: Callable[..., NavPath | None],
        confirmed: bool = False,
    ) -> NavPath | None:
        """Área nova depois dos espinhos. Em cima deles só serve se a faixa de placas continua além da tela."""
        path = choose(blocked, memory, only_new=True, confirmed=confirmed, avoid=grid.hazard)
        return path or choose(blocked, memory, only_new=True, confirmed=confirmed)

    def _hold_goal(self, grid: NavGrid, memory: ExplorationMemory) -> NavPath | None:
        """Segue por alguns frames para a área nova que acabou de sumir, para não hesitar por uma falha."""
        if memory.goal is None or memory.trail.target is not None:
            return None
        memory.goal_lost_frames += 1
        if memory.goal_lost_frames > self.HOLD_GOAL_FRAMES:
            return None
        x, y = memory.goal[0] - memory.world_x, memory.goal[1] - memory.world_y
        path = self.plan_to(grid, (0.5 + x / VIEW_W, 0.5 + y / VIEW_H))
        return path if path is not None and len(path.cells) > 1 else None

    def _keep_crossing(
        self,
        grid: NavGrid,
        memory: ExplorationMemory,
        extend: Callable[[], NavPath | None] = lambda: None,
    ) -> NavPath | None:
        """Mantém a travessia já iniciada até não haver mais espinhos no caminho.

        Ao avançar, a área do outro lado passa a contar como visitada, e sem isto ele daria meia-volta
        em cima das placas.
        """
        crossing = memory.trail.crossing
        if crossing is None:
            return None
        if grid.hazard is not None and math.dist(crossing, (memory.world_x, memory.world_y)) < self.CROSSING_STEP:
            # Escolhido de longe, o destino pode cair na própria fileira. Parar ali é o pior lugar: segue adiante.
            if grid.hazard[self._window(*grid.start, 2)].any():
                path = extend()
                if path is not None and not grid.hazard[path.goal[1], path.goal[0]]:
                    assert memory.goal is not None
                    memory.trail.crossing = memory.goal
                    return path
                start = memory.trail.crossing_from
                length = math.dist(crossing, start) or 1.0
                crossing = memory.trail.crossing = (
                    crossing[0] + (crossing[0] - start[0]) / length * self.CROSSING_STEP,
                    crossing[1] + (crossing[1] - start[1]) / length * self.CROSSING_STEP,
                )
        around = None if grid.hazard is None else grid.hazard[self._window(*grid.start, 1)]
        if around is not None and around.sum() > around.size / 2:
            memory.trail.crossing_stepped = True
        target = 0.5 + (crossing[0] - memory.world_x) / VIEW_W, 0.5 + (crossing[1] - memory.world_y) / VIEW_H
        path = self.plan_to(grid, target)
        if path is None:
            # Os espinhos subindo ou um efeito na tela fecham o caminho por alguns frames
            memory.trail.crossing_lost += 1
            if memory.trail.crossing_lost > self.MAX_CROSSING_LOST:
                memory.trail.crossing = None
            return None
        memory.trail.crossing_lost = 0
        if grid.hazard is None or not any(grid.hazard[y, x] for x, y in path.cells):
            memory.trail.crossing = None
            if memory.trail.crossing_stepped:
                # Chegou ao outro lado: o que está livre a partir daqui já não fica atrás de espinhos, e o ponto de
                # retorno, que ficou para trás, o faria cruzar de volta
                self.note_access(grid, memory, landed=True)
                memory.trail.target = None
            return None
        memory.goal = crossing
        return path

    def _open_beyond_hazard(self, grid: NavGrid, hazard: np.ndarray, blocked: np.ndarray) -> np.ndarray:
        """Células bloqueadas ao cruzar os espinhos. Inclui os cantos fechados, que só guardam loot."""
        _, labels = cv2.connectedComponents((~(blocked | hazard)).astype(np.uint8), connectivity=4)
        rows, cols = np.indices(labels.shape)
        useful = np.append(labels[self._on_border(grid, cols, rows)], labels[grid.start[1], grid.start[0]])
        return (blocked & ~hazard) | ((labels > 0) & ~np.isin(labels, useful))

    def note_access(self, grid: NavGrid, memory: ExplorationMemory, landed: bool = False) -> None:
        """Diz à memória o que está à vista mas só se alcança cruzando espinhos, para não contar como visitado.

        landed indica que ele acabou de cruzá-los.
        """
        if grid.hazard is None or not (grid.hazard.any() or memory.has_spikes_ahead):
            return
        solid = self._solid_walls(grid).copy()
        solid[grid.start[1], grid.start[0]] = False
        # Com folga, para uma fresta entre a última placa e a parede não parecer uma passagem
        spikes = cv2.dilate(grid.hazard.astype(np.uint8), self._inflate_kernel) > 0
        spikes[grid.start[1], grid.start[0]] = False
        free = self._reachable_from(solid | spikes, grid.start)
        behind = self._reachable_from(solid & ~grid.hazard, grid.start) & ~free & ~spikes
        rows, cols = np.indices(free.shape)
        memory.note_access(
            self.cell_offset(grid, cols[free], rows[free]), self.cell_offset(grid, cols[behind], rows[behind]), landed
        )

    def _note_new_cells(
        self,
        grid: NavGrid,
        blocked: np.ndarray,
        min_distance: float,
        memory: ExplorationMemory,
        behind_hazard: bool = False,
    ) -> None:
        """Anota no rastro a área nova alcançável, para voltar a ela se a tela atual se esgotar."""
        ys, xs, _ = self._far_cells(grid, blocked, min_distance)
        offset_x, offset_y = self._points_of_interest(grid, xs, ys, memory)
        new = memory.visits_at(offset_x, offset_y) == 0
        memory.note_frontiers(offset_x[new], offset_y[new], behind_hazard)

    def _points_of_interest(
        self, grid: NavGrid, xs: np.ndarray, ys: np.ndarray, memory: ExplorationMemory
    ) -> tuple[np.ndarray, np.ndarray]:
        """O que cada célula leva a ver, relativo ao personagem: ela mesma ou, na borda da tela, o que vem
        depois dela, se ainda for inexplorado.

        O raio que conta como visitado cobre quase toda a altura visível. Sem isto, um corredor que
        continua para baixo seria dado por explorado antes de alguém ver aonde ele leva.
        """
        x, y = self.cell_offset(grid, xs, ys)
        beyond_x, beyond_y = self._beyond(grid, xs, ys)
        new = memory.visits_at(beyond_x, beyond_y) == 0
        return np.where(new, beyond_x, x), np.where(new, beyond_y, y)

    def _beyond(self, grid: NavGrid, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Posição de cada célula relativa ao personagem. Na borda da tela, a do que vem depois dela."""
        x, y = (np.asarray(v, dtype=np.float64) for v in self.cell_offset(grid, xs, ys))
        first_row, last_row = self._playable_rows(grid)
        step = self.BEYOND_BORDER
        beyond_x = x + step * ((xs == grid.cols - 1).astype(int) - (xs == 0))
        beyond_y = y + step * ((ys == last_row).astype(int) - (ys == first_row))
        return beyond_x, beyond_y

    def _far_cells(
        self, grid: NavGrid, blocked: np.ndarray, min_distance: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Linhas, colunas e distâncias das células alcançáveis a pelo menos min_distance."""
        ys, xs = np.nonzero(self._reachable_from(blocked, grid.start))
        dist = np.hypot((xs - grid.start[0]).astype(np.float32), (ys - grid.start[1]).astype(np.float32))
        far = dist >= min_distance
        return ys[far], xs[far], dist[far]

    @classmethod
    def _playable_rows(cls, grid: NavGrid) -> tuple[int, int]:
        """Primeira e última linha entre a HUD superior e a barra de chat."""
        return math.ceil(cls.HUD_TOP * grid.rows), int(cls.HUD_BOTTOM * grid.rows) - 1

    @classmethod
    def _on_border(cls, grid: NavGrid, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Células na borda visível da tela, por onde se sai para mapa novo."""
        first_row, last_row = cls._playable_rows(grid)
        return (xs == 0) | (xs == grid.cols - 1) | (ys == first_row) | (ys == last_row)

    @staticmethod
    def cell_offset(grid: NavGrid, x: np.ndarray | int, y: np.ndarray | int) -> tuple:
        """Posição de uma ou mais células relativa ao personagem, na unidade do espaço global."""
        return (x - grid.start[0]) * (VIEW_W / grid.cols), (y - grid.start[1]) * (VIEW_H / grid.rows)

    @classmethod
    def exploration_layers(cls, grid: NavGrid, memory: ExplorationMemory) -> tuple[np.ndarray, np.ndarray]:
        """Células livres já visitadas e fronteira: as inexploradas alcançáveis que encostam nelas."""
        ys, xs = np.indices(grid.blocked.shape)
        visited = memory.visits_at(*cls.cell_offset(grid, xs, ys)) > 0
        near_visited = cv2.dilate(visited.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
        frontier = near_visited & ~visited & cls._reachable_from(grid.blocked, grid.start)
        return visited & ~grid.blocked, frontier

    @staticmethod
    def _window(cx: int, cy: int, radius: int) -> tuple[slice, slice]:
        return (
            slice(max(0, cy - radius), cy + radius + 1),
            slice(max(0, cx - radius), cx + radius + 1),
        )

    @staticmethod
    def _reachable_from(blocked: np.ndarray, start: Cell) -> np.ndarray:
        """Células ligadas ao personagem. Evita rodar o A* inteiro para um alvo isolado.

        Conectividade 4 equivale ao A* em 8 direções porque ele não corta quinas.
        """
        if blocked[start[1], start[0]]:
            return np.zeros_like(blocked)
        _, labels = cv2.connectedComponents((~blocked).astype(np.uint8), connectivity=4)
        return labels == labels[start[1], start[0]]

    def _make_path(
        self, grid: NavGrid, blocked: np.ndarray, goal: Cell, penalty: np.ndarray | None = None
    ) -> NavPath | None:
        cost = self._extra_cost(grid) if penalty is None else penalty
        cells = self._astar(blocked, grid.openness, grid.start, goal, cost)
        if cells is None:
            return None
        if len(cells) == 1:
            return NavPath(cells=cells, waypoint=goal, direction=(0.0, 0.0))

        # O atalho em linha reta não pode passar por uma armadilha que o caminho contornou
        blocked = blocked if grid.hazard is None else blocked | grid.hazard
        waypoint = cells[1]
        for cell in cells[2 : self.lookahead_cells + 1]:
            if not self._line_is_free(blocked, grid.start, cell):
                break
            waypoint = cell

        # O WASD só anda em 8 direções. Se a direção arredondada bater numa quina, usa o primeiro
        # passo do caminho, que é sempre livre.
        sx, sy = grid.start
        angle = math.atan2(waypoint[1] - sy, waypoint[0] - sx)
        octant = round(angle / (math.pi / 4)) * (math.pi / 4)
        step = (round(math.cos(octant)), round(math.sin(octant)))
        if not self._line_is_free(blocked, grid.start, (sx + 2 * step[0], sy + 2 * step[1])):
            step = (cells[1][0] - sx, cells[1][1] - sy)
        norm = math.hypot(*step)
        return NavPath(cells=cells, waypoint=waypoint, direction=(step[0] / norm, step[1] / norm))

    def _extra_cost(self, grid: NavGrid) -> np.ndarray:
        """Custo adicional por célula: armadilhas e abandono do caminho em curso."""
        cost = np.zeros(grid.blocked.shape, dtype=np.uint8)
        if grid.loose is not None:
            cost[grid.loose] = self.LOOSE_COST
        if grid.danger is not None:
            cost[grid.danger] = np.maximum(cost[grid.danger], self.DANGER_COST)
        if grid.hazard is not None:
            cost[grid.hazard] = self.HAZARD_COST
        if grid.route is not None:
            cost[~grid.route] += self.OFF_ROUTE_COST
        return cost

    @staticmethod
    def _line_is_free(blocked: np.ndarray, a: Cell, b: Cell) -> bool:
        """Testa a linha reta entre duas células, sem passar entre quinas na diagonal."""
        rows, cols = blocked.shape
        if not (0 <= b[0] < cols and 0 <= b[1] < rows):
            return False
        steps = max(abs(b[0] - a[0]), abs(b[1] - a[1]))
        px, py = a
        for i in range(1, steps + 1):
            x = round(a[0] + (b[0] - a[0]) * i / steps)
            y = round(a[1] + (b[1] - a[1]) * i / steps)
            if blocked[y, x] or blocked[py, x] or blocked[y, px]:
                return False
            px, py = x, y
        return True

    @classmethod
    def _astar(
        cls,
        blocked: np.ndarray,
        openness: np.ndarray,
        start: Cell,
        goal: Cell,
        penalty: np.ndarray | None = None,
    ) -> list[Cell] | None:
        """A* em 8 direções sem cortar quinas, com preferência por passar longe das paredes."""
        # Borda bloqueada de 1 célula dispensa checar limites; bytes são rápidos de indexar
        wall = np.pad(blocked, 1, constant_values=True).astype(np.uint8).tobytes()
        near_wall = np.pad(openness < 3.0, 1).astype(np.uint8) * cls.NEAR_WALL_COST
        if penalty is not None:
            near_wall = near_wall + np.pad(penalty, 1)
        extra = near_wall.astype(np.uint8).tobytes()
        stride = blocked.shape[1] + 2
        src = (start[1] + 1) * stride + start[0] + 1
        dst = (goal[1] + 1) * stride + goal[0] + 1
        gx, gy = goal[0] + 1, goal[1] + 1
        straight, diag_extra = cls.STRAIGHT_COST, cls.DIAGONAL_EXTRA
        diagonal = straight + diag_extra
        moves = (
            (1, 0, 0, straight), (-1, 0, 0, straight), (stride, 0, 0, straight), (-stride, 0, 0, straight),
            (stride + 1, stride, 1, diagonal), (stride - 1, stride, -1, diagonal),
            (-stride + 1, -stride, 1, diagonal), (-stride - 1, -stride, -1, diagonal),
        )

        cost = {src: 0}
        parent = {src: src}
        closed = bytearray(len(wall))
        heap = [(0, src)]
        while heap:
            _, node = heapq.heappop(heap)
            if closed[node]:
                continue
            if node == dst:
                path = [node]
                while node != src:
                    node = parent[node]
                    path.append(node)
                return [(n % stride - 1, n // stride - 1) for n in reversed(path)]
            closed[node] = 1
            base = cost[node]
            for offset, side_a, side_b, move_cost in moves:
                nxt = node + offset
                if wall[nxt] or closed[nxt] or (side_a and (wall[node + side_a] or wall[node + side_b])):
                    continue
                new_cost = base + move_cost + extra[nxt]
                if new_cost < cost.get(nxt, 1 << 30):
                    cost[nxt] = new_cost
                    parent[nxt] = node
                    dx = abs(nxt % stride - gx)
                    dy = abs(nxt // stride - gy)
                    far, short = (dx, dy) if dx > dy else (dy, dx)
                    heapq.heappush(heap, (new_cost + straight * far + diag_extra * short, nxt))
        return None

    def scan(self, mask: np.ndarray) -> list[RayResult]:
        """Dispara 8 raios a partir do centro (pés do personagem) e retorna o espaço livre [0..1]."""
        cx = self.work_w // 2
        cy = self.work_h // 2
        span = max(1, self.max_radius - self.start_radius)

        results: list[RayResult] = []
        for dx, dy in RAY_DIRECTIONS:
            consecutive_hits = 0
            free_steps = span

            for step in range(span):
                r = self.start_radius + step
                px = int(round(cx + dx * r))
                py = int(round(cy + dy * r))
                if px < 0 or px >= self.work_w or py < 0 or py >= self.work_h:
                    free_steps = step
                    break

                if mask[py, px] == self.WALL:
                    consecutive_hits += 1
                    # Exige 2 pixels seguidos de contorno para ignorar rachaduras finas no chão
                    if consecutive_hits >= 2:
                        free_steps = max(0, step - 1)
                        break
                else:
                    consecutive_hits = 0

            results.append(RayResult(dx=dx, dy=dy, clearance=free_steps / span))
        return results

    @staticmethod
    def steer(
        desired: tuple[float, float],
        rays: Sequence[RayResult],
        min_clear: float = 0.28,
    ) -> tuple[float, float]:
        """Escolhe a direção livre mais alinhada com o objetivo desejado."""
        norm = math.hypot(desired[0], desired[1]) or 1.0
        tx, ty = desired[0] / norm, desired[1] / norm

        best_ray: RayResult | None = None
        best_score = -1e9
        for ray in rays:
            # Alinhamento [-1, 1] -> mapeado para [0.1, 2.1] para priorizar direções próximas do alvo
            dot = ray.dx * tx + ray.dy * ty
            if ray.clearance < min_clear:
                score = ray.clearance * 0.2 + dot * 0.1
            else:
                score = (dot + 1.1) * (0.4 + ray.clearance)
            if score > best_score:
                best_score = score
                best_ray = ray

        if best_ray is None:
            return tx, ty
        return best_ray.dx, best_ray.dy

    @staticmethod
    def best_open_direction(
        rays: Sequence[RayResult],
        preferred: tuple[float, float] = (0.3, -0.95),
        current_heading: tuple[float, float] | None = None,
    ) -> tuple[float, float]:
        """Retorna a direção mais aberta para exploração, com inércia para evitar oscilações."""
        norm = math.hypot(preferred[0], preferred[1]) or 1.0
        px, py = preferred[0] / norm, preferred[1] / norm

        if current_heading is not None:
            cn = math.hypot(current_heading[0], current_heading[1]) or 1.0
            cx, cy = current_heading[0] / cn, current_heading[1] / cn
        else:
            cx, cy = px, py

        def _score(r: RayResult) -> float:
            pref_dot = r.dx * px + r.dy * py
            curr_dot = r.dx * cx + r.dy * cy
            # Bônus forte para manter a direção atual se ainda estiver livre; penaliza reversão 180°
            inertia = (curr_dot * 0.65) if r.clearance >= 0.35 else (curr_dot * 0.10)
            reverse_penalty = -0.85 if curr_dot < -0.5 else 0.0
            return r.clearance * 1.2 + pref_dot * 0.30 + inertia + reverse_penalty

        best = max(rays, key=_score)
        return best.dx, best.dy
