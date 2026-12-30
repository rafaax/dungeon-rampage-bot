from dataclasses import dataclass
import heapq
import math
from typing import Sequence
import cv2
import numpy as np

from src.vision.detector import Detection
from src.vision.odometry import VIEW_H, VIEW_W, ExplorationMemory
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
    hazard: np.ndarray | None = None  # True onde pisar é possível, mas arriscado (placas de espinhos)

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
    # Ponto onde o personagem está pisando, livre por definição. Maior que isto, apagaria a parede encostada
    FOOTING = 1
    # Custos inteiros do A*: passo reto, extra da diagonal e penalidade por raspar na parede
    STRAIGHT_COST = 10
    DIAGONAL_EXTRA = 4
    NEAR_WALL_COST = 8
    # Por célula de armadilha: vale um desvio longo, mas não impede a travessia quando é o único caminho
    HAZARD_COST = 100
    # Penalidade de destino já visitado na exploração. Supera a soma dos outros critérios, então uma
    # área nova ganha mesmo no sentido oposto; entre visitadas, ganha a de menos passagens.
    VISITED_PENALTY = 5.0
    REVISIT_PENALTY = 1.0
    MAX_REVISITS = 5
    # Mantém o destino inexplorado em curso. Sem isso, dois cantos novos em lados opostos de uma porta
    # se alternam como melhor opção a cada frame e o personagem fica indo e voltando.
    GOAL_BONUS = 5.0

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
        """Máscara com 255 onde há obstáculo.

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
        mask[pet_green > 0] = 0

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
        else:
            body = self._around_player(self.BODY_SIDE, self.BODY_ABOVE, self.BODY_BELOW)
            hidden = targets | (pet_green > 0)
            # Só está escondido o que fica perto de um contorno do corpo ou na coluna dele. Chão à vista
            # desmente a memória, que pode ter guardado o dragão ou um inimigo que passou por ali.
            hidden[body] |= cv2.dilate(mask, np.ones((5, 5), dtype=np.uint8))[body] > 0
            hidden[self._around_player(self.PLAYER_GAP, self.BODY_ABOVE, self.PLAYER_GAP)] = True
            wall_memory.observe(mask, hidden)
            wall_memory.clear(self._around_player(self.FOOTING, self.FOOTING, self.FOOTING))
            mask[body] = np.where(wall_memory.walls()[body], 255, 0)
        mask[targets] = 0

        # Marca a HUD superior e a barra de chat inferior como bloqueadas
        mask[: int(self.HUD_TOP * self.work_h), :] = 255
        mask[int(self.HUD_BOTTOM * self.work_h) :, :] = 255

        return mask

    def _around_player(self, side: int, above: int, below: int) -> tuple[slice, slice]:
        cx, cy = self.work_w // 2, self.work_h // 2
        return (
            slice(max(0, cy - above), min(self.work_h, cy + below)),
            slice(max(0, cx - side), min(self.work_w, cx + side)),
        )

    def build_grid(self, mask: np.ndarray) -> NavGrid:
        """Reduz a máscara de obstáculos a uma grade compacta com margem ao redor das paredes."""
        fill = cv2.resize(
            (mask > 0).astype(np.float32), (self.grid_w, self.grid_h), interpolation=cv2.INTER_AREA
        )
        walls = (fill >= self.wall_fill_ratio).astype(np.uint8)

        # A HUD não é parede: bloqueia as próprias linhas, mas não recebe margem. Assim uma saída
        # colada na borda visível da tela continua alcançável.
        top = math.ceil(self.HUD_TOP * self.grid_h)
        bottom = int(self.HUD_BOTTOM * self.grid_h)
        walls[:top] = 0
        walls[bottom:] = 0
        blocked = cv2.dilate(walls, self._inflate_kernel)
        openness = cv2.distanceTransform(1 - walls, cv2.DIST_L2, 3)
        for layer in (walls, blocked):
            layer[:top] = 1
            layer[bottom:] = 1

        # A célula onde o personagem está em pé nunca é parede; vizinhos que não são parede
        # real também ficam livres para evitar que a margem de inflação/partículas prenda o start.
        sx, sy = self._start_cell(fill)
        blocked[sy, sx] = 0
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = sx + dx, sy + dy
            if 0 <= nx < self.grid_w and top <= ny < bottom and not walls[ny, nx]:
                blocked[ny, nx] = 0

        return NavGrid(
            walls=walls.astype(bool),
            blocked=blocked.astype(bool),
            openness=openness,
            start=(sx, sy),
        )

    @staticmethod
    def mark_hazards(grid: NavGrid, boxes: Sequence[tuple[int, int, int, int]], frame_size: tuple[int, int]) -> None:
        """Marca áreas (x1, y1, x2, y2) do frame que o A* só deve cruzar se não houver outro caminho."""
        grid.hazard = np.zeros(grid.blocked.shape, dtype=bool)
        scale_x, scale_y = grid.cols / frame_size[0], grid.rows / frame_size[1]
        for x1, y1, x2, y2 in boxes:
            rows = slice(int(y1 * scale_y), math.ceil(y2 * scale_y))
            grid.hazard[rows, int(x1 * scale_x) : math.ceil(x2 * scale_x)] = True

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
        playable = np.flatnonzero(~grid.walls.all(axis=1))
        if playable.size == 0:
            return None
        gx = min(max(int(target[0] * grid.cols), 0), grid.cols - 1)
        gy = min(max(int(target[1] * grid.rows), int(playable[0])), int(playable[-1]))

        blocked = grid.blocked.copy()
        # Perto do alvo vale a parede real, sem margem: loot encostado no muro é alcançável
        near = self._window(gx, gy, 2)
        blocked[near] = grid.walls[near]
        if clear_radius > 0:
            blocked[self._window(gx, gy, clear_radius)] = False
            # A janela pode ter invadido as linhas da HUD
            blocked[: playable[0]] = True
            blocked[playable[-1] + 1 :] = True

        reachable = self._reachable_from(blocked, grid.start)
        if reachable[gy, gx]:
            return self._make_path(grid, blocked, (gx, gy))

        # Corredores/portas estreitas podem ser estrangulados pela margem de inflação;
        # tenta passar pelas paredes reais mantendo a penalidade NEAR_WALL_COST no A*.
        raw_blocked = grid.walls.copy()
        if clear_radius > 0:
            raw_blocked[self._window(gx, gy, clear_radius)] = False
            raw_blocked[: playable[0]] = True
            raw_blocked[playable[-1] + 1 :] = True
        raw_blocked[grid.start[1], grid.start[0]] = False
        if not self._reachable_from(raw_blocked, grid.start)[gy, gx]:
            return None
        return self._make_path(grid, raw_blocked, (gx, gy))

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
        e por isso sempre parece livre. Com memory, áreas ainda não visitadas têm prioridade, e o
        destino inexplorado escolhido fica guardado nela até ser visitado.
        """
        active_blocked = grid.blocked
        reachable = self._reachable_from(active_blocked, grid.start)
        ys, xs = np.nonzero(reachable)
        vx = (xs - grid.start[0]).astype(np.float32)
        vy = (ys - grid.start[1]).astype(np.float32)
        dist = np.hypot(vx, vy)
        far = dist >= min_distance
        if not far.any():
            # Se a margem de inflação prendeu o personagem num corredor estreito, tenta paredes reais
            active_blocked = grid.walls.copy()
            active_blocked[grid.start[1], grid.start[0]] = False
            reachable = self._reachable_from(active_blocked, grid.start)
            ys, xs = np.nonzero(reachable)
            vx = (xs - grid.start[0]).astype(np.float32)
            vy = (ys - grid.start[1]).astype(np.float32)
            dist = np.hypot(vx, vy)
            far = dist >= min_distance
            if not far.any():
                return None
        xs, ys, vx, vy, dist = xs[far], ys[far], vx[far], vy[far], dist[far]
        ux, uy = vx / dist, vy / dist

        pn = math.hypot(*preferred) or 1.0
        pref_dot = (ux * preferred[0] + uy * preferred[1]) / pn
        heading = current_heading if current_heading is not None else preferred
        hn = math.hypot(*heading) or 1.0
        head_dot = (ux * heading[0] + uy * heading[1]) / hn

        # Sair pela borda da tela revela mapa novo; dentro da sala, prefere o ponto mais aberto
        playable = np.flatnonzero(~grid.walls.all(axis=1))
        border = (xs == 0) | (xs == grid.cols - 1) | (ys == playable[0]) | (ys == playable[-1])
        # Satura na meia altura visível para não favorecer diagonais e laterais, que são mais longas
        half_height = max(1.0, playable.size / 2)
        score = (
            1.2 * np.minimum(dist / half_height, 1.0)
            + 0.30 * pref_dot
            + 0.65 * head_dot
            - 0.85 * (head_dot < -0.5)
            + 0.40 * border
            + 0.25 * np.minimum(grid.openness[ys, xs] / 5.0, 1.0)
        )
        if memory is not None:
            offset_x, offset_y = self.cell_offset(grid, xs, ys)
            visits = memory.visits_at(offset_x, offset_y)
            revisits = np.clip(visits - 1, 0, self.MAX_REVISITS)
            score -= (visits > 0) * (self.VISITED_PENALTY + self.REVISIT_PENALTY * revisits)
            if memory.goal is not None:
                to_goal_x = memory.world_x + offset_x - memory.goal[0]
                to_goal_y = memory.world_y + offset_y - memory.goal[1]
                score += self.GOAL_BONUS * ((visits == 0) & (np.hypot(to_goal_x, to_goal_y) <= memory.TILE))
        best = int(np.argmax(score))
        if memory is not None:
            goal = (memory.world_x + float(offset_x[best]), memory.world_y + float(offset_y[best]))
            memory.goal = goal if visits[best] == 0 else None
        return self._make_path(grid, active_blocked, (int(xs[best]), int(ys[best])))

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

    def _make_path(self, grid: NavGrid, blocked: np.ndarray, goal: Cell) -> NavPath | None:
        cells = self._astar(blocked, grid.openness, grid.start, goal, grid.hazard)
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
        hazard: np.ndarray | None = None,
    ) -> list[Cell] | None:
        """A* em 8 direções sem cortar quinas, com preferência por passar longe das paredes."""
        # Borda bloqueada de 1 célula dispensa checar limites; bytes são rápidos de indexar
        wall = np.pad(blocked, 1, constant_values=True).astype(np.uint8).tobytes()
        near_wall = np.pad(openness < 3.0, 1).astype(np.uint8) * cls.NEAR_WALL_COST
        if hazard is not None:
            near_wall = near_wall + np.pad(hazard, 1).astype(np.uint8) * np.uint8(cls.HAZARD_COST)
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

                if mask[py, px] > 0:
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
