from dataclasses import dataclass, field
from functools import partial
import logging
import math
import time
from time import perf_counter
from typing import Any
import cv2
import numpy as np

from src.fsm.states import MicroState
from src.input.controller import InputController
from src.tools.frame_collector import FrameCollector
from src.tools.run_recorder import RunRecorder
from src.tools.stuck_recorder import StuckRecorder, StuckSnapshot
from src.vision.barriers import BarrierTracker, Piece
from src.vision.decoys import DecoyFilter
from src.vision.detector import Detection, ObjectDetector
from src.vision.exit_gate import ExitGate
from src.vision.fire import FireTracker
from src.vision.floor import FloorReader, Segmenter
from src.vision.hud import HudState
from src.vision.navigator import NavGrid, NavPath, RayResult, VisualNavigator
from src.vision.odometry import VIEW_H, VIEW_W, CameraShift, VisualOdometry
from src.vision.passages import PassageTracker
from src.vision.screens import ScreenDetector
from src.vision.spikes import SpikeTracker
from src.vision.stuck import StuckDetector
from src.vision.switches import SwitchTracker

logger = logging.getLogger(__name__)

# Direções de exploração com viés de avanço (Norte / Leste predominantes nas dungeons)
EXPLORE_DIRECTIONS: list[tuple[float, float]] = [
    (0.0, -1.0),   # Cima (avanço principal)
    (1.0, 0.0),    # Direita (avanço principal)
    (0.7, -0.7),   # Diagonal cima-direita
    (-0.7, -0.7),  # Diagonal cima-esquerda (contorno)
    (0.7, 0.7),    # Diagonal baixo-direita (contorno)
    (-1.0, 0.0),   # Esquerda (último recurso)
    (0.0, 1.0),    # Baixo (último recurso)
]

# Tempo sem caminho até o alvo antes de desistir dele. Tolera falhas de poucos frames na máscara.
ISOLATED_TIMEOUT_SECONDS = 1.5
# Quanto tempo ignora um inimigo sem caminho antes de tentar de novo
IGNORE_ISOLATED_SECONDS = 6.0
MAX_CHASE_BUMPS = 3
# Por quanto tempo ainda vale um inimigo cujo caminho sumiu. Tolera falhas de poucos frames na máscara.
REACH_GRACE_SECONDS = 0.5
# A esta distância (fração da largura) ele está em luta, com ou sem caminho na grade
MELEE_RATIO = 0.07
# Depois de desistir do portão, deixa de preferir as áreas perto dele por este tempo
EXIT_FORGET_SECONDS = 60.0
# Descanso com pouca vida e nenhum inimigo por perto. O jogo recupera cerca de 0.5% da vida por segundo.
REST_BELOW, REST_UNTIL = 0.35, 0.6
REST_CALM_SECONDS = 1.5  # sem inimigos à vista antes de parar
REST_MAX_SECONDS = 60.0  # o jogo expulsa quem fica parado por alguns minutos
REST_COOLDOWN_SECONDS = 20.0  # depois de ser atingido ou de descansar o máximo
REST_DAMAGE = 0.03  # perda de vida que mostra que o lugar não é seguro
# Por quanto tempo uma perda de vida indica que os inimigos por perto o alcançam
HURT_SECONDS = 1.5
# Pausa depois de não conseguir chegar ao portão de saída
EXIT_RETRY_SECONDS = 15.0
# Duração da manobra de destravamento
UNSTUCK_SECONDS = 1.65
# Antes dela, tempo golpeando o obstáculo, que pode ser quebrável. Dá para dois golpes.
UNSTUCK_HIT_SECONDS = 0.45
# Intervalo sem passar por um estado que conta como interrupção dele. Maior que um destravamento inteiro.
INTERRUPTED_SECONDS = 2.5
# Tempo perseguindo área nova sem descobrir nenhum bloco antes de desistir do destino. Cruzar meia
# tela até a fronteira leva cerca de 4.3s, a 150 px/s.
EXPLORE_STALL_SECONDS = 8.0
# Espera máxima pelos espinhos de uma placa antes de desistir do que está do outro lado
SPIKE_WAIT_SECONDS = 12.0
# Por quanto tempo um inimigo perto das placas adia a travessia. Um que não sai do lugar não pode fechar o caminho.
THREAT_WAIT_SECONDS = 6.0
# Tempo esperando sem conseguir ler as placas, encobertas pelo corpo, pelo nome ou pelo dragão, antes de sair um
# pouco do lugar para vê-las. Cada tentativa recua por PEEK_SECONDS, reto e depois para cada lado.
BLIND_WAIT_SECONDS, PEEK_SECONDS = 1.5, 0.35
# Tempo voltando pelo rastro sem chegar mais perto antes de desistir daquele ponto
BACKTRACK_STALL_SECONDS = 8.0
BACKTRACK_MIN_PROGRESS = 30.0
# A busca custa cerca de 6 ms, e em 4 frames o personagem anda no máximo 30 px
SWITCH_SEARCH_FRAMES = 4
# Pausa depois de ficar sem caminho até o botão. O tempo total gasto com ele continua contando.
SWITCH_RETRY_SECONDS = 3.0
# Raio, em células da grade, dos contornos desenhados pelo próprio botão de chão
SWITCH_CLEAR_RADIUS = 2

# Com o portão já visto, só persegue o inimigo que está tão perto, o que não afasta da frente do portão ou, depois de um
# golpe recebido, o que pode ter batido de longe. Distâncias em pixels de uma tela 1280x720.
THREAT_RADIUS = 200
HURT_THREAT_RADIUS = 350
CHASE_DETOUR = 40  # quanto a perseguição pode afastar do portão sem contar como afastar
GATE_ROOM_RADIUS = 600  # a esta distância da frente, o inimigo está na sala do portão e pode ser o chefe
EXIT_MAX_FAILURES = 3  # seguidas sem chegar ao portão, até desistir dele por um tempo
# Grade fechada: é preciso derrotar o chefe antes. Fica na sala do portão, tentando passar de tempos em tempos, e só vai
# procurar em outro lugar depois de tanto tempo sem nenhum inimigo por ali.
GATE_RETRY_SECONDS = 4.0
GATE_GUARD_SECONDS = 25.0
GATE_TOUCH_RADIUS = 130  # do vão ao chão diante da grade: travar ali é dar com ela fechada

# Obstáculos quebráveis que fecham o caminho. Um caixote cai com 1 ou 2 golpes, segundo quem joga.
BARRIER_SEARCH_FRAMES = 5  # cada busca custa cerca de 7 ms, e só ocorre sem área nova alcançável
BARRIER_NOTE_FRAMES = 15  # com área nova alcançável, procura só para guardar a barreira e voltar depois
BARRIER_CONFIRMATIONS = 2  # buscas seguidas que precisam achar a barreira antes de ir até ela
BARRIER_REACH = 45  # distância do tronco à peça para começar a golpear
BARRIER_MAX_HITS = 12  # seguidos sem avançar
BARRIER_STALL_SECONDS = 5.0  # sem avançar
BARRIER_MIN_PROGRESS = 8.0  # avanço, em pixels de uma tela 1280x720, que prova que algo quebrou
BARRIER_RETRY_SECONDS = 30.0  # depois de desistir
BARRIER_DOUBT_SECONDS = 3.0  # idem, se ele nem chegou a golpear porque de perto nada parecia fechado
BARRIER_ONWARD_SECONDS = 0.6  # depois de passar, segue em frente até procurar a fileira seguinte
BARRIER_LOST_FRAMES = 10  # sem caminho pela barreira antes de largá-la
# Barreira vista e não aberta: tentativas até esquecê-la, espera ao voltar a ela e distância até ser outra
BARRIER_MAX_TRIES = 2
BARRIER_WAIT_SECONDS = 1.5
SAME_BARRIER_RADIUS = 200
BODY_HALF = 20  # meia largura do personagem

# Loot que não some ao ser tocado (poção com a barra cheia). Distâncias na unidade do espaço global.
LOOT_CONTACT_RADIUS = 60.0
# Tempo entre chegar perto e concluir que o loot não some. Dá para passar por cima e o item sumir da tela.
LOOT_CONTACT_SECONDS = 0.5
# Tempo de perseguição sem chegar mais perto antes de desistir. Não limita a duração total porque
# alcançar um loot na borda da tela já leva cerca de 3s.
LOOT_STALL_SECONDS = 2.5
LOOT_MIN_PROGRESS = 20.0
# Distância até a última posição vista para ainda ser o mesmo loot. Menor que o raio ignorado para
# não confundir uma moeda vizinha com a que acabou de ser coletada.
LOOT_MATCH_RADIUS = 45.0
IGNORED_LOOT_RADIUS = 90.0


@dataclass
class LootTrack:
    """Loot já perseguido nesta fase, em coordenadas globais."""

    x: float
    y: float
    best_distance: float = math.inf
    stalled_seconds: float = 0.0  # só conta o tempo em COLLECT_LOOT
    contact_at: float | None = None


@dataclass
class Breach:
    """Travessia em curso por uma barreira quebrável, até um ponto do mapa depois dela."""

    goal: tuple[float, float]
    progress_at: float
    last_at: float
    best: float = math.inf  # o mais perto que chegou: em células até o destino ou, já golpeando, em pixels até passar
    hits: int = 0  # desde que avançou pela última vez
    frames: int = 0
    lost_frames: int = 0
    known: bool = False  # o destino pode estar em área já vista: um inimigo ou o de uma barreira pendente
    doubts: int = 0  # conferências seguidas em que as peças pareceram não fechar nada
    # Definidos ao encostar: uma das 4 direções e as peças que estão na frente dele
    heading: tuple[float, float] | None = None
    lane: list[Piece] = field(default_factory=list)


@dataclass
class PendingBarrier:
    """Barreira vista e ainda não aberta: o destino depois dela e o ponto do rastro de onde foi vista."""

    goal: tuple[float, float]
    node: int
    tries: int = 0
    nearest: float = math.inf  # o mais perto que chegou do ponto, na volta em curso
    progress_at: float = 0.0
    arrived_at: float | None = None


class MicroFSM:
    """Controla movimentação, perseguição, combate (J/K/L), cura (1/2), loot e desvio de paredes."""

    def __init__(
        self,
        config: dict[str, Any],
        detector: ObjectDetector,
        controller: InputController,
        screen_detector: ScreenDetector | None = None,
        floor_segmenter: Segmenter | None = None,
        recorder: RunRecorder | None = None,
    ) -> None:
        combat_cfg = config["combat"]
        self.retreat_hp_threshold: float = combat_cfg["retreat_hp_threshold"]
        self.potion_hp_threshold: float = combat_cfg["potion_hp_threshold"]
        self.attack_range_ratio: float = combat_cfg.get("attack_range_ratio", 0.11)
        self.melee_stop_ratio: float = combat_cfg.get("melee_stop_ratio", 0.055)
        self.attack_cooldown: float = combat_cfg.get("attack_cooldown_seconds", 0.24)
        self.enemy_min_confidence: float = combat_cfg.get("enemy_min_confidence", 0.55)
        self.collect_loot: bool = combat_cfg.get("collect_loot", True)
        self.loot_min_confidence: float = combat_cfg.get("loot_min_confidence", 0.62)

        self.detector = detector
        self.controller = controller
        self.screen_detector = screen_detector
        self.navigator = VisualNavigator()
        self.floor = FloorReader(floor_segmenter)
        self.odometry = VisualOdometry()
        self.passages = PassageTracker(screen_detector)
        self.spikes = SpikeTracker(screen_detector)
        self.exit_gate = ExitGate(screen_detector)
        self.fire = FireTracker(screen_detector)
        self.barriers = BarrierTracker(screen_detector)
        self.switches = SwitchTracker(screen_detector)
        self.decoys = DecoyFilter()
        self.stuck_detector = StuckDetector(
            timeout_seconds=combat_cfg["stuck_timeout_seconds"],
            min_camera_shift=combat_cfg.get("min_camera_shift", 0.35),
        )
        self.stuck_recorder = StuckRecorder(**(config.get("stuck_recorder") or {}))
        self.frame_collector = FrameCollector(**(config.get("frame_collector") or {}))
        self.recorder = recorder or RunRecorder(enabled=False)

        self.reset_run()

    def reset_run(self) -> None:
        """Descarta o que vale só para a fase atual: mapa visitado, rumo e pausas de alvos."""
        self.odometry.reset()
        self.passages.reset()
        self.spikes.reset()
        self.exit_gate.reset()
        self.floor.reset()
        self.fire.reset()
        self.decoys.reset()
        self.barriers.reset()
        self.switches.reset()
        self.spikes.seal(self.switches.in_cage)
        self.stuck_detector.reset()
        self.stuck_recorder.reset()
        self.frame_collector.reset()
        self.state = MicroState.EXPLORE
        self._next_attack_at: float = 0.0
        self._next_potion_at: float = 0.0
        self._ignore_loot_until: float = 0.0
        self._loot_tracks: list[LootTrack] = []
        self._ignored_loots: list[tuple[float, float]] = []
        self._loot_step_at: float = 0.0
        self._ignore_far_enemies_until: float = 0.0
        self._ignore_switch_until: float = 0.0
        self._switch_searches: int = 0
        self._ignore_exit_until: float = 0.0
        self._forget_exit_until: float = 0.0
        self._exit_failures: int = 0
        self._gate_node: int | None = None  # ponto do rastro diante do portão, se já esteve lá
        self._gate_return: tuple[float, float] = (math.inf, 0.0)  # o mais perto que chegou na volta em curso, e quando
        self._guard_until: float = 0.0  # até quando fica diante da grade fechada, mesmo sem inimigos
        self._enemy_seen_at: float = 0.0
        self._reached_at: float = 0.0  # última vez em que havia caminho até algum inimigo
        self._rest_since: float | None = None
        self._rest_hp: float = 0.0
        self._no_rest_until: float = 0.0
        self._chase_bumps: int = 0  # travamentos seguidos indo até inimigos, sem alcançar nenhum
        self._isolated_since: float | None = None
        self._isolated_last_at: float = 0.0
        self._combat_stuck_since: float | None = None
        self._spike_wait_since: float | None = None
        self._spike_wait_last_at: float = 0.0
        self._peek: tuple[tuple[float, float], float] = ((0.0, 0.0), 0.0)  # recuo para ler as placas, e até quando
        self._peeks: int = 0
        self._plate_heading: tuple[float, float] | None = None  # rumo com que entrou nas placas em que está
        self._last_hp: float = 0.0
        self._hurt_at: float = -math.inf  # última perda de vida
        self._threats: list[tuple[float, float]] = []  # inimigos do frame, relativos ao personagem
        self._enemy_seen_frames: int = 0
        self._wall_slide_sign: float = 1.0
        self._explore_idx: int = 0
        self._discovered: int = 0
        self._chasing_seconds: float = 0.0
        self._explored_at: float = 0.0
        self._backtrack: tuple[tuple[int, bool] | None, float, float] = (None, 0.0, 0.0)  # alvo, distância, instante
        self._current_heading: tuple[float, float] = (0.0, -1.0)
        self._breach: Breach | None = None
        self._barriers_opened: int = 0
        self._barriers_failed: int = 0
        self._pending_barriers: list[PendingBarrier] = []
        self._returning_at: float = 0.0  # última vez em que voltava a uma barreira pendente
        self._breach_searches: int = 0
        self._breach_votes: int = 0
        self._enemy_searches: int = 0
        self._enemies_behind: bool = False  # na última busca, só se chegava aos inimigos quebrando a barreira
        self._ignore_barriers_until: float = 0.0
        self._onward: tuple[tuple[float, float], float] = ((0.0, 0.0), 0.0)  # direção depois da barreira, até quando
        self._unstuck_phase_until: float = 0.0
        self._unstuck_hit_until: float = 0.0
        self._unstuck_hit_dir: tuple[float, float] = (0.0, -1.0)
        self._unstuck_back_until: float = 0.0
        self._unstuck_back_dir: tuple[float, float] = (-1.0, 0.0)
        self._unstuck_alt_dir: tuple[float, float] = (0.0, -1.0)
        self._floor_seen: bool = False  # a grade do frame atual veio do modelo de chão
        self._grid: NavGrid | None = None
        self._path: NavPath | None = None  # caminho A* seguido no frame atual
        self._route: np.ndarray | None = None  # o do frame anterior, em pontos do mapa

    def step(self, frame: np.ndarray, hud: HudState) -> None:
        began = perf_counter()
        if frame.shape[1] > VIEW_W:
            # Uma redução só, aqui, em vez de cada busca de template reduzir a tela cheia de novo
            frame = cv2.resize(frame, (VIEW_W, VIEW_H), interpolation=cv2.INTER_AREA)
        w = frame.shape[1]
        # Roda em todos os estados: andar em combate também muda a posição no mapa
        shift = self.odometry.update(frame)

        detections = self.detector.detect(frame)
        enemies = [
            d for d in detections
            if d.label == "enemy"
            and d.confidence >= self.enemy_min_confidence
            and (d.x2 - d.x1) < w * 0.35
        ]
        now = time.monotonic()
        enemies = self.decoys.keep_enemies(enemies, (w, frame.shape[0]), self.odometry.memory, now)
        loots = [d for d in detections if d.label == "loot" and d.confidence >= self.loot_min_confidence]

        if enemies:
            self._enemy_seen_frames += 1
        else:
            self._enemy_seen_frames = 0

        memory = self.odometry.memory
        self.spikes.update(frame, memory, now)
        self.exit_gate.update(frame, memory, [d for d in detections if d.label == "enemy"])
        self._aim_at_gate(now)
        self.fire.update(frame, memory)
        mask, grid = self._build_grid(frame, detections)
        rays = self.navigator.scan(mask)
        fire_lanes = self.fire.lanes(memory)
        self.navigator.mark_danger(grid, fire_lanes, (VIEW_W, VIEW_H))
        self.navigator.mark_bumps(grid, [(x - memory.world_x, y - memory.world_y) for x, y in memory.bumps])
        if self._route is not None:
            self.navigator.mark_route(grid, self._route - (memory.world_x, memory.world_y))

        self.navigator.note_access(grid, memory)
        enemies = self._within_reach(enemies, grid, (w, frame.shape[0]), now)
        if enemies:
            self._enemy_seen_at = now

        scale = VIEW_W / w
        self._threats = [(e.center[0] * scale - VIEW_W / 2, e.center[1] * scale - VIEW_H / 2) for e in enemies]
        self._grid = grid
        self._path = None
        if hud.hp_ratio < self._last_hp - REST_DAMAGE:
            self._hurt_at = now
        self._last_hp = hud.hp_ratio
        self._act(frame, hud, shift, enemies, loots, rays, grid, now)
        self._route = None
        if self._path is not None:
            cells = np.array(self._path.cells)
            offsets = np.stack(self.navigator.cell_offset(grid, cells[:, 0], cells[:, 1]), axis=1)
            self._route = offsets + (memory.world_x, memory.world_y)
        snapshot = StuckSnapshot(
            frame=frame,
            state=self.state,
            hud=hud,
            detections=detections,
            rays=rays,
            grid=grid,
            path=self._path,
            memory=self.odometry.memory,
            direction=self.controller.direction,
        )
        stuck = self.stuck_recorder.observe(snapshot, now) is not None
        self.frame_collector.observe(snapshot, now, stuck=stuck)
        self.recorder.observe(
            snapshot,
            now,
            enemies=enemies,
            traps=self.spikes.traps,
            fire_lanes=fire_lanes,
            floor_model=self._floor_seen,
            barriers=(self._barriers_opened, self._barriers_failed),
            step_ms=(perf_counter() - began) * 1000,
        )

    def _build_grid(self, frame: np.ndarray, detections: list[Detection]) -> tuple[np.ndarray, NavGrid]:
        """Grade do frame pelo modelo de chão ou, sem ele, pelos contornos do cenário."""
        memory = self.odometry.memory
        passages = self.passages.update(frame, memory)
        classes = self.floor.read(frame, (memory.world_x, memory.world_y))
        self._floor_seen = classes is not None
        if classes is not None:
            self.spikes.complete_rows(classes, memory)
        plates = self.spikes.boxes(frame, memory)
        solids = self.switches.solid_boxes(memory) + self.spikes.solid_boxes(frame, memory)
        if classes is not None:
            return self.navigator.grid_for(frame, detections, passages, plates, classes, solids=solids)
        passages = passages + self.spikes.boxes(frame, memory, spikes=True)
        mask, grid = self.navigator.grid_for(frame, detections, passages, plates, None, self.odometry.walls, solids)
        self.navigator.mark_doubtful(grid, self.odometry.walls, detections, (frame.shape[1], frame.shape[0]))
        return mask, grid

    def _act(
        self,
        frame: np.ndarray,
        hud: HudState,
        shift: CameraShift | None,
        enemies: list[Detection],
        loots: list[Detection],
        rays: list[RayResult],
        grid: NavGrid,
        now: float,
    ) -> None:
        """Escolhe o estado deste frame, por ordem de prioridade, e envia os comandos."""
        h, w = frame.shape[:2]
        player_center = (w // 2, h // 2)
        attack_range_px = w * self.attack_range_ratio
        melee_stop_px = w * self.melee_stop_ratio
        previous_state = self.state

        # 1. Manobra ativa de desvio de parede (recua brevemente e segue numa nova direção livre)
        if now < self._unstuck_phase_until:
            self.state = MicroState.UNSTUCK
            if now < self._unstuck_hit_until:
                self._walk(self._unstuck_hit_dir, now)
                if now >= self._next_attack_at and self.controller.tap("weapon_1"):
                    self._next_attack_at = now + self.attack_cooldown
                return
            direction = self._unstuck_back_dir if now < self._unstuck_back_until else self._unstuck_alt_dir
            self._walk(direction, now)
            return

        worth = self._worth_fighting(enemies, w, now)

        # 2. Prioridade máxima: sobrevivência
        if hud.hp_ratio <= self.retreat_hp_threshold and enemies:
            self.state = MicroState.RETREAT_AND_HEAL
            if hud.hp_ratio <= self.potion_hp_threshold and now >= self._next_potion_at:
                self.controller.tap("potion_1")
                self._next_potion_at = now + 2.0
            if hud.rampage_ready:
                self.controller.tap("rampage")
            dx, dy = self._away_from_enemies(player_center, enemies)
            # Fugindo não dá para esperar: descarta as direções que levam a espinhos, se sobrar alguma
            memory = self.odometry.memory
            safe_rays = [r for r in rays if self.spikes.blocks((r.dx, r.dy), memory, now) is None]
            sx, sy = self.switches.keep_out(self.navigator.steer((dx, dy), safe_rays or rays), memory)
            moving = self.controller.set_movement(sx, sy)
            self._check_stuck(shift, moving, (sx, sy))
            return

        enemies = worth
        # Inimigos que só se alcançam através de caixotes: abre passagem em vez de empurrá-los
        if enemies and self._barrier_before(enemies, frame, grid, now):
            assert self._breach is not None
            if self._cross_barrier(self._breach, frame, shift, grid, now):
                return

        # 3. Inimigos visíveis: primeiro PERSEGUE (sem bater no ar), só ATACA dentro do alcance
        if enemies:
            ordered = sorted(
                enemies,
                key=lambda d: math.hypot(d.center[0] - player_center[0], d.center[1] - player_center[1]),
            )
            nearest = ordered[0]
            dx, dy, dist = self._vector_to(player_center, nearest.center)

            if dist > attack_range_px:
                # Se acabou de travar tentando alcançar inimigos em outra sala/jaula, ignora-os para explorar
                if now < self._ignore_far_enemies_until:
                    pass
                else:
                    self.state = MicroState.CHASE
                    self._combat_stuck_since = None
                    # Prefere o inimigo mais próximo com caminho real no A* (pula bichos presos em jaulas)
                    chosen = nearest
                    for cand in ordered[:4]:
                        if self.navigator.plan_to(grid, (cand.center[0] / w, cand.center[1] / h)) is not None:
                            chosen = cand
                            break
                    (sx, sy), gave_up = self._steer_to(chosen.center, (w, h), grid, rays, now, through=True)
                    moving = self._walk((sx, sy), now)
                    gave_up = gave_up or self._spike_wait_expired(now)
                    stuck = self._check_stuck(shift, moving, (sx, sy), perpendicular=True)
                    if stuck:
                        self._chase_bumps += 1
                    if gave_up or self._chase_bumps >= MAX_CHASE_BUMPS:
                        self._chase_bumps = 0
                        self._ignore_far_enemies_until = now + IGNORE_ISOLATED_SECONDS
                    return
            else:
                # Dentro do alcance de ataque!
                self.state = MicroState.COMBAT
                self._chase_bumps = 0
                if hud.rampage_ready:
                    self.controller.tap("rampage")

                # Continua se aproximando suavemente até distância corpo a corpo para manter direção voltada ao alvo
                moving = self._walk((dx, dy) if dist > melee_stop_px else (0.0, 0.0), now)
                self.state = MicroState.COMBAT  # continua lutando mesmo parado antes dos espinhos

                # Detecta se está preso tentando bater através de um muro (câmera parada + alvo fora do melee_stop)
                if self.stuck_detector.update(shift, moving):
                    if self._combat_stuck_since is None:
                        self._combat_stuck_since = now
                    elif (now - self._combat_stuck_since) >= 1.2:
                        self._trigger_unstuck((dx, dy), perpendicular=True)
                        self._ignore_far_enemies_until = now + 3.0
                        self._combat_stuck_since = None
                        return
                else:
                    self._combat_stuck_since = None

                # Só ataca se o inimigo foi confirmado em >= 2 frames seguidos (evita golpes no ar por ruído de 1 frame)
                if self._enemy_seen_frames >= 2 and now >= self._next_attack_at:
                    nearby_count = sum(
                        1
                        for e in enemies
                        if math.hypot(e.center[0] - player_center[0], e.center[1] - player_center[1]) <= attack_range_px * 1.4
                    )
                    if self.controller.tap("weapon_2" if nearby_count >= 3 else "weapon_1"):
                        self._next_attack_at = now + self.attack_cooldown
                return

        if self._rest(hud, grid, now):
            return

        # 4. Pisar no botão de chão que está sozinho na sala, que pode abrir um portão
        if self._go_to_switch(frame, shift, grid, rays, now):
            return

        # Portão de saída à vista e nenhum inimigo por perto: conclui a fase
        if self._go_to_exit(shift, (w, h), grid, rays, now):
            return

        # 5. Coletar loot próximo (opcional; desligado por padrão em settings.yaml para priorizar XP/avanço)
        if self.collect_loot:
            if previous_state in (MicroState.CHASE, MicroState.COMBAT, MicroState.RETREAT_AND_HEAL):
                # O combate pode ter desviado o personagem antes de ele pisar no loot
                for track in self._loot_tracks:
                    track.contact_at = None
            loots = self._collectable_loots(loots, (w, h), now)
            if loots and now >= self._ignore_loot_until:
                self.state = MicroState.COLLECT_LOOT
                nearest_loot = self._nearest(player_center, loots)
                self._track_loot(nearest_loot, (w, h), now, resumed=previous_state != MicroState.COLLECT_LOOT)
                (sx, sy), gave_up = self._steer_to(nearest_loot.center, (w, h), grid, rays, now)
                moving = self._walk((sx, sy), now)
                if gave_up or self._spike_wait_expired(now) or self._check_stuck(shift, moving, (sx, sy)):
                    # Evita insistir em loot atrás de parede ou falso positivo fora da arena
                    self._ignore_loot_until = now + 3.0
                return

        # 6. Passagem em curso por uma barreira quebrável
        if self._breach is not None and self._cross_barrier(self._breach, frame, shift, grid, now):
            return

        # 7. Exploração pelo A* com inércia de direção (mantém o rumo escolhido até encontrar parede/alvo)
        self.state = MicroState.EXPLORE
        pref_dir = EXPLORE_DIRECTIONS[self._explore_idx]
        path = self.navigator.plan_explore(
            grid, preferred=pref_dir, current_heading=self._current_heading, memory=self.odometry.memory
        )
        if self._find_barrier(frame, grid, now):
            assert self._breach is not None
            if self._cross_barrier(self._breach, frame, shift, grid, now):
                return
        returning, back = self._return_to_barrier(grid, now)
        if returning:
            path = back
        self._path = path
        if path is not None:
            sx, sy = path.direction
            # A inércia segue o destino, não o passo atual, para não trocar de rumo no meio da curva
            hx, hy, _ = self._vector_to(grid.start, path.goal)
            self._current_heading = (hx, hy)
        else:
            sx, sy = self.navigator.best_open_direction(
                rays,
                preferred=pref_dir,
                current_heading=self._current_heading,
            )
            self._current_heading = (sx, sy)
        if now < self._onward[1] and self.odometry.memory.goal is None:
            sx, sy = self._onward[0]  # voltar pelo vão recém-aberto esconderia a fileira seguinte
        if returning and path is None:
            sx, sy = 0.0, 0.0  # chegou: espera a busca reconhecer a barreira
        moving = self._walk((sx, sy), now)
        if self.state == MicroState.WAIT_SPIKES or returning:
            self._chasing_seconds = 0.0  # esperar não é falta de progresso
            trail = self.odometry.memory.trail
            self._backtrack = (trail.target, trail.remaining, now)
        self._check_backtrack(now)
        stuck = self._check_stuck(shift, moving, (sx, sy))
        stalled = self._spike_wait_expired(now) or self._exploration_stalled(now)
        if stalled:
            self.odometry.memory.trail.crossing = None
        if path is not None and (stuck or stalled):
            memory = self.odometry.memory
            count = memory.FAILURES_PER_VISIT if stalled else 1
            offset = self.navigator.cell_offset(grid, *path.goal)
            if memory.goal is not None:
                # Na borda da tela, o que se busca fica depois da célula de chegada
                offset = memory.goal[0] - memory.world_x, memory.goal[1] - memory.world_y
            memory.report_failure(*offset, count=count)

    def _find_barrier(self, frame: np.ndarray, grid: NavGrid, now: float) -> bool:
        """Procura peças quebráveis que fechem o caminho. Devolve se achou e é hora de abri-las.

        Uma barreira à vista vem antes de voltar a um ponto distante. Com área nova alcançável, só a guarda.
        """
        memory = self.odometry.memory
        busy = memory.goal is not None or memory.lead_cost < math.inf
        if now < self._ignore_barriers_until:
            return False
        self._breach_searches += 1
        if self._breach_searches % (BARRIER_NOTE_FRAMES if busy else BARRIER_SEARCH_FRAMES):
            return False
        self._search_pieces(frame, grid)
        boxes = [piece.box(memory) for piece in self.barriers.pieces]
        goal = self.navigator.find_breach(grid, boxes, self._floor_seen, memory)
        self._breach_votes = self._breach_votes + 1 if goal is not None else 0
        if goal is None or self._breach_votes < BARRIER_CONFIRMATIONS:
            return False
        self._breach_votes = 0
        goal = memory.world_x + goal[0], memory.world_y + goal[1]
        if self._pending_near(goal) is None:
            self._pending_barriers.append(PendingBarrier(goal, memory.trail.here))
        if busy and not self._beats_lead(goal, math.dist(goal, (memory.world_x, memory.world_y))):
            return False
        self._breach = Breach(goal, progress_at=now, last_at=now)
        logger.info("Caminho fechado por obstáculos quebráveis. Indo abrir passagem.")
        return True

    def _search_pieces(self, frame: np.ndarray, grid: NavGrid) -> None:
        # Só o modelo de chão distingue uma peça encoberta de uma que quebrou
        still_there = partial(self.navigator.looks_solid, grid, feet=True) if self._floor_seen else None
        self.barriers.search(frame, self.odometry.memory, still_there)

    def _barrier_before(self, enemies: list[Detection], frame: np.ndarray, grid: NavGrid, now: float) -> bool:
        """Os inimigos só se alcançam quebrando uma barreira? Nesse caso, deixa a travessia dela em curso."""
        memory, (h, w) = self.odometry.memory, frame.shape[:2]
        if now < self._ignore_barriers_until:
            return False
        ordered = sorted(enemies, key=lambda e: math.hypot(e.center[0] - w // 2, e.center[1] - h // 2))
        if math.hypot(ordered[0].center[0] - w // 2, ordered[0].center[1] - h // 2) <= w * MELEE_RATIO:
            return False
        crossing = self._breach is not None and now - self._breach.last_at <= INTERRUPTED_SECONDS
        self._enemy_searches += 1
        if self._enemy_searches % BARRIER_SEARCH_FRAMES:
            return crossing and self._enemies_behind
        self._search_pieces(frame, grid)
        boxes = [piece.box(memory) for piece in self.barriers.pieces]
        targets = [(enemy.center[0] / w, enemy.center[1] / h) for enemy in ordered[:4]]
        feet = self._floor_seen
        behind = None
        if boxes and not any(self.navigator.reaches_around(grid, boxes, feet, target) for target in targets):
            behind = next((t for t in targets if self.navigator.closes_way_to(grid, boxes, feet, t)), None)
        confirmed, self._enemies_behind = self._enemies_behind, behind is not None
        if behind is None:
            return False
        if crossing:
            return True
        if not confirmed:
            return False  # não muda de plano por algo visto uma vez só
        x, y = (behind[0] - 0.5) * VIEW_W, (behind[1] - 0.5) * VIEW_H
        self._breach = Breach((memory.world_x + x, memory.world_y + y), progress_at=now, last_at=now, known=True)
        logger.info("Inimigos atrás de obstáculos quebráveis. Indo abrir passagem.")
        return True

    def _is_closed(self, goal: tuple[float, float], grid: NavGrid) -> bool:
        """Este ponto do mapa só se alcança quebrando as peças conhecidas?"""
        memory = self.odometry.memory
        boxes = [piece.box(memory) for piece in self.barriers.pieces]
        target = 0.5 + (goal[0] - memory.world_x) / VIEW_W, 0.5 + (goal[1] - memory.world_y) / VIEW_H
        return self.navigator.closes_way_to(grid, boxes, self._floor_seen, target)

    def _pending_near(self, goal: tuple[float, float]) -> PendingBarrier | None:
        return next((p for p in self._pending_barriers if math.dist(p.goal, goal) < SAME_BARRIER_RADIUS), None)

    def _return_to_barrier(self, grid: NavGrid, now: float) -> tuple[bool, NavPath | None]:
        """Sem mais nada livre a explorar, volta a uma barreira vista e não aberta.

        Devolve se está voltando e o caminho, que é None depois de chegar. Vem antes de cruzar espinhos.
        """
        memory = self.odometry.memory
        trail = memory.trail
        free_target = trail.target is not None and not trail.target[1]
        if trail.crossing is not None or now < self._ignore_barriers_until:
            return False, None
        busy = memory.goal is not None or free_target
        if busy and memory.attractor is None:
            return False, None
        self._pending_barriers = [
            p for p in self._pending_barriers  # se ele já andou por lá, entrou por outro caminho
            if all(math.dist(p.goal, node) > trail.ARRIVAL_RADIUS for node in trail.nodes)
        ]
        resumed = now - self._returning_at > INTERRUPTED_SECONDS
        for pending in list(self._pending_barriers):
            found = trail.route_to(pending.node)
            if found is None:
                self._pending_barriers.remove(pending)
                continue
            route, remaining = found
            if busy and not self._beats_lead(pending.goal, remaining):
                continue
            if resumed or pending.progress_at == 0.0:
                if remaining > trail.ARRIVAL_RADIUS:
                    logger.info("Voltando %.0f px até uma barreira que ficou fechada.", remaining)
                pending.nearest, pending.progress_at, pending.arrived_at = math.inf, now, None
            self._returning_at = now
            if remaining < pending.nearest - BACKTRACK_MIN_PROGRESS:
                pending.nearest, pending.progress_at = remaining, now
            x, y = trail.nodes[pending.node][0] - memory.world_x, trail.nodes[pending.node][1] - memory.world_y
            if math.hypot(x, y) <= trail.ARRIVAL_RADIUS:
                pending.arrived_at = now if pending.arrived_at is None else pending.arrived_at
                if self._is_closed(pending.goal, grid):
                    self._breach = Breach(pending.goal, progress_at=now, last_at=now, known=True)
                    logger.info("De volta à barreira. Indo abrir passagem.")
                    return True, None
                if now - pending.arrived_at < BARRIER_WAIT_SECONDS:
                    return True, None
            elif now - pending.progress_at < BACKTRACK_STALL_SECONDS:
                path = self.navigator.follow_route(grid, [(a - memory.world_x, b - memory.world_y) for a, b in route])
                return path is not None, path
            self._count_try(pending)
        return False, None

    def _beats_lead(self, goal: tuple[float, float], walk: float) -> bool:
        """Com o portão já visto: abrir esta barreira aproxima mais dele que a área nova livre em vista?"""
        memory = self.odometry.memory
        return memory.attractor is not None and memory.cost_through(walk, *goal) < memory.lead_cost

    def _count_try(self, pending: PendingBarrier) -> None:
        pending.tries += 1
        pending.progress_at = 0.0
        self._pending_barriers.remove(pending)
        if pending.tries < BARRIER_MAX_TRIES:
            self._pending_barriers.append(pending)  # depois das outras

    def _cross_barrier(
        self, breach: Breach, frame: np.ndarray, shift: CameraShift | None, grid: NavGrid, now: float
    ) -> bool:
        """Vai até a barreira e a atravessa golpeando. Devolve se assumiu o frame."""
        if now - breach.last_at > INTERRUPTED_SECONDS:
            self._breach = None  # um combate pode tê-lo levado para longe: avalia de novo
            return False
        breach.last_at = now
        breach.frames += 1
        if breach.frames % (2 * BARRIER_SEARCH_FRAMES) == 0:
            self._search_pieces(frame, grid)  # de perto aparecem peças que estavam fora da tela
            if breach.heading is None and not self._still_closes(breach, grid):
                self._give_up_barrier(now, "De perto, os obstáculos não fecham nada.", BARRIER_DOUBT_SECONDS)
                return False

        if breach.heading is None:
            direction = self._approach_barrier(breach, grid, now)
        else:
            direction = self._push_through(breach, now)
        if direction is None:
            return False

        self.state = MicroState.BREAK_BARRIER
        moving = self._walk(direction, now)
        if self._spike_wait_expired(now):
            self._give_up_barrier(now, "Os espinhos impedem de chegar à barreira.")
        elif self.state == MicroState.WAIT_SPIKES:
            breach.progress_at = now  # esperar não é falta de progresso
        elif breach.heading is None:
            self._check_stuck(shift, moving, direction, perpendicular=True)
        else:
            self.stuck_detector.reset()  # parado contra a peça é o esperado
            if now >= self._next_attack_at and self.controller.tap("weapon_1"):
                self._next_attack_at = now + self.attack_cooldown
                breach.hits += 1
        return True

    def _still_closes(self, breach: Breach, grid: NavGrid) -> bool:
        """Confere no caminho se há mesmo área nova depois das peças. Tolera uma falha isolada."""
        memory = self.odometry.memory
        boxes = [piece.box(memory) for piece in self.barriers.pieces]
        if breach.known:
            found = self._is_closed(breach.goal, grid)
        else:
            found = self.navigator.find_breach(grid, boxes, self._floor_seen, memory) is not None
        breach.doubts = 0 if found else breach.doubts + 1
        return breach.doubts < BARRIER_CONFIRMATIONS

    def _approach_barrier(self, breach: Breach, grid: NavGrid, now: float) -> tuple[float, float] | None:
        """Direção até a barreira, ou None se desistiu. Ao encostar, define para onde golpear."""
        memory, feet = self.odometry.memory, self._floor_seen
        boxes = [piece.box(memory) for piece in self.barriers.pieces]
        opened = self.navigator.without(grid, boxes, feet)
        target = (
            0.5 + (breach.goal[0] - memory.world_x) / VIEW_W,
            0.5 + (breach.goal[1] - memory.world_y) / VIEW_H,
        )
        path = self.navigator.plan_to(opened, target)
        if path is None:
            breach.lost_frames += 1
            if breach.lost_frames > BARRIER_LOST_FRAMES:
                self._give_up_barrier(now, "Perdi o caminho pela barreira.")
                return None
            # De perto, o ponto escolhido de longe pode ter se mostrado uma parede
            goal = self.navigator.find_breach(grid, boxes, feet, memory)
            if goal is not None:
                breach.goal = memory.world_x + goal[0], memory.world_y + goal[1]
            return self.controller.direction  # uma falha de poucos frames não o faz recuar
        breach.lost_frames = 0
        self._path = path
        if len(path.cells) < breach.best:
            breach.best, breach.progress_at = len(path.cells), now
        elif now - breach.progress_at >= BARRIER_STALL_SECONDS:
            self._give_up_barrier(now, "Não consegui chegar à barreira.")
            return None

        offsets = [self.navigator.cell_offset(grid, *cell) for cell in path.cells]
        ahead = self._pieces_along(offsets, feet)
        if not ahead:
            self._give_up_barrier(now, "De perto, os obstáculos não fecham nada.", BARRIER_DOUBT_SECONDS)
            return None
        x, y = min((self._gap_to(piece, feet) for piece in ahead), key=lambda gap: math.hypot(*gap))
        if math.hypot(x, y) > BARRIER_REACH:
            return path.direction
        # De frente para a fileira, e não em diagonal, porque o golpe sai na direção em que ele anda
        if (x, y) == (0.0, 0.0):
            x, y = offsets[min(3, len(offsets) - 1)]
        if abs(x) < BODY_HALF or abs(y) >= abs(x):
            breach.heading = (0.0, math.copysign(1.0, y))
        else:
            breach.heading = (math.copysign(1.0, x), 0.0)
        breach.best, breach.progress_at = math.inf, now
        return self._push_through(breach, now)

    def _push_through(self, breach: Breach, now: float) -> tuple[float, float] | None:
        """Direção para atravessar golpeando, ou None se já passou ou desistiu.

        De perto, o corpo e o nome do personagem encobrem as peças. Por isso a prova de que a barreira abriu é a
        câmera mostrar que ele passou por ela, e não deixar de reconhecê-la.
        """
        assert breach.heading is not None
        remaining = self._distance_to_clear(breach)
        if remaining <= 0.0:
            self._finish_barrier(breach, now)
            return None
        if remaining < breach.best - BARRIER_MIN_PROGRESS:
            breach.best, breach.progress_at, breach.hits = remaining, now, 0
        elif breach.hits >= BARRIER_MAX_HITS or now - breach.progress_at >= BARRIER_STALL_SECONDS:
            self._give_up_barrier(now, f"A barreira não abriu com {breach.hits} golpes.")
            return None
        return breach.heading

    def _distance_to_clear(self, breach: Breach) -> float:
        """Quanto falta andar para deixar para trás todas as peças que estão na frente dele, em fileiras coladas."""
        assert breach.heading is not None
        memory, (hx, hy) = self.odometry.memory, breach.heading
        known = {(piece.x, piece.y) for piece in breach.lane}
        candidates = breach.lane + [p for p in self.barriers.pieces if (p.x, p.y) not in known]
        spans = []
        for piece in candidates:
            x1, y1, x2, y2 = self.navigator.piece_area(piece.box(memory), self._floor_seen)
            x1, x2, y1, y2 = x1 - VIEW_W / 2, x2 - VIEW_W / 2, y1 - VIEW_H / 2, y2 - VIEW_H / 2
            side, along = ((x1, x2), (y1 * hy, y2 * hy)) if hy else ((y1, y2), (x1 * hx, x2 * hx))
            if side[0] < BODY_HALF and side[1] > -BODY_HALF:
                spans.append((min(along), max(along), piece))
        spans.sort(key=lambda span: span[0])
        end = 0.0
        breach.lane = []
        for near, far, piece in spans:
            # Uma fileira separada da anterior fica para depois: entre as duas pode haver outra saída
            if near > max(end, 0.0) + BARRIER_REACH:
                break
            end = max(end, far)
            breach.lane.append(piece)
        return end

    def _finish_barrier(self, breach: Breach, now: float) -> None:
        assert breach.heading is not None
        logger.info("Passagem aberta. Seguindo a exploração.")
        self._barriers_opened += 1
        self.odometry.memory.forgive(*breach.goal)
        pending = self._pending_near(breach.goal)
        if pending is not None:
            self._pending_barriers.remove(pending)
        self._breach = None
        self._breach_searches = BARRIER_SEARCH_FRAMES - 1  # procura a fileira seguinte já no próximo frame
        self._onward = breach.heading, now + BARRIER_ONWARD_SECONDS
        self._current_heading = breach.heading

    def _give_up_barrier(self, now: float, reason: str, retry: float = BARRIER_RETRY_SECONDS) -> None:
        logger.info("%s Tentando de novo em %.0f s.", reason, retry)
        self._barriers_failed += retry >= BARRIER_RETRY_SECONDS  # uma dúvida não é uma barreira que resistiu
        pending = None if self._breach is None else self._pending_near(self._breach.goal)
        if pending is not None:
            self._count_try(pending)
        self._breach = None
        self._ignore_barriers_until = now + retry

    def _pieces_along(self, offsets: list[tuple[float, float]], feet: bool) -> list[Piece]:
        """Peças que o corpo do personagem tocaria ao seguir estes pontos, relativos a ele."""
        # Sem o ponto de partida: uma peça ao lado dele já não está no caminho
        points = np.array(offsets[1:] or offsets) + (VIEW_W / 2, VIEW_H / 2)
        found = []
        for piece in self.barriers.pieces:
            x1, y1, x2, y2 = self.navigator.piece_area(piece.box(self.odometry.memory), feet)
            touches = (
                (points[:, 0] > x1 - BODY_HALF) & (points[:, 0] < x2 + BODY_HALF)
                & (points[:, 1] > y1 - BODY_HALF / 2) & (points[:, 1] < y2 + BODY_HALF / 2)
            )
            if touches.any():
                found.append(piece)
        return found

    def _gap_to(self, piece: Piece, feet: bool) -> tuple[float, float]:
        """Vetor do personagem até o ponto mais próximo da peça."""
        x1, y1, x2, y2 = self.navigator.piece_area(piece.box(self.odometry.memory), feet)
        cx, cy = VIEW_W / 2, VIEW_H / 2
        return min(max(cx, x1), x2) - cx, min(max(cy, y1), y2) - cy

    def _within_reach(
        self, enemies: list[Detection], grid: NavGrid, frame_size: tuple[int, int], now: float
    ) -> list[Detection]:
        """Inimigos a que dá para chegar. Os vistos por cima de um muro não são alvo nem ameaça.

        Sem isto, um grupo do outro lado o faria empurrar a parede a cada poucos segundos, e ele nunca
        terminaria a volta que leva até lá.
        """
        w, h = frame_size
        ordered = sorted(enemies, key=lambda e: math.hypot(e.center[0] - w // 2, e.center[1] - h // 2))
        reachable = []
        for enemy in ordered[:4]:
            target = enemy.center[0] / w, enemy.center[1] / h
            if (
                math.hypot(enemy.center[0] - w // 2, enemy.center[1] - h // 2) <= w * MELEE_RATIO
                or self.navigator.plan_to(grid, target) is not None
                or self.navigator.plan_through(grid, target) is not None
            ):
                reachable.append(enemy)
        if reachable:
            self._reached_at = now
            return reachable
        return enemies if now - self._reached_at < REACH_GRACE_SECONDS else []

    def _go_to_switch(
        self, frame: np.ndarray, shift: CameraShift | None, grid: NavGrid, rays: list[RayResult], now: float
    ) -> bool:
        """Procura botões de chão e vai até o que ainda vale pisar. Devolve se assumiu o frame."""
        memory = self.odometry.memory
        if self._switch_searches % SWITCH_SEARCH_FRAMES == 0:
            self.switches.search(frame, memory)
            self.switches.find_cages(self.spikes)
        self._switch_searches += 1
        if now < self._ignore_switch_until:
            return False
        switch = self.switches.target(memory)
        if switch is None or not self.switches.pursue(switch, memory, now):
            return False

        self.state = MicroState.STEP_ON_SWITCH
        h, w = frame.shape[:2]
        # O centro da tela é o tronco, e quem pisa são os pés
        x = VIEW_W / 2 + switch.x - memory.world_x
        y = VIEW_H / 2 + switch.y - memory.world_y - self.spikes.FEET_Y
        target = round(x * w / VIEW_W), round(y * h / VIEW_H)
        direction, gave_up = self._steer_to(target, (w, h), grid, rays, now, clear_radius=SWITCH_CLEAR_RADIUS)
        moving = self._walk(direction, now)
        if gave_up or self._spike_wait_expired(now):
            self._ignore_switch_until = now + SWITCH_RETRY_SECONDS
        else:
            self._check_stuck(shift, moving, direction, perpendicular=True)
        return True

    def _rest(self, hud: HudState, grid: NavGrid, now: float) -> bool:
        """Para e recupera vida, se ela está baixa e nada o ameaça. Devolve se assumiu o frame."""
        if self._rest_since is None:
            tired = hud.hp_ratio <= REST_BELOW and now >= self._no_rest_until
            calm = now - self._enemy_seen_at >= REST_CALM_SECONDS
            sx, sy = grid.start
            safe = (grid.danger is None or not grid.danger[sy, sx]) and self.spikes.is_clear(self.odometry.memory)
            if not (tired and calm and safe):
                return False
            self._rest_since, self._rest_hp = now, hud.hp_ratio
            logger.info("Vida em %.0f%%. Descansando.", hud.hp_ratio * 100)
        hurt = hud.hp_ratio < self._rest_hp - REST_DAMAGE
        done = hud.hp_ratio >= REST_UNTIL
        if hurt or done or now - self._rest_since >= REST_MAX_SECONDS or now - self._enemy_seen_at < REST_CALM_SECONDS:
            self._rest_since = None
            if not done:
                self._no_rest_until = now + REST_COOLDOWN_SECONDS
            return False
        self._rest_hp = max(self._rest_hp, hud.hp_ratio)
        self.state = MicroState.REST
        self.controller.set_movement(0.0, 0.0)
        return True

    def _aim_at_gate(self, now: float) -> None:
        """Faz a exploração preferir o que aproxima da frente do portão, se ele já foi visto."""
        memory, front = self.odometry.memory, self.exit_gate.front()
        if front is not None and memory.attractor is None and now >= self._forget_exit_until:
            distance = math.dist(front, (memory.world_x, memory.world_y))
            logger.info("Portão de saída visto. A frente dele está a %.0f px em linha reta.", distance)
        memory.attractor = front if now >= self._forget_exit_until else None
        memory.attractor_wall = self.exit_gate.wall()

    def _worth_fighting(self, enemies: list[Detection], width: int, now: float) -> list[Detection]:
        """Com o portão já visto, descarta os inimigos que não ameaçam e que levariam para longe da frente dele."""
        memory = self.odometry.memory
        if memory.attractor is None:
            return enemies
        threat = HURT_THREAT_RADIUS if now - self._hurt_at <= HURT_SECONDS else THREAT_RADIUS
        limit = max(memory.remaining(memory.world_x, memory.world_y) + CHASE_DETOUR, GATE_ROOM_RADIUS)
        kept = []
        for enemy in enemies:
            x, y, distance = self._locate(enemy, (width, width * VIEW_H // VIEW_W))
            remaining = memory.remaining(x, y)
            if remaining <= GATE_ROOM_RADIUS and now < self._guard_until:
                self._guard_until = now + GATE_GUARD_SECONDS  # o chefe ainda pode estar vivo
            if distance <= threat or remaining <= limit:
                kept.append(enemy)
        return kept

    def _guard_gate(self, grid: NavGrid, now: float) -> bool:
        """Diante da grade fechada, espera por ali. Devolve se assumiu o frame."""
        memory = self.odometry.memory
        if now >= self._guard_until or memory.attractor is None:
            return False
        x, y = memory.attractor[0] - memory.world_x, memory.attractor[1] - memory.world_y
        direction = (0.0, 0.0)
        if math.hypot(x, y) > self.exit_gate.ARRIVAL_RADIUS:
            self._path = self.navigator.plan_to(grid, (0.5 + x / VIEW_W, 0.5 + y / VIEW_H))
            if self._path is None:
                return False
            direction = self._path.direction
        self.state = MicroState.GO_TO_EXIT
        self._walk(direction, now)
        return True

    def _go_to_exit(
        self,
        shift: CameraShift | None,
        frame_size: tuple[int, int],
        grid: NavGrid,
        rays: list[RayResult],
        now: float,
    ) -> bool:
        """Vai até o portão de saída, se houver caminho pela frente dele. Devolve se assumiu o frame."""
        memory, gate = self.odometry.memory, self.exit_gate
        offset, front = gate.offset(memory), gate.front()
        if offset is None or front is None:
            return False
        if 0.0 < self._guard_until <= now:
            logger.info("Nenhum inimigo diante do portão fechado. Procurando em outro lugar.")
            self._guard_until = 0.0
            self._forget_exit(now)
        if now < self._ignore_exit_until:
            return self._guard_gate(grid, now)

        w, h = frame_size
        facing = gate.is_facing(memory)
        if facing and math.hypot(*offset) <= gate.ARRIVAL_RADIUS:
            direction = (0.0, -1.0)  # no vão: basta seguir em frente
        else:
            x, y = offset if facing else (front[0] - memory.world_x, front[1] - memory.world_y)
            if abs(x) > VIEW_W / 2 or abs(y) > VIEW_H / 2:
                return self._return_to_gate(shift, grid, now)
            target = 0.5 + x / VIEW_W, 0.5 + y / VIEW_H
            path = self.navigator.plan_to(grid, target, clear_radius=SWITCH_CLEAR_RADIUS if facing else 0)
            if path is None and facing:
                path = self.navigator.plan_through(grid, target)
            if path is None:
                return self._return_to_gate(shift, grid, now)
            self._path = path
            self._gate_return = math.inf, now
            norm = math.hypot(x, y) or 1.0
            direction = path.direction if len(path.cells) > 1 else (x / norm, y / norm)
        if self.state != MicroState.GO_TO_EXIT:
            logger.info("Portão de saída com caminho livre. Indo concluir a fase.")
        self.state = MicroState.GO_TO_EXIT
        moving = self._walk(direction, now)
        if facing and math.hypot(*offset) <= GATE_TOUCH_RADIUS and self.state == MicroState.GO_TO_EXIT:
            if self.stuck_detector.update(shift, moving):
                if now >= self._guard_until:
                    logger.info("Portão de saída fechado. Esperando o chefe diante dele.")
                    self._guard_until = now + GATE_GUARD_SECONDS
                self.stuck_detector.reset()
                self._ignore_exit_until = now + GATE_RETRY_SECONDS
                self._exit_failures = 0
                self._gate_node = memory.trail.here
        elif self._spike_wait_expired(now) or self._check_stuck(shift, moving, direction):
            self._fail_exit(now)
        return True

    def _return_to_gate(self, shift: CameraShift | None, grid: NavGrid, now: float) -> bool:
        """Volta pelo rastro ao portão em que já esteve: o chefe pode ter morrido. Devolve se assumiu o frame."""
        memory = self.odometry.memory
        found = None if self._gate_node is None else memory.trail.route_to(self._gate_node)
        if found is None:
            return False
        route, remaining = found
        path = self.navigator.follow_route(grid, [(x - memory.world_x, y - memory.world_y) for x, y in route])
        best, progress_at = self._gate_return
        if math.isinf(best) or remaining < best - BACKTRACK_MIN_PROGRESS:
            self._gate_return = remaining, now
        elif now - progress_at >= BACKTRACK_STALL_SECONDS:
            self._gate_return = math.inf, now
            self._fail_exit(now)
            return False
        if path is None:
            return False
        if self.state != MicroState.GO_TO_EXIT:
            logger.info("Voltando %.0f px até o portão de saída.", remaining)
        self._path = path
        self.state = MicroState.GO_TO_EXIT
        moving = self._walk(path.direction, now)
        if self._spike_wait_expired(now) or self._check_stuck(shift, moving, path.direction):
            self._fail_exit(now)
        return True

    def _fail_exit(self, now: float) -> None:
        self._exit_failures += 1
        self._ignore_exit_until = now + EXIT_RETRY_SECONDS
        if self._exit_failures >= EXIT_MAX_FAILURES:
            logger.info("Não consegui chegar ao portão de saída. Tentando mais tarde.")
            self._forget_exit(now)

    def _forget_exit(self, now: float) -> None:
        self._exit_failures = 0
        self._ignore_exit_until = self._forget_exit_until = now + EXIT_FORGET_SECONDS

    def _walk(self, direction: tuple[float, float], now: float) -> bool:
        """Anda na direção dada, mas para e espera antes de uma placa com os espinhos para cima."""
        memory = self.odometry.memory
        wants_to_move = direction != (0.0, 0.0)
        if wants_to_move:
            direction = self.spikes.keep_off(self.switches.keep_out(direction, memory), memory)
        if not self.spikes.on_plate(memory, margin=self._plate_heading is not None):
            if self._plate_heading is not None:
                self.spikes.finish_crossing()
            self._plate_heading = None
        elif self._plate_heading is None:
            if direction != (0.0, 0.0):
                self._plate_heading = direction
                logger.info("Atravessando os espinhos.")
        elif self.state != MicroState.UNSTUCK:
            # Parar, lutar ou dar meia-volta em cima delas é o pior: termina de sair pelo lado para onde ia
            x, y = self._plate_heading
            if direction == (0.0, 0.0) or direction[0] * x + direction[1] * y < -1e-6:
                direction = self._plate_heading
        if wants_to_move and direction == (0.0, 0.0):
            self.controller.set_movement(0.0, 0.0)
            return True  # como diante de uma parede: sem sair do lugar, conta como travado
        if now < self._peek[1] and self.spikes.blocks(self._peek[0], memory, now) is None:
            self._spike_wait_last_at = now
            self.state = MicroState.WAIT_SPIKES
            self.controller.set_movement(*self._peek[0])
            return False
        route = []
        if self._path is not None and self._grid is not None:
            route = [self.navigator.cell_offset(self._grid, *cell) for cell in self._path.cells[1:]]
        waiting = self._spike_wait_since is not None and now - self._spike_wait_last_at <= 1.0
        patient = not waiting or now - (self._spike_wait_since or now) < THREAT_WAIT_SECONDS
        threats = self._threats if patient else []
        distance = self.spikes.blocks(direction, memory, now, route, threats)
        if distance is None:
            return self.controller.set_movement(*direction)

        if self._spike_wait_since is None or now - self._spike_wait_last_at > 1.0:
            self._spike_wait_since = now
            self._peeks = 0
            logger.info("Espinhos à frente. Esperando recolherem.")
        self._spike_wait_last_at = now
        self.state = MicroState.WAIT_SPIKES
        back = (-direction[0], -direction[1])
        blind = min(self.spikes.blind_for(now), now - max(self._spike_wait_since, self._peek[1]))
        if blind >= BLIND_WAIT_SECONDS:
            side = (0, 1, -1)[self._peeks % 3]
            self._peeks += 1
            self._peek = (back[0] - back[1] * side, back[1] + back[0] * side), now + PEEK_SECONDS
        # Perto demais, o próprio corpo encobre a placa e o estado dela nunca seria lido
        if self.spikes.too_close(distance, direction) and self.spikes.blocks(back, memory, now) is None:
            self.controller.set_movement(*back)
        elif self.spikes.too_far(distance, direction):
            self.controller.set_movement(*direction)
        else:
            self.controller.set_movement(0.0, 0.0)
        return False

    def _spike_wait_expired(self, now: float) -> bool:
        """Esperou SPIKE_WAIT_SECONDS sem os espinhos recolherem?"""
        if self.state != MicroState.WAIT_SPIKES or self._spike_wait_since is None:
            return False
        if now - self._spike_wait_since < SPIKE_WAIT_SECONDS:
            return False
        self._spike_wait_since = None
        logger.info("Espinhos não recolheram. Desistindo deste caminho.")
        return True

    def _collectable_loots(self, loots: list[Detection], frame_size: tuple[int, int], now: float) -> list[Detection]:
        """Loots que ainda vale buscar. Passa a ignorar, até o fim da fase, os que não sumiram."""
        collectable = []
        for loot in loots:
            x, y, distance = self._locate(loot, frame_size)
            if any(math.dist((x, y), ignored) <= IGNORED_LOOT_RADIUS for ignored in self._ignored_loots):
                continue
            track = self._find_loot_track(x, y)
            if track is None:
                # Colado no personagem sem ter sido perseguido: falso positivo
                if distance > VIEW_W * 0.04:
                    collectable.append(loot)
                continue
            track.x, track.y = x, y  # corrige a deriva da odometria enquanto o loot está à vista
            touched = track.contact_at is not None and now - track.contact_at >= LOOT_CONTACT_SECONDS
            if touched or track.stalled_seconds > LOOT_STALL_SECONDS:
                self._ignored_loots.append((x, y))
                self._loot_tracks.remove(track)
                logger.info("Loot em (%.0f, %.0f) não some. Ignorando até o fim da fase.", x, y)
                continue
            collectable.append(loot)
        return collectable

    def _track_loot(self, loot: Detection, frame_size: tuple[int, int], now: float, resumed: bool) -> None:
        """Registra a aproximação ao loot perseguido neste frame."""
        x, y, distance = self._locate(loot, frame_size)
        track = self._find_loot_track(x, y)
        if track is None:
            track = LootTrack(x, y)
            self._loot_tracks.append(track)
        if distance < track.best_distance - LOOT_MIN_PROGRESS:
            track.best_distance = distance
            track.stalled_seconds = 0.0
        elif not resumed:
            # Uma pausa longa entre frames (tela de carregamento) não é tempo de perseguição
            track.stalled_seconds += min(now - self._loot_step_at, 0.5)
        self._loot_step_at = now
        if track.contact_at is None and distance <= LOOT_CONTACT_RADIUS:
            track.contact_at = now

    def _find_loot_track(self, x: float, y: float) -> LootTrack | None:
        track = min(self._loot_tracks, key=lambda t: math.dist((t.x, t.y), (x, y)), default=None)
        if track is None or math.dist((track.x, track.y), (x, y)) > LOOT_MATCH_RADIUS:
            return None
        return track

    def _locate(self, detection: Detection, frame_size: tuple[int, int]) -> tuple[float, float, float]:
        """Posição global da detecção e distância até o personagem, na unidade do espaço global."""
        w, h = frame_size
        scale = VIEW_W / w
        dx = (detection.center[0] - w // 2) * scale
        dy = (detection.center[1] - h // 2) * scale
        memory = self.odometry.memory
        return memory.world_x + dx, memory.world_y + dy, math.hypot(dx, dy)

    def _check_backtrack(self, now: float) -> None:
        """Desiste do ponto de retorno se faz tempo que o personagem não chega mais perto dele."""
        trail = self.odometry.memory.trail
        target, best, progress_at = self._backtrack
        interrupted = now - self._explored_at > INTERRUPTED_SECONDS
        if interrupted or trail.target != target or trail.remaining < best - BACKTRACK_MIN_PROGRESS:
            if trail.target is not None and trail.target != target:
                logger.info("Sem área nova aqui. Voltando %.0f px pelo caminho já andado.", trail.remaining)
            self._backtrack = (trail.target, trail.remaining, now)
        elif target is not None and now - progress_at >= BACKTRACK_STALL_SECONDS:
            logger.info("Não consegui voltar. Desistindo desse ponto.")
            self.odometry.memory.give_up_route()

    def _exploration_stalled(self, now: float) -> bool:
        """Persegue área nova há EXPLORE_STALL_SECONDS sem descobrir nenhum bloco do mapa?"""
        memory = self.odometry.memory
        # Combate e loot interrompem a exploração sem que isso seja falta de progresso
        elapsed = now - self._explored_at
        self._explored_at = now
        if elapsed > INTERRUPTED_SECONDS or memory.discovered != self._discovered:
            self._discovered = memory.discovered
            self._chasing_seconds = 0.0
            return False
        # Soma só o tempo com destino novo. Um destino que pisca de um frame para outro não zera a conta.
        if memory.goal is not None:
            self._chasing_seconds += elapsed
        if self._chasing_seconds < EXPLORE_STALL_SECONDS:
            return False
        self._chasing_seconds = 0.0
        logger.info("Exploração sem progresso. Desistindo do destino atual.")
        return True

    def _steer_to(
        self,
        target: tuple[int, int],
        frame_size: tuple[int, int],
        grid: NavGrid,
        rays: list[RayResult],
        now: float,
        clear_radius: int = 0,
        through: bool = False,
    ) -> tuple[tuple[float, float], bool]:
        """Direção até o alvo pelo A* e se é hora de desistir dele.

        Sem caminho, segue o raio livre mais alinhado, pois a máscara pode ter falhado por alguns
        frames. Se o alvo continuar isolado por ISOLATED_TIMEOUT_SECONDS, sinaliza a desistência.
        """
        w, h = frame_size
        dx, dy, _ = self._vector_to((w // 2, h // 2), target)
        path = self.navigator.plan_to(grid, (target[0] / w, target[1] / h), clear_radius=clear_radius)
        if path is None and through:
            path = self.navigator.plan_through(grid, (target[0] / w, target[1] / h))
        self._path = path
        if path is not None:
            self._isolated_since = None
            # Já na célula do alvo: termina a aproximação em linha reta
            return (path.direction if len(path.cells) > 1 else (dx, dy)), False

        # A contagem sobrevive à manobra de destravamento, mas não a uma pausa maior
        if self._isolated_since is None or now - self._isolated_last_at > INTERRUPTED_SECONDS:
            self._isolated_since = now
        self._isolated_last_at = now
        gave_up = now - self._isolated_since >= ISOLATED_TIMEOUT_SECONDS
        if gave_up:
            self._isolated_since = None
            logger.info("Alvo sem caminho livre. Ignorando temporariamente.")
        return self.navigator.steer((dx, dy), rays), gave_up

    def _trigger_unstuck(self, current_dir: tuple[float, float], perpendicular: bool = False) -> None:
        # 0) Tenta quebrar caixas/barris destrutíveis à frente antes de recuar e contornar
        self.controller.set_movement(*current_dir)
        self.controller.tap("weapon_1")
        now = time.monotonic()
        self._next_attack_at = now + self.attack_cooldown
        self._unstuck_hit_dir = current_dir
        self._unstuck_hit_until = now + UNSTUCK_HIT_SECONDS

        # 1) Recua 0.25s na direção oposta para desencostar da parede
        self._unstuck_back_dir = (-current_dir[0], -current_dir[1])
        self._unstuck_back_until = self._unstuck_hit_until + 0.25

        # 2) Contorna perpendicularmente ao muro (alternando esquerda/direita) ou rotaciona exploração
        if perpendicular:
            px = -current_dir[1] * self._wall_slide_sign
            py = current_dir[0] * self._wall_slide_sign
            self._wall_slide_sign *= -1.0
            self._unstuck_alt_dir = (px, py)
        else:
            self._explore_idx = (self._explore_idx + 1) % len(EXPLORE_DIRECTIONS)
            self._unstuck_alt_dir = EXPLORE_DIRECTIONS[self._explore_idx]

        self._unstuck_phase_until = self._unstuck_hit_until + UNSTUCK_SECONDS
        self._current_heading = self._unstuck_alt_dir
        self.stuck_detector.reset()
        self.stuck_recorder.note_unstuck(now)
        logger.info("Travamento/parede detectado! Contornando na direção (%.2f, %.2f)", *self._unstuck_alt_dir)

    def _check_stuck(
        self,
        shift: CameraShift | None,
        is_moving: bool,
        current_dir: tuple[float, float],
        perpendicular: bool = False,
    ) -> bool:
        if self.stuck_detector.update(shift, is_moving):
            self.odometry.memory.note_bump(current_dir)
            self._trigger_unstuck(current_dir, perpendicular=perpendicular)
            return True
        return False

    @staticmethod
    def _nearest(origin: tuple[int, int], items: list[Detection]) -> Detection:
        return min(items, key=lambda d: math.hypot(d.center[0] - origin[0], d.center[1] - origin[1]))

    @staticmethod
    def _vector_to(origin: tuple[int, int], target: tuple[int, int]) -> tuple[float, float, float]:
        vx = target[0] - origin[0]
        vy = target[1] - origin[1]
        dist = math.hypot(vx, vy) or 1.0
        return vx / dist, vy / dist, dist

    @staticmethod
    def _away_from_enemies(origin: tuple[int, int], enemies: list[Detection]) -> tuple[float, float]:
        avg_x = sum(e.center[0] for e in enemies) / len(enemies)
        avg_y = sum(e.center[1] for e in enemies) / len(enemies)
        vx = origin[0] - avg_x
        vy = origin[1] - avg_y
        dist = math.hypot(vx, vy) or 1.0
        return vx / dist, vy / dist
