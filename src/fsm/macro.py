import logging
import time
from typing import Any
import numpy as np

from src.capture.screen import WindowRegion
from src.fsm.micro import MicroFSM
from src.fsm.states import MacroState, SessionMetrics
from src.input.controller import InputController
from src.vision.detector import ObjectDetector
from src.vision.hud import HudReader
from src.vision.screens import GameScreen, ScreenDetector

logger = logging.getLogger(__name__)


class MacroFSM:
    """Controla o ciclo fora de combate: cidade, escolha/regressão de dungeon, derrota e vitória."""

    def __init__(
        self,
        config: dict[str, Any],
        screen_detector: ScreenDetector,
        hud_reader: HudReader,
        object_detector: ObjectDetector,
        controller: InputController,
    ) -> None:
        self.config = config
        self.screen_detector = screen_detector
        self.hud_reader = hud_reader
        self.controller = controller
        self.micro = MicroFSM(config, object_detector, controller)

        prog = config["progression"]
        self.dungeon_nodes: list[dict[str, Any]] = config["dungeons"]["nodes"]
        self.max_consecutive_deaths: int = prog["max_consecutive_deaths"]
        self.wins_before_retry_higher: int = prog["wins_before_retry_higher"]
        self.max_run_duration: float = prog["max_run_duration_seconds"]

        self.metrics = SessionMetrics(dungeon_index=prog["start_dungeon_index"])
        self.state = MacroState.IDLE

    def step(self, frame: np.ndarray, region: WindowRegion) -> None:
        screen = self.screen_detector.detect_screen(frame)

        if screen == GameScreen.TOWN:
            self._handle_town(frame, region)
        elif screen == GameScreen.WORLD_MAP:
            self._handle_world_map(region)
        elif screen == GameScreen.DUNGEON_CONFIRM:
            self._handle_dungeon_confirm(frame, region)
        elif screen == GameScreen.KNOCKED_OUT:
            self._handle_defeat(frame, region)
        elif screen == GameScreen.VICTORY:
            self._handle_victory(frame, region)
        elif screen == GameScreen.IN_DUNGEON:
            self._handle_in_dungeon(frame)

    def _handle_town(self, frame: np.ndarray, region: WindowRegion) -> None:
        self.state = MacroState.TOWN
        self.controller.release_all()
        battle_btn = self.screen_detector.find_template(frame, "town_battle_btn")
        if battle_btn:
            self.controller.click_pixel(region, battle_btn[0], battle_btn[1])
            time.sleep(0.5)

    def _handle_world_map(self, region: WindowRegion) -> None:
        self.state = MacroState.SELECT_DUNGEON
        self.controller.release_all()
        node = self.dungeon_nodes[self.metrics.dungeon_index]
        nx, ny = node["map_pos"]
        logger.info("Selecionando dungeon [%d]: %s", self.metrics.dungeon_index, node["name"])
        self.controller.click_normalized(region, nx, ny)
        time.sleep(0.5)

    def _handle_dungeon_confirm(self, frame: np.ndarray, region: WindowRegion) -> None:
        self.state = MacroState.CONFIRM_SOLO_AND_START
        self.controller.release_all()

        # Garante modo solo: marca 'PLAY WITH FRIENDS ONLY' clicando no checkbox à direita
        unchecked = self.screen_detector.find_template(
            frame,
            "friends_only_unchecked",
            threshold=0.90,
            anchor=(0.93, 0.5),
        )
        if unchecked:
            logger.info("Marcando PLAY WITH FRIENDS ONLY")
            self.controller.click_pixel(region, unchecked[0], unchecked[1])
            time.sleep(0.3)
            return

        battle_btn = self.screen_detector.find_template(frame, "dungeon_confirm_battle")
        if battle_btn:
            self.metrics.run_started_at = time.monotonic()
            self.controller.click_pixel(region, battle_btn[0], battle_btn[1])
            time.sleep(1.0)

    def _handle_in_dungeon(self, frame: np.ndarray) -> None:
        self.state = MacroState.RUNNING_DUNGEON
        hud = self.hud_reader.read(frame)
        self.micro.step(frame, hud)

    def _handle_defeat(self, frame: np.ndarray, region: WindowRegion) -> None:
        self.state = MacroState.HANDLE_DEFEAT
        self.controller.release_all()

        exit_btn = self.screen_detector.find_template(frame, "exit_to_town_btn", threshold=0.92)
        if not exit_btn:
            return

        self.metrics.total_deaths += 1
        self.metrics.consecutive_deaths += 1
        self.metrics.consecutive_wins = 0

        if self.metrics.consecutive_deaths >= self.max_consecutive_deaths and self.metrics.dungeon_index > 0:
            self.metrics.dungeon_index -= 1
            self.metrics.consecutive_deaths = 0
            logger.warning(
                "Mortes consecutivas atingidas. Recuando para dungeon [%d]: %s",
                self.metrics.dungeon_index,
                self.dungeon_nodes[self.metrics.dungeon_index]["name"],
            )

        # Nunca clicar em USE (revive bomb) ou gemas; sempre sair para a cidade
        self.controller.click_pixel(region, exit_btn[0], exit_btn[1])
        time.sleep(1.0)

    def _handle_victory(self, frame: np.ndarray, region: WindowRegion) -> None:
        self.state = MacroState.HANDLE_VICTORY
        self.controller.release_all()

        self.metrics.total_wins += 1
        self.metrics.consecutive_wins += 1
        self.metrics.consecutive_deaths = 0

        if (
            self.metrics.consecutive_wins >= self.wins_before_retry_higher
            and self.metrics.dungeon_index < len(self.dungeon_nodes) - 1
        ):
            self.metrics.dungeon_index += 1
            self.metrics.consecutive_wins = 0
            logger.info(
                "Farm consistente atingido. Avançando para dungeon [%d]: %s",
                self.metrics.dungeon_index,
                self.dungeon_nodes[self.metrics.dungeon_index]["name"],
            )

        continue_btn = self.screen_detector.find_template(frame, "victory_continue_btn")
        if continue_btn:
            self.controller.click_pixel(region, continue_btn[0], continue_btn[1])
            time.sleep(1.0)
