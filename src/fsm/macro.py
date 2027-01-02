import logging
import time
from typing import Any
import numpy as np

from src.capture.screen import WindowRegion
from src.fsm.micro import MicroFSM
from src.fsm.session import SessionLimit
from src.fsm.states import MacroState, SessionMetrics
from src.input.controller import InputController
from src.tools.run_recorder import RunRecorder
from src.vision.detector import ObjectDetector
from src.vision.floor import Segmenter
from src.vision.hud import HudReader
from src.vision.screens import GameScreen, ScreenDetector

logger = logging.getLogger(__name__)

MENUS = (GameScreen.TOWN, GameScreen.WORLD_MAP, GameScreen.DUNGEON_CONFIRM)

# Alguns botões demoram a aparecer ou a ficar verdes: só depois disto a falta deles é um problema
MISSING_BUTTON_SECONDS = 5.0
MISSING_BUTTON_REPEAT_SECONDS = 60.0


class MacroFSM:
    """Controla o ciclo fora de combate: cidade, escolha/regressão de dungeon, derrota e vitória."""

    def __init__(
        self,
        config: dict[str, Any],
        screen_detector: ScreenDetector,
        hud_reader: HudReader,
        object_detector: ObjectDetector,
        controller: InputController,
        macro_only: bool = False,
        floor_segmenter: Segmenter | None = None,
        recorder: RunRecorder | None = None,
        limit: SessionLimit | None = None,
    ) -> None:
        self.config = config
        self.screen_detector = screen_detector
        self.hud_reader = hud_reader
        self.controller = controller
        self.macro_only = macro_only
        self.recorder = recorder or RunRecorder(enabled=False)
        self.limit = limit or SessionLimit()
        self.micro = MicroFSM(
            config,
            object_detector,
            controller,
            screen_detector=screen_detector,
            floor_segmenter=floor_segmenter,
            recorder=self.recorder,
        )

        prog = config["progression"]
        self.dungeon_nodes: list[dict[str, Any]] = config["dungeons"]["nodes"]
        self.max_consecutive_deaths: int = prog["max_consecutive_deaths"]
        self.wins_before_retry_higher: int = prog["wins_before_retry_higher"]
        self.max_run_duration: float = prog["max_run_duration_seconds"]

        self.metrics = SessionMetrics(dungeon_index=prog["start_dungeon_index"])
        self.state = MacroState.IDLE
        self._next_action_at: float = 0.0
        self._outcome_recorded: bool = False
        self._screen = GameScreen.UNKNOWN
        self._warn_missing_at: dict[str, float] = {}  # botões procurados e não achados na tela atual

    def _can_act(self) -> bool:
        return time.monotonic() >= self._next_action_at

    def _set_cooldown(self, seconds: float) -> None:
        self._next_action_at = time.monotonic() + seconds

    def _find_button(
        self,
        frame: np.ndarray,
        name: str,
        threshold: float | None = None,
        anchor: tuple[float, float] = (0.5, 0.5),
    ) -> tuple[int, int, float] | None:
        """Procura um botão da tela atual e avisa no log se ele continua faltando."""
        button = self.screen_detector.find_template(frame, name, threshold=threshold, anchor=anchor)
        now = time.monotonic()
        if button is not None:
            self._warn_missing_at.pop(name, None)
        elif now >= self._warn_missing_at.setdefault(name, now + MISSING_BUTTON_SECONDS):
            self._warn_missing_at[name] = now + MISSING_BUTTON_REPEAT_SECONDS
            closest = self.screen_detector.find_template(frame, name, threshold=-1.0)
            logger.warning(
                "%s -> botão '%s' não encontrado. O bot está parado nesta tela (semelhança %.2f, mínimo %.2f).",
                self._screen.name,
                name,
                closest[2] if closest else 0.0,
                self.screen_detector.threshold if threshold is None else threshold,
            )
        return button

    def step(self, frame: np.ndarray, region: WindowRegion) -> GameScreen:
        self.controller.release_due()
        screen = self.screen_detector.detect_screen(frame)
        if screen != self._screen:
            self._screen = screen
            self._warn_missing_at.clear()
        self.recorder.before_step(screen, self.dungeon_nodes[self.metrics.dungeon_index]["name"])

        if screen in MENUS and self._stop_in_menus():
            pass
        elif screen == GameScreen.TOWN:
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

        self.recorder.after_step(screen)
        return screen

    def _stop_in_menus(self) -> bool:
        """Com o limite da sessão atingido, não clica em mais nada. Devolve False se o bot deve seguir."""
        self.limit.expect_run()
        if not self.limit.reached:
            return False
        self.controller.release_all()
        # Logo depois de um clique, a fase escolhida ainda pode estar abrindo
        if self._can_act():
            self.limit.in_menus()
        return True

    def _handle_town(self, frame: np.ndarray, region: WindowRegion) -> None:
        self.state = MacroState.TOWN
        self._outcome_recorded = False
        self.micro.reset_run()
        self.controller.release_all()
        if not self._can_act():
            return
        battle_btn = self._find_button(frame, "town_battle_btn")
        if battle_btn:
            logger.info("TOWN -> clicando em BATTLE!")
            self.controller.click_pixel(region, battle_btn[0], battle_btn[1])
            self._set_cooldown(1.2)

    def _handle_world_map(self, region: WindowRegion) -> None:
        self.state = MacroState.SELECT_DUNGEON
        self._outcome_recorded = False
        self.micro.reset_run()
        self.controller.release_all()
        if not self._can_act():
            return
        node = self.dungeon_nodes[self.metrics.dungeon_index]
        nx, ny = node["map_pos"]
        logger.info("WORLD_MAP -> selecionando dungeon [%d]: %s", self.metrics.dungeon_index, node["name"])
        self.controller.click_normalized(region, nx, ny)
        self._set_cooldown(1.0)

    @staticmethod
    def _is_checkbox_checked(frame: np.ndarray, cx: int, cy: int) -> bool:
        """Verifica se há pixels claros (checkmark) dentro da caixa de seleção."""
        import cv2

        h, w = frame.shape[:2]
        r = max(4, int(0.008 * h))
        y1, y2 = max(0, cy - r), min(h, cy + r)
        x1, x2 = max(0, cx - r), min(w, cx + r)
        patch = frame[y1:y2, x1:x2]
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        return float((hsv[:, :, 2] > 150).mean()) > 0.05

    def _handle_dungeon_confirm(self, frame: np.ndarray, region: WindowRegion) -> None:
        self.state = MacroState.CONFIRM_SOLO_AND_START
        self.micro.reset_run()
        self.controller.release_all()
        if not self._can_act():
            return

        # Garante modo solo: localiza o checkbox de 'PLAY WITH FRIENDS ONLY' e verifica se está marcado
        checkbox = self._find_button(
            frame,
            "friends_only_unchecked",
            threshold=0.75,
            anchor=(0.93, 0.5),
        )
        if checkbox is None:
            return  # sem ver a caixa, não há como garantir o modo solo
        if not self._is_checkbox_checked(frame, checkbox[0], checkbox[1]):
            logger.info("DUNGEON_CONFIRM -> marcando PLAY WITH FRIENDS ONLY")
            self.controller.click_pixel(region, checkbox[0], checkbox[1])
            self._set_cooldown(0.6)
            return

        battle_btn = self._find_button(frame, "dungeon_confirm_battle")
        if battle_btn:
            logger.info("DUNGEON_CONFIRM -> iniciando dungeon solo (BATTLE)")
            self.metrics.run_started_at = time.monotonic()
            self._outcome_recorded = False
            self.controller.click_pixel(region, battle_btn[0], battle_btn[1])
            self._set_cooldown(2.0)

    def _handle_in_dungeon(self, frame: np.ndarray) -> None:
        self.state = MacroState.RUNNING_DUNGEON
        self._outcome_recorded = False
        hud = self.hud_reader.read(frame)
        if self.macro_only:
            return
        self.micro.step(frame, hud)

    def _handle_defeat(self, frame: np.ndarray, region: WindowRegion) -> None:
        if not self._outcome_recorded:
            self.limit.run_finished()
        self.state = MacroState.HANDLE_DEFEAT
        self.micro.reset_run()
        self.controller.release_all()

        if not self._outcome_recorded:
            self._outcome_recorded = True
            self.metrics.total_deaths += 1
            self.metrics.consecutive_deaths += 1
            self.metrics.consecutive_wins = 0
            logger.warning(
                "KNOCKED_OUT -> derrota registrada (seguidas: %d/%d)",
                self.metrics.consecutive_deaths,
                self.max_consecutive_deaths,
            )

            if self.metrics.consecutive_deaths >= self.max_consecutive_deaths and self.metrics.dungeon_index > 0:
                self.metrics.dungeon_index -= 1
                self.metrics.consecutive_deaths = 0
                self.metrics.farming_mode = True
                logger.warning(
                    "Mortes consecutivas atingidas. Entrando em modo farm na dungeon [%d]: %s",
                    self.metrics.dungeon_index,
                    self.dungeon_nodes[self.metrics.dungeon_index]["name"],
                )

        if not self._can_act():
            return

        # Nunca clicar em USE (revive bomb) ou gemas; sempre aguardar EXIT TO TOWN ficar verde
        exit_btn = self._find_button(frame, "exit_to_town_btn", threshold=0.92)
        if exit_btn:
            logger.info("KNOCKED_OUT -> clicando em EXIT TO TOWN")
            self.controller.click_pixel(region, exit_btn[0], exit_btn[1])
            self._set_cooldown(2.0)

    def _handle_victory(self, frame: np.ndarray, region: WindowRegion) -> None:
        if not self._outcome_recorded:
            self.limit.run_finished()
        self.state = MacroState.HANDLE_VICTORY
        self.micro.reset_run()
        self.controller.release_all()

        if not self._outcome_recorded:
            self._outcome_recorded = True
            self.metrics.total_wins += 1
            self.metrics.consecutive_wins += 1
            self.metrics.consecutive_deaths = 0
            logger.info(
                "VICTORY -> vitória registrada (seguidas: %d/%d | farm=%s)",
                self.metrics.consecutive_wins,
                self.wins_before_retry_higher,
                self.metrics.farming_mode,
            )

            if self.metrics.farming_mode and self.metrics.consecutive_wins >= self.wins_before_retry_higher:
                self.metrics.farming_mode = False
                self.metrics.consecutive_wins = 0
                logger.info("Meta de farm atingida. Pronto para avançar de dungeon via NEXT.")

        if not self._can_act():
            return

        # Só age quando a tela de resumo pós-vitória (com botão NEXT) estiver visível
        continue_btn = self._find_button(frame, "victory_continue_btn", threshold=0.75)
        if not continue_btn:
            return

        if self.metrics.farming_mode or self.limit.reached:
            reason = "fim da sessão" if self.limit.reached else "modo farm"
            logger.info("VICTORY (%s) -> pressionando ESC para voltar sem avançar de dungeon", reason)
            self.controller.press("esc")
            self.recorder.expect_run()
            self.limit.expect_run()
            self._set_cooldown(1.5)
        else:
            next_index = min(self.metrics.dungeon_index + 1, len(self.dungeon_nodes) - 1)
            logger.info(
                "VICTORY -> clicando em NEXT para avançar para dungeon [%d]: %s",
                next_index,
                self.dungeon_nodes[next_index]["name"],
            )
            # Clique recusado é repetido depois: avançar o índice aqui pularia uma fase
            if self.controller.click_pixel(region, continue_btn[0], continue_btn[1]):
                self.metrics.dungeon_index = next_index
                self.recorder.expect_run()
                self.limit.expect_run()
            self._set_cooldown(2.0)
