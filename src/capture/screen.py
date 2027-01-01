import logging
import threading
import time
from typing import Any, Callable, Optional
import numpy as np

from src.capture import windows
from src.capture.background import BackgroundGrabber
from src.capture.chooser import choose_window, describe_window
from src.capture.windows import WindowInfo, WindowRegion, fit_game_area

__all__ = ["ScreenCapture", "WindowRegion", "fit_game_area"]

logger = logging.getLogger(__name__)

# Sem frame novo do dxcam neste prazo (tela parada), o mss captura no lugar
_DXCAM_FRAME_TIMEOUT = 0.1


def find_dxcam_output(dxcam: Any, monitor: windows.Monitor) -> Optional[tuple[int, int]]:
    """Índices (placa, saída) do monitor no dxcam, ou None se ele não o conhece.

    O dxcam lista as saídas uma vez só. Comparar também a posição descarta uma lista desatualizada,
    que capturaria outra parte da tela depois de uma mudança nos monitores.
    """
    # O dxcam só publica a lista como texto, sem a posição das saídas
    for device_idx, outputs in enumerate(getattr(dxcam, "__factory").outputs):
        for output_idx, output in enumerate(outputs):
            output.update_desc()
            rect = output.desc.DesktopCoordinates
            region = WindowRegion(rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top)
            if output.devicename == monitor.device and region == monitor.region:
                return device_idx, output_idx
    return None


class ScreenCapture:
    """Acompanha a janela do jogo e captura frames via dxcam (GPU/DXGI), com o mss como reserva.

    Com background, a imagem vem da própria janela, que pode estar sem foco e coberta por outras.
    """

    def __init__(
        self,
        window_title: str,
        process_name: Optional[str] = None,
        backend: str = "dxcam",
        target_fps: int = 60,
        choose_from_all: bool = False,
        stop_event: Optional[threading.Event] = None,
        chooser: Callable[[list[WindowInfo], Optional[threading.Event]], WindowInfo] = choose_window,
        background: bool = False,
    ) -> None:
        self.window_title = window_title
        self.process_name = process_name
        self.backend = backend.lower()
        self.target_fps = target_fps
        self.choose_from_all = choose_from_all
        self._stop_event = stop_event
        self._chooser = chooser
        self.background = background
        self._grabber: Optional[BackgroundGrabber] = None
        self._window: Optional[WindowInfo] = None
        self._picked_from_all: Optional[WindowInfo] = None
        self._region: Optional[WindowRegion] = None
        self._cam: Any = None
        self._cam_output: Optional[tuple[int, int]] = None
        self._cam_region: Optional[WindowRegion] = None
        self._dxcam_failed_region: Optional[WindowRegion] = None
        self._sct: Any = None
        self._waiting_logged = False
        windows.enable_dpi_awareness()

    @classmethod
    def from_config(
        cls,
        win_cfg: dict[str, Any],
        target_fps: int,
        choose_from_all: bool = False,
        stop_event: Optional[threading.Event] = None,
    ) -> "ScreenCapture":
        return cls(
            window_title=win_cfg["title"],
            process_name=win_cfg.get("process_name"),
            backend=win_cfg.get("capture_backend", "dxcam"),
            target_fps=target_fps,
            choose_from_all=choose_from_all,
            stop_event=stop_event,
            background=bool(win_cfg.get("background", False)),
        )

    def _search(self) -> Optional[WindowInfo]:
        """Procura a janela do jogo e pergunta quando há mais de uma possível."""
        found = windows.list_windows()

        if self.choose_from_all:
            previous = self._picked_from_all
            if previous is None:
                options = [w for w in found if w.title and not w.is_tool]
            else:
                options = [w for w in found if w.process_name.lower() == previous.process_name.lower()]
                same_title = [w for w in options if w.title == previous.title]
                if len(same_title) == 1:
                    return same_title[0]
                # Outra janela do mesmo programa pode não ser o jogo: só entra com a confirmação do usuário
            if not options:
                return None
            self._picked_from_all = self._chooser(options, self._stop_event)
            return self._picked_from_all

        matches = []
        if self.process_name:
            matches = [w for w in found if w.process_name.lower() == self.process_name.lower()]
        if not matches:
            # Título completo: um trecho casaria com a aba do navegador aberta na página do jogo
            title = self.window_title.strip().lower()
            matches = [w for w in found if w.title.strip().lower() == title]
        if len(matches) > 1:
            return self._chooser(matches, self._stop_event)
        return matches[0] if matches else None

    def locate_window(self) -> Optional[WindowRegion]:
        """Procura a janela do jogo, perguntando ao usuário se for preciso."""
        self._window = self._search()
        if self._window is None:
            if not self._waiting_logged:
                logger.info("Aguardando a janela do jogo (%s)...", self.process_name or self.window_title)
                self._waiting_logged = True
        else:
            self._waiting_logged = False
            logger.info("Janela do jogo: %s", describe_window(self._window))
        self._region = self._read_region()
        return self._region

    def _read_region(self) -> Optional[WindowRegion]:
        """Área do jogo agora, ou None se a janela está minimizada ou fechada."""
        if self._window is None or not windows.window_exists(self._window.hwnd, self._window.pid):
            return None
        region = windows.client_region(self._window.hwnd)
        return fit_game_area(region) if region else None

    def is_window_focused(self) -> bool:
        """Retorna True se a janela do jogo está em primeiro plano (foco ativo)."""
        return self._window is not None and windows.foreground_window() == self._window.hwnd

    def accepts_input(self) -> bool:
        """Retorna True se os comandos do bot chegariam ao jogo agora."""
        return self._region is not None if self.background else self.is_window_focused()

    def target_window(self) -> Optional[int]:
        """Identificador da janela do jogo, ou None se ela foi fechada."""
        if self._window is None or not windows.window_exists(self._window.hwnd, self._window.pid):
            return None
        return self._window.hwnd

    def click_blocker(self, region: WindowRegion, x: int, y: int) -> Optional[str]:
        """Motivo para não clicar em (x, y), calculado sobre `region`, ou None se o clique é seguro."""
        if self._window is None or self._read_region() != region:
            return "a janela do jogo mudou de lugar ou foi fechada"
        if not region.contains(x, y):
            return "o ponto está fora da janela do jogo"
        if self.background:
            return None  # o clique vai direto para a janela, coberta ou não
        if not self.is_window_focused():
            return "a janela do jogo está sem foco"
        if windows.top_window_at(x, y) != self._window.hwnd:
            return "outra janela está por cima do ponto"
        return None

    def _start_dxcam(self, region: WindowRegion) -> bool:
        assert self._window is not None
        try:
            import dxcam

            monitor = windows.window_monitor(self._window.hwnd)
            # O dxcam captura um monitor só; cortar a região desalinharia o frame e os cliques
            if monitor is None or not monitor.region.encloses(region):
                logger.info("Janela fora dos limites de um único monitor; usando mss.")
                return False
            output = find_dxcam_output(dxcam, monitor)
            if output is None:
                logger.info("O dxcam não encontrou o monitor %s; usando mss.", monitor.device)
                return False

            if self._cam is not None and self._cam_output == output:
                self._cam.stop()
            else:
                self._release_dxcam()
                self._cam = dxcam.create(device_idx=output[0], output_idx=output[1], output_color="BGR")
                self._cam_output = output

            left, top = region.left - monitor.region.left, region.top - monitor.region.top
            self._cam.start(
                region=(left, top, left + region.width, top + region.height),
                target_fps=self.target_fps,
                video_mode=True,
            )
            self._cam_region = region
            logger.info("Capturando %s com dxcam.", monitor.device)
            return True
        except Exception as exc:
            logger.warning("Falha ao iniciar dxcam (%s); usando mss.", exc)
            return False

    def _release_dxcam(self) -> None:
        cam, self._cam, self._cam_output, self._cam_region = self._cam, None, None, None
        if cam is None:
            return
        try:
            cam.release()
        except Exception as exc:
            logger.warning("Falha ao encerrar o dxcam: %s", exc)

    def _grab_dxcam(self, region: WindowRegion) -> Optional[np.ndarray]:
        if self._dxcam_failed_region == region:
            return None  # só tenta de novo quando a janela mudar
        started = self._cam_region == region
        if not (self._cam.is_capturing if started else self._start_dxcam(region)):
            self._release_dxcam()
            self._dxcam_failed_region = region
            return None
        self._dxcam_failed_region = None

        # get_latest_frame() esperaria para sempre com a tela parada, e o F12 não seria atendido
        deadline = time.monotonic() + _DXCAM_FRAME_TIMEOUT
        while True:
            frame = self._cam.grab()
            if frame is not None or time.monotonic() >= deadline:
                return frame
            time.sleep(0.002)

    def _grab_mss(self, region: WindowRegion) -> Optional[np.ndarray]:
        import mss
        from mss.exception import ScreenShotError

        if self._sct is None:
            self._sct = mss.MSS()
        monitor = {"left": region.left, "top": region.top, "width": region.width, "height": region.height}
        try:
            raw = np.asarray(self._sct.grab(monitor))
        except ScreenShotError as exc:
            logger.warning("Falha na captura com mss: %s", exc)
            self._sct.close()
            self._sct = None
            return None
        return np.ascontiguousarray(raw[:, :, :3])

    def grab(self) -> Optional[np.ndarray]:
        """Captura um frame BGR da área do jogo, na posição atual da janela.

        Quando a janela é fechada, devolve None antes de procurar outra: a procura pode ficar parada
        esperando a escolha no terminal, e quem chama precisa soltar as teclas antes disso.
        """
        if self._window is None:
            self.locate_window()
        elif windows.window_exists(self._window.hwnd, self._window.pid):
            self._region = self._read_region()
        else:
            logger.warning("A janela do jogo foi fechada.")
            self._window = self._region = None
            self._release_dxcam()
            self._release_grabber()
            return None

        if self._region is None:
            return None
        if self.background:
            return self._grab_background()
        frame = self._grab_dxcam(self._region) if self.backend == "dxcam" else None
        return frame if frame is not None else self._grab_mss(self._region)

    def _grab_background(self) -> Optional[np.ndarray]:
        assert self._window is not None
        if self._grabber is None or self._grabber.hwnd != self._window.hwnd:
            self._release_grabber()
            self._grabber = BackgroundGrabber(self._window.hwnd)
        shot = self._grabber.grab()
        if shot is None:
            return None
        # A posição de quando o frame foi tirado: se a janela mudou depois, o click_blocker recusa o clique
        frame, self._region = shot
        return frame

    def _release_grabber(self) -> None:
        if self._grabber is not None:
            self._grabber.close()
            self._grabber = None

    def close(self) -> None:
        self._release_dxcam()
        self._release_grabber()
        if self._sct is not None:
            self._sct.close()
            self._sct = None

    @property
    def region(self) -> Optional[WindowRegion]:
        return self._region
