"""Limite da sessão: parar depois de um número de partidas ou de um tempo, sem abandonar a partida em curso."""

import logging
import time
from typing import Optional

logger = logging.getLogger(__name__)

# Prazos depois do limite, para um personagem preso ou uma tela desconhecida não segurar o bot para sempre
FINISH_RUN_SECONDS = 600.0
BACK_TO_TOWN_SECONDS = 60.0


class SessionLimit:
    """Sem max_runs nem max_seconds, a sessão só termina pelo kill switch."""

    def __init__(self, max_runs: Optional[int] = None, max_seconds: Optional[float] = None) -> None:
        self.max_runs = max_runs
        self.max_seconds = max_seconds
        self.runs = 0
        self.done = False
        self._started_at = time.monotonic()
        self._deadline: Optional[float] = None  # só existe depois de o limite ser atingido
        self._run_counted = False

    @property
    def reached(self) -> bool:
        """O limite foi atingido: terminar a partida em curso e não começar outra."""
        return self._deadline is not None

    def run_finished(self) -> None:
        """Chamado em toda tela de resultado. A mesma partida só conta uma vez."""
        if self._run_counted:
            return
        self._run_counted = True
        self.runs += 1
        now = time.monotonic()
        if self.max_runs is not None and self.runs >= self.max_runs and not self.reached:
            logger.info("Limite de %d partida(s) atingido. Voltando à cidade para parar.", self.max_runs)
            self._deadline = now + BACK_TO_TOWN_SECONDS
        elif self._deadline is not None:
            self._deadline = min(self._deadline, now + BACK_TO_TOWN_SECONDS)

    def expect_run(self) -> None:
        """O resultado foi dispensado ou o bot está nos menus: o próximo resultado é de outra partida."""
        self._run_counted = False

    def in_menus(self) -> None:
        """Nenhuma partida em curso: se o limite já foi atingido, a sessão termina aqui."""
        if self.reached and not self.done:
            self.done = True
            logger.info("Sessão encerrada fora das fases, com %d partida(s).", self.runs)

    def tick(self) -> bool:
        """Chamado a cada volta do loop, mesmo sem imagem do jogo. Devolve True quando é hora de parar."""
        now = time.monotonic()
        if self.max_seconds is not None and not self.reached and now - self._started_at >= self.max_seconds:
            logger.info("Limite de tempo atingido. Terminando a partida em curso, se houver.")
            self._deadline = now + FINISH_RUN_SECONDS
        if self._deadline is not None and not self.done and now >= self._deadline:
            self.done = True
            logger.warning("O bot não conseguiu voltar à cidade a tempo. Parando onde está.")
        return self.done
