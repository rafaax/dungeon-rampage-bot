from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional


class MacroState(Enum):
    IDLE = auto()
    TOWN = auto()
    SELECT_DUNGEON = auto()
    CONFIRM_SOLO_AND_START = auto()
    RUNNING_DUNGEON = auto()
    HANDLE_DEFEAT = auto()
    HANDLE_VICTORY = auto()


class MicroState(Enum):
    EXPLORE = auto()
    CHASE = auto()
    COMBAT = auto()
    RETREAT_AND_HEAL = auto()
    STEP_ON_SWITCH = auto()
    COLLECT_LOOT = auto()
    UNSTUCK = auto()
    REST = auto()  # parado longe de perigo até recuperar parte da vida
    GO_TO_EXIT = auto()  # indo ao portão que conclui a fase
    WAIT_SPIKES = auto()  # parado antes de uma placa, até os espinhos recolherem
    BREAK_BARRIER = auto()  # abrindo passagem por obstáculos quebráveis que fecham o caminho


@dataclass
class SessionMetrics:
    dungeon_index: int = 0
    consecutive_deaths: int = 0
    consecutive_wins: int = 0
    total_wins: int = 0
    total_deaths: int = 0
    farming_mode: bool = False
    run_started_at: Optional[float] = None
