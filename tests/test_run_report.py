"""Resumo e tabela das partidas, a partir de registros montados à mão."""

from pathlib import Path
import json
import sys
from typing import Any

import pytest

from src.tools import run_report
from src.tools.run_report import DEFEAT, INTERRUPTED, VICTORY, format_run, format_table, summarize

STEP = 0.05


class Run:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self.t = 0.0

    def add(self, seconds: float, speed: float = 0.0, **fields: Any) -> "Run":
        last = self.records[-1] if self.records else {"pos": [0, 0]}
        x = last["pos"][0]
        for i in range(round(seconds / STEP)):
            self.t += STEP
            self.records.append({
                "t": round(self.t, 3), "state": "EXPLORE", "pos": [round(x + speed * STEP * (i + 1)), 0],
                "hp": 1.0, "enemies": [], "spikes": [], "fire": [], "grid": "modelo", "discovered": len(self.records),
                "ms": 10.0,
            } | fields)
        return self

    def summary(self, result: str = VICTORY, **info: Any) -> dict[str, Any]:
        return summarize({"result": result, "reason": "", "duration": self.t, "dungeon": "1-1"} | info, self.records)


def causes(summary: dict[str, Any], stuck: bool = True) -> list[str]:
    return [s["cause"] for s in summary["stalls"] if s["stuck"] == stuck]


def test_tempo_por_estado_e_pausa_sem_dados() -> None:
    run = Run().add(2, speed=150).add(3, speed=150, state="CHASE")
    run.t += 10  # jogo sem foco
    summary = run.add(1, speed=150).summary()
    assert summary["states"] == pytest.approx({"CHASE": 3.0, "EXPLORE": 2.9}, abs=0.06)
    assert summary["no_data"] == pytest.approx(10.1, abs=0.1)
    assert summary["stalls"] == []


def test_parado_explorando_e_travamento_com_lugar_e_duracao() -> None:
    summary = Run().add(2, speed=150).add(6).add(2, speed=150).summary()
    (stall,) = summary["stalls"]
    assert stall["cause"] == "parado explorando" and stall["stuck"]
    assert stall["end"] - stall["start"] == pytest.approx(6.5, abs=0.6)
    assert stall["pos"][0] == pytest.approx(300, abs=80)


@pytest.mark.parametrize("state, seconds, stuck", [
    ("REST", 30, False), ("COMBAT", 8, False), ("COMBAT", 25, True), ("WAIT_SPIKES", 5, False), ("WAIT_SPIKES", 9, True),
])
def test_parada_normal_nao_conta_como_travamento(state: str, seconds: float, stuck: bool) -> None:
    (stall,) = Run().add(seconds, state=state).summary()["stalls"]
    assert stall["stuck"] is stuck


def test_destravamentos_seguidos_contam_uma_vez() -> None:
    run = Run()
    for _ in range(4):
        run.add(0.6, state="CHASE").add(1.65, speed=150, state="UNSTUCK")
    summary = run.summary()
    assert causes(summary) == ["batendo em obstáculo indo até inimigo"]
    assert summary["unstucks"] == {"indo até inimigo": 4}


def test_andar_sem_achar_area_nova() -> None:
    assert causes(Run().add(25, speed=150, discovered=7).summary()) == ["andando sem achar área nova"]


@pytest.mark.parametrize("around, cause", [
    ({"enemies": [[100, 0, 0.9, 1]]}, "inimigos"),
    ({"enemies": [[100, 0, 0.9, 0]]}, "inimigo ignorado"),
    ({"enemies": [[10, 0, 0.6, 0]]}, "desconhecida"),  # o próprio personagem
    ({"enemies": [[500, 0, 0.9, 1]]}, "inimigo distante"),
    ({"spikes": [[0, 25, "?"]]}, "espinhos"),
    ({"spikes": [[0, 25, "down"]]}, "desconhecida"),
    ({"spikes": [[200, 25, "up"]]}, "desconhecida"),
    ({"fire": [[-35, -100, 35, 170]]}, "fogo"),
    ({"fire": [[300, -100, 370, 170]]}, "desconhecida"),
    ({"spikes": [[0, 25, "up"]], "enemies": [[100, 0, 0.9, 1]]}, "espinhos+inimigos"),
])
def test_perda_de_vida_diz_o_que_havia_por_perto(around: dict[str, Any], cause: str) -> None:
    summary = Run().add(2, speed=150).add(1, speed=150, **around).add(3, speed=150, hp=0.7).summary()
    # A queda é vista logo depois do contato
    (loss,) = summary["losses"]
    assert (loss["cause"], loss["from"], loss["to"]) == (cause, 1.0, 0.7)
    assert loss["start"] == pytest.approx(3.0, abs=0.2)


def test_leitura_errada_isolada_nao_vira_perda() -> None:
    run = Run().add(2, speed=150).add(0.1, speed=150, hp=0.2).add(2, speed=150)
    assert run.summary()["losses"] == []


def test_duas_perdas_separadas_com_cura_no_meio() -> None:
    run = Run().add(1, 150).add(3, 150, hp=0.6).add(3, 150, hp=0.9).add(3, 150, hp=0.5)
    assert [(loss["from"], loss["to"]) for loss in run.summary()["losses"]] == [(1.0, 0.6), (0.9, 0.5)]


def test_causa_da_derrota_e_a_maior_perda_do_fim() -> None:
    run = Run().add(1, 150).add(1, 150, fire=[[-35, -100, 35, 170]]).add(20, 150, hp=0.3)  # antiga, não decide
    run.add(1, 150, hp=0.3, enemies=[[100, 0, 0.9, 1]], state="COMBAT")
    summary = run.add(0.5, 150, hp=0.1, enemies=[[90, 0, 0.9, 1]], state="COMBAT").add(6, hp=0.032).summary(DEFEAT)
    assert summary["death"]["cause"] == "inimigos" and summary["death"]["enemies"] == 1
    assert summary["death"]["t"] == pytest.approx(23.5, abs=0.2)
    assert causes(summary) == []  # caído no chão não é travamento


def test_derrota_sem_queda_lida_usa_o_que_havia_por_perto() -> None:
    death = Run().add(5, 150, enemies=[[100, 0, 0.9, 1]]).summary(DEFEAT)["death"]
    assert death["cause"] == "inimigos" and "sem perda" in death["basis"]


def test_partida_sem_nenhum_frame() -> None:
    for result in (VICTORY, DEFEAT, INTERRUPTED):
        summary = summarize({"result": result, "duration": 3.0}, [])
        assert summary["no_data"] == 3.0
        assert "Resultado" in format_run("run_x", summary) and "run" not in format_table([("run_x", summary)])


def save(directory: Path, name: str, run: Run, **info: Any) -> None:
    folder = directory / name
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps({"dungeon": "1-1", "mode": "completo"} | info), encoding="utf-8")
    (folder / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in run.records), encoding="utf-8")


def command(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *args: object) -> str:
    monkeypatch.setattr(sys, "argv", ["run_report", *map(str, args)])
    run_report.main()
    return capsys.readouterr().out


def test_tabela_junta_as_partidas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    save(tmp_path, "run_1", Run().add(5, 150), result=VICTORY, reason="", duration=5)
    save(tmp_path, "run_2", Run().add(8).add(1, enemies=[[90, 0, 0.9, 1]], hp=0.2), result=DEFEAT, reason="", duration=9)
    save(tmp_path, "run_3", Run().add(2, 150), mode="dry-run", result=VICTORY, duration=2)
    # Bot fechado à força: sem resultado e com a última linha cortada
    save(tmp_path, "run_4", Run().add(3, 150))
    with (tmp_path / "run_4" / "frames.jsonl").open("a", encoding="utf-8") as file:
        file.write('{"t": 3.1, "sta')

    table = command(monkeypatch, capsys, "--dir", tmp_path)
    assert "3 partida(s): 1 vitória, 1 derrota, 1 interrompida" in table
    assert "1-1: 1 de 3" in table and "inimigos: 1" in table and "parado explorando: 1x" in table
    assert "sem registro do fim" in table
    assert "1 partida(s)" in command(monkeypatch, capsys, "--dir", tmp_path, "--last", 1)
    assert "4 partida(s)" in command(monkeypatch, capsys, "--dir", tmp_path, "--all")
    assert "Tempo em cada estado" in command(monkeypatch, capsys, "--dir", tmp_path, "--run", "run_2")
    assert "Nenhuma partida" in command(monkeypatch, capsys, "--dir", tmp_path / "vazia")


def test_barreiras_abertas_e_abandonadas_no_resumo() -> None:
    summary = Run().add(2, speed=150).add(4.5, state="BREAK_BARRIER", barriers=[2, 1]).summary()
    assert summary["barriers"] == [2, 1]
    assert [s["cause"] for s in summary["stalls"]] == ["parado abrindo barreira"]
    assert causes(summary) == []  # parar para golpear é esperado
    text = format_run("run_x", summary)
    assert "abrindo barreira" in text and "2 aberta(s), 1 tentativa(s) abandonada(s)" in text


def test_partida_antiga_sem_dados_de_barreira() -> None:
    assert Run().add(1).summary()["barriers"] == [0, 0]
