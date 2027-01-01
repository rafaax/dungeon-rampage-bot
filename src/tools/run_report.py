"""Resume as partidas gravadas em logs/runs/ e as junta em uma tabela.

    python -m src.tools.run_report                  # tabela com todas as partidas
    python -m src.tools.run_report --last 10        # só as 10 mais recentes
    python -m src.tools.run_report --run 20270101   # resumo completo das que têm isto no nome

As causas são deduzidas do que havia em volta do personagem. Duas coisas por perto ao mesmo tempo aparecem
juntas, como em "espinhos+inimigos", porque os dados não dizem qual das duas acertou.
"""

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

RUNS_DIR = Path(__file__).resolve().parents[2] / "logs" / "runs"
INFO_FILE, RECORDS_FILE = "run.json", "frames.jsonl"
SUMMARY_JSON, SUMMARY_TEXT = "summary.json", "resumo.txt"

VICTORY, DEFEAT, INTERRUPTED = "vitória", "derrota", "interrompida"
UNKNOWN = "desconhecida"

Record = dict[str, Any]

# Pausa entre frames (jogo sem foco, tela de carregamento) que não conta para o estado anterior
MAX_GAP_SECONDS = 1.0

# Perda de vida: queda mínima e quanto tempo sem cair separa uma perda da outra
HP_DROP, HP_QUIET_SECONDS = 0.03, 1.5
HP_WINDOW = 5  # mediana em frames, contra leituras erradas isoladas
EMPTY_HP = 0.04  # o fim da barra fica atrás do retrato, e vazia ela é lida como 3%
# Derrota: as perdas dos últimos segundos decidem a causa
DEATH_SECONDS = 15.0
ENEMY_RADIUS = 250
# Meia placa de espinhos mais uma folga, em volta dos pés, que ficam abaixo do centro da tela
TRAP_HALF_W, TRAP_HALF_H, FEET_Y = 40, 36, 25
FIRE_MARGIN = 20

# Parado: tempo sem se afastar STILL_RADIUS do mesmo ponto
STILL_RADIUS, STILL_SECONDS = 80, 4.0
# Parar nestes estados é normal até este tempo
PATIENCE = {"REST": math.inf, "COMBAT": 20.0, "WAIT_SPIKES": 6.0, "BREAK_BARRIER": 6.0}
AIMLESS_SECONDS = 20.0  # explorando sem descobrir nada
BUMPS, BUMP_GAP_SECONDS = 3, 5.0  # destravamentos seguidos

ACTIVITY = {
    "EXPLORE": "explorando",
    "CHASE": "indo até inimigo",
    "COMBAT": "lutando",
    "RETREAT_AND_HEAL": "fugindo",
    "STEP_ON_SWITCH": "indo ao botão",
    "COLLECT_LOOT": "buscando loot",
    "UNSTUCK": "destravando",
    "REST": "descansando",
    "GO_TO_EXIT": "indo à saída",
    "WAIT_SPIKES": "esperando espinhos",
    "BREAK_BARRIER": "abrindo barreira",
}


def load_run(run: Path) -> tuple[dict[str, Any], list[Record]]:
    """Dados de uma partida. A última linha pode estar cortada, se o bot foi fechado à força."""
    try:
        info = json.loads((run / INFO_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        info = {}
    records = []
    try:
        with (run / RECORDS_FILE).open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                try:
                    records.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        pass
    return info, records


def summarize(info: dict[str, Any], records: list[Record]) -> dict[str, Any]:
    result = info.get("result", INTERRUPTED)
    duration = info.get("duration", records[-1]["t"] if records else 0.0)
    times: Counter[str] = Counter()
    for current, following in zip(records, records[1:]):
        if following["t"] - current["t"] <= MAX_GAP_SECONDS:
            times[current["state"]] += following["t"] - current["t"]
    hp = _smooth([record["hp"] for record in records])
    alive = _until_death(hp) if result == DEFEAT else len(records)
    losses = _find_losses(records, hp)
    step_ms = [record.get("ms", 0.0) for record in records]
    return {
        "dungeon": info.get("dungeon", "?"),
        "mode": info.get("mode", "?"),
        "started": info.get("started", "?"),
        "result": result,
        "reason": info.get("reason", "sem registro do fim"),
        "duration": round(duration, 1),
        "states": {state: round(seconds, 1) for state, seconds in times.most_common()},
        "no_data": round(max(0.0, duration - sum(times.values())), 1),
        "losses": losses,
        "stalls": _find_stalls(records[:alive]),
        "unstucks": _count_unstucks(records),
        "barriers": records[-1].get("barriers", [0, 0]) if records else [0, 0],  # falta nas partidas antigas
        "death": _explain_death(records, alive, losses) if result == DEFEAT else None,
        "floor_model": round(sum(r["grid"] == "modelo" for r in records) / len(records), 3) if records else None,
        "step_ms": {
            "median": round(statistics.median(step_ms), 1),
            "p95": round(sorted(step_ms)[int(len(step_ms) * 0.95)], 1),
        } if step_ms else None,
        "recorder_ms": info.get("recorder_ms"),
        "records": len(records),
        "dropped": info.get("dropped", 0),
        "images": info.get("images"),
    }


def _smooth(values: list[float]) -> list[float]:
    half = HP_WINDOW // 2
    return [statistics.median(values[max(0, i - half) : i + half + 1]) for i in range(len(values))]


def _until_death(hp: list[float]) -> int:
    """Quantos frames vieram antes de a vida zerar. Caído, ele fica parado, mas isso não é travamento."""
    end = len(hp)
    while end > 0 and hp[end - 1] <= EMPTY_HP:
        end -= 1
    return end


def _surroundings(records: Iterable[Record]) -> str:
    """O que podia ferir o personagem nestes frames."""
    found = set()
    ignored = distant = False
    for record in records:
        if any(
            abs(dx) <= TRAP_HALF_W and abs(dy - FEET_Y) <= TRAP_HALF_H and state != "down"
            for dx, dy, state in record["spikes"]
        ):
            found.add("espinhos")
        if any(
            x1 - FIRE_MARGIN <= 0 <= x2 + FIRE_MARGIN and y1 - FIRE_MARGIN <= 0 <= y2 + FIRE_MARGIN
            for x1, y1, x2, y2 in record["fire"]
        ):
            found.add("fogo")
        for dx, dy, _, considered in record["enemies"]:
            near = math.hypot(dx, dy) <= ENEMY_RADIUS
            if near and considered:
                found.add("inimigos")
            # No centro da tela, o detector costuma estar marcando o próprio personagem
            ignored |= near and not considered and math.hypot(dx, dy) > 40
            distant |= not near
    if not found and ignored:
        found.add("inimigo ignorado")
    elif not found and distant:
        found.add("inimigo distante")
    return "+".join(sorted(found)) or UNKNOWN


def _find_losses(records: list[Record], hp: list[float]) -> list[dict[str, Any]]:
    losses: list[dict[str, Any]] = []
    high, start, low = 0.0, None, 0

    def close() -> None:
        assert start is not None
        began = records[start]
        window = [r for r in records[max(0, start - 20) : low + 1] if r["t"] >= began["t"] - 0.5]
        losses.append({
            "start": began["t"],
            "end": records[low]["t"],
            "from": round(high, 3),
            "to": round(hp[low], 3),
            "pos": began["pos"],
            "state": began["state"],
            "cause": _surroundings(window),
        })

    for i, value in enumerate(hp):
        if start is None:
            high = max(high, value)
            if high - value >= HP_DROP:
                start, low = i, i
        elif value < hp[low] - 0.005:
            low = i
        elif records[i]["t"] - records[low]["t"] > HP_QUIET_SECONDS or value > hp[low] + HP_DROP:
            close()
            high, start = value, None
    if start is not None:
        close()
    return losses


def _explain_death(records: list[Record], alive: int, losses: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"cause": UNKNOWN, "basis": "sem dados"}
    last = records[max(0, alive - 1)]
    recent: Counter[str] = Counter()
    for loss in losses:
        if loss["end"] >= last["t"] - DEATH_SECONDS:
            recent[loss["cause"]] += loss["from"] - loss["to"]
    if recent:
        cause, basis = recent.most_common(1)[0][0], "vida perdida no fim"
    else:
        cause = _surroundings(r for r in records[:max(1, alive)] if r["t"] >= last["t"] - 3.0)
        basis = "o que havia por perto, sem perda de vida lida"
    return {
        "cause": cause,
        "basis": basis,
        "t": last["t"],
        "pos": last["pos"],
        "state": last["state"],
        "enemies": sum(enemy[3] for enemy in last["enemies"]),
    }


def _find_stalls(records: list[Record]) -> list[dict[str, Any]]:
    """Trechos em que a partida não avançou. "stuck" separa o travamento da parada esperada."""
    stalls = _find_still(records)
    for extra in (*_find_bumping(records), *_find_aimless(records)):
        covered = sum(
            max(0.0, min(extra["end"], s["end"]) - max(extra["start"], s["start"])) for s in stalls if s["stuck"]
        )
        if covered < 0.5 * (extra["end"] - extra["start"]):
            stalls.append(extra)
    return sorted(stalls, key=lambda stall: stall["start"])


def _stall(records: Sequence[Record], cause: str, stuck: bool = True) -> dict[str, Any]:
    return {
        "start": records[0]["t"], "end": records[-1]["t"], "pos": records[0]["pos"], "cause": cause, "stuck": stuck
    }


def _find_still(records: list[Record]) -> list[dict[str, Any]]:
    stalls = []
    first = 0
    for i in range(1, len(records) + 1):
        if i < len(records):
            paused = records[i]["t"] - records[i - 1]["t"] > MAX_GAP_SECONDS
            if not paused and math.dist(records[i]["pos"], records[first]["pos"]) < STILL_RADIUS:
                continue
        segment = records[first:i]
        first = i
        seconds = segment[-1]["t"] - segment[0]["t"]
        if seconds < STILL_SECONDS:
            continue
        states = Counter(r["state"] for r in segment if r["state"] != "UNSTUCK") or Counter({"UNSTUCK": 1})
        state = states.most_common(1)[0][0]
        stuck = seconds >= PATIENCE.get(state, 0.0)
        stalls.append(_stall(segment, f"parado {ACTIVITY.get(state, state)}", stuck))
    return stalls


def _unstuck_starts(records: list[Record]) -> list[int]:
    return [
        i for i in range(1, len(records))
        if records[i]["state"] == "UNSTUCK" and records[i - 1]["state"] != "UNSTUCK"
    ]


def _count_unstucks(records: list[Record]) -> dict[str, int]:
    """Manobras de destravamento pelo que ele fazia antes de cada uma."""
    return dict(Counter(ACTIVITY.get(s, s) for s in (records[i - 1]["state"] for i in _unstuck_starts(records))))


def _find_bumping(records: list[Record]) -> list[dict[str, Any]]:
    groups: list[list[int]] = []
    for i in _unstuck_starts(records):
        if groups and records[i]["t"] - records[groups[-1][-1]]["t"] <= BUMP_GAP_SECONDS:
            groups[-1].append(i)
        else:
            groups.append([i])
    stalls = []
    for group in groups:
        if len(group) >= BUMPS:
            state = Counter(records[i - 1]["state"] for i in group).most_common(1)[0][0]
            cause = f"batendo em obstáculo {ACTIVITY.get(state, state)}"
            stalls.append(_stall(records[group[0] : group[-1] + 1], cause))
    return stalls


def _find_aimless(records: list[Record]) -> list[dict[str, Any]]:
    stalls = []
    first, seconds = 0, 0.0
    for i in range(1, len(records) + 1):
        if i < len(records) and records[i]["discovered"] == records[first]["discovered"]:
            if records[i]["state"] == "EXPLORE":
                seconds += min(records[i]["t"] - records[i - 1]["t"], MAX_GAP_SECONDS)
            continue
        if seconds >= AIMLESS_SECONDS:
            stalls.append(_stall(records[first:i], "andando sem achar área nova"))
        first, seconds = i, 0.0
    return stalls


def write_summary(run: Path) -> dict[str, Any]:
    summary = summarize(*load_run(run))
    (run / SUMMARY_JSON).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (run / SUMMARY_TEXT).write_text(format_run(run.name, summary), encoding="utf-8")
    return summary


def _clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def _stuck(summary: dict[str, Any]) -> list[dict[str, Any]]:
    return [stall for stall in summary["stalls"] if stall["stuck"]]


def _seconds(stalls: Iterable[dict[str, Any]]) -> float:
    return sum(stall["end"] - stall["start"] for stall in stalls)


def explanation(summary: dict[str, Any]) -> str:
    """Por que a partida acabou assim. Vazio na vitória."""
    return summary["death"]["cause"] if summary["death"] else summary["reason"]


def headline(summary: dict[str, Any]) -> str:
    why = explanation(summary)
    return f"{summary['result']}{f' ({why})' if why else ''} em {_clock(summary['duration'])}"


def format_run(name: str, summary: dict[str, Any]) -> str:
    lines = [f"{name} | {summary['dungeon']} | {summary['mode']}", f"Resultado: {headline(summary)}"]
    death = summary["death"]
    if death and "pos" in death:
        lines.append(
            f"Derrota: aos {_clock(death['t'])} em {tuple(death['pos'])}, {ACTIVITY.get(death['state'], death['state'])}, "
            f"{death['enemies']} inimigo(s). Causa por {death['basis']}."
        )
    lines += ["", "Tempo em cada estado:"]
    lines += [f"  {ACTIVITY.get(state, state):<20} {seconds:6.1f} s" for state, seconds in summary["states"].items()]
    lines.append(f"  {'sem dados':<20} {summary['no_data']:6.1f} s")
    lines += ["", "Trechos parados:"]
    lines += [
        f"  {_clock(s['start'])} a {_clock(s['end'])} ({s['end'] - s['start']:.0f} s) em {tuple(s['pos'])}: {s['cause']}"
        f"{'' if s['stuck'] else ' (esperado)'}"
        for s in summary["stalls"]
    ] or ["  nenhum"]
    lines += ["", "Perdas de vida:"]
    lines += [
        f"  {_clock(s['start'])} a {_clock(s['end'])}: {s['from']:.0%} para {s['to']:.0%} em {tuple(s['pos'])}, "
        f"{ACTIVITY.get(s['state'], s['state'])}. Por perto: {s['cause']}"
        for s in summary["losses"]
    ] or ["  nenhuma"]
    unstucks = ", ".join(f"{count} {activity}" for activity, count in summary["unstucks"].items())
    lines += ["", f"Destravamentos: {unstucks or 'nenhum'}"]
    opened, failed = summary["barriers"]
    lines.append(f"Barreiras quebráveis: {opened} aberta(s), {failed} tentativa(s) abandonada(s)")
    if summary["floor_model"] is not None:
        lines.append(f"Grade pelo modelo de chão: {summary['floor_model']:.0%} dos frames")
    if summary["step_ms"]:
        lines.append(f"Decisão por frame: mediana {summary['step_ms']['median']} ms, p95 {summary['step_ms']['p95']} ms")
    if summary["recorder_ms"]:
        cost = summary["recorder_ms"]
        lines.append(
            f"Custo da gravação por frame: média {cost['mean']} ms, máximo {cost['max']} ms "
            f"({summary['dropped']} frame(s) descartado(s))"
        )
    return "\n".join(lines) + "\n"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    widths = [max(len(row[i]) for row in (header, *rows)) for i in range(len(header))]
    lines = ["  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in (header, *rows)]
    return [lines[0], "-" * len(lines[0]), *lines[1:]]


def _ranking(title: str, entries: dict[str, list[float]], describe: Callable[[list[float]], str]) -> list[str]:
    ordered = sorted(entries.items(), key=lambda item: (-sum(item[1]), item[0]))
    return ["", title, *([f"  {cause}: {describe(values)}" for cause, values in ordered] or ["  nenhum registro"])]


def format_table(runs: list[tuple[str, dict[str, Any]]]) -> str:
    rows = []
    wins: dict[str, list[float]] = defaultdict(list)
    deaths: dict[str, list[float]] = defaultdict(list)
    stalls: dict[str, list[float]] = defaultdict(list)
    losses: dict[str, list[float]] = defaultdict(list)
    for name, summary in runs:
        stuck = _stuck(summary)
        by_cause: Counter[str] = Counter()
        for stall in stuck:
            by_cause[stall["cause"]] += stall["end"] - stall["start"]
            stalls[stall["cause"]].append(stall["end"] - stall["start"])
        for loss in summary["losses"]:
            losses[loss["cause"]].append(loss["from"] - loss["to"])
        wins[summary["dungeon"]].append(float(summary["result"] == VICTORY))
        if summary["death"]:
            deaths[summary["death"]["cause"]].append(1.0)
        rows.append([
            name.removeprefix("run_"),
            summary["dungeon"],
            summary["result"],
            _clock(summary["duration"]),
            explanation(summary) or "-",
            f"{len(stuck)} ({_seconds(stuck):.0f} s)",
            by_cause.most_common(1)[0][0] if by_cause else "-",
            "-" if summary["floor_model"] is None else f"{summary['floor_model']:.0%}",
        ])
    header = ["Partida", "Fase", "Resultado", "Duração", "Causa", "Travamentos", "Principal travamento", "Modelo"]
    lines = _table(header, rows)
    results = Counter(summary["result"] for _, summary in runs)
    lines += ["", f"{len(runs)} partida(s): " + ", ".join(f"{results[r]} {r}" for r in (VICTORY, DEFEAT, INTERRUPTED))]
    lines += _ranking("Fases concluídas:", wins, lambda v: f"{sum(v):.0f} de {len(v)}")
    lines += _ranking("Mortes por causa:", deaths, lambda v: str(len(v)))
    lines += _ranking("Travamentos por causa:", stalls, lambda v: f"{len(v)}x, {sum(v):.0f} s")
    lines += _ranking(
        "Vida perdida por causa (100% = uma barra cheia):", losses, lambda v: f"{sum(v):.0%} em {len(v)} perda(s)"
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume as partidas gravadas")
    parser.add_argument("--last", type=int, help="usa só as N partidas mais recentes")
    parser.add_argument("--run", help="mostra o resumo completo das partidas com este texto no nome")
    parser.add_argument("--all", action="store_true", help="inclui as de --dry-run e --macro-only na tabela")
    parser.add_argument("--dir", type=Path, default=RUNS_DIR, help="pasta das partidas")
    args = parser.parse_args()
    if args.last is not None and args.last < 1:
        parser.error("--last precisa ser 1 ou mais")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    folders = sorted(run for run in args.dir.glob("run_*") if run.is_dir())
    if args.run:
        folders = [run for run in folders if args.run in run.name]
    # Resumido de novo a partir dos dados: as regras de causa podem ter mudado desde a partida
    runs = [(run.name, summarize(*load_run(run))) for run in folders]
    if not args.run and not args.all:
        runs = [(name, summary) for name, summary in runs if summary["mode"] in ("completo", "?")]
    if args.last is not None:
        runs = runs[-args.last :]
    if not runs:
        print(f"Nenhuma partida gravada em {args.dir}.")
    elif args.run:
        print("\n".join(format_run(name, summary) for name, summary in runs))
    else:
        print(format_table(runs))


if __name__ == "__main__":
    main()
