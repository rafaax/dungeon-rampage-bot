"""Treina a segmentação do chão e a compara com a grade atual em partidas que ficaram fora do treino.

A validação é cruzada por partida: cada grupo de partidas é avaliado por um modelo que nunca viu nenhuma
imagem delas. Só as máscaras corrigidas à mão servem de gabarito; os rascunhos ajudam apenas no treino.

Uso:
    python -m src.tools.train_floor --weights D:/caminho/do/bot/models/best.pt
    python -m src.tools.train_floor --weights ... --provisional   # sem nenhuma máscara corrigida
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.tools.floor_dataset import (
    BOTTOM, EXIT_GATE, FLOOR, IGNORE, KNIGHT, OUTPUT, ROOT, SPIKES, TOP, VIEW_H, VIEW_W, read_image,
)
from src.vision.floor_segmenter import INPUT_H, INPUT_W, OUTPUT_H, OUTPUT_W, FloorNet, FloorSegmenter, crop_strip
from src.vision.navigator import NavGrid, VisualNavigator

# Espinhos e portão ocupam poucos pixels e sumiriam na média
CLASS_WEIGHTS = (1.0, 1.0, 3.0, 2.0)


@dataclass
class Item:
    name: str
    run: str
    image: np.ndarray
    mask: np.ndarray
    corrected: bool


def load_items(folder: Path, biome: str) -> list[Item]:
    items = []
    with (folder / "index.csv").open(encoding="utf-8", newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["biome"] == biome]
    for row in rows:
        mask_name = f"{Path(row['image']).stem}.png"
        corrected = (folder / "masks" / mask_name).exists()
        path = folder / ("masks" if corrected else "drafts") / mask_name
        mask = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        items.append(Item(row["image"], row["run"], read_image(folder / "images" / row["image"]), mask, corrected))
    return items


def split_runs(items: list[Item], folds: int) -> list[set[str]]:
    """Distribui as partidas em grupos de tamanho parecido, sem nunca dividir uma."""
    counts = {run: sum(i.run == run for i in items) for run in {i.run for i in items}}
    groups: list[set[str]] = [set() for _ in range(min(folds, len(counts)))]
    for run in sorted(counts, key=lambda r: (-counts[r], r)):
        min(groups, key=lambda g: sum(counts[r] for r in g)).add(run)
    return groups


# --- Treino ----------------------------------------------------------------------------------------------


def augment(image: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Espelho, zoom e iluminação: a mesma fase aparece clara em umas partidas e escura em outras."""
    if rng.random() < 0.5:
        image, mask = image[:, ::-1], mask[:, ::-1]
    height, width = mask.shape
    scale = rng.uniform(0.75, 1.0)
    h, w = int(height * scale), int(width * scale)
    y, x = rng.integers(0, height - h + 1), rng.integers(0, width - w + 1)
    image, mask = image[y : y + h, x : x + w], mask[y : y + h, x : x + w]
    gain = rng.uniform(0.45, 1.15) * rng.uniform(0.9, 1.1, 3)
    table = (np.linspace(0, 1, 256)[:, None] ** rng.uniform(0.8, 1.3) * gain * 255).clip(0, 255).astype(np.uint8)
    return cv2.LUT(np.ascontiguousarray(image), table[None]), np.ascontiguousarray(mask)


def to_batch(pairs: list[tuple[np.ndarray, np.ndarray]], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    images = [cv2.cvtColor(cv2.resize(i, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
              for i, _ in pairs]
    masks = [cv2.resize(m, (OUTPUT_W, OUTPUT_H), interpolation=cv2.INTER_NEAREST) for _, m in pairs]
    x = torch.from_numpy(np.stack(images)).to(device).permute(0, 3, 1, 2).float() / 255
    return x, torch.from_numpy(np.stack(masks)).to(device).long()


def fit(items: list[Item], weights: Path, epochs: int, batch: int = 8, seed: int = 0) -> FloorNet:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = FloorNet.create(weights).to(device)
    model.requires_grad_(True)
    heads = [p for name, p in model.named_parameters() if not name.startswith("backbone")]
    optimizer = torch.optim.AdamW(
        [{"params": model.backbone.parameters(), "lr": 3e-4}, {"params": heads, "lr": 2e-3}], weight_decay=1e-3
    )
    steps = epochs * max(1, len(items) // batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, [3e-4, 2e-3], total_steps=steps, pct_start=0.15)
    class_weights = torch.tensor(CLASS_WEIGHTS, device=device)
    size = (INPUT_W, INPUT_H)  # reduzir uma vez só deixa o treino bem mais rápido
    strips = [
        (
            cv2.resize(crop_strip(i.image), size, interpolation=cv2.INTER_AREA),
            cv2.resize(crop_strip(i.mask), size, interpolation=cv2.INTER_NEAREST),
        )
        for i in items
    ]
    order: list[int] = []
    for _ in range(steps):
        while len(order) < batch:
            order += rng.permutation(len(items)).tolist()
        chosen, order = order[:batch], order[batch:]
        x, y = to_batch([augment(*strips[i], rng) for i in chosen], device)
        model.train()
        model.backbone.eval()  # lotes pequenos estragariam as médias já aprendidas
        loss = F.cross_entropy(model(x), y, weight=class_weights, ignore_index=IGNORE)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        schedule.step()
    return model.eval()


# --- Comparação com a grade ------------------------------------------------------------------------------


def to_screen(classes: np.ndarray) -> np.ndarray:
    """Máscara da faixa jogável de volta à tela 1280x720, com a HUD marcada como IGNORE."""
    screen = np.full((VIEW_H, VIEW_W), IGNORE, np.uint8)
    screen[TOP:BOTTOM] = cv2.resize(classes, (VIEW_W, BOTTOM - TOP), interpolation=cv2.INTER_NEAREST)
    return screen


def walkable_fraction(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    walkable = np.isin(mask, (FLOOR, SPIKES, EXIT_GATE)).astype(np.float32)
    return cv2.resize(walkable, size, interpolation=cv2.INTER_AREA)


@dataclass
class Errors:
    """Células em que um método e o gabarito discordam sobre o que dá para alcançar a pé."""

    closed: int = 0  # chão que o método dá como inalcançável: o bot não vai, ou trava
    opened: int = 0  # parede que o método dá como caminho: o bot bate nela
    union: int = 0

    def add(self, other: "Errors") -> None:
        self.closed += other.closed
        self.opened += other.opened
        self.union += other.union

    @property
    def rate(self) -> float:
        return (self.closed + self.opened) / max(1, self.union)

    def __str__(self) -> str:
        total = max(1, self.union)
        return f"erro {self.rate:6.1%}  (chão fechado {self.closed / total:6.1%}, parede aberta {self.opened / total:6.1%})"


def compare(truth: np.ndarray, walls: np.ndarray, start: tuple[int, int]) -> Errors:
    """Compara células alcançáveis. As que o contorno do gabarito corta ao meio não contam para ninguém."""
    fraction = walkable_fraction(truth, walls.shape[::-1])
    real, guess = fraction < 0.5, walls.copy()
    body = VisualNavigator._window(*start, 2)  # o corpo desenha contornos que não são cenário
    real[body] = guess[body] = False
    reachable = VisualNavigator._reachable_from(real, start)
    guessed = VisualNavigator._reachable_from(guess, start)
    clear = (fraction < 0.1) | (fraction > 0.9)
    first, last = VisualNavigator._playable_rows(NavGrid(walls, walls, walls, start))
    clear[:first] = clear[last + 1 :] = False
    return Errors(
        int((reachable & ~guessed & clear).sum()),
        int((guessed & ~reachable & clear & real).sum()),
        int(((reachable | (guessed & real)) & clear).sum()),
    )


class GridBaseline:
    """A grade como o bot a monta, com passagens e espinhos reconhecidos, mas sem a memória entre frames."""

    def __init__(self, weights: Path) -> None:
        from src.vision.detector import ObjectDetector
        from src.vision.screens import ScreenDetector

        self.navigator = VisualNavigator()
        self.detector = ObjectDetector(weights)
        self.templates = ScreenDetector(ROOT / "assets" / "templates")

    def grid(self, image: np.ndarray) -> NavGrid:
        from src.vision.odometry import ExplorationMemory
        from src.vision.passages import PassageTracker
        from src.vision.spikes import SpikeTracker

        memory = ExplorationMemory()
        spikes = SpikeTracker(self.templates)
        spikes.update(image, memory, 0.0)
        free = PassageTracker(self.templates).update(image, memory, search_all=True)
        free += spikes.boxes(image, memory, spikes=True)
        mask = self.navigator.build_obstacle_mask(image, self.detector.detect(image), passages=free)
        return self.navigator.build_grid(mask)


def class_iou(truth: np.ndarray, guess: np.ndarray, value: int) -> tuple[int, int]:
    valid = truth != IGNORE
    a, b = (truth == value) & valid, (guess == value) & valid
    return int((a & b).sum()), int((a | b).sum())


def measure_time(segmenter: FloorSegmenter, image: np.ndarray, repeats: int = 200) -> tuple[float, float, float]:
    """Mediana, percentil 95 e máximo em ms, do frame pronto à máscara na CPU."""
    for _ in range(20):
        segmenter.predict(image)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        segmenter.predict(image)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times)), float(np.percentile(times, 95)), max(times)


def cross_validate(
    items: list[Item], weights: Path, epochs: int, folds: int, provisional: bool
) -> list[tuple[Item, np.ndarray, NavGrid]]:
    """Imprime a comparação e devolve, de cada imagem de teste, a máscara do modelo e a grade."""
    outputs = []
    baseline = GridBaseline(weights)
    totals: dict[str, dict[str, Errors]] = {}
    pixels = {FLOOR: [0, 0], SPIKES: [0, 0], EXIT_GATE: [0, 0]}
    for number, held_out in enumerate(split_runs(items, folds), 1):
        train = [i for i in items if i.run not in held_out]
        test = [i for i in items if i.run in held_out and (i.corrected or provisional)]
        if not train or not test:
            continue
        started = time.perf_counter()
        segmenter = FloorSegmenter(fit(train, weights, epochs))
        print(f"grupo {number}: treino {len(train)}, teste {len(test)}, {time.perf_counter() - started:.0f} s")
        for item in test:
            guess = to_screen(segmenter.predict(item.image))
            grid = baseline.grid(item.image)
            outputs.append((item, guess, grid))
            walls = walkable_fraction(guess, (grid.cols, grid.rows)) < 0.5
            result = totals.setdefault(item.run, {"grade": Errors(), "modelo": Errors()})
            result["grade"].add(compare(item.mask, grid.walls, grid.start))
            result["modelo"].add(compare(item.mask, walls, grid.start))
            for value, count in pixels.items():
                hit, union = class_iou(item.mask, guess, value)
                count[0] += hit
                count[1] += union
    overall = {"grade": Errors(), "modelo": Errors()}
    for run, result in sorted(totals.items()):
        print(run)
        for method, errors in result.items():
            print(f"  {method:7}{errors}")
            overall[method].add(errors)
    print("TOTAL")
    for method, errors in overall.items():
        print(f"  {method:7}{errors}")
    for value, name in ((FLOOR, "chão"), (SPIKES, "espinhos"), (EXIT_GATE, "portão")):
        hit, union = pixels[value]
        print(f"  acerto do modelo em {name} (IoU): {hit / max(1, union):.1%}")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina a segmentação do chão e compara com a grade.")
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / "best.pt", help="YOLO11n de partida.")
    parser.add_argument("--output", type=Path, default=ROOT / "models" / "floor.pt")
    parser.add_argument("--biome", default=KNIGHT)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--folds", type=int, default=3, help="Grupos de partidas da validação. 0 só treina.")
    parser.add_argument("--provisional", action="store_true", help="Aceita rascunhos como gabarito. Só para ensaio.")
    args = parser.parse_args()

    items = load_items(args.folder, args.biome)
    corrected = sum(i.corrected for i in items)
    print(f"{len(items)} imagens, {corrected} corrigidas, {len({i.run for i in items})} partidas")
    if args.folds and not corrected and not args.provisional:
        parser.error("Nenhuma máscara corrigida. Use o src.tools.floor_annotator, ou --provisional para um ensaio.")
    if args.provisional:
        print("PROVISÓRIO: rascunhos no gabarito. Estes números não dizem se o modelo é melhor que a grade.")
    if args.folds:
        cross_validate(items, args.weights, args.epochs, args.folds, args.provisional)

    model = fit(items, args.weights, args.epochs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output)
    median, p95, worst = measure_time(FloorSegmenter.load(args.output), items[0].image)
    print(f"tempo por frame: mediana {median:.1f} ms, p95 {p95:.1f} ms, máximo {worst:.1f} ms")
    print(f"modelo final, treinado com todas as partidas: {args.output}")


if __name__ == "__main__":
    main()
