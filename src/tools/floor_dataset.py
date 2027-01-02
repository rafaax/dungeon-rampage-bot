"""Monta o dataset de segmentação do chão: escolhe imagens variadas e gera um rascunho da máscara de cada uma.

O rascunho junta o que já se sabe sem anotação manual: a cor do chão em volta do personagem, os contornos
do cenário, as posições por onde ele passou e os templates de espinhos, portão de saída e ponte. Depois é
só corrigir com o src.tools.floor_annotator. Tudo roda nesta máquina e nada é enviado para fora.

Uso:
    python -m src.tools.floor_dataset --source D:/caminho/do/bot/dataset
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
from typing import TYPE_CHECKING

import cv2
import numpy as np

from src.vision.floor import EXIT_GATE, FLOOR, SPIKES, WALL

if TYPE_CHECKING:
    from src.vision.navigator import NavGrid

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "dataset" / "floor_seg"
VIEW_W, VIEW_H = 1280, 720

# IGNORE é a HUD, que não entra no treino nem na comparação.
IGNORE = 255
CLASS_NAMES = {WALL: "parede", FLOOR: "chao", SPIKES: "espinhos", EXIT_GATE: "portao"}
# Faixa jogável, a mesma que o navigator usa (HUD_TOP e HUD_BOTTOM)
TOP, BOTTOM = 80, 640

COLOR_SAMPLES = 20  # imagens por bioma para aprender a cor do chão
FEET_Y = 25  # os pés ficam abaixo do centro da tela
KNIGHT = "knight_fortress"
# Imagens manuais, sem .json: primeira e última de cada bioma. Um bloco pode juntar mais de uma partida,
# mas nunca divide uma, então separar treino e teste por bloco é seguro.
MANUAL_BLOCKS = {
    "raw": ((1, 137, "gelo"), (138, 200, "deserto")),
    "raw_v2": (
        (1, 17, KNIGHT), (18, 53, "floresta"), (54, 87, "masmorra"),
        (88, 124, "neve"), (125, 162, "selva"), (163, 180, "gelo_ruinas"),
    ),
}


@dataclass(frozen=True)
class DraftRules:
    """Ajustes do rascunho para cada bioma. Ver draft_floor."""

    min_ratio: float = 0.75
    min_room: int = 25
    canny: tuple[int, int] = (70, 170)


RULES = {
    "masmorra": DraftRules(min_room=40),  # os pilares têm a cor do chão e são largos
    "neve": DraftRules(min_ratio=0.45, min_room=30, canny=(120, 260)),  # chão de terra manchada
}


@dataclass
class Sample:
    path: Path
    run: str
    biome: str
    position: tuple[float, float] | None = None
    detections: list[tuple[str, tuple[int, int, int, int]]] = field(default_factory=list)


def load_samples(source: Path) -> list[Sample]:
    samples = []
    for folder, blocks in MANUAL_BLOCKS.items():
        for path in sorted((source / folder).glob("*.jpg")):
            number = int(path.stem.rsplit("_", 1)[1])
            biome = next((name for first, last, name in blocks if first <= number <= last), None)
            if biome is not None:
                samples.append(Sample(path, f"{folder}_{biome}", biome))
    for path in sorted((source / "raw_auto").glob("*.jpg")):
        try:
            data = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # o bot pode estar gravando este par agora
        boxes = [(d["label"], tuple(d["box"])) for d in data["detections"]]
        samples.append(Sample(path, data["run"], KNIGHT, tuple(data["position"]), boxes))
    return samples


def read_image(path: Path) -> np.ndarray:
    # imdecode: o imread falha no Windows em caminhos com acento
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"imagem ilegível: {path}")
    if image.shape[:2] != (VIEW_H, VIEW_W):
        image = cv2.resize(image, (VIEW_W, VIEW_H), interpolation=cv2.INTER_AREA)
    return image


def write_png(path: Path, image: np.ndarray) -> None:
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"falha ao codificar {path}")
    path.write_bytes(data.tobytes())


# --- Escolha das imagens ---------------------------------------------------------------------------------


def _thumbnail(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image[TOP:BOTTOM], cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (160, 70), interpolation=cv2.INTER_AREA).astype(np.float32)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Quanto do cenário de uma miniatura já aparece na outra, de 0 a 1, compensando o andar da câmera."""
    window = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(a, b, window)
    rows, cols = a.shape
    if response < 0.05 or abs(dx) > cols * 0.6 or abs(dy) > rows * 0.6:
        return 0.0
    # O personagem e a HUD não saem do lugar e dão um deslocamento perto de zero mesmo entre cenas distintas.
    # Só vale se o cenário coincidir depois de alinhado: em cenas distintas a correlação fica perto de 0.
    shift = np.array([[1, 0, -dx], [0, 1, -dy]], dtype=np.float32)
    aligned = cv2.warpAffine(b, shift, (cols, rows))
    valid = cv2.warpAffine(np.ones_like(b), shift, (cols, rows)) > 0.99
    if np.corrcoef(a[valid], aligned[valid])[0, 1] < 0.5:
        return 0.0
    return max(0.0, 1 - abs(dx) / cols) * max(0.0, 1 - abs(dy) / rows)


def pick_varied(thumbnails: list[np.ndarray], limit: int, max_similarity: float) -> list[int]:
    """Índices das imagens menos parecidas entre si. Para antes do limite se só sobrarem quase iguais."""
    if not thumbnails or limit <= 0:
        return []
    chosen = [0]
    order = np.arange(len(thumbnails))
    # Entre cenas igualmente distintas, vence a mais distante na sequência: espalha a escolha pela partida
    far = order / len(order)
    closest = np.array([similarity(thumbnails[0], t) for t in thumbnails])
    closest[0] = np.inf
    while len(chosen) < limit:
        candidate = int(np.argmin(closest - 1e-3 * far))
        if closest[candidate] > max_similarity:
            break
        chosen.append(candidate)
        closest = np.maximum(closest, [similarity(thumbnails[candidate], t) for t in thumbnails])
        closest[candidate] = np.inf
        far = np.minimum(far, np.abs(order - candidate) / len(order))
    return sorted(chosen)


def select(samples: list[Sample], per_biome: int, max_similarity: float) -> list[Sample]:
    """Da Knight Fortress, todas as que não se repetem. Dos outros biomas, só algumas de cada."""
    chosen: list[Sample] = []
    for run in dict.fromkeys(s.run for s in samples):
        group = [s for s in samples if s.run == run]
        limit = len(group) if group[0].biome == KNIGHT else per_biome
        with ThreadPoolExecutor(4) as pool:
            thumbnails = list(pool.map(lambda s: _thumbnail(read_image(s.path)), group))
        chosen += [group[i] for i in pick_varied(thumbnails, limit, max_similarity)]
    return chosen


# --- Rascunho --------------------------------------------------------------------------------------------


class FloorColors:
    """Chance de cada cor ser chão em um bioma: o que aparece junto ao personagem contra a tela inteira."""

    SHIFT = 3  # 32 níveis por canal
    RING = 130

    def __init__(self) -> None:
        size = 256 >> self.SHIFT
        self._near = np.zeros((size, size, size), dtype=np.float64)
        self._all = np.zeros_like(self._near)

    def _bins(self, lab: np.ndarray) -> tuple[np.ndarray, ...]:
        return tuple((lab[..., i] >> self.SHIFT).astype(np.intp) for i in range(3))

    def learn(self, lab: np.ndarray, known: np.ndarray) -> None:
        ys, xs = np.ogrid[:VIEW_H, :VIEW_W]
        near = known & (np.hypot(xs - VIEW_W / 2, (ys - VIEW_H / 2 - FEET_Y) * 1.4) < self.RING)
        np.add.at(self._near, self._bins(lab[near]), 1)
        np.add.at(self._all, self._bins(lab[known]), 1)

    def finish(self) -> None:
        """Espalha a contagem para as cores vizinhas e guarda a razão entre as duas frequências."""
        near, everywhere = (self._smooth(h) / max(1.0, h.sum()) for h in (self._near, self._all))
        self._ratio = np.where(near > 1e-4, near / np.maximum(everywhere, 1e-9), 0.0)

    @staticmethod
    def _smooth(histogram: np.ndarray) -> np.ndarray:
        for axis in range(3):
            histogram = (
                0.5 * histogram + 0.25 * np.roll(histogram, 1, axis) + 0.25 * np.roll(histogram, -1, axis)
            )
        return histogram

    def ratio(self, lab: np.ndarray) -> np.ndarray:
        return self._ratio[self._bins(lab)]


def actor_area(image: np.ndarray, boxes: list[tuple[int, int, int, int]], pet: np.ndarray) -> np.ndarray:
    """Onde personagem, dragão, inimigos e loot encobrem o cenário."""
    # A sombra do dragão fica bem abaixo dele e tem a borda de um obstáculo
    area = cv2.dilate(pet, np.ones((75, 1), np.uint8), anchor=(0, 74)) | pet
    cv2.rectangle(area, (585, 282), (690, 402), 1, -1)
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(area, (x1 - 5, y1 - 5), (x2 + 5, y2 + 8), 1, -1)
    return area > 0


def fill_from_nearest(labels: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """Completa o que está encoberto com a classe do pixel visível mais próximo."""
    if not hidden.any() or hidden.all():
        return labels
    _, nearest = cv2.distanceTransformWithLabels(
        hidden.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    lookup = np.zeros(nearest.max() + 1, dtype=labels.dtype)
    lookup[nearest[~hidden]] = labels[~hidden]
    return np.where(hidden, lookup[nearest], labels)


def draft_floor(
    image: np.ndarray,
    colors: FloorColors,
    hidden: np.ndarray,
    seeds: list[tuple[int, int]],
    rules: DraftRules = DraftRules(),
    max_hole: int = 1500,
) -> np.ndarray:
    """Máscara booleana do chão: cor de chão, sem contorno, ligada ao personagem ou larga como uma sala.

    seeds são pontos por onde ele andou. rules.min_room é a meia largura mínima de um chão isolado: o topo e a
    face dos muros têm cor parecida, mas são mais estreitos. max_hole é a área até a qual um buraco é só
    enfeite, como rachadura ou caveira.
    """
    lab = cv2.cvtColor(cv2.medianBlur(image, 5), cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    outline = cv2.dilate(cv2.Canny(gray, *rules.canny), np.ones((3, 3), np.uint8)) > 0
    open_floor = (colors.ratio(lab) >= rules.min_ratio) & ~outline & ~hidden
    # Contornos têm falhas de poucos pixels, por onde o chão vazaria para dentro do muro
    core = cv2.erode(open_floor.astype(np.uint8), np.ones((5, 5), np.uint8))
    core[:TOP], core[BOTTOM:] = 0, 0

    count, labels, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=4)
    thickness = cv2.distanceTransform(core, cv2.DIST_L2, 5)
    # Pedaço de chão cercado pelo personagem, pelo dragão ou por inimigos: boa parte da borda dá neles
    near_hidden = cv2.dilate(hidden.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    border = (core > 0) & (cv2.erode(core, np.ones((3, 3), np.uint8)) == 0)
    perimeter = np.bincount(labels[border], minlength=count)
    touching = np.bincount(labels[border & near_hidden], minlength=count)
    keep = (touching >= 0.25 * np.maximum(perimeter, 1)) & (stats[:, cv2.CC_STAT_AREA] >= 100)
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area >= 2000:
            window = (slice(y, y + h), slice(x, x + w))
            keep[label] |= thickness[window][labels[window] == label].max() >= rules.min_room
    for x, y in seeds:
        window = labels[max(TOP, y - 12) : min(BOTTOM, y + 13), max(0, x - 12) : x + 13]
        found = np.bincount(window.ravel(), minlength=count)
        found[0] = 0
        if found.any() and stats[found.argmax(), cv2.CC_STAT_AREA] >= 400:
            keep[found.argmax()] = True
    keep[0] = False

    floor = cv2.dilate(keep[labels].astype(np.uint8), np.ones((7, 7), np.uint8))
    floor = fill_from_nearest(floor, hidden)
    holes, labels, stats, _ = cv2.connectedComponentsWithStats(1 - floor, connectivity=4)
    small = stats[:, cv2.CC_STAT_AREA] <= max_hole
    small[0] = False
    floor[small[labels]] = 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    return cv2.morphologyEx(floor, cv2.MORPH_OPEN, kernel) > 0


def trail_seeds(sample: Sample, samples: list[Sample], neighbors: int = 3) -> list[tuple[int, int]]:
    """Pontos desta imagem por onde o personagem andou. Só vizinhos na sequência: a odometria deriva."""
    seeds = [(VIEW_W // 2, VIEW_H // 2 + FEET_Y)]
    if sample.position is None:
        return seeds
    run = [s for s in samples if s.run == sample.run and s.position is not None]
    index = run.index(sample)
    for other in run[max(0, index - neighbors) : index + neighbors + 1]:
        x = round(VIEW_W / 2 + other.position[0] - sample.position[0])
        y = round(VIEW_H / 2 + FEET_Y + other.position[1] - sample.position[1])
        if other is not sample and 0 <= x < VIEW_W and TOP <= y < BOTTOM:
            seeds.append((x, y))
    return seeds


def grid_disagreement(mask: np.ndarray, grid: "NavGrid") -> float:
    """Fração das células livres para a grade do navigator, ou para o rascunho, em que só um dos dois concorda.

    Só conta o que cada um considera alcançável: a grade marca o contorno dos muros, não o interior.
    """
    from src.vision.navigator import VisualNavigator

    walkable = np.isin(mask, (FLOOR, SPIKES, EXIT_GATE)).astype(np.float32)
    walkable = cv2.resize(walkable, (grid.cols, grid.rows), interpolation=cv2.INTER_AREA) >= 0.5
    # O personagem está em chão firme, mas o corpo e o nome dele desenham contornos na grade
    walls, body = grid.walls.copy(), VisualNavigator._window(*grid.start, 2)
    walkable[body], walls[body] = True, False
    by_mask = VisualNavigator._reachable_from(~walkable, grid.start)
    by_grid = VisualNavigator._reachable_from(walls, grid.start)
    return float((by_mask ^ by_grid).sum() / max(1, (by_mask | by_grid).sum()))


def overlay(image: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Imagem com as classes pintadas por cima: chão verde, espinhos vermelho e portão azul."""
    colors = {FLOOR: (60, 200, 0), SPIKES: (0, 0, 255), EXIT_GATE: (255, 90, 0)}
    painted = image.copy()
    for value, color in colors.items():
        painted[mask == value] = color
    result = cv2.addWeighted(painted, alpha, image, 1 - alpha, 0)
    edges = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    result[edges] = (255, 0, 255)
    result[mask == IGNORE] = image[mask == IGNORE] // 3
    return result


class Drafter:
    """Gera os rascunhos com os detectores que o bot já tem."""

    # Área em volta do centro de cada template: deck da ponte e vão com a grade do portão
    # O SpikeTracker aceita 0.6 porque confirma a placa em vários frames. Aqui só há uma imagem.
    SPIKES_UP_THRESHOLD, SPIKES_DOWN_THRESHOLD = 0.70, 0.6
    BRIDGE = (-110, -50, 110, 40)
    GATE = (-108, 4, 112, 108)

    def __init__(self, weights: Path) -> None:
        from src.vision.detector import ObjectDetector
        from src.vision.navigator import VisualNavigator
        from src.vision.screens import ScreenDetector

        self.navigator = VisualNavigator()
        self.templates = ScreenDetector(ROOT / "assets" / "templates")
        self.detector = ObjectDetector(weights)

    def boxes(self, sample: Sample, image: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]:
        if sample.position is None:  # as da coleta automática já trazem as detecções no .json
            sample.detections = [(d.label, (d.x1, d.y1, d.x2, d.y2)) for d in self.detector.detect(image)]
        return sample.detections

    def hidden(self, sample: Sample, image: np.ndarray) -> np.ndarray:
        small = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
        pet = self.navigator._pet_area(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)).astype(np.uint8)
        pet = cv2.resize(pet, (VIEW_W, VIEW_H), interpolation=cv2.INTER_NEAREST)
        return actor_area(image, [box for _, box in self.boxes(sample, image)], pet)

    def draft(
        self, sample: Sample, image: np.ndarray, colors: FloorColors, seeds: list[tuple[int, int]]
    ) -> tuple[np.ndarray, float]:
        """Máscara de classes e o quanto ela discorda da grade atual."""
        from src.vision.detector import Detection
        from src.vision.spikes import SpikeTracker

        rules = RULES.get(sample.biome, DraftRules())
        mask = np.where(draft_floor(image, colors, self.hidden(sample, image), seeds, rules), FLOOR, WALL)
        mask = mask.astype(np.uint8)
        if sample.biome == KNIGHT:  # os templates são só desta fase
            self._paint(mask, image, "wood_bridge", 0.6, self.BRIDGE, FLOOR)
            half_w, half_h = SpikeTracker.HALF_W, SpikeTracker.HALF_H
            for name, offset, threshold in (
                (SpikeTracker.DOWN, 0, self.SPIKES_DOWN_THRESHOLD),
                (SpikeTracker.UP, SpikeTracker.UP_OFFSET, self.SPIKES_UP_THRESHOLD),
            ):
                area = (-half_w, -half_h + offset, half_w, half_h + offset)
                self._paint(mask, image, name, threshold, area, SPIKES)
            self._paint(mask, image, "exit_gate", 0.8, self.GATE, EXIT_GATE)
        mask[:TOP], mask[BOTTOM:] = IGNORE, IGNORE
        detections = [Detection(name, 1.0, *box) for name, box in self.boxes(sample, image)]
        obstacles = self.navigator.build_obstacle_mask(image, detections)
        return mask, grid_disagreement(mask, self.navigator.build_grid(obstacles))

    def _paint(
        self, mask: np.ndarray, image: np.ndarray, name: str, threshold: float,
        area: tuple[int, int, int, int], value: int,
    ) -> None:
        for x, y, _ in self.templates.find_all(image, name, threshold):
            left, top, right, bottom = area
            rows = slice(max(0, round(y + top)), max(0, round(y + bottom)))
            mask[rows, max(0, round(x + left)) : max(0, round(x + right))] = value


def main() -> None:
    parser = argparse.ArgumentParser(description="Escolhe imagens e gera rascunhos das máscaras de chão.")
    parser.add_argument("--source", type=Path, default=ROOT / "dataset", help="Pasta com raw, raw_v2 e raw_auto.")
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / "best.pt", help="YOLO de inimigos e loot.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--per-biome", type=int, default=6, help="Imagens de cada bioma fora da Knight Fortress.")
    parser.add_argument("--max-similarity", type=float, default=0.87, help="Acima disto, a imagem é repetida.")
    parser.add_argument("--redo", action="store_true", help="Refaz a escolha e os rascunhos que já existem.")
    args = parser.parse_args()
    if (args.output / "index.csv").exists() and not args.redo:
        parser.error(f"{args.output} já tem rascunhos. Use --redo para refazer; as máscaras corrigidas não mudam.")

    samples = load_samples(args.source)
    chosen = select(samples, args.per_biome, args.max_similarity)
    print(f"{len(chosen)} de {len(samples)} imagens escolhidas.")

    # Uma imagem já corrigida continua na lista, mesmo que a escolha mude com as partidas novas
    corrected = {path.stem for path in (args.output / "masks").glob("*.png")}
    picked = {s.path.stem for s in chosen}
    chosen += [s for s in samples if s.path.stem in corrected - picked]

    folders = {name: args.output / name for name in ("images", "drafts", "masks", "previews")}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)

    drafter = Drafter(args.weights)
    # As cores vêm de imagens espalhadas pelo bioma inteiro, não só das escolhidas
    colors = {biome: FloorColors() for biome in {s.biome for s in chosen}}
    for biome in colors:
        group = [s for s in samples if s.biome == biome]
        for sample in group[:: max(1, len(group) // COLOR_SAMPLES)]:
            image = read_image(sample.path)
            known = ~drafter.hidden(sample, image)
            known[:TOP], known[BOTTOM:] = False, False
            colors[biome].learn(cv2.cvtColor(cv2.medianBlur(image, 5), cv2.COLOR_BGR2LAB), known)
    for model in colors.values():
        model.finish()

    for name in ("images", "drafts", "previews"):  # sobras da escolha anterior; masks nunca é apagada
        for path in folders[name].iterdir():
            path.unlink()
    rows = []
    for sample in chosen:
        image = read_image(sample.path)
        mask, disagreement = drafter.draft(sample, image, colors[sample.biome], trail_seeds(sample, samples))
        stem = sample.path.stem
        shutil.copy2(sample.path, folders["images"] / sample.path.name)
        write_png(folders["drafts"] / f"{stem}.png", mask)
        cv2.imencode(".jpg", overlay(image, mask))[1].tofile(folders["previews"] / f"{stem}.jpg")
        rows.append({
            "image": sample.path.name, "run": sample.run, "biome": sample.biome,
            "grid_disagreement": round(disagreement, 3), "floor": round(float((mask == FLOOR).mean()), 3),
        })
    with (args.output / "index.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for biome in dict.fromkeys(r["biome"] for r in rows):
        group = [r for r in rows if r["biome"] == biome]
        print(f"  {biome}: {len(group)} imagens, {len({r['run'] for r in group})} partida(s)")
    print(f"Rascunhos em {args.output}")


if __name__ == "__main__":
    main()
