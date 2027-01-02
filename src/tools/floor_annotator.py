"""Corrige os rascunhos das máscaras de chão em uma janela local. Nada sai desta máquina.

Uso:
    python -m src.tools.floor_annotator
    python -m src.tools.floor_annotator --only knight_fortress

Mouse:  botão esquerdo pinta, botão direito apaga (parede), roda muda o pincel.
        Shift + arrastar pinta um retângulo. Ctrl + clique preenche a região até o contorno.
Teclas: 1 chão, 2 espinhos, 3 portão de saída, 0 parede
        Espaço salva e vai para a próxima, A volta, D pula sem salvar
        Z desfaz, R volta ao rascunho, H mostra ou esconde a pintura, Q sai
"""

import argparse
from collections import Counter
import csv
from pathlib import Path
import zlib

import cv2
import numpy as np

from src.tools.floor_dataset import (
    CLASS_NAMES, EXIT_GATE, FLOOR, IGNORE, OUTPUT, SPIKES, TOP, WALL, overlay, read_image, write_png,
)

WINDOW = "Mascara do chao"
KEYS = {ord("0"): WALL, ord("1"): FLOOR, ord("2"): SPIKES, ord("3"): EXIT_GATE}
MAX_UNDO = 40
Point = tuple[int, int]


class MaskEditor:
    """Edição da máscara de uma imagem, sem depender da janela."""

    def __init__(self, image: np.ndarray, mask: np.ndarray) -> None:
        self.image = image
        self.mask = mask.copy()
        self._undo: list[np.ndarray] = []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self._outline = cv2.dilate(cv2.Canny(gray, 70, 170), np.ones((3, 3), np.uint8))

    def checkpoint(self) -> None:
        """Chamado antes de cada gesto, para o Z desfazer o traço inteiro."""
        self._undo = self._undo[-(MAX_UNDO - 1):] + [self.mask.copy()]

    def undo(self) -> None:
        if self._undo:
            self.mask = self._undo.pop()

    def stroke(self, start: Point, end: Point, radius: int, value: int) -> None:
        area = np.zeros(self.mask.shape, np.uint8)
        cv2.line(area, start, end, 1, max(1, 2 * radius))
        cv2.circle(area, end, radius, 1, -1)
        self._apply(area > 0, value)

    def rectangle(self, start: Point, end: Point, value: int) -> None:
        area = np.zeros(self.mask.shape, np.uint8)
        cv2.rectangle(area, start, end, 1, -1)
        self._apply(area > 0, value)

    def fill(self, point: Point, value: int) -> None:
        """Pinta a região em volta do ponto até os contornos do desenho e a borda da classe atual."""
        current = self.mask[point[1], point[0]]
        # O contorno e a mudança de classe seguram o preenchimento
        barrier = np.where((self._outline > 0) | (self.mask != current), 1, 0).astype(np.uint8)
        if barrier[point[1], point[0]]:
            return
        flood = cv2.copyMakeBorder(barrier, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
        cv2.floodFill(barrier, flood, point, 2, flags=4)
        area = cv2.dilate((barrier == 2).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        self._apply(area, value)

    def _apply(self, area: np.ndarray, value: int) -> None:
        self.mask[area & (self.mask != IGNORE)] = value


class Annotator:
    """Janela que percorre as imagens e grava em masks/ só o que foi aprovado."""

    def __init__(self, folder: Path, names: list[str]) -> None:
        self.folder = folder
        self.names = names
        self.value = FLOOR
        self.radius = 14
        self.show_mask = True
        self._drag: Point | None = None
        self._rectangle: Point | None = None
        self._painting = FLOOR
        self._cursor: Point = (0, 0)
        # Continua de onde parou
        pending = (i for i, name in enumerate(names) if not self._mask_path(name).exists())
        self.index = next(pending, 0)
        self._load()

    def _mask_path(self, name: str) -> Path:
        return self.folder / "masks" / f"{Path(name).stem}.png"

    def _draft(self) -> np.ndarray:
        path = self.folder / "drafts" / f"{Path(self.names[self.index]).stem}.png"
        return self._read_mask(path)

    @staticmethod
    def _read_mask(path: Path) -> np.ndarray:
        mask = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise OSError(f"máscara ilegível: {path}")
        return mask

    def _load(self) -> None:
        name = self.names[self.index]
        saved = self._mask_path(name)
        mask = self._read_mask(saved) if saved.exists() else self._draft()
        self.editor = MaskEditor(read_image(self.folder / "images" / name), mask)
        self._drag = self._rectangle = None

    def go(self, step: int) -> None:
        self.index = min(max(self.index + step, 0), len(self.names) - 1)
        self._load()

    def save(self) -> None:
        path = self._mask_path(self.names[self.index])
        path.parent.mkdir(parents=True, exist_ok=True)
        write_png(path, self.editor.mask)

    def on_mouse(self, event: int, x: int, y: int, flags: int, _: object) -> None:
        point = self._cursor = (min(max(x, 0), 1279), min(max(y, 0), 719))
        if event == cv2.EVENT_MOUSEWHEEL:
            self.radius = min(max(self.radius + (3 if flags > 0 else -3), 2), 80)
        elif event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            self._painting = self.value if event == cv2.EVENT_LBUTTONDOWN else WALL
            self.editor.checkpoint()
            if flags & cv2.EVENT_FLAG_CTRLKEY:
                self.editor.fill(point, self._painting)
            elif flags & cv2.EVENT_FLAG_SHIFTKEY:
                self._rectangle = point
            else:
                self._drag = point
                self.editor.stroke(point, point, self.radius, self._painting)
        elif event == cv2.EVENT_MOUSEMOVE and self._drag is not None:
            self.editor.stroke(self._drag, point, self.radius, self._painting)
            self._drag = point
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            if self._rectangle is not None:
                self.editor.rectangle(self._rectangle, point, self._painting)
            self._drag = self._rectangle = None

    def on_key(self, key: int) -> bool:
        """Trata uma tecla. Devolve False para sair."""
        if key in KEYS:
            self.value = KEYS[key]
        elif key == ord(" "):
            self.save()
            if self.index == len(self.names) - 1:
                return False
            self.go(1)
        elif key == ord("a"):
            self.go(-1)
        elif key == ord("d"):
            self.go(1)
        elif key == ord("z"):
            self.editor.undo()
        elif key == ord("r"):
            self.editor.checkpoint()
            self.editor.mask = self._draft()
        elif key == ord("h"):
            self.show_mask = not self.show_mask
        return key not in (ord("q"), 27)

    def render(self) -> np.ndarray:
        view = overlay(self.editor.image, self.editor.mask) if self.show_mask else self.editor.image.copy()
        if self._rectangle is not None:
            cv2.rectangle(view, self._rectangle, self._cursor, (0, 255, 255), 2)
        else:
            cv2.circle(view, self._cursor, self.radius, (0, 255, 255), 1)
        name = self.names[self.index]
        done = sum(self._mask_path(n).exists() for n in self.names)
        saved = "corrigida" if self._mask_path(name).exists() else "rascunho"
        lines = (
            f"{self.index + 1}/{len(self.names)}  {saved}  prontas: {done}  pintando: {CLASS_NAMES[self.value]}",
            "1 chao  2 espinhos  3 portao  0 parede | Ctrl+clique preenche  Shift+arrastar retangulo",
            "Espaco salva  A volta  D pula  Z desfaz  R rascunho  H esconde  Q sai",
        )
        cv2.rectangle(view, (0, 0), (view.shape[1], TOP - 4), (30, 30, 30), -1)
        for i, line in enumerate(lines):
            cv2.putText(view, line, (12, 22 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        return view

    def run(self) -> None:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        while True:
            cv2.imshow(WINDOW, self.render())
            key = cv2.waitKey(25) & 0xFF
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key != 0xFF and not self.on_key(ord(chr(key).lower())):
                break
        cv2.destroyAllWindows()


def ordered_names(folder: Path, only: str | None = None) -> list[str]:
    """Knight Fortress primeiro, alternando as partidas.

    Assim, corrigir só as primeiras já dá uma amostra justa para comparar o modelo com a grade. Começar pelas
    que mais discordam da grade faria a comparação pender contra ela.
    """
    with (folder / "index.csv").open(encoding="utf-8", newline="") as file:
        rows = [r for r in csv.DictReader(file) if only is None or r["biome"] == only]
    rows.sort(key=lambda r: zlib.crc32(r["image"].encode()))  # sorteio que não muda entre uma vez e outra
    seen: Counter[str] = Counter()
    turns = {}
    for row in rows:
        turns[row["image"]] = seen[row["run"]]
        seen[row["run"]] += 1
    rows.sort(key=lambda r: (r["biome"] != "knight_fortress", r["biome"], turns[r["image"]]))
    return [r["image"] for r in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description="Corrige as máscaras de chão em uma janela local.")
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    parser.add_argument("--only", help="Só um bioma, por exemplo knight_fortress.")
    args = parser.parse_args()
    if not (args.folder / "index.csv").exists():
        parser.error("Nenhum rascunho encontrado. Rode antes: python -m src.tools.floor_dataset")
    names = ordered_names(args.folder, args.only)
    if not names:
        parser.error("Nenhuma imagem desse bioma.")
    Annotator(args.folder, names).run()


if __name__ == "__main__":
    main()
