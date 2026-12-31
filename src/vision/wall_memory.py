"""Memória curta das paredes que passam por trás do personagem.

O corpo e o nome do personagem ficam fixos no centro da tela e escondem o cenário. A parede que está
ali agora, porém, estava à vista alguns frames antes: basta acompanhá-la pelo deslocamento da câmera.
"""

import cv2
import numpy as np


class WallMemory:
    """Evidência de parede em cada pixel da máscara de obstáculos, alinhada ao frame atual."""

    # Peso do frame novo na evidência. Com o limiar abaixo, uma parede precisa de 2 frames seguidos para
    # valer, o que descarta números de dano e efeitos, e sobrevive a 1 frame de falha do Canny.
    LEARNING_RATE = 0.3
    THRESHOLD = 0.5 * 255
    # Ganho mínimo de sobreposição para corrigir a posição da memória em 1 pixel. Evita que ela trema
    # atrás de inimigos ou do pet; uma parede de 3 a 4 pixels de largura perde 25% ou mais.
    MIN_ALIGNMENT_GAIN = 1.1

    def __init__(self, view_size: tuple[int, int]) -> None:
        self._view_w, self._view_h = view_size  # tela inteira na unidade do espaço global
        self.reset()

    def reset(self) -> None:
        self._evidence: np.ndarray | None = None
        self._seen: np.ndarray | None = None  # 1 onde o cenário já esteve à vista alguma vez
        self._pending = (0.0, 0.0)

    def move(self, dx: float, dy: float) -> None:
        """Registra o passo do personagem, na unidade do espaço global."""
        self._pending = (self._pending[0] + dx, self._pending[1] + dy)

    def observe(self, mask: np.ndarray, hidden: np.ndarray, body: np.ndarray | None = None) -> None:
        """Aprende as paredes à vista. Onde hidden é True, mantém o que já se sabia.

        body é a parte de hidden encoberta pelo personagem, onde pode haver parede nunca vista.
        """
        if self._evidence is None or self._seen is None or self._evidence.shape != mask.shape:
            self._evidence = np.zeros(mask.shape, dtype=np.float32)
            self._seen = np.zeros(mask.shape, dtype=np.uint8)
            self._pending = (0.0, 0.0)
        known = self._evidence
        px, py = self._camera_shift(mask.shape)
        if px or py:
            known = self._align(self._translate(known, px, py), mask, hidden)
            self._seen = self._translate(self._seen, px, py)
        self._seen[~(hidden if body is None else body)] = 1
        seen = cv2.addWeighted(known, 1 - self.LEARNING_RATE, mask, self.LEARNING_RATE, 0, dtype=cv2.CV_32F)
        self._evidence = np.where(hidden, known, seen)

    def walls(self) -> np.ndarray:
        """Matriz booleana, do tamanho da máscara observada, com as paredes lembradas."""
        if self._evidence is None:
            raise RuntimeError("observe() precisa ser chamado antes de walls()")
        return self._evidence >= self.THRESHOLD

    def unseen(self) -> np.ndarray:
        """Matriz booleana com o que o personagem encobre desde sempre, onde não se sabe se há parede."""
        if self._seen is None:
            raise RuntimeError("observe() precisa ser chamado antes de unseen()")
        return self._seen == 0

    def clear(self, area: tuple[slice, slice]) -> None:
        """Apaga uma área que se mostrou livre, como o ponto onde o personagem está pisando."""
        if self._evidence is not None and self._seen is not None:
            self._evidence[area] = 0
            self._seen[area] = 1

    def _camera_shift(self, shape: tuple[int, ...]) -> tuple[int, int]:
        """Deslocamento da câmera em pixels inteiros. Guarda o resto, para não borrar a memória."""
        rows, cols = shape
        scale_x, scale_y = self._view_w / cols, self._view_h / rows
        # O cenário anda no sentido oposto ao do personagem
        px, py = round(-self._pending[0] / scale_x), round(-self._pending[1] / scale_y)
        self._pending = (self._pending[0] + px * scale_x, self._pending[1] + py * scale_y)
        return px, py

    def _align(self, evidence: np.ndarray, mask: np.ndarray, hidden: np.ndarray) -> np.ndarray:
        """Corrige em até 1 pixel o erro da odometria, usando as paredes que continuam à vista.

        O erro é de poucos por cento, mas se acumula enquanto a parede está escondida, e ali 2 ou 3
        pixels já a colocam do outro lado do personagem.
        """
        visible = np.where(hidden, 0, mask).astype(np.uint8)
        walls = (evidence >= self.THRESHOLD).astype(np.uint8)
        rows, cols = walls.shape
        center = visible[1 : rows - 1, 1 : cols - 1]

        def overlap(px: int, py: int) -> int:
            moved = walls[1 - py : rows - 1 - py, 1 - px : cols - 1 - px]
            return cv2.countNonZero(cv2.bitwise_and(center, center, mask=moved))

        offsets = [(px, py) for px in (-1, 0, 1) for py in (-1, 0, 1)]
        scores = {offset: overlap(*offset) for offset in offsets}
        # Em empate vence a menor correção: um muro reto não diz nada sobre o eixo paralelo a ele
        best = max(offsets, key=lambda offset: (scores[offset], -abs(offset[0]) - abs(offset[1])))
        if scores[best] <= scores[0, 0] * self.MIN_ALIGNMENT_GAIN:
            return evidence
        return self._translate(evidence, *best)

    @staticmethod
    def _translate(evidence: np.ndarray, px: int, py: int) -> np.ndarray:
        shift = np.array([[1, 0, px], [0, 1, py]], dtype=np.float32)
        return cv2.warpAffine(evidence, shift, evidence.shape[::-1], flags=cv2.INTER_NEAREST)
