"""Teclado e mouse do Windows: os comandos vão para a janela em foco, que precisa ser a do jogo."""

from collections.abc import Collection

from src.input import mouse


class FocusedInput:
    def key_down(self, key: str, pause: bool = False) -> None:
        import pydirectinput

        pydirectinput.keyDown(key, _pause=pause)

    def key_up(self, key: str, pause: bool = False) -> None:
        import pydirectinput

        pydirectinput.keyUp(key, _pause=pause)

    def repeat(self, keys: Collection[str]) -> None:
        """Nada a fazer: o Windows guarda quais teclas estão apertadas."""

    def release(self, keys: Collection[str]) -> None:
        """Ignora o failsafe: com o cursor no canto da tela, ele impediria de soltar as teclas."""
        import pydirectinput

        failsafe, pydirectinput.FAILSAFE = pydirectinput.FAILSAFE, False
        try:
            for key in keys:
                pydirectinput.keyUp(key, _pause=False)
        finally:
            pydirectinput.FAILSAFE = failsafe

    def move_to(self, x: int, y: int) -> bool:
        import pydirectinput

        pydirectinput.failSafeCheck()
        return mouse.move_to(x, y)

    def click_at(self, x: int, y: int) -> bool:
        return mouse.click_at(x, y)
