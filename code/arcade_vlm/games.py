"""Implement this interface and register a constructor to add a game."""

from collections.abc import Callable
from typing import Protocol

from PIL import Image

from .cracer import Cracer


class Game(Protocol):
    instructions: str

    def frame(self) -> Image.Image: ...

    def step(self, reply: str) -> bool:
        """Advance one decision, applying a fallback for an invalid reply. Return validity."""
        ...

    @property
    def outcome(self) -> str | None:
        """Return 'won', 'lost', or None while playing."""
        ...

    def score(self) -> float:
        """Score the current position in [0, 1], including at the decision limit."""
        ...


GAMES: dict[str, Callable[[int], Game]] = {"cracer": Cracer}
