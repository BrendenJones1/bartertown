"""Agent interface (CLAUDE.md §8)."""

from typing import Protocol

from paperclip.actions import Phase
from paperclip.observation import Observation


class Agent(Protocol):
    def act(self, observation: Observation, phase: Phase) -> object:
        """Return an action for ``phase``: its schema model (``paperclip.actions.SCHEMAS``),
        an equivalent dict, or a JSON string. The engine validates whatever comes back and
        treats anything invalid as a pass, so agents need not be trusted.
        """
        ...
