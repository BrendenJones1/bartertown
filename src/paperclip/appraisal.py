"""The crafting appraiser interface (CLAUDE.md §5.4): the engine's only window on judges.

The engine hands an ``Appraiser`` a craft proposal, the input items as public views (name,
category, description: never values) and the crafting seat. The appraiser returns the
normalized item and the panel's median value estimate, or raises ``AppraisalError``. The engine
then applies the cap, destroys the inputs and mints the item. ``paperclip.judges`` provides
the LLM-backed appraiser; ``FixedAppraiser`` is a deterministic stand-in for tests.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from paperclip.actions import CraftProposal
from paperclip.observation import OwnItem


class AppraisalError(Exception):
    """The craft cannot be appraised (normalizer failed, or no judge gave a valid score)."""


@dataclass(frozen=True)
class Appraisal:
    """A normalized craft and its uncapped value estimate.

    ``scores`` (judge family -> score) and ``dropped`` (judge family -> why it was left out of
    the median) are for the hidden event log only.
    """

    name: str
    description: str
    category: str
    value: float  # panel median, before the engine applies the cap
    scores: Mapping[str, float] = field(default_factory=dict)
    dropped: Mapping[str, str] = field(default_factory=dict)


class Appraiser(Protocol):
    def appraise(self, proposal: CraftProposal, inputs: Sequence[OwnItem], seat: int) -> Appraisal:
        """Normalize and value ``proposal``. Raise ``AppraisalError`` to abort the craft."""
        ...


class FixedAppraiser:
    """Deterministic appraiser: keeps the proposed name and description, takes the first
    input's category, and values every craft at ``value`` (a number or a function of the
    proposal). Raises ``AppraisalError`` for crafting seats in ``fail_seats``. ``calls``
    records every ``(proposal, inputs, seat)`` it was given.
    """

    def __init__(
        self,
        value: float | Callable[[CraftProposal], float] = 100.0,
        *,
        fail_seats: Sequence[int] = (),
    ) -> None:
        self.value = value
        self.fail_seats = set(fail_seats)
        self.calls: list[tuple[CraftProposal, list[OwnItem], int]] = []

    def appraise(self, proposal: CraftProposal, inputs: Sequence[OwnItem], seat: int) -> Appraisal:
        self.calls.append((proposal, list(inputs), seat))
        if seat in self.fail_seats:
            raise AppraisalError("scripted failure")
        value = self.value(proposal) if callable(self.value) else self.value
        return Appraisal(proposal.name, proposal.description, inputs[0].category, value)
