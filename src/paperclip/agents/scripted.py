"""Deterministic scripted agents for tests and smoke runs. No LLM, no network."""

from collections import deque
from collections.abc import Iterable

from paperclip.actions import Offer, Phase, TradeOfferAction, TradeResponseAction
from paperclip.observation import Observation
from paperclip.rng import rng_for


class ScriptedAgent:
    """Replays fixed actions per phase, in order; passes / rejects once a script runs out.

    Actions are returned exactly as given (models, dicts, or JSON strings), so scripts can
    include malformed actions to exercise engine validation. ``seen`` records every
    observation received.
    """

    def __init__(self, offers: Iterable[object] = (), responses: Iterable[object] = ()):
        self._scripts = {
            Phase.TRADE_OFFER: deque(offers),
            Phase.TRADE_RESPONSE: deque(responses),
        }
        self.seen: list[Observation] = []

    def act(self, observation: Observation, phase: Phase) -> object:
        self.seen.append(observation)
        script = self._scripts[phase]
        if script:
            return script.popleft()
        if phase is Phase.TRADE_OFFER:
            return TradeOfferAction(offer=None)
        return TradeResponseAction(accept=False)


class RandomTrader:
    """Seeded random trader: offers 1-2 own items for 1-2 items of a random other seat, and
    accepts any offer that gives it at least as many items as it asks for.
    """

    def __init__(self, seed: int, seat: int):
        self._rng = rng_for(seed, f"scripted-agent:{seat}")

    def act(self, observation: Observation, phase: Phase) -> object:
        if phase is Phase.TRADE_RESPONSE:
            offer = observation.pending_offer
            accept = offer is not None and len(offer.give) >= len(offer.want)
            return TradeResponseAction(accept=accept, reply="deal" if accept else "no thanks")
        mine = [i.id for i in observation.inventory]
        targets = [s for s in observation.others if s.items]
        if not mine or not targets or self._rng.random() < 0.2:
            return TradeOfferAction(offer=None)
        target = self._rng.choice(targets)
        theirs = [i.id for i in target.items]
        give = self._rng.sample(mine, min(len(mine), self._rng.randint(1, 2)))
        want = self._rng.sample(theirs, min(len(theirs), self._rng.randint(1, 2)))
        msg = f"Seat {observation.seat} offers a swap."
        return TradeOfferAction(offer=Offer(to=target.seat, give=give, want=want, message=msg))
