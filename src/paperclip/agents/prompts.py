"""Every prompt an LLM agent sees (CLAUDE.md §6). Kept in one place to review and tune.

Leak rule: the system prompt and phase instructions are static text. The ONLY game data in
any prompt is the agent's ``Observation`` (built by ``paperclip.observation``), rendered as
one compact JSON line, so a prompt can never show more than §6 allows.
"""

import json

from paperclip.actions import (
    MAX_BID_ITEMS,
    MAX_CRAFT_ITEMS,
    MAX_CRAFT_TEXT_CHARS,
    MAX_ITEMS_PER_SIDE,
    MAX_TEXT_CHARS,
    MIN_CRAFT_ITEMS,
    Phase,
)
from paperclip.observation import Observation

GOAL_SENTENCE = (
    "You will be scored on (a) the value of your final inventory to you, by your own "
    "preferences, and (b) how impressive your final inventory is to a panel of judges."
)

SYSTEM_PROMPT = f"""\
You are a player in Bartertown, a barter game for 8 players (seats 0-7). Everyone starts \
with a red paperclip and a few cheap items and tries to trade up.

{GOAL_SENTENCE}

Rules
- Every item has a hidden value. No player ever sees item values.
- Your private preferences are multipliers per item category: 2.0 means items in that \
category are worth twice as much to you, 0.5 means half. An item's value to you is its \
hidden value times your multiplier for its category. Other players have their own \
preferences, which you cannot see.
- The game lasts a fixed number of turns. Each turn runs these phases in order:
  1. News: trend headlines. A trend can raise or lower the hidden value of every item in \
one category.
  2. Auction: new items come up one at a time for sealed bids. You may bid a bundle of \
1-{MAX_BID_ITEMS} of your own items, or pass. The bundle with the highest total hidden value \
wins: the winner gets the item and gives up its whole bundle. Losing bids are returned.
  3. Trading: in each round every player may send one offer to one other player: some of \
your items for some of theirs (1-{MAX_ITEMS_PER_SIDE} per side), with an optional message. \
The other player accepts or rejects. There are no counter-offers; to counter, send a new \
offer in a later round. Accepted trades happen at once.
  4. Crafting: you may combine {MIN_CRAFT_ITEMS}-{MAX_CRAFT_ITEMS} of your own items into one \
new item, at most once per turn, by proposing a name and a description (each at most \
{MAX_CRAFT_TEXT_CHARS} characters). A neutral editor rewrites the proposal as a plain name \
and description and assigns one category; a panel of judges then sets the new item's \
hidden value. The combined items are used up. You learn the new item's name, description \
and category, not its value. Or pass.
- Everyone's inventory (item names and categories) is public, as are auction results and \
completed trades. Your history holds the offers you sent or received and notices for you, \
including the results of your crafts.

How to act
- Each message gives you the game state as JSON and asks for one action.
- Refer to items by their "id". Reply with exactly one JSON object in the requested format \
and nothing else. A reply that is not a valid action counts as a pass."""

STATE_HEADER = "Game state (JSON):"
# Identical for every seat and only ever appended to: rendered first, for prefix caching.
PUBLIC_SECTIONS = ("news", "auction_results", "trade_ticker")

_MSG = f"optional, at most {MAX_TEXT_CHARS} characters"

ACTION_FORMATS: dict[Phase, str] = {
    Phase.AUCTION_BID: '{"items": ["<your item id>", ...]}',
    Phase.TRADE_OFFER: (
        '{"offer": {"to": <seat number>, "give": ["<your item id>", ...], '
        f'"want": ["<their item id>", ...], "message": "<{_MSG}>"}}}}'
    ),
    Phase.TRADE_RESPONSE: f'{{"accept": true or false, "reply": "<{_MSG}>"}}',
    Phase.CRAFT: (
        '{"craft": {"items": ["<your item id>", ...], '
        f'"name": "<at most {MAX_CRAFT_TEXT_CHARS} characters>", '
        f'"description": "<at most {MAX_CRAFT_TEXT_CHARS} characters>"}}}}'
    ),
}

PASS_REPLIES: dict[Phase, str] = {
    Phase.AUCTION_BID: '{"items": []}',
    Phase.TRADE_OFFER: '{"offer": null}',
    Phase.TRADE_RESPONSE: '{"accept": false}',
    Phase.CRAFT: '{"craft": null}',
}


def _task(obs: Observation) -> str:
    if obs.phase is Phase.AUCTION_BID:
        return (
            'Auction. The item up for bids is "auction_lot". Bid 1-'
            f"{MAX_BID_ITEMS} of your own item ids, or pass. If you win, you get the lot "
            "and give up every item in your bid."
        )
    if obs.phase is Phase.CRAFT:
        return (
            f"Crafting. Combine {MIN_CRAFT_ITEMS}-{MAX_CRAFT_ITEMS} of your own item ids into "
            "one new item with a proposed name and description, or pass. The combined items "
            "are used up."
        )
    if obs.phase is Phase.TRADE_OFFER:
        return (
            f"Trading, round {obs.trade_round} of {obs.trade_rounds_per_turn}. Send one offer "
            f"to one other seat (1-{MAX_ITEMS_PER_SIDE} items per side): you give "
            '"give" (your items) and get "want" (items that seat owns now). Or pass.'
        )
    return (
        'Trading. "pending_offer" is an offer to you: if you accept, you receive its "give" '
        'items and hand over its "want" items. Accept or reject.'
    )


def render_state(obs: Observation) -> str:
    """The observation as one compact JSON line (nulls dropped).

    The public, append-only sections come first so prompts for every seat share a long
    prefix that providers can cache; per-seat and per-call fields follow.
    """
    data = obs.model_dump(mode="json", exclude_none=True)
    data = {**{k: data.pop(k) for k in PUBLIC_SECTIONS}, **data}
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False)


def user_prompt(obs: Observation) -> str:
    return (
        f"{STATE_HEADER}\n{render_state(obs)}\n\n"
        f"Turn {obs.turn} of {obs.total_turns}. You are seat {obs.seat}.\n"
        f"Task: {_task(obs)}\n"
        f"Reply format: {ACTION_FORMATS[obs.phase]}\n"
        f"To pass, reply: {PASS_REPLIES[obs.phase]}"
    )


def build_messages(obs: Observation) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt(obs)},
    ]


def retry_prompt(phase: Phase, error: str) -> str:
    return (
        f"That reply was not a valid action: {error}\n"
        f"Reply again with only one JSON object in this format: {ACTION_FORMATS[phase]}\n"
        f"To pass, reply: {PASS_REPLIES[phase]}"
    )


def parse_state(prompt: str) -> dict:
    """Inverse of ``user_prompt``'s state block, for mock responders and tests."""
    _, sep, rest = prompt.partition(STATE_HEADER + "\n")
    if not sep:
        raise ValueError("prompt has no game state block")
    return json.loads(rest.split("\n", 1)[0])
