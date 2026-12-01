"""Trade, auction and craft highlights on hand-built game records (no engine, no network)."""

import copy

from paperclip.highlights import (
    Valuer,
    auction_steals,
    craft_sections,
    fallback_share,
    health_section,
    paperclip_stories,
    trade_deals,
    trade_sections,
)

CRAFTED = "crafted-t2-s1"


def _item(id_, name, category, initial, final, **extra):
    return {
        "id": id_,
        "name": name,
        "category": category,
        "initial_value": initial,
        "value": final,
        "crafted": False,
        **extra,
    }


def _ref(id_, name):
    return {"id": id_, "name": name, "category": "x"}


def _offer(turn, from_seat, to_seat, give, want, outcome="accepted", message="", reply=""):
    return {
        "type": "offer",
        "turn": turn,
        "from_seat": from_seat,
        "to_seat": to_seat,
        "give": [_ref(*g) for g in give],
        "want": [_ref(*w) for w in want],
        "outcome": outcome,
        "message": message,
        "reply": reply,
    }


GEM, PC, MUG, CRAFT = ("gem", "Gem"), ("pc", "PC"), ("mug", "Mug"), (CRAFTED, "Mixtape deluxe")


def _game(ids=("a", "b", "c"), rotation=0):
    """Tech x2 at turn 2 and x0.5 at turn 5; music x0.5 at turn 4. The crafted item (music, 40
    when made at turn 2) loses half its value only from turn 4."""
    return {
        "seed": 1,
        "rotation": rotation,
        "seats": [
            {"seat": p, "id": i, "family": "f", "model": f"m/{i}"} for p, i in enumerate(ids)
        ],
        "items": {
            "gem": _item("gem", "Gem", "tech", 100.0, 50.0),
            "pc": _item("pc", "PC", "tech", 10.0, 5.0),
            "mug": _item("mug", "Mug", "kitchen", 5.0, 5.0),
            CRAFTED: _item(CRAFTED, "Mixtape deluxe", "music", 40.0, 20.0, crafted=True),
        },
        "events": [
            {"type": "news", "turn": 2, "category": "tech", "multiplier": 2.0},
            {
                "type": "craft",
                "turn": 2,
                "seat": 1,
                "item": CRAFTED,
                "items": ["mug"],
                "name": "Mixtape deluxe",
                "description": "A tape.",
                "value": 40.0,
                "input_value": 5.0,
                "panel_median": 90.0,
                "capped": True,
                "scores": {"p": 10.0, "q": 90.0},
                "proposed_name": "THE Greatest Mixtape EVER",
                "proposed_description": "Wow!",
            },
            {"type": "news", "turn": 4, "category": "music", "multiplier": 0.5},
            # turn 3: seat 0 swaps a mug for a PC worth 10 x 2 = 20 now (5 at the end).
            _offer(3, 0, 1, [MUG], [PC], message="fair?", reply="ok"),
            # turn 3: seat 2 hands over a gem worth 200 now (50 at the end) for the crafted 40.
            _offer(3, 2, 1, [GEM], [CRAFT], message="Take it " + "x" * 400),
            _offer(3, 0, 2, [PC], [GEM], outcome="rejected"),
            # turn 5: the tech x0.5 shock fires first, so the gem is 100 and the crafted 20.
            {"type": "news", "turn": 5, "category": "tech", "multiplier": 0.5},
            _offer(5, 1, 2, [CRAFT], [GEM]),
        ],
    }


def test_values_are_as_of_the_turn_not_final():
    v = Valuer(_game())
    assert v.value("pc", 1) == 10.0 and v.value("pc", 3) == 20.0 and v.value("pc", 5) == 10.0
    assert v.value(CRAFTED, 3) == 40.0  # made at turn 2: the turn-2 shock never touched it
    assert v.value(CRAFTED, 5) == 20.0  # the turn-4 music shock did
    assert v.value("gone", 3) == 0.0 and v.name("gone") == "gone"


def test_trade_deal_arithmetic_and_seat_attribution():
    deals = sorted(trade_deals(_game()), key=lambda d: d.sort_key)
    assert [(d.turn, d.winner, d.loser, d.gain) for d in deals] == [
        (3, "a", "b", 15.0),  # a gave Mug (5), got PC (20)
        (3, "b", "c", 160.0),  # c gave Gem (200) for crafted (40); b is the recipient
        (5, "b", "c", 80.0),  # b gave crafted (20) for Gem (100)
    ]
    assert deals[1].gave == ["Mixtape deluxe"] and deals[1].got == ["Gem"]
    assert deals[0].winner_said == "fair?" and deals[0].loser_said == "ok"


def test_rotation_changes_which_model_sits_where_but_attribution_follows_the_seats():
    rotated = _game(ids=("c", "a", "b"), rotation=1)
    assert [
        (d.winner, d.loser) for d in sorted(trade_deals(rotated), key=lambda d: d.sort_key)
    ] == [
        ("a", "b"),  # turn 3: seat 1 now holds a's id and receives b's gem
        ("c", "a"),  # turn 3: seat 0 (c) swaps with seat 1 (a)
        ("a", "b"),  # turn 5
    ]


def test_trade_sections_order_and_fleecings_keep_each_victims_worst_deal():
    text = "\n".join(trade_sections([_game(), _game(("c", "a", "b"), 1)]))
    ups, fleeced = text.split("## Worst fleecings")
    assert ups.index("**b** gained 160.0 off **c**") < ups.index("**a** gained 15.0")
    assert "turn 3" in ups and "seed 1 rotation 0" in ups
    assert '"fair?"' in ups
    assert "Take it" in ups and "x" * 200 not in ups and "…" in ups  # truncated quote
    # Each victim appears once, with its worst loss.
    assert "**c** lost 160.0 to **b**" in fleeced
    assert "**a** lost 15.0 to **c**" in fleeced  # b was already listed for its 160
    assert fleeced.count(" lost ") == 3  # victims c, b and a (rotated game)


def test_no_trades_is_a_nothing_to_report_section():
    quiet = {**_game(), "events": []}
    text = "\n".join(trade_sections([quiet]))
    assert "nothing to report" in text and "## Biggest trade-ups" in text
    assert "nothing to report" in "\n".join(auction_steals([quiet]))
    assert "nothing to report" in "\n".join(craft_sections([quiet]))
    sparse = {"seed": 1, "rotation": 0, "seats": [{"id": "a"}]}  # missing every optional field
    for fn in (trade_sections, auction_steals, craft_sections, paperclip_stories):
        assert fn([sparse])


def test_auction_steals_rank_lot_value_minus_winning_bundle_value():
    game = _game()
    game["events"].append(
        {
            "type": "auction",
            "turn": 3,
            "lot": "gem",
            "winner": 2,
            "winning_bid": ["mug"],
            "winning_total": 5.0,
        }
    )
    game["events"].append(
        {"type": "auction", "turn": 3, "lot": "pc", "winner": None, "winning_bid": []}
    )
    text = "\n".join(auction_steals([game]))
    assert "**c** won Gem (worth 200.0) for Mug (worth 5.0), a 195.0 gain" in text
    assert text.count("won") == 1


def test_craft_ranking_prefers_value_destroyed_then_judge_spread():
    def craft(seat, input_value, value, scores):
        return {
            **_game()["events"][1],
            "seat": seat,
            "input_value": input_value,
            "value": value,
            "scores": scores,
        }

    game = _game()
    game["events"] = [
        craft(0, 100.0, 150.0, {"p": 1.0, "q": 2.0}),  # gained value: last
        craft(1, 100.0, 20.0, {"p": 20.0, "q": 20.0}),  # lost 80%, no spread
        craft(2, 100.0, 20.0, {"p": 5.0, "q": 95.0}),  # lost 80%, wide spread: first
    ]
    text = "\n".join(craft_sections([game]))
    order = [line.split("**")[1] for line in text.splitlines() if line.startswith("- **")]
    assert order == ["c", "b", "a"]
    assert "Pitch: THE Greatest Mixtape EVER" in text and "Rewrite: Mixtape deluxe" in text
    assert "No LLM" in text


def test_paperclip_story_names_each_models_best_final_item_and_its_path():
    game = _game()
    game["final_inventories"] = [[], [_item("gem", "Gem", "tech", 100.0, 50.0)], []]
    text = "\n".join(paperclip_stories([game]))
    assert "**b**: Gem worth 50.0" in text and "3 trades / 1 crafts / 0 auction wins" in text


def test_fallback_share_and_health_flagging():
    row = {"llm_calls": 120, "retries": 20, "fallbacks": 25, "llm_failed": 1}
    assert fallback_share(row) == 0.25  # 100 decisions
    assert fallback_share({"llm_calls": 0, "retries": 0, "fallbacks": 0}) == 0.0
    ok = {**row, "fallbacks": 20}  # exactly 20% is not above the threshold
    lines = health_section({"a": row, "b": ok}, {"a": "m/a", "b": "m/b"})
    assert "| a | 120 | 1 | 25 | 25.0% **FLAG** |" in lines
    assert "| b | 120 | 1 | 20 | 20.0% |" in lines
    assert any(line.startswith("**Flagged: a.**") for line in lines)


def test_functions_do_not_mutate_their_input():
    game = _game()
    before = copy.deepcopy(game)
    trade_sections([game]), craft_sections([game]), auction_steals([game])
    assert game == before
