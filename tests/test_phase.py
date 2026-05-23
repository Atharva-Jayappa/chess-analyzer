"""Phase classifier tests."""
from __future__ import annotations

from chess_analyzer.features.phase import classify_game, transition_zone_mask


def test_starting_position_is_opening():
    phases = classify_game(["e4"])
    assert phases == ["opening"]


def test_main_italian_stays_opening_then_middlegame():
    moves = "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6 d4 exd4 cxd4 Bb4+ Nc3".split()
    phases = classify_game(moves)
    assert phases[0] == "opening"
    assert phases[-1] in {"opening", "middlegame"}
    # After the central capture (exd4), opening should not last forever.
    assert "middlegame" in phases or len(phases) < 13


def test_queenless_low_material_is_endgame():
    # Long game ending in a pure rook endgame.
    moves = (
        "e4 e5 Nf3 Nc6 Bb5 a6 Bxc6 dxc6 O-O f6 d4 exd4 Nxd4 Bc5 Nf3 Qxd1 "
        "Rxd1 Nh6 b3 Nf7 Bb2 O-O Nbd2 Re8 Nc4 Bd6 Nxd6 Nxd6 Nd4 Rd8 "
        "c4 c5 Nf3 Bg4 h3 Bxf3 gxf3 Nxe4 fxe4 Rxd1+ Rxd1 c6 Re1 b5 "
        "cxb5 axb5 Bxf6 gxf6"
    ).split()
    phases = classify_game(moves)
    assert phases[-1] == "endgame"


def test_phases_are_monotonic():
    """Once we leave a phase, we don't return."""
    moves = (
        "d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7 e3 O-O Nf3 Nbd7 Rc1 c6 Bd3 dxc4 "
        "Bxc4 Nd5 Bxe7 Qxe7 O-O Nxc3 Rxc3 e5 dxe5 Nxe5 Nxe5 Qxe5 "
        "Qd6 Qxd6 Rxd6"
    ).split()
    phases = classify_game(moves)
    seen_order = []
    for p in phases:
        if not seen_order or seen_order[-1] != p:
            seen_order.append(p)
    # Allowed sequences: any non-decreasing chain through opening→middle→endgame.
    rank = {"opening": 0, "middlegame": 1, "endgame": 2}
    for a, b in zip(seen_order, seen_order[1:]):
        assert rank[b] >= rank[a], f"Phase regressed: {seen_order}"


def test_transition_zone_marks_neighborhood():
    phases = ["opening"] * 5 + ["middlegame"] * 5 + ["endgame"] * 5
    mask = transition_zone_mask(phases, radius=2)
    # Around index 5 and index 10.
    assert mask[3] and mask[4] and mask[5] and mask[6] and mask[7]
    assert mask[8] and mask[9] and mask[10] and mask[11] and mask[12]
    # Center of opening should NOT be marked.
    assert not mask[0]
    assert not mask[14]
