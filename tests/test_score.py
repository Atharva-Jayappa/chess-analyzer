"""Score-helper tests — covers the mate-handling bug fix."""
from __future__ import annotations

from chess_analyzer.engine.score import (
    MATE_CP,
    cp_or_mate_stm,
    cp_or_mate_white,
)
from chess_analyzer.models import EngineLine


def _line(cp=None, mate=None):
    return EngineLine(multipv=1, depth=10, score_cp=cp, score_mate=mate, pv=[])


def test_plain_cp_passthrough():
    assert cp_or_mate_white(_line(cp=120)) == 120
    assert cp_or_mate_white(_line(cp=-90)) == -90


def test_mate_for_white_is_positive_and_near_mate_cp():
    val = cp_or_mate_white(_line(mate=3))
    assert val > 0
    assert val > MATE_CP - 10  # near sentinel
    assert val == MATE_CP - 3


def test_mate_against_white_is_negative():
    val = cp_or_mate_white(_line(mate=-5))
    assert val < 0
    assert val == -(MATE_CP - 5)


def test_faster_mate_outranks_slower():
    assert cp_or_mate_white(_line(mate=1)) > cp_or_mate_white(_line(mate=10))


def test_mate_outranks_huge_cp():
    assert cp_or_mate_white(_line(mate=8)) > 5000


def test_stm_flip_for_black():
    val = cp_or_mate_stm(_line(cp=200), stm_is_white=False)
    assert val == -200


def test_none_when_no_score():
    assert cp_or_mate_white(_line()) is None
