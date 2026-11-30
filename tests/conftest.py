import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest


@pytest.fixture(autouse=True)
def measured_prealign(monkeypatch):
    """기본 시험은 YOLO 측정 방식을 본다. 고정 회전(fixed_turn)은 그 시험에서 따로 켠다."""
    from tools import prealign_sequence
    load = prealign_sequence.load

    def load_measured(*args, **kwargs):
        cfg = load(*args, **kwargs)
        cfg["prealign"].pop("fixed_turn", None)
        return cfg
    monkeypatch.setattr(prealign_sequence, "load", load_measured)
