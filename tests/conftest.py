import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest


@pytest.fixture(autouse=True)
def measured_prealign(monkeypatch, tmp_path):
    """장비 PC의 out/prealign_mode.json을 읽지 않게 한다. 기본은 측정 방식, 고정 회전은 그 시험에서 켠다."""
    from tools import prealign_sequence
    monkeypatch.setattr(prealign_sequence, "MODE_FILE", tmp_path / "prealign_mode.json")
