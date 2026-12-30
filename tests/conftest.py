import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataclasses import replace

import pytest


@pytest.fixture
def clean_freeze_fixture(tmp_path):
    """Phase 2 gate 판정용 불변 probe (셸·실제 평가 파일을 건드리지 않음)."""
    from run_phase2_test import GateProbe
    return GateProbe(
        dirty=False,
        head="abc123",
        freeze_tag_commit="abc123",
        hashes_match=True,
        test_receipt_matches=True,
        output_exists=False,
        opened_marker_exists=False,
        run_dir=tmp_path / "sept-oos-v1",
    )


@pytest.fixture
def dirty_freeze_fixture(clean_freeze_fixture):
    return replace(clean_freeze_fixture, dirty=True)


@pytest.fixture
def opened_freeze_fixture(clean_freeze_fixture):
    return replace(clean_freeze_fixture, opened_marker_exists=True)
