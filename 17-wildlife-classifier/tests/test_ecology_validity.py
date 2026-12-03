"""Tests for ecological biodiversity invariants (Shannon, Simpson, Pielou, Chao1)."""

from __future__ import annotations

import math
from datetime import datetime

import pytest

from wild_eye.analytics.biodiversity_metrics import (
    Sighting,
    compute_chao1_richness,
    compute_pielou_evenness,
    compute_shannon_index,
    compute_simpson_index,
)


def _sightings(counts: dict[str, int]) -> list[Sighting]:
    out = []
    for sp, n in counts.items():
        for _ in range(n):
            out.append(Sighting(species=sp, timestamp=datetime(2026, 6, 1), camera_id="CAM1"))
    return out


def test_shannon_simpson_pielou_and_chao1_invariants() -> None:
    single = _sightings({"deer": 50})
    assert compute_shannon_index(single) == pytest.approx(0.0, abs=1e-6)
    assert compute_chao1_richness(single) == pytest.approx(1.0)

    uniform = _sightings({"deer": 25, "bear": 25, "fox": 25, "elk": 25})
    assert compute_shannon_index(uniform) == pytest.approx(math.log(4), rel=1e-3)
    assert compute_pielou_evenness(uniform) == pytest.approx(1.0, rel=1e-3)
    assert compute_simpson_index(uniform) == pytest.approx(0.75, abs=0.02)

    # Many singletons -> Chao1 estimates higher unseen richness than S_obs
    rare_heavy = _sightings({"deer": 50, "wolf": 1, "lynx": 1, "marten": 1, "bobcat": 1})
    assert compute_chao1_richness(rare_heavy) > 5.0
