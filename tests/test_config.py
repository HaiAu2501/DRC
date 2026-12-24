from __future__ import annotations

import pytest

from src.experiments.runner import _compose_config
from src.experiments.specs import EXPERIMENTS


@pytest.mark.parametrize("profile", ("default", "paper", "smoke"))
def test_configuration_composes(profile: str) -> None:
    cfg = _compose_config(["paths.root=/tmp/drc", f"experiment={profile}"])
    assert cfg.monitor.name == "ours"


@pytest.mark.parametrize("number", sorted(EXPERIMENTS))
def test_every_method_has_a_configuration(number: int) -> None:
    for method in EXPERIMENTS[number].methods:
        cfg = _compose_config(["paths.root=/tmp/drc", f"monitor={method}"])
        assert cfg.monitor.name == method
