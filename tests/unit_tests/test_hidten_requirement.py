"""The restrictive HMM must refuse to run on a hidten without the
transitioner activation API (hidten < 1.0.0)."""

import pytest

pytest.importorskip("bricks2marble")
pytest.importorskip("tensorflow")

from hidten.tf import TFTransitioner

from tiberius import hmm


def test_current_hidten_passes():
    hmm._require_hidten_activation_api()


def test_old_hidten_is_rejected(monkeypatch):
    monkeypatch.delattr(TFTransitioner, "activation_start")
    with pytest.raises(RuntimeError, match="hidten >= 1.0.0"):
        hmm._require_hidten_activation_api()
