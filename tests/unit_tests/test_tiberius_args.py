"""Tests for the command line switch of the spliced-stop reprediction."""

import sys
from unittest import mock

from tiberius.tiberius_args import parseCmd


def _parse(*flags):
    argv = ["tiberius.py", "--genome", "g.fa", "--model_cfg", "m", *flags]
    with mock.patch.object(sys, "argv", argv):
        return parseCmd()


def test_spliced_stop_reprediction_is_on_by_default():
    args = _parse()
    assert args.no_spliced_stop_reprediction is False


def test_no_spliced_stop_reprediction_flag():
    args = _parse("--no_spliced_stop_reprediction")
    assert args.no_spliced_stop_reprediction is True
