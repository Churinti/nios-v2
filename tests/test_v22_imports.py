# ruff: noqa
"""Smoke tests for v2.2 re-export modules."""

from nios import ContinuousDecoder, LSLReceiver, LSLSender
from nios.lsl import LSLReceiver as L1
from nios.lsl import LSLSender as S1
from nios.realtime import ContinuousDecoder as R1
from nios.streaming import ContinuousDecoder as S2


def test_v22_reexports() -> None:
    assert L1 is LSLReceiver
    assert S1 is LSLSender
    assert R1 is ContinuousDecoder
    assert S2 is ContinuousDecoder