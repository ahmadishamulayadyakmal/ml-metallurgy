"""Regression tests for the strict heat-treatment parser in prepare_data.py."""

import numpy as np

from scripts.prepare_data import extract_dur_min, extract_temp


def test_temperature_traps():
    assert extract_temp("1160 ± 10°C") == 1160.0
    assert extract_temp("1020°±5°C") == 1020.0
    assert extract_temp("room temperature") == 25.0
    assert extract_temp("800-900 °C") == 850.0
    assert extract_temp("515°C") == 515.0
    assert np.isnan(extract_temp("10 °C/min"))
    assert np.isnan(extract_temp("as per Fig. 9 c"))
    assert np.isnan(extract_temp("20 °C superheat"))


def test_duration_units():
    assert extract_dur_min("2 h") == 120.0
    assert extract_dur_min("30 min") == 30.0
    assert extract_dur_min("300 s") == 5.0
    assert np.isnan(extract_dur_min("not reported"))
