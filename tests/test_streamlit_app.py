"""Automated Streamlit AppTest suite verifying all 8 pages render cleanly."""

from __future__ import annotations

import pathlib
import pytest
from streamlit.testing.v1 import AppTest

ROOT = pathlib.Path(__file__).resolve().parent.parent

VIEW_FILES = [
    "frontend/views/executive_overview.py",
    "frontend/views/customer_explorer.py",
    "frontend/views/data_quality.py",
    "frontend/views/segmentation_hmm.py",
    "frontend/views/model_performance.py",
    "frontend/views/explainable_ai.py",
    "frontend/views/q_learning_policy.py",
    "frontend/views/budget_simulator.py",
]


def test_app_entrypoint_starts_cleanly():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("rel_path", VIEW_FILES)
def test_each_view_renders_without_exceptions(rel_path: str):
    at = AppTest.from_file(str(ROOT / rel_path), default_timeout=45)
    at.run()
    assert not at.exception, f"{rel_path} raised: {[e.value for e in at.exception]}"


def test_model_performance_threshold_slider_updates():
    at = AppTest.from_file(str(ROOT / "frontend/views/model_performance.py"), default_timeout=30)
    at.run()
    assert not at.exception
    at.slider(key="mp_thr_slider").set_value(0.50).run()
    assert not at.exception, [e.value for e in at.exception]


def test_budget_simulator_zero_budget_preset():
    at = AppTest.from_file(str(ROOT / "frontend/views/budget_simulator.py"), default_timeout=45)
    at.run()
    assert not at.exception
    # Click Zero Budget preset button (5th button on page)
    zero_btn = [b for b in at.button if "Zero Budget" in b.label][0]
    zero_btn.click().run()
    assert not at.exception, [e.value for e in at.exception]
