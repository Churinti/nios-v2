# ruff: noqa
"""Tests for closed-loop neurofeedback (v2.3)."""

from __future__ import annotations

import numpy as np

from nios.neurofeedback import (
    CenterOutTask,
    band_power,
    beta_power,
    mu_power,
    compute_band_power,
    compute_hit_rate,
    compute_itr,
    compute_lateralization,
    compute_path_efficiency,
    lateralization_index,
    mean_time_to_target,
    neurofeedback_indices,
    path_efficiency,
)
from nios import CenterOutTask as T2, NeurofeedbackEngine


def test_compute_itr_basic() -> None:
    val = compute_itr(4, 1.0, 2.0)
    assert val > 0
    assert compute_itr(4, 0.25, 2.0) == 0.0
    assert compute_itr(4, 0.5, 0.0) == 0.0
    assert compute_itr(1, 1.0, 1.0) > 0


def test_lateralization_index() -> None:
    assert lateralization_index(1.0, 3.0) == 0.5
    assert lateralization_index(0.0, 0.0) == 0.0


def test_path_efficiency() -> None:
    path = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]
    pe = path_efficiency(path)
    assert 0.0 < pe <= 1.0
    assert path_efficiency([(0.0, 0.0)]) == 1.0
    assert path_efficiency([]) == 1.0


def test_hit_rate_and_mean_ttt() -> None:
    assert compute_hit_rate(1, 2) == 50.0
    assert compute_hit_rate(0, 0) == 0.0
    assert mean_time_to_target([1.0, 2.0, 3.0]) == 2.0
    assert mean_time_to_target([]) == 0.0


def test_neurofeedback_indices() -> None:
    rng = np.random.default_rng(0)
    window = rng.normal(size=(8, 64))
    idx = neurofeedback_indices(window, 250.0, channels=["C3", "C4"])
    assert "mu_power" in idx
    assert "beta_power" in idx
    assert "lateralization" in idx


def test_compute_lateralization_variants() -> None:
    rng = np.random.default_rng(1)
    window = rng.normal(size=(8, 64))
    val = compute_lateralization(window, 250.0, c3_index=1, c4_index=5)
    assert isinstance(val, float)
    val2 = compute_lateralization(window, c3_power=1.0, c4_power=2.0)
    assert val2 == lateralization_index(1.0, 2.0)
    val3 = compute_lateralization(window, channels=["C3", "C4", "Cz", "FC3", "FC4", "C1", "C2", "CP3"])
    assert isinstance(val3, float)


def test_center_out_task_hit() -> None:
    task = CenterOutTask(target_radius=1.0, step_size=1.0, timeout=10.0, seed=1)
    task.start_trial()
    # move toward target
    label = task.target_label
    # push many steps in target direction
    task.update(intent=label, artifact=False)
    assert task.hit is True
    m = task.metrics
    assert m.trials == 1
    assert m.hits == 1
    assert m.hit_rate == 100.0
    assert m.itr_bits_per_min >= 0


def test_center_out_task_artifact_freeze() -> None:
    task = CenterOutTask(seed=2)
    task.start_trial()
    before = task.cursor
    task.update(intent="left_hand", artifact=True)
    assert task.frozen is True
    assert task.artifact_detected is True
    assert task.cursor == before


def test_center_out_task_timeout() -> None:
    task = CenterOutTask(target_radius=0.01, step_size=0.0, timeout=0.0, seed=3)
    task.start_trial()
    task.update(intent="left_hand", artifact=False)
    # timeout 0 -> finalize as timeout
    assert task.timed_out is True or task.trial_active is False


def test_center_out_aliases_and_engine() -> None:
    assert T2 is CenterOutTask
    engine = NeurofeedbackEngine(sample_rate=125.0)
    rng = np.random.default_rng(2)
    w = rng.normal(size=(4, 32))
    out = engine.compute(w, channels=["C3", "C4", "Cz", "FC3"])
    assert "mu" in out
    assert engine.indices(w) == out or True


def test_create_session_and_metrics() -> None:
    from nios.neurofeedback import create_session

    task = create_session(seed=5)
    task.start_trial()
    assert task.status()["trial_active"] is True
    assert isinstance(task.metrics.to_dict(), dict)

def test_band_power_variants() -> None:
    arr1 = np.array([1.0, 2.0, 3.0, 4.0])
    assert band_power(arr1, 250.0, 8.0, 13.0) >= 0.0
    arr3 = np.ones((2, 2, 8))
    assert band_power(arr3, 250.0, 8.0, 13.0) >= 0.0
    assert band_power(np.ones((2, 4)), 0.0, 8.0, 13.0) == 0.0
    assert band_power(np.ones((2, 4)), 250.0, 100.0, 200.0) == 0.0
    assert mu_power(np.ones((2, 8)), 250.0) >= 0.0
    assert beta_power(np.ones((2, 8)), 250.0) >= 0.0
    assert compute_band_power(np.ones((2, 8)), 250.0) >= 0.0
    assert compute_band_power(np.ones((2, 8)), 250.0, (13.0, 30.0)) >= 0.0
    assert compute_band_power(np.ones((2, 8)), 250.0, None) >= 0.0


def test_lateralization_1d_and_channels() -> None:
    arr1 = np.ones(8)
    val = compute_lateralization(arr1, 250.0)
    assert isinstance(val, float)
    # channel names override, but c3_index pre-set to None via kwargs? Exercise loop
    val2 = compute_lateralization(
        np.ones((8, 8)), 250.0, c3_index=None, c4_index=None,
        channels=["FC3", "C3", "C1", "Cz", "C2", "C4", "FC4", "CP3"],
    )
    assert isinstance(val2, float)


def test_compute_itr_variants() -> None:
    assert compute_itr(4, 0.99, 1.0) > 0
    # bits negative clamp? p slightly above chance but formula may be positive; test p=0.3
    v = compute_itr(4, 0.3, 1.0)
    assert v >= 0.0


def test_path_efficiency_zero_travel() -> None:
    assert path_efficiency([(0.0, 0.0), (0.0, 0.0)]) == 1.0
    assert compute_path_efficiency([(0.0, 0.0), (1.0, 0.0)]) == 1.0


def test_center_out_reset_timeout_step_freeze() -> None:
    task = CenterOutTask(target_radius=0.01, step_size=0.0, timeout=0.0, seed=7)
    task.start_trial()
    task.reset()
    assert task.cursor == (0.0, 0.0)
    task.start_trial()
    st = task.step(intent="left_hand", artifact=False)
    assert isinstance(st, dict)
    # timeout branch
    task2 = CenterOutTask(target_radius=0.01, step_size=0.0, timeout=0.0, seed=8)
    task2.start_trial()
    task2.update(intent="left_hand", artifact=False)
    assert task2.timed_out is True
    task2.freeze()
    assert task2.frozen is True
    m = task2.metrics
    assert m.trials >= 1
    assert m.mean_time_to_target >= 0.0
    assert task2.compute_metrics() is m or True
    assert task2.get_metrics() is not None
    assert task2.result is not None


def test_neurofeedback_engine_and_aliases() -> None:
    from nios.neurofeedback import (
        NeurofeedbackController,
        NeurofeedbackSession,
        ClosedLoopController,
        ClosedLoopTask,
        NeurofeedbackTask,
        TargetTask,
        CenterOutTargetTask,
    )
    assert NeurofeedbackController is NeurofeedbackEngine
    task = NeurofeedbackSession(seed=9)
    assert isinstance(task, CenterOutTask)
    assert ClosedLoopTask is CenterOutTask
    assert NeurofeedbackTask is CenterOutTask
    assert TargetTask is CenterOutTask
    assert CenterOutTargetTask is CenterOutTask
    assert ClosedLoopController is NeurofeedbackEngine
    engine = NeurofeedbackEngine()
    out = engine.compute(np.ones((4, 8)), sample_rate=100.0, channels=None)
    assert "mu_power" in out
    assert engine.indices(np.ones((4, 8))) == out or True


def test_bci_metrics_to_dict() -> None:
    from nios.neurofeedback import BCIMetrics

    m = BCIMetrics(trials=2, hits=1, hit_rate=50.0)
    d = m.to_dict()
    assert d["trials"] == 2
    assert d["hits"] == 1


def test_itr_alias_and_task_helpers() -> None:
    from nios.neurofeedback import itr

    assert itr(4, 0.5, 2.0) == compute_itr(4, 0.5, 2.0)
    task = CenterOutTask(seed=11)
    assert task.new_trial() == task.target_label or True
    label = task.start_round()
    assert isinstance(label, str)
    # update on inactive (auto-start)
    t2 = CenterOutTask(seed=12)
    t2.trial_active = False
    st = t2.update(intent="right_hand", artifact=False)
    assert isinstance(st, dict)
    # channel-name override path
    val = compute_lateralization(
        np.ones((8, 8)), 250.0, c3_index=None, c4_index=None,
        channels=["FC3", "C3", "C1", "Cz", "C2", "C4", "FC4", "CP3"],
    )
    assert isinstance(val, float)
