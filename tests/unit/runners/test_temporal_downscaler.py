# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import datetime

import numpy as np
import pytest
import torch

from anemoi.inference.config.run import RunConfiguration
from anemoi.inference.inputs.dummy import DummyInput
from anemoi.inference.runners import create_runner
from anemoi.inference.runners.temporal_downscaler import WindowBoundaryOverlap
from anemoi.inference.testing import fake_checkpoints
from anemoi.inference.testing import float_hash
from anemoi.inference.types import State


@pytest.mark.parametrize(
    "config, expected",
    [
        pytest.param(None, {"2t": "prediction", "tp": "prediction"}, id="default"),
        pytest.param("input", {"2t": "input", "tp": "input"}, id="string"),
        pytest.param({"default": "input"}, {"2t": "input", "tp": "input"}, id="mapping"),
        pytest.param(
            {"default": "input", "overrides": {"tp": "prediction", "t_*": "prediction"}},
            {"2t": "input", "tp": "prediction", "t_500": "prediction"},
            id="overrides",
        ),
        pytest.param({"overrides": {"2t": "input"}}, {"2t": "input", "2d": "prediction"}, id="override-only"),
    ],
)
def test_window_boundary_overlap_source(config, expected: dict[str, str]) -> None:
    overlap = WindowBoundaryOverlap(config)
    assert {v: overlap.source(v) for v in expected} == expected


@pytest.mark.parametrize(
    "config",
    [
        pytest.param("forecaster", id="bad-string"),
        pytest.param({"default": "first"}, id="bad-default"),
        pytest.param({"default": "input", "overrides": {"tp": "last"}}, id="bad-override"),
        pytest.param({"default": "input", "override": {"tp": "prediction"}}, id="unknown-key"),
        pytest.param({"overrides": ["tp"]}, id="overrides-not-mapping"),
        pytest.param(["input"], id="not-mapping"),
    ],
)
def test_window_boundary_overlap_invalid(config) -> None:
    with pytest.raises(ValueError):
        WindowBoundaryOverlap(config)


def test_window_boundary_overlap_input_variables() -> None:
    outputs = ["2t", "t_500", "tp", "cp"]
    inputs = {"2t", "t_500", "lsm"}

    # Diagnostics (not model inputs) always keep the prediction
    assert WindowBoundaryOverlap("input").input_variables(outputs, inputs) == ["2t", "t_500"]
    assert WindowBoundaryOverlap("prediction").input_variables(outputs, inputs) == []
    overlap = WindowBoundaryOverlap({"default": "input", "overrides": {"t_*": "prediction"}})
    assert overlap.input_variables(outputs, inputs) == ["2t"]

    # Asking for the input value of a variable that is not an input is an error
    with pytest.raises(ValueError, match="not model inputs"):
        WindowBoundaryOverlap({"overrides": {"tp": "input"}}).input_variables(outputs, inputs)
    with pytest.raises(ValueError, match=r"overrides\.\*.*\['tp', 'cp'\]"):
        WindowBoundaryOverlap({"overrides": {"*": "input"}}).input_variables(outputs, inputs)

    # Only a variable's first matching override applies: diagnostics routed to `prediction` first
    # are not checked against a later catch-all `input` pattern
    overlap = WindowBoundaryOverlap({"overrides": {"tp": "prediction", "cp": "prediction", "*": "input"}})
    assert overlap.input_variables(outputs, inputs) == ["2t", "t_500"]
    with pytest.raises(ValueError, match=r"overrides\.\*.*\['cp'\]"):
        WindowBoundaryOverlap({"overrides": {"tp": "prediction", "*": "input"}}).input_variables(outputs, inputs)


HOUR = datetime.timedelta(hours=1)
REFERENCE_DATE = datetime.datetime(2020, 1, 1)
DIAGNOSTICS = {"tp", "cp"}


def _run_downscaler(monkeypatch: pytest.MonkeyPatch, runner_options: dict) -> dict[datetime.timedelta, dict]:
    """Run the downscaler over two 18h windows of 6h data (inputs [0, 3], targets [1, 2, 3])."""
    config = RunConfiguration(
        checkpoint="unit/checkpoints/multi-single.ckpt",
        date=REFERENCE_DATE.isoformat(),
        lead_time="36h",
        device="cpu",
        input="dummy",
        output="none",
        write_initial_state=True,
        runner={"temporal_downscaler": runner_options},
        patch_metadata={
            "config": {"training": {"multistep_output": 3}},
            "metadata_inference": {
                "task": "temporal_downscaler",
                "data": {
                    "timesteps": {"input_relative_date_indices": [0, 3], "output_relative_date_indices": [1, 2, 3]}
                },
            },
        },
    )
    create_input_state = DummyInput.create_input_state

    def create_analysis_input_state(self: DummyInput, *, select_reference_date: bool = False, **kwargs) -> State:
        return create_input_state(self, **kwargs)

    monkeypatch.setattr(DummyInput, "create_input_state", create_analysis_input_state)

    runner = create_runner(config)

    def predict_ones(model, input_tensors, **kwargs):
        # The model predicts ones everywhere, so predictions are told apart from input values
        result = {}
        for dataset, handler in runner.tensor_handlers.items():
            n_values = input_tensors[dataset].shape[2]
            n_vars = len(handler.metadata.output_tensor_index_to_variable)
            n_steps = len(runner.checkpoint.target_explicit_times)
            result[dataset] = torch.ones(1, n_steps, 1, n_values, n_vars)
        return result

    monkeypatch.setattr(runner, "predict_step", predict_ones)

    written: dict[datetime.timedelta, dict] = {}

    def record(state: State) -> None:
        written[state["step"]] = {name: np.array(values) for name, values in state["fields"].items()}

    for output in runner.outputs.values():
        monkeypatch.setattr(output, "write_step", record)

    runner.execute()
    return written


@pytest.mark.parametrize(
    "window_boundary_overlap, input_variable",
    [
        pytest.param(None, lambda name: False, id="default-prediction"),
        pytest.param("input", lambda name: name not in DIAGNOSTICS, id="input"),
        pytest.param(
            {"default": "input", "overrides": {"tp": "prediction", "t_*": "prediction"}},
            lambda name: name not in DIAGNOSTICS and not name.startswith("t_"),
            id="input-with-overrides",
        ),
    ],
)
@fake_checkpoints
def test_temporal_downscaler_window_boundary_overlap(
    monkeypatch: pytest.MonkeyPatch, window_boundary_overlap, input_variable
) -> None:
    options = {} if window_boundary_overlap is None else {"window_boundary_overlap": window_boundary_overlap}
    written = _run_downscaler(monkeypatch, options)

    for hour in (6, 12, 18, 30, 36):
        step = hour * HOUR
        fields = written[step]
        boundary = hour in (18, 36)
        assert DIAGNOSTICS <= set(fields)
        for name, values in fields.items():
            if boundary and input_variable(name):
                assert np.allclose(values, float_hash(name, REFERENCE_DATE + step)), (hour, name)
            else:
                assert np.all(values == 1), (hour, name)
