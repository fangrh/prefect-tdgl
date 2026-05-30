"""Tests for Pydantic configuration models."""
import pytest
from pydantic import ValidationError

from prefect_tdgl.config import (
    DeviceConfig,
    ScanConfig,
    SimulationConfig,
    SolverOptions,
)


class TestDeviceConfig:
    def test_rectangle_device(self):
        cfg = DeviceConfig(type="rectangle", length=500e-9, width=200e-9, thickness=10e-9)
        assert cfg.type == "rectangle"
        assert cfg.length == 500e-9

    def test_missing_required_field(self):
        with pytest.raises(ValidationError):
            DeviceConfig(type="rectangle")


class TestScanConfig:
    def test_current_sweep(self):
        cfg = ScanConfig(type="current_sweep", Je_values=[0.5e6, 1.0e6, 1.5e6, 2.0e6])
        assert len(cfg.Je_values) == 4

    def test_je_values_must_be_positive(self):
        with pytest.raises(ValidationError):
            ScanConfig(type="current_sweep", Je_values=[-1.0e6])


class TestSimulationConfig:
    def test_full_config(self):
        cfg = SimulationConfig(
            device=DeviceConfig(type="rectangle", length=500e-9, width=200e-9, thickness=10e-9),
            scan=ScanConfig(type="current_sweep", Je_values=[1.0e6, 2.0e6]),
            solver=SolverOptions(solver="py-tdgl", time_steps=10000, dt=0.01),
        )
        assert cfg.solver.solver == "py-tdgl"
        assert cfg.run_name is None
