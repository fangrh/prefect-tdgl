"""Integration tests for Prefect workflows (small mesh, 2 Je values)."""
import json
from pathlib import Path

import h5py
import pytest

from prefect_tdgl.config import (
    DeviceConfig,
    ScanConfig,
    SimulationConfig,
    SolverOptions,
)


class TestPyTdglWorkflow:
    def test_creates_run_directory_with_manifest(self, tmp_path):
        """A workflow run should create a run dir with valid manifest."""
        from prefect_tdgl.tasks.build_device import build_device

        config = SimulationConfig(
            device=DeviceConfig(type="rectangle", length=500e-9, width=200e-9, thickness=10e-9),
            scan=ScanConfig(type="current_sweep", Je_values=[1.0e6, 2.0e6]),
            solver=SolverOptions(solver="py-tdgl", time_steps=10, dt=0.01),
            output_dir=str(tmp_path),
        )

        run_id, run_dir = build_device.fn(config)  # .fn bypasses Prefect orchestration

        assert Path(run_dir).exists()
        manifest = json.loads((Path(run_dir) / "manifest.json").read_text())
        assert manifest["run_id"] == run_id
        assert manifest["scan"]["Je_values"] == [1.0e6, 2.0e6]
        assert manifest["scan"]["status"] == "pending"

    def test_simulate_je_saves_hdf5(self, tmp_path):
        """simulate_je should save a valid HDF5 file."""
        from prefect_tdgl.tasks.simulate import simulate_je
        from prefect_tdgl.utils import create_run_directory

        run_dir = create_run_directory(
            base_dir=tmp_path, run_id="test_sim",
            scan_type="current_sweep", je_values=[1.0e6],
            solver="py-tdgl", time_steps=5, dt=0.01,
        )

        final_state = simulate_je.fn(
            run_id="test_sim", run_dir=run_dir,
            je_value=1.0e6, initial_state=None,
            solver="py-tdgl", time_steps=5, dt=0.01,
        )

        # Find the result file (use glob since format may vary)
        h5_files = list(Path(run_dir).glob("result_Je_*.h5"))
        assert len(h5_files) == 1

        with h5py.File(h5_files[0], "r") as f:
            assert f.attrs["Je"] == 1.0e6
            assert "psi" in f
            assert "current" in f

    def test_resume_skips_completed_je(self, tmp_path):
        """A resumed workflow should skip already-completed Je values."""
        from prefect_tdgl.utils import (
            create_run_directory,
            update_manifest,
            get_pending_je_values,
        )

        run_dir = create_run_directory(
            base_dir=tmp_path, run_id="test_resume",
            scan_type="current_sweep", je_values=[1.0e6, 2.0e6, 3.0e6],
            solver="py-tdgl", time_steps=5, dt=0.01,
        )
        update_manifest(run_dir, completed_je=1.0e6, status="running")
        pending = get_pending_je_values(run_dir)
        assert pending == [2.0e6, 3.0e6]

    def test_full_sweep_produces_all_files(self, tmp_path):
        """A full 2-Je sweep should produce 2 HDF5 files."""
        from prefect_tdgl.tasks.simulate import simulate_je
        from prefect_tdgl.utils import create_run_directory

        run_dir = create_run_directory(
            base_dir=tmp_path, run_id="test_full",
            scan_type="current_sweep", je_values=[1.0e6, 2.0e6],
            solver="py-tdgl", time_steps=3, dt=0.01,
        )

        state = simulate_je.fn(
            run_id="test_full", run_dir=run_dir,
            je_value=1.0e6, initial_state=None,
            solver="py-tdgl", time_steps=3, dt=0.01,
        )
        state = simulate_je.fn(
            run_id="test_full", run_dir=run_dir,
            je_value=2.0e6, initial_state=state,
            solver="py-tdgl", time_steps=3, dt=0.01,
        )

        h5_files = sorted(Path(run_dir).glob("result_Je_*.h5"))
        assert len(h5_files) == 2

        # Verify Je values in attrs
        je_values = []
        for f in h5_files:
            with h5py.File(f, "r") as h5:
                je_values.append(h5.attrs["Je"])
        assert sorted(je_values) == [1.0e6, 2.0e6]
