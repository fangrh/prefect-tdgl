"""Prefect task: build device mesh and create run directory."""
from __future__ import annotations

from pathlib import Path
from prefect import task

from prefect_tdgl.config import SimulationConfig
from prefect_tdgl.utils import create_run_directory


@task(name="build_device", retries=1)
def build_device(config: SimulationConfig) -> tuple[str, Path]:
    """Build the device mesh and create the run directory."""
    run_id = config.get_run_id()
    run_dir = create_run_directory(
        base_dir=Path(config.output_dir),
        run_id=run_id,
        scan_type=config.scan.type,
        je_values=config.scan.Je_values,
        solver=config.solver.solver,
        time_steps=config.solver.time_steps,
        dt=config.solver.dt,
    )
    return run_id, run_dir
