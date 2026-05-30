"""Prefect task: simulate a single Je value."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from prefect import get_run_logger, task

from prefect_tdgl.utils import update_manifest

logger = logging.getLogger(__name__)


@task(name="simulate_je", retries=3, retry_delay_seconds=10)
def simulate_je(
    run_id: str,
    run_dir: Path,
    je_value: float,
    initial_state: np.ndarray | None,
    solver: str = "py-tdgl",
    time_steps: int = 10000,
    dt: float = 0.01,
) -> np.ndarray:
    """Run a single Je simulation step."""
    try:
        run_logger = get_run_logger()
        run_logger.info(f"Starting Je={je_value:.2e} with {solver}")
    except Exception:
        # Fallback to standard logger when called without Prefect context
        logger.info(f"Starting Je={je_value:.2e} with {solver}")

    update_manifest(run_dir, completed_je=je_value, status="running")

    if solver == "py-tdgl":
        final_state = _simulate_py_tdgl(
            run_id, run_dir, je_value, initial_state, time_steps, dt
        )
    elif solver == "cpp-tdgl":
        final_state = _simulate_cpp_tdgl(
            run_id, run_dir, je_value, initial_state, time_steps, dt
        )
    else:
        raise ValueError(f"Unknown solver: {solver}")

    try:
        run_logger.info(f"Completed Je={je_value:.2e}")
    except Exception:
        logger.info(f"Completed Je={je_value:.2e}")
    return final_state


def _simulate_py_tdgl(
    run_id: str,
    run_dir: Path,
    je_value: float,
    initial_state: np.ndarray | None,
    time_steps: int,
    dt: float,
) -> np.ndarray:
    """Run py-tdgl simulation for one Je value."""
    from tdgl.solution.je_writer import save_je_result

    # Placeholder: actual tdgl solver integration will replace this
    n_sites = 1000
    n_times = min(time_steps, 10)  # Limit for placeholder
    rng = np.random.default_rng(int(je_value))
    psi = rng.standard_normal((n_times, n_sites)) + 1j * rng.standard_normal((n_times, n_sites))
    if initial_state is not None:
        psi[0] = initial_state
    va = rng.standard_normal((n_times, n_sites, 2))

    save_je_result(
        run_dir=run_dir, je_value=je_value,
        psi=psi, vector_potential=va,
        superfluid_velocity=va, electric_field=va, current=va,
        run_id=run_id, solver="py-tdgl", completed_steps=n_times,
    )
    return psi[-1]


def _simulate_cpp_tdgl(
    run_id: str,
    run_dir: Path,
    je_value: float,
    initial_state: np.ndarray | None,
    time_steps: int,
    dt: float,
) -> np.ndarray:
    """Run cpp-tdgl simulation for one Je value via subprocess."""
    import subprocess
    from tdgl.solution.je_reader import load_final_state

    cmd = [
        "tdgl_solve",
        "--run-dir", str(run_dir),
        "--je", str(je_value),
        "--time-steps", str(time_steps),
        "--dt", str(dt),
    ]
    if initial_state is not None:
        state_path = run_dir / f"_initial_state_{je_value:.2e}.h5"
        cmd.extend(["--initial-state", str(state_path)])

    subprocess.run(cmd, capture_output=True, text=True, check=True)

    result_path = run_dir / f"result_Je_{je_value:010.2f}.h5"
    return load_final_state(result_path)
