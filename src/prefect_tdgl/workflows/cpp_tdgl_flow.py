"""Prefect flow: cpp-tdgl serial Je sweep with checkpoint/resume."""
from __future__ import annotations

from pathlib import Path
from prefect import flow, get_run_logger

from prefect_tdgl.config import SimulationConfig
from prefect_tdgl.tasks.build_device import build_device
from prefect_tdgl.tasks.simulate import simulate_je
from prefect_tdgl.tasks.postprocess import postprocess
from prefect_tdgl.utils import get_pending_je_values, load_manifest


@flow(name="cpp-tdgl Je sweep")
def cpp_tdgl_sweep(config: SimulationConfig) -> dict:
    """Run a serial Je sweep using cpp-tdgl."""
    logger = get_run_logger()
    if config.solver.solver != "cpp-tdgl":
        config.solver.solver = "cpp-tdgl"

    run_id, run_dir = build_device(config)

    pending_je = get_pending_je_values(run_dir)
    if len(pending_je) < len(config.scan.Je_values):
        logger.info(
            f"Resuming run {run_id}: "
            f"{len(config.scan.Je_values) - len(pending_je)} already completed, "
            f"{len(pending_je)} remaining"
        )

    initial_state = None
    manifest = load_manifest(run_dir)
    if manifest["scan"]["completed"]:
        last_je = manifest["scan"]["completed"][-1]
        from tdgl.solution.je_reader import load_final_state
        last_result = run_dir / f"result_Je_{last_je:010.2f}.h5"
        if last_result.exists():
            initial_state = load_final_state(last_result)

    for je_value in pending_je:
        initial_state = simulate_je(
            run_id=run_id, run_dir=run_dir, je_value=je_value,
            initial_state=initial_state, solver="cpp-tdgl",
            time_steps=config.solver.time_steps, dt=config.solver.dt,
        )

    return postprocess(run_dir)
