"""Prefect task: post-process simulation results."""
from __future__ import annotations

from pathlib import Path
from prefect import get_run_logger, task

from prefect_tdgl.utils import load_manifest, update_manifest


@task(name="postprocess")
def postprocess(run_dir: Path) -> dict:
    """Post-process completed simulation run."""
    logger = get_run_logger()
    manifest = load_manifest(run_dir)
    total_je = len(manifest["scan"]["Je_values"])
    completed_je = len(manifest["scan"]["completed"])
    summary = {
        "run_id": manifest["run_id"],
        "total_je": total_je,
        "completed_je": completed_je,
        "status": "completed",
    }
    update_manifest(run_dir, status="completed")
    logger.info(f"Run {manifest['run_id']}: {completed_je}/{total_je} Je completed")
    return summary
