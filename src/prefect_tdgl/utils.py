"""Utility functions for manifest management and run directories."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def create_run_directory(
    base_dir: Path,
    run_id: str,
    scan_type: str,
    je_values: list[float],
    solver: str,
    time_steps: int,
    dt: float,
) -> Path:
    run_dir = Path(base_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scan": {
            "type": scan_type,
            "Je_values": je_values,
            "completed": [],
            "current_Je": 0.0,
            "status": "pending",
        },
        "simulation": {
            "solver": solver,
            "time_steps": time_steps,
            "dt": dt,
        },
    }

    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return run_dir


def load_manifest(run_dir: Path) -> dict[str, Any]:
    manifest_path = Path(run_dir) / "manifest.json"
    return json.loads(manifest_path.read_text())


def update_manifest(
    run_dir: Path,
    completed_je: float | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    manifest = load_manifest(run_dir)

    if completed_je is not None:
        completed = manifest["scan"]["completed"]
        if completed_je not in completed:
            completed.append(completed_je)
        manifest["scan"]["current_Je"] = completed_je

    if status is not None:
        manifest["scan"]["status"] = status

    manifest_path = Path(run_dir) / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def get_pending_je_values(run_dir: Path) -> list[float]:
    manifest = load_manifest(run_dir)
    completed = set(manifest["scan"]["completed"])
    return [je for je in manifest["scan"]["Je_values"] if je not in completed]
