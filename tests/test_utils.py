"""Tests for manifest and run directory utilities."""
import json
from pathlib import Path

import pytest

from prefect_tdgl.utils import (
    create_run_directory,
    load_manifest,
    update_manifest,
)


class TestRunDirectory:
    def test_creates_directory_with_manifest(self, tmp_path):
        run_dir = create_run_directory(
            base_dir=tmp_path, run_id="test_run",
            scan_type="current_sweep", je_values=[1.0e6, 2.0e6],
            solver="py-tdgl", time_steps=100, dt=0.01,
        )
        assert run_dir.exists()
        manifest_path = run_dir / "manifest.json"
        assert manifest_path.exists()
        manifest = json.loads(manifest_path.read_text())
        assert manifest["run_id"] == "test_run"
        assert manifest["scan"]["Je_values"] == [1.0e6, 2.0e6]
        assert manifest["scan"]["completed"] == []
        assert manifest["scan"]["status"] == "pending"

    def test_update_manifest_completed(self, tmp_path):
        run_dir = create_run_directory(
            base_dir=tmp_path, run_id="test_update",
            scan_type="current_sweep", je_values=[1.0e6, 2.0e6],
            solver="py-tdgl", time_steps=100, dt=0.01,
        )
        update_manifest(run_dir, completed_je=1.0e6, status="running")
        manifest = load_manifest(run_dir)
        assert 1.0e6 in manifest["scan"]["completed"]
        assert manifest["scan"]["status"] == "running"
        assert manifest["scan"]["current_Je"] == 1.0e6

    def test_resume_skips_completed(self, tmp_path):
        run_dir = create_run_directory(
            base_dir=tmp_path, run_id="test_resume",
            scan_type="current_sweep", je_values=[1.0e6, 2.0e6, 3.0e6],
            solver="py-tdgl", time_steps=100, dt=0.01,
        )
        update_manifest(run_dir, completed_je=1.0e6, status="running")
        manifest = load_manifest(run_dir)
        pending = [je for je in manifest["scan"]["Je_values"]
                   if je not in manifest["scan"]["completed"]]
        assert pending == [2.0e6, 3.0e6]
