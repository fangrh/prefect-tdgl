# Prefect-TDGL Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Prefect-orchestrated TDGL simulation platform with per-Je HDF5 output, serial sweep workflows, and a Rust-based auto-discovery viewer.

**Architecture:** File-system-driven data pipeline. py-tdgl and cpp-tdgl each produce one HDF5 file per Je value into a run directory. A manifest.json tracks progress. tdgl-viewer-rust watches the directory for incremental I-V updates and cross-Je playback. Prefect orchestrates the serial sweep with checkpoint/resume.

**Tech Stack:** Python (Prefect, Pydantic, h5py, tdgl), C++ (Eigen3, HighFive/HDF5, CMake), Rust (hdf5-rs, notify, clap, pyo3/maturin), Git submodules

**Reference spec:** `docs/superpowers/specs/2026-05-30-prefect-tdgl-design.md`

**Key paths:**
- Main project: `/mnt/c/Users/photo/Photonics_Group/Ruihuan/prefect-tdgl/`
- Reference (kubeflow-tdgl): `/mnt/c/Users/photo/Photonics_Group/Ruihuan/kubeflow-tdgl/`
- py-tdgl source: `/mnt/c/Users/photo/Photonics_Group/Ruihuan/py-tdgl/tdgl/`
- GitHub account: `fangrh` (verified via `gh auth status`)

---

## File Map

### Main repository (`prefect-tdgl/`)

| File | Responsibility |
|------|---------------|
| `pyproject.toml` | Project metadata, dependencies (prefect, pydantic, h5py) |
| `README.md` | Project overview and quickstart |
| `.gitmodules` | Submodule tracking |
| `src/prefect_tdgl/__init__.py` | Package init |
| `src/prefect_tdgl/config.py` | Pydantic config models (SimulationConfig, ScanConfig, DeviceConfig) |
| `src/prefect_tdgl/utils.py` | Manifest I/O, run directory helpers |
| `src/prefect_tdgl/tasks/build_device.py` | Prefect task: create run dir, mesh, manifest |
| `src/prefect_tdgl/tasks/simulate.py` | Prefect task: run single Je simulation |
| `src/prefect_tdgl/tasks/postprocess.py` | Prefect task: aggregate results |
| `src/prefect_tdgl/workflows/py_tdgl_flow.py` | Prefect flow: py-tdgl Je sweep |
| `src/prefect_tdgl/workflows/cpp_tdgl_flow.py` | Prefect flow: cpp-tdgl Je sweep |
| `tests/test_config.py` | Config model tests |
| `tests/test_utils.py` | Manifest and file helper tests |
| `tests/test_workflows.py` | Workflow integration tests (small mesh) |

### Submodule: `py-tdgl/` (fork from fangrh/py-tdgl)

| File | Responsibility |
|------|---------------|
| `tdgl/solution/je_writer.py` | NEW: Per-Je HDF5 saving |
| `tdgl/solution/je_reader.py` | NEW: Load final state from Je file |
| `tdgl/solver/runner.py` | MODIFY: Add per-Je output mode |
| `tdgl/solver/solve.py` | MODIFY: Accept initial_state parameter |
| `tests/test_je_writer.py` | NEW: Per-Je data format tests |
| `tests/test_je_reader.py` | NEW: Final state loading tests |

### Submodule: `cpp-tdgl/` (from kubeflow-tdgl/cpp-tdgl)

| File | Responsibility |
|------|---------------|
| `CMakeLists.txt` | MODIFY: Standalone build, remove MinIO deps |
| `src/solution/je_writer.hpp` | NEW: Per-Je HDF5 writer matching py-tdgl format |
| `src/main.cpp` | MODIFY: CLI args for per-Je mode (--run-dir, --je, --initial-state) |
| `tests/test_je_writer.cpp` | NEW: HDF5 format consistency tests |

### Submodule: `tdgl-viewer-rust/` (new Rust project)

| File | Responsibility |
|------|---------------|
| `Cargo.toml` | Deps: hdf5, notify, clap, pyo3, serde, rayon |
| `src/main.rs` | CLI entry point (clap) |
| `src/lib.rs` | PyO3 module exports |
| `src/scanner.rs` | Directory watch, new file detection |
| `src/dataset.rs` | HDF5 loading per Je file |
| `src/iv_curve.rs` | I-V curve from completed Je files |
| `src/timeline.rs` | Cross-Je timeline composition |
| `src/manifest.rs` | manifest.json parsing |
| `pyproject.toml` | maturin build config |

---

## Phase 1: Project Infrastructure

### Task 1: Create GitHub Repositories

**Files:** None (GitHub operations only)

- [ ] **Step 1: Fork py-tdgl from original repo, create new branch**

```bash
# Fork the original py-tdgl repo (not the thermal-coupling fork)
gh repo fork fangrh/py-tdgl --clone=false
# Create our working branch from the default branch
gh api repos/fangrh/py-tdgl/git/refs/heads/main --jq '.object.sha' > /tmp/py-tdgl-sha.txt
SHA=$(cat /tmp/py-tdgl-sha.txt)
gh api repos/fangrh/py-tdgl/git/refs -f ref="refs/heads/prefect-tdgl" -f sha="$SHA"
```

Expected: Branch `prefect-tdgl` created on fangrh/py-tdgl

- [ ] **Step 2: Create cpp-tdgl repository**

```bash
# Create new empty repo on GitHub
gh repo create fangrh/cpp-tdgl --public --description "C++ TDGL solver with per-Je HDF5 output"
```

Expected: Repository fangrh/cpp-tdgl created

- [ ] **Step 3: Create tdgl-viewer-rust repository**

```bash
gh repo create fangrh/tdgl-viewer-rust --public --description "Rust-based TDGL viewer with per-Je auto-discovery and PyO3 bindings"
```

Expected: Repository fangrh/tdgl-viewer-rust created

- [ ] **Step 4: Verify all repos exist**

```bash
gh repo view fangrh/py-tdgl --json name --jq '.name'
gh repo view fangrh/cpp-tdgl --json name --jq '.name'
gh repo view fangrh/tdgl-viewer-rust --json name --jq '.name'
```

Expected: All three repos listed without errors

---

### Task 2: Initialize Main Project Structure

**Files:**
- Create: `pyproject.toml`
- Create: `src/prefect_tdgl/__init__.py`
- Create: `README.md`
- Create: `.gitignore`
- Create: `tests/__init__.py`

- [ ] **Step 1: Create pyproject.toml**

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "prefect-tdgl"
version = "0.1.0"
description = "Prefect-orchestrated TDGL simulation platform"
requires-python = ">=3.11"
dependencies = [
    "prefect>=3.0",
    "pydantic>=2.0",
    "h5py>=3.10",
    "numpy>=1.26",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-cov",
    "ruff",
]

[tool.hatch.build.targets.wheel]
packages = ["src/prefect_tdgl"]

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 2: Create package init**

```python
# src/prefect_tdgl/__init__.py
"""Prefect-orchestrated TDGL simulation platform."""
```

- [ ] **Step 3: Create .gitignore**

```
# Python
__pycache__/
*.py[cod]
*.egg-info/
dist/
build/
.eggs/

# Data (simulation output)
data/

# IDE
.vscode/
.idea/

# OS
.DS_Store
Thumbs.db

# Virtual environments
.venv/
venv/

# Prefect
.prefect/
```

- [ ] **Step 4: Create README.md**

```markdown
# prefect-tdgl

Prefect-orchestrated TDGL (Time-Dependent Ginzburg-Landau) simulation platform.

## Structure

- `py-tdgl/` — Python TDGL solver (submodule, fork of fangrh/py-tdgl)
- `cpp-tdgl/` — C++ TDGL solver (submodule)
- `tdgl-viewer-rust/` — Rust viewer with PyO3 bindings (submodule)
- `src/prefect_tdgl/` — Prefect workflows and configuration

## Quick Start

```bash
# Install
pip install -e ".[dev]"
pip install -e ./py-tdgl

# Run a simulation
prefect run src/prefect_tdgl/workflows/py_tdgl_flow.py
```
```

- [ ] **Step 5: Create tests/__init__.py**

```python
# tests/__init__.py
```

- [ ] **Step 6: Commit initial project structure**

```bash
git add pyproject.toml src/ tests/ README.md .gitignore
git commit -m "Initialize prefect-tdgl project structure

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 3: Set Up Git Submodules

**Files:**
- Create: `.gitmodules`
- Modify: project root (submodule dirs added)

- [ ] **Step 1: Add py-tdgl submodule**

```bash
cd /mnt/c/Users/photo/Photonics_Group/Ruihuan/prefect-tdgl
git submodule add -b prefect-tdgl git@github.com:fangrh/py-tdgl.git py-tdgl
```

Expected: `py-tdgl/` directory populated with source, `.gitmodules` created

- [ ] **Step 2: Populate cpp-tdgl repo and add as submodule**

First push the kubeflow-tdgl/cpp-tdgl code to the new GitHub repo:

```bash
# Clone kubeflow-tdgl's cpp-tdgl into a temp dir
cp -r /mnt/c/Users/photo/Photonics_Group/Ruihuan/kubeflow-tdgl/cpp-tdgl /tmp/cpp-tdgl-init
cd /tmp/cpp-tdgl-init
rm -rf .git
git init
git add -A
git commit -m "Initial import from kubeflow-tdgl/cpp-tdgl

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
git branch -M main
git remote add origin git@github.com:fangrh/cpp-tdgl.git
git push -u origin main
```

Then add as submodule:

```bash
cd /mnt/c/Users/photo/Photonics_Group/Ruihuan/prefect-tdgl
git submodule add git@github.com:fangrh/cpp-tdgl.git cpp-tdgl
```

Expected: `cpp-tdgl/` directory populated with source code

- [ ] **Step 3: Create tdgl-viewer-rust repo and add as submodule**

```bash
# Create initial Rust project in temp dir
mkdir -p /tmp/tdgl-viewer-rust-init/src
cd /tmp/tdgl-viewer-rust-init
git init

# Create minimal Cargo.toml
cat > Cargo.toml << 'CARGO'
[package]
name = "tdgl-viewer-rust"
version = "0.1.0"
edition = "2021"

[lib]
name = "tdgl_viewer_rust"
crate-type = ["cdylib", "rlib"]

[dependencies]
hdf5 = "0.8"
notify = "7.0"
clap = { version = "4", features = ["derive"] }
pyo3 = { version = "0.22", features = ["extension-module"] }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
rayon = "1.10"
numpy = "0.22"
CARGO

# Create minimal src/lib.rs
cat > src/lib.rs << 'RUST'
/// tdgl-viewer-rust: Auto-discovery viewer for per-Je TDGL HDF5 files.
use pyo3::prelude::*;

mod manifest;
mod dataset;
mod scanner;
mod iv_curve;
mod timeline;

#[pymodule]
fn tdgl_viewer_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<scanner::Scanner>()?;
    m.add_class::<iv_curve::IVCurve>()?;
    Ok(())
}
RUST

# Create stub modules
for mod in manifest dataset scanner iv_curve timeline; do
    echo "//! $mod module" > "src/${mod}.rs"
done

# Create pyproject.toml for maturin
cat > pyproject.toml << 'PYPROJ'
[build-system]
requires = ["maturin>=1.0,<2.0"]
build-backend = "maturin"

[project]
name = "tdgl-viewer-rust"
version = "0.1.0"
requires-python = ">=3.11"

[tool.maturin]
features = ["pyo3/extension-module"]
PYPROJ

git add -A
git commit -m "Initialize tdgl-viewer-rust project

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
git branch -M main
git remote add origin git@github.com:fangrh/tdgl-viewer-rust.git
git push -u origin main
```

Then add as submodule:

```bash
cd /mnt/c/Users/photo/Photonics_Group/Ruihuan/prefect-tdgl
git submodule add git@github.com:fangrh/tdgl-viewer-rust.git tdgl-viewer-rust
```

Expected: `tdgl-viewer-rust/` directory populated with initial Rust project

- [ ] **Step 4: Verify submodules**

```bash
git submodule status
```

Expected: Three submodules listed with commit hashes

- [ ] **Step 5: Commit submodules**

```bash
git add .gitmodules py-tdgl cpp-tdgl tdgl-viewer-rust
git commit -m "Add git submodules: py-tdgl, cpp-tdgl, tdgl-viewer-rust

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Phase 2: py-tdgl Per-Je Data Format

### Task 4: Add Per-Je HDF5 Writer

**Files:**
- Create: `py-tdgl/tdgl/solution/je_writer.py`
- Create: `py-tdgl/tests/test_je_writer.py`

This task modifies the py-tdgl submodule. All commands run from `py-tdgl/` directory.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_je_writer.py
"""Tests for per-Je HDF5 writer."""
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from tdgl.solution.je_writer import save_je_result, atomic_write_hdf5


class TestSaveJeResult:
    def test_creates_hdf5_with_correct_structure(self, tmp_path):
        """A saved Je result must contain psi, vector_potential, and attrs."""
        run_dir = tmp_path / "run_001"
        run_dir.mkdir()
        n_times = 5
        n_sites = 100
        psi = np.random.randn(n_times, n_sites) + 1j * np.random.randn(n_times, n_sites)
        vector_potential = np.random.randn(n_times, n_sites, 2)
        superfluid_velocity = np.random.randn(n_times, n_sites, 2)
        electric_field = np.random.randn(n_times, n_sites, 2)
        current = np.random.randn(n_times, n_sites, 2)

        result_path = save_je_result(
            run_dir=run_dir,
            je_value=1.0e6,
            psi=psi,
            vector_potential=vector_potential,
            superfluid_velocity=superfluid_velocity,
            electric_field=electric_field,
            current=current,
            run_id="run_001",
            solver="py-tdgl",
            completed_steps=n_times,
        )

        assert result_path.exists()
        assert result_path.name == "result_Je_1.00e+06.h5"

        with h5py.File(result_path, "r") as f:
            assert f.attrs["Je"] == 1.0e6
            assert f.attrs["run_id"] == "run_001"
            assert f.attrs["solver"] == "py-tdgl"
            assert f.attrs["completed_steps"] == n_times
            np.testing.assert_array_equal(f["psi"], psi)
            np.testing.assert_array_equal(f["vector_potential"], vector_potential)
            np.testing.assert_array_equal(f["superfluid_velocity"], superfluid_velocity)
            np.testing.assert_array_equal(f["electric_field"], electric_field)
            np.testing.assert_array_equal(f["current"], current)

    def test_uses_atomic_write(self, tmp_path):
        """If write is interrupted, no partial file should exist."""
        run_dir = tmp_path / "run_002"
        run_dir.mkdir()
        n_times, n_sites = 3, 10
        psi = np.zeros((n_times, n_sites), dtype=complex)
        va = np.zeros((n_times, n_sites, 2))

        result_path = save_je_result(
            run_dir=run_dir,
            je_value=2.5e5,
            psi=psi,
            vector_potential=va,
            superfluid_velocity=va,
            electric_field=va,
            current=va,
            run_id="run_002",
            solver="py-tdgl",
            completed_steps=n_times,
        )

        # No .tmp files should remain
        tmp_files = list(run_dir.glob("*.tmp"))
        assert len(tmp_files) == 0
        assert result_path.exists()

    def test_file_naming_sorts_correctly(self, tmp_path):
        """Files with different Je values must sort lexicographically by Je."""
        run_dir = tmp_path / "run_003"
        run_dir.mkdir()
        n_times, n_sites = 1, 5
        dummy = np.zeros((n_times, n_sites), dtype=complex)
        va = np.zeros((n_times, n_sites, 2))

        for je in [1.0e6, 2.0e6, 5.0e5, 1.5e6]:
            save_je_result(
                run_dir=run_dir, je_value=je,
                psi=dummy, vector_potential=va,
                superfluid_velocity=va, electric_field=va, current=va,
                run_id="run_003", solver="py-tdgl", completed_steps=n_times,
            )

        h5_files = sorted(run_dir.glob("result_Je_*.h5"))
        # Extract Je values from filenames
        je_from_name = lambda p: float(p.stem.split("_Je_")[1])
        je_values = [je_from_name(f) for f in h5_files]
        assert je_values == sorted(je_values), f"Files not sorted by Je: {je_values}"
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd py-tdgl && python -m pytest tests/test_je_writer.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'tdgl.solution.je_writer'`

- [ ] **Step 3: Write the implementation**

```python
# tdgl/solution/je_writer.py
"""Per-Je HDF5 writer for TDGL simulation results.

Each Je value in a current sweep produces one independent HDF5 file.
Files are written atomically (write to .tmp, then rename) to prevent corruption.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import h5py
import numpy as np


def _je_filename(je_value: float) -> str:
    """Generate filename for a Je result: result_Je_{:.2e}.h5"""
    return f"result_Je_{je_value:.2e}.h5"


def atomic_write_hdf5(target_path: Path, write_fn) -> Path:
    """Write an HDF5 file atomically.

    Writes to a .tmp file first, then renames to the target path.
    If the write fails, the .tmp file is cleaned up and no partial
    file remains at the target path.

    Args:
        target_path: Final file path.
        write_fn: Callable(h5py.File) that writes datasets/attrs.

    Returns:
        The target_path after successful write.
    """
    tmp_path = target_path.with_suffix(".h5.tmp")
    try:
        with h5py.File(tmp_path, "w") as f:
            write_fn(f)
        tmp_path.rename(target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return target_path


def save_je_result(
    run_dir: Path,
    je_value: float,
    psi: np.ndarray,
    vector_potential: np.ndarray,
    superfluid_velocity: np.ndarray,
    electric_field: np.ndarray,
    current: np.ndarray,
    run_id: str,
    solver: str,
    completed_steps: int,
) -> Path:
    """Save a single Je simulation result to an HDF5 file.

    Args:
        run_dir: Directory for this simulation run.
        je_value: Applied current density (A/m^2).
        psi: Complex order parameter, shape (N_times, N_sites).
        vector_potential: Vector potential, shape (N_times, N_sites, 2).
        superfluid_velocity: Superfluid velocity, shape (N_times, N_sites, 2).
        electric_field: Electric field, shape (N_times, N_sites, 2).
        current: Total current density, shape (N_times, N_sites, 2).
        run_id: Unique run identifier.
        solver: Solver name ("py-tdgl" or "cpp-tdgl").
        completed_steps: Number of completed time steps.

    Returns:
        Path to the saved HDF5 file.
    """
    run_dir = Path(run_dir)
    target_path = run_dir / _je_filename(je_value)

    def _write(f: h5py.File):
        # Attributes
        f.attrs["Je"] = je_value
        f.attrs["run_id"] = run_id
        f.attrs["solver"] = solver
        f.attrs["completed_steps"] = completed_steps

        # Datasets — complex psi stored as-is, others as float64
        f.create_dataset("psi", data=psi)
        f.create_dataset("vector_potential", data=vector_potential)
        f.create_dataset("superfluid_velocity", data=superfluid_velocity)
        f.create_dataset("electric_field", data=electric_field)
        f.create_dataset("current", data=current)

    return atomic_write_hdf5(target_path, _write)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd py-tdgl && python -m pytest tests/test_je_writer.py -v
```

Expected: All 3 tests PASS

- [ ] **Step 5: Commit**

```bash
cd py-tdgl
git add tdgl/solution/je_writer.py tests/test_je_writer.py
git commit -m "feat: add per-Je HDF5 writer with atomic writes

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 5: Add Final State Loader

**Files:**
- Create: `py-tdgl/tdgl/solution/je_reader.py`
- Create: `py-tdgl/tests/test_je_reader.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_je_reader.py
"""Tests for per-Je HDF5 reader (final state loading)."""
from pathlib import Path

import h5py
import numpy as np
import pytest

from tdgl.solution.je_writer import save_je_result
from tdgl.solution.je_reader import load_final_state, load_je_result


class TestLoadFinalState:
    def test_loads_last_timestep_psi(self, tmp_path):
        """load_final_state should return the psi from the last time step."""
        run_dir = tmp_path / "run_fs"
        run_dir.mkdir()
        n_times, n_sites = 10, 50
        rng = np.random.default_rng(42)
        psi = rng.standard_normal((n_times, n_sites)) + 1j * rng.standard_normal((n_times, n_sites))
        va = rng.standard_normal((n_times, n_sites, 2))

        path = save_je_result(
            run_dir=run_dir, je_value=1.0e6,
            psi=psi, vector_potential=va,
            superfluid_velocity=va, electric_field=va, current=va,
            run_id="run_fs", solver="py-tdgl", completed_steps=n_times,
        )

        final_psi = load_final_state(path)
        np.testing.assert_array_equal(final_psi, psi[-1])

    def test_load_je_result_returns_all_data(self, tmp_path):
        """load_je_result should return all datasets and attrs."""
        run_dir = tmp_path / "run_lr"
        run_dir.mkdir()
        n_times, n_sites = 5, 20
        rng = np.random.default_rng(43)
        psi = rng.standard_normal((n_times, n_sites)) + 1j * rng.standard_normal((n_times, n_sites))
        va = rng.standard_normal((n_times, n_sites, 2))
        sfv = rng.standard_normal((n_times, n_sites, 2))
        ef = rng.standard_normal((n_times, n_sites, 2))
        cur = rng.standard_normal((n_times, n_sites, 2))

        path = save_je_result(
            run_dir=run_dir, je_value=2.0e6,
            psi=psi, vector_potential=va,
            superfluid_velocity=sfv, electric_field=ef, current=cur,
            run_id="run_lr", solver="py-tdgl", completed_steps=n_times,
        )

        result = load_je_result(path)
        assert result["je_value"] == 2.0e6
        assert result["run_id"] == "run_lr"
        assert result["solver"] == "py-tdgl"
        assert result["completed_steps"] == n_times
        np.testing.assert_array_equal(result["psi"], psi)
        np.testing.assert_array_equal(result["current"], cur)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd py-tdgl && python -m pytest tests/test_je_reader.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'tdgl.solution.je_reader'`

- [ ] **Step 3: Write the implementation**

```python
# tdgl/solution/je_reader.py
"""Per-Je HDF5 reader for TDGL simulation results.

Loads data from individual Je HDF5 files, including extracting
the final state for use as initial conditions in the next Je step.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import h5py
import numpy as np


def load_final_state(h5_path: Path) -> np.ndarray:
    """Load the final-time-step psi from a Je result file.

    This is used to set initial conditions for the next Je value
    in a serial sweep.

    Args:
        h5_path: Path to a result_Je_*.h5 file.

    Returns:
        Complex psi array of shape (N_sites,) from the last time step.
    """
    h5_path = Path(h5_path)
    with h5py.File(h5_path, "r") as f:
        psi = f["psi"][:]
        return psi[-1]


def load_je_result(h5_path: Path) -> Dict[str, Any]:
    """Load all data from a Je result file.

    Args:
        h5_path: Path to a result_Je_*.h5 file.

    Returns:
        Dictionary with keys: je_value, run_id, solver, completed_steps,
        psi, vector_potential, superfluid_velocity, electric_field, current.
    """
    h5_path = Path(h5_path)
    with h5py.File(h5_path, "r") as f:
        return {
            "je_value": float(f.attrs["Je"]),
            "run_id": str(f.attrs["run_id"]),
            "solver": str(f.attrs["solver"]),
            "completed_steps": int(f.attrs["completed_steps"]),
            "psi": f["psi"][:],
            "vector_potential": f["vector_potential"][:],
            "superfluid_velocity": f["superfluid_velocity"][:],
            "electric_field": f["electric_field"][:],
            "current": f["current"][:],
        }
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd py-tdgl && python -m pytest tests/test_je_reader.py -v
```

Expected: All 2 tests PASS

- [ ] **Step 5: Commit**

```bash
cd py-tdgl
git add tdgl/solution/je_reader.py tests/test_je_reader.py
git commit -m "feat: add per-Je HDF5 reader for final state loading

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 6: Push py-tdgl Changes to GitHub

**Files:** None (git operations only)

- [ ] **Step 1: Push the prefect-tdgl branch**

```bash
cd py-tdgl
git push origin prefect-tdgl
```

Expected: Branch pushed to fangrh/py-tdgl

---

## Phase 3: cpp-tdgl Standalone Repository

### Task 7: Adapt cpp-tdgl CMakeLists for Standalone Build

**Files:**
- Modify: `cpp-tdgl/CMakeLists.txt`

The cpp-tdgl from kubeflow-tdgl already has a working CMake build. We need to:
1. Remove MinIO/CURL dependency (optional, not needed for local runs)
2. Ensure it builds as a standalone project

- [ ] **Step 1: Read current CMakeLists.txt and identify MinIO deps**

```bash
cd cpp-tdgl && grep -n "CURL\|minio\|sync" CMakeLists.txt src/CMakeLists.txt 2>/dev/null
```

Note: The MinIO synchronizer in `src/sync/minio_synchronizer.cpp` is already behind a CMake option `--enable-sync`. Verify this.

- [ ] **Step 2: Verify standalone build works**

```bash
cd cpp-tdgl && mkdir -p build && cd build && cmake .. -DENABLE_SYNC=OFF && make -j$(nproc)
```

Expected: `tdgl_solve` executable built successfully

- [ ] **Step 3: Commit if any CMake changes were needed**

```bash
cd cpp-tdgl
git add -A
git diff --cached --quiet || git commit -m "fix: ensure standalone build without MinIO

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 8: Add Per-Je CLI Interface to cpp-tdgl

**Files:**
- Modify: `cpp-tdgl/src/main.cpp`
- Modify: `cpp-tdgl/src/solution/` (add je output mode)

The cpp-tdgl already has a `SplitSolutionWriter` that writes per-step files. We need to add a mode that writes per-Je files matching py-tdgl's HDF5 format.

- [ ] **Step 1: Add CLI arguments for per-Je mode**

Add to the CLI argument parser in `src/main.cpp`:

```
--run-dir <path>      Output directory for the run (manifest + per-Je files)
--je <value>          Applied current density for this Je step
--initial-state <path> HDF5 file with initial psi state
--mesh-file <path>    Path to shared mesh.h5 file
```

- [ ] **Step 2: Add per-Je HDF5 writer**

Create a `JeSolutionWriter` class in `src/solution/` that writes:
- Datasets: `/psi`, `/vector_potential`, `/superfluid_velocity`, `/electric_field`, `/current`
- Attrs: `Je`, `run_id`, `solver` ("cpp-tdgl"), `completed_steps`
- Same layout as py-tdgl's `save_je_result` for viewer compatibility

- [ ] **Step 3: Add initial state loader**

Add function to read the final psi from a previous Je HDF5 file and use it to initialize the solver state.

- [ ] **Step 4: Test locally**

```bash
cd cpp-tdgl/build && cmake .. && make -j$(nproc)
./tdgl_solve --help
```

Expected: New CLI arguments listed in help output

- [ ] **Step 5: Commit**

```bash
cd cpp-tdgl
git add -A
git commit -m "feat: add per-Je CLI interface and HDF5 writer

Adds --run-dir, --je, --initial-state, --mesh-file arguments.
Output format aligned with py-tdgl for viewer compatibility.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 9: Push cpp-tdgl to GitHub

- [ ] **Step 1: Push changes**

```bash
cd cpp-tdgl && git push origin main
```

Expected: Changes pushed to fangrh/cpp-tdgl

---

## Phase 4: tdgl-viewer-rust

### Task 10: Implement manifest.rs — Manifest Parser

**Files:**
- Create: `tdgl-viewer-rust/src/manifest.rs`

- [ ] **Step 1: Write manifest parsing module**

```rust
// src/manifest.rs
//! Parse manifest.json for a TDGL simulation run.

use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub run_id: String,
    pub created_at: String,
    pub scan: ScanInfo,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanInfo {
    #[serde(rename = "type")]
    pub scan_type: String,
    pub Je_values: Vec<f64>,
    pub completed: Vec<f64>,
    pub current_Je: f64,
    pub status: String,
}

impl Manifest {
    /// Load manifest from a run directory.
    pub fn load(run_dir: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let manifest_path = run_dir.join("manifest.json");
        let content = std::fs::read_to_string(&manifest_path)?;
        let manifest: Manifest = serde_json::from_str(&content)?;
        Ok(manifest)
    }

    /// Get the list of Je values that have not yet been simulated.
    pub fn pending(&self) -> Vec<f64> {
        self.scan
            .Je_values
            .iter()
            .filter(|je| !self.scan.completed.contains(je))
            .copied()
            .collect()
    }

    /// Check if a specific Je value has been completed.
    pub fn is_completed(&self, je: f64) -> bool {
        self.scan.completed.iter().any(|v| (v - je).abs() < 1e-3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn test_parse_manifest() {
        let dir = tempfile::tempdir().unwrap();
        let json = r#"{
            "run_id": "test_001",
            "created_at": "2026-05-30T10:00:00Z",
            "scan": {
                "type": "current_sweep",
                "Je_values": [1.0e6, 2.0e6, 3.0e6],
                "completed": [1.0e6],
                "current_Je": 2.0e6,
                "status": "running"
            }
        }"#;
        fs::write(dir.path().join("manifest.json"), json).unwrap();

        let m = Manifest::load(dir.path()).unwrap();
        assert_eq!(m.run_id, "test_001");
        assert_eq!(m.scan.completed, vec![1.0e6]);
        assert_eq!(m.pending(), vec![2.0e6, 3.0e6]);
        assert!(m.is_completed(1.0e6));
        assert!(!m.is_completed(2.0e6));
    }
}
```

Add `tempfile = "3"` to `[dev-dependencies]` in Cargo.toml.

- [ ] **Step 2: Run tests**

```bash
cd tdgl-viewer-rust && cargo test manifest
```

Expected: 1 test PASS

- [ ] **Step 3: Commit**

```bash
cd tdgl-viewer-rust
git add src/manifest.rs Cargo.toml
git commit -m "feat: add manifest.json parser

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 11: Implement dataset.rs — HDF5 Data Loader

**Files:**
- Create: `tdgl-viewer-rust/src/dataset.rs`

- [ ] **Step 1: Write dataset loading module**

```rust
// src/dataset.rs
//! Load per-Je HDF5 result files.

use hdf5::{Dataset, File};
use ndarray::{Array2, Array3};
use std::path::Path;

/// Metadata and data from a single Je result file.
#[derive(Debug)]
pub struct JeDataset {
    pub je_value: f64,
    pub run_id: String,
    pub solver: String,
    pub completed_steps: usize,
    pub psi: Array3<f64>,       // (N_times, N_sites, 2) — real + imag
    pub vector_potential: Array3<f64>,
    pub superfluid_velocity: Array3<f64>,
    pub electric_field: Array3<f64>,
    pub current: Array3<f64>,
}

impl JeDataset {
    /// Load a Je result from an HDF5 file.
    pub fn load(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let file = File::open(path)?;

        let je_value: f64 = file.attr("Je")?.read_scalar()?;
        let run_id: String = file.attr("run_id")?.read_scalar()?;
        let solver: String = file.attr("solver")?.read_scalar()?;
        let completed_steps: usize = file.attr("completed_steps")?.read_scalar()?;

        // Read complex psi as (N, 2) real+imag, reshape to (N_times, N_sites, 2)
        let psi_raw: Array2<ndarray::Ix2> = file.dataset("psi")?.read_2d()?;
        let shape = psi_raw.dim();
        let n_times = shape.0;
        let n_sites = shape.1;
        // Reinterpret complex as (n_times, n_sites, 2)
        let psi_vec: Vec<f64> = psi_raw.iter().flat_map(|c| {
            let re = c.re;
            let im = c.im;
            [re, im]
        }).collect();
        let psi = Array3::from_shape_vec((n_times, n_sites, 2), psi_vec)?;

        let vector_potential: Array3<f64> = file.dataset("vector_potential")?.read_2d()?.into_dyn().into_shape((n_times, n_sites, 2))?;
        let superfluid_velocity: Array3<f64> = file.dataset("superfluid_velocity")?.read_2d()?.into_dyn().into_shape((n_times, n_sites, 2))?;
        let electric_field: Array3<f64> = file.dataset("electric_field")?.read_2d()?.into_dyn().into_shape((n_times, n_sites, 2))?;
        let current: Array3<f64> = file.dataset("current")?.read_2d()?.into_dyn().into_shape((n_times, n_sites, 2))?;

        Ok(Self {
            je_value,
            run_id,
            solver,
            completed_steps,
            psi,
            vector_potential,
            superfluid_velocity,
            electric_field,
            current,
        })
    }
}
```

Add `ndarray = "0.16"` to `[dependencies]` in Cargo.toml.

> **Note:** The exact HDF5 complex number handling may need adjustment based on how py-tdgl stores complex arrays (native HDF5 complex vs interleaved). Test with actual py-tdgl output in Phase 6 integration.

- [ ] **Step 2: Verify compilation**

```bash
cd tdgl-viewer-rust && cargo check
```

Expected: Compiles without errors

- [ ] **Step 3: Commit**

```bash
cd tdgl-viewer-rust
git add src/dataset.rs Cargo.toml
git commit -m "feat: add HDF5 dataset loader for per-Je files

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 12: Implement scanner.rs — Directory Watcher

**Files:**
- Create: `tdgl-viewer-rust/src/scanner.rs`

- [ ] **Step 1: Write scanner module**

```rust
// src/scanner.rs
//! Watch a run directory for new Je result files.

use notify::{Config, Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use crate::manifest::Manifest;

/// A Je file discovered in the run directory.
#[derive(Debug, Clone)]
pub struct JeFile {
    pub path: PathBuf,
    pub je_value: f64,
}

/// Scanner watches a run directory and tracks completed Je files.
pub struct Scanner {
    run_dir: PathBuf,
    je_files: BTreeMap<u64, JeFile>,  // ordered by Je as sortable key
}

fn je_value_from_filename(name: &str) -> Option<f64> {
    // Parse "result_Je_1.00e+06.h5" -> 1.0e6
    let prefix = "result_Je_";
    let suffix = ".h5";
    if name.starts_with(prefix) && name.ends_with(suffix) {
        let je_str = &name[prefix.len()..name.len() - suffix.len()];
        je_str.parse::<f64>().ok()
    } else {
        None
    }
}

/// Convert f64 Je value to u64 for BTreeMap ordering (preserves float ordering).
fn je_to_key(je: f64) -> u64 {
    je.to_bits()
}

impl Scanner {
    /// Create a new scanner for a run directory.
    pub fn new(run_dir: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let mut scanner = Scanner {
            run_dir: run_dir.to_path_buf(),
            je_files: BTreeMap::new(),
        };
        scanner.scan_existing()?;
        Ok(scanner)
    }

    /// Scan existing Je files in the directory.
    pub fn scan_existing(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        for entry in std::fs::read_dir(&self.run_dir)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().to_string();
            if let Some(je) = je_value_from_filename(&name) {
                self.je_files.insert(je_to_key(je), JeFile {
                    path: entry.path(),
                    je_value: je,
                });
            }
        }
        Ok(())
    }

    /// Get all discovered Je files, sorted by Je value.
    pub fn je_files_sorted(&self) -> Vec<&JeFile> {
        self.je_files.values().collect()
    }

    /// Get the number of completed Je files.
    pub fn count(&self) -> usize {
        self.je_files.len()
    }

    /// Get Je values of all completed files.
    pub fn je_values(&self) -> Vec<f64> {
        self.je_files.values().map(|f| f.je_value).collect()
    }

    /// Watch for new files and call the callback for each new Je file.
    /// Blocks until stopped. Use with a timeout or in a separate thread.
    pub fn watch<F: Fn(JeFile) + Send + 'static>(
        &self,
        callback: F,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (tx, rx) = mpsc::channel();
        let mut watcher = RecommendedWatcher::new(
            move |res: Result<Event, notify::Error>| {
                if let Ok(event) = res {
                    let _ = tx.send(event);
                }
            },
            Config::default(),
        )?;

        watcher.watch(&self.run_dir, RecursiveMode::NonRecursive)?;

        // Track already-known files to avoid duplicates
        let known: std::collections::HashSet<u64> = self.je_files.keys().copied().collect();

        for event in rx.iter() {
            if let EventKind::Create(_) | EventKind::Modify(_) = event.kind {
                for path in event.paths {
                    let name = path.file_name().unwrap().to_string_lossy().to_string();
                    if let Some(je) = je_value_from_filename(&name) {
                        let key = je_to_key(je);
                        if !known.contains(&key) && path.exists() {
                            callback(JeFile { path, je_value: je });
                        }
                    }
                }
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_je_value_from_filename() {
        assert_eq!(je_value_from_filename("result_Je_1.00e+06.h5"), Some(1.0e6));
        assert_eq!(je_value_from_filename("result_Je_2.50e+05.h5"), Some(2.5e5));
        assert_eq!(je_value_from_filename("manifest.json"), None);
        assert_eq!(je_value_from_filename("mesh.h5"), None);
    }

    #[test]
    fn test_scan_existing() {
        let dir = tempfile::tempdir().unwrap();
        // Create fake result files
        std::fs::File::create(dir.path().join("result_Je_1.00e+06.h5")).unwrap();
        std::fs::File::create(dir.path().join("result_Je_2.00e+06.h5")).unwrap();
        std::fs::File::create(dir.path().join("mesh.h5")).unwrap();

        let scanner = Scanner::new(dir.path()).unwrap();
        assert_eq!(scanner.count(), 2);
        let values = scanner.je_values();
        assert_eq!(values, vec![1.0e6, 2.0e6]);
    }
}
```

- [ ] **Step 2: Run tests**

```bash
cd tdgl-viewer-rust && cargo test scanner
```

Expected: 2 tests PASS

- [ ] **Step 3: Commit**

```bash
cd tdgl-viewer-rust
git add src/scanner.rs
git commit -m "feat: add directory scanner with file watch

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 13: Implement iv_curve.rs — I-V Curve Computation

**Files:**
- Create: `tdgl-viewer-rust/src/iv_curve.rs`

- [ ] **Step 1: Write I-V curve module**

```rust
// src/iv_curve.rs
//! Compute I-V curve from completed Je files.

use rayon::prelude::*;
use std::path::Path;

use crate::dataset::JeDataset;
use crate::scanner::Scanner;

/// A single point on the I-V curve.
#[derive(Debug, Clone)]
pub struct IVPoint {
    pub je_applied: f64,
    pub voltage: f64,        // Average voltage across the device
    pub resistance: f64,     // V / Je (differential resistance proxy)
}

/// Compute I-V curve from all Je files in a run directory.
pub struct IVCurve {
    pub points: Vec<IVPoint>,
}

impl IVCurve {
    /// Compute the I-V curve by loading all completed Je files.
    ///
    /// Voltage is estimated as the spatial average of the electric field
    /// magnitude at the final time step, integrated along the current direction.
    pub fn compute(scanner: &Scanner) -> Result<Self, Box<dyn std::error::Error>> {
        let files = scanner.je_files_sorted();
        let points: Vec<IVPoint> = files
            .par_iter()
            .map(|je_file| {
                let dataset = JeDataset::load(&je_file.path)?;
                let voltage = compute_voltage(&dataset);
                let resistance = if dataset.je_value.abs() > 0.0 {
                    voltage / dataset.je_value
                } else {
                    0.0
                };
                Ok(IVPoint {
                    je_applied: dataset.je_value,
                    voltage,
                    resistance,
                })
            })
            .collect::<Result<Vec<_>, Box<dyn std::error::Error>>>()?;

        let mut points = points;
        points.sort_by(|a, b| a.je_applied.partial_cmp(&b.je_applied).unwrap());

        Ok(IVCurve { points })
    }

    /// Get Je and voltage arrays for plotting.
    pub fn arrays(&self) -> (Vec<f64>, Vec<f64>) {
        let je: Vec<f64> = self.points.iter().map(|p| p.je_applied).collect();
        let v: Vec<f64> = self.points.iter().map(|p| p.voltage).collect();
        (je, v)
    }
}

/// Compute voltage from the electric field data in a Je dataset.
///
/// Uses the final time step's electric field, averaged over all sites,
/// projected onto the current direction (x-component).
fn compute_voltage(dataset: &JeDataset) -> f64 {
    // E_field shape: (n_times, n_sites, 2)
    // Take final time step, average x-component of E over all sites
    let n_sites = dataset.electric_field.dim().1;
    let e_final = dataset.electric_field.slice(ndarray::s![-1, .., 0]);  // last time, all sites, x
    e_final.sum() / n_sites as f64
}
```

Add `ndarray = { version = "0.16", features = ["rayon"] }` to Cargo.toml.

- [ ] **Step 2: Verify compilation**

```bash
cd tdgl-viewer-rust && cargo check
```

Expected: Compiles without errors

- [ ] **Step 3: Commit**

```bash
cd tdgl-viewer-rust
git add src/iv_curve.rs Cargo.toml
git commit -m "feat: add I-V curve computation from Je files

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 14: Implement timeline.rs — Cross-Je Timeline

**Files:**
- Create: `tdgl-viewer-rust/src/timeline.rs`

- [ ] **Step 1: Write timeline module**

```rust
// src/timeline.rs
//! Compose a cross-Je timeline for continuous playback.

use std::path::Path;

use crate::dataset::JeDataset;
use crate::scanner::Scanner;

/// A unified timeline spanning all Je values for playback.
pub struct Timeline {
    /// (global_step, je_value, local_step) mapping
    pub steps: Vec<(usize, f64, usize)>,
    /// Total number of frames across all Je files
    pub total_frames: usize,
}

impl Timeline {
    /// Build a timeline from the scanner's completed Je files.
    ///
    /// Je files are sorted by Je value. Each file contributes
    /// its time steps sequentially to the global timeline.
    pub fn build(scanner: &Scanner) -> Result<Self, Box<dyn std::error::Error>> {
        let files = scanner.je_files_sorted();
        let mut steps = Vec::new();
        let mut global_step = 0;

        for je_file in files {
            let dataset = JeDataset::load(&je_file.path)?;
            let n_times = dataset.completed_steps;
            for local_step in 0..n_times {
                steps.push((global_step, dataset.je_value, local_step));
                global_step += 1;
            }
        }

        let total_frames = global_step;
        Ok(Timeline { steps, total_frames })
    }

    /// Get the Je value at a given global frame index.
    pub fn je_at_frame(&self, frame: usize) -> Option<f64> {
        self.steps.get(frame).map(|(_, je, _)| *je)
    }

    /// Get the local step index within a Je file for a given global frame.
    pub fn local_step_at_frame(&self, frame: usize) -> Option<(f64, usize)> {
        self.steps.get(frame).map(|(_, je, local)| (*je, *local))
    }
}
```

- [ ] **Step 2: Verify compilation**

```bash
cd tdgl-viewer-rust && cargo check
```

Expected: Compiles without errors

- [ ] **Step 3: Commit**

```bash
cd tdgl-viewer-rust
git add src/timeline.rs
git commit -m "feat: add cross-Je timeline composition for playback

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 15: Implement CLI and PyO3 Bindings

**Files:**
- Create: `tdgl-viewer-rust/src/main.rs`
- Modify: `tdgl-viewer-rust/src/lib.rs`

- [ ] **Step 1: Write CLI entry point**

```rust
// src/main.rs
//! tdgl-viewer CLI: watch and inspect TDGL simulation runs.

use clap::{Parser, Subcommand};
use std::path::PathBuf;

mod dataset;
mod iv_curve;
mod manifest;
mod scanner;
mod timeline;

#[derive(Parser)]
#[command(name = "tdgl-viewer", about = "TDGL simulation viewer")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Watch a run directory for new Je files
    Watch {
        /// Path to the run directory
        run_dir: PathBuf,
    },
    /// Show I-V curve from completed Je files
    Iv {
        /// Path to the run directory
        run_dir: PathBuf,
    },
    /// Show run manifest info
    Info {
        /// Path to the run directory
        run_dir: PathBuf,
    },
}

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Commands::Watch { run_dir } => {
            let mut sc = scanner::Scanner::new(&run_dir)
                .expect("Failed to create scanner");
            println!("Watching {} ({} Je files found)", run_dir.display(), sc.count());
            println!("Waiting for new files...");
            sc.watch(|je_file| {
                println!("New Je file: {} (Je={:.2e})", je_file.path.display(), je_file.je_value);
            }).expect("Watch failed");
        }
        Commands::Iv { run_dir } => {
            let sc = scanner::Scanner::new(&run_dir)
                .expect("Failed to create scanner");
            let iv = iv_curve::IVCurve::compute(&sc)
                .expect("Failed to compute I-V curve");
            println!("I-V Curve ({} points):", iv.points.len());
            println!("{:>12} {:>12} {:>12}", "Je", "Voltage", "Resistance");
            for p in &iv.points {
                println!("{:12.4e} {:12.6e} {:12.6e}", p.je_applied, p.voltage, p.resistance);
            }
        }
        Commands::Info { run_dir } => {
            let m = manifest::Manifest::load(&run_dir)
                .expect("Failed to load manifest");
            println!("Run: {}", m.run_id);
            println!("Status: {}", m.scan.status);
            println!("Completed: {} / {}", m.scan.completed.len(), m.scan.Je_values.len());
            println!("Current Je: {:.2e}", m.scan.current_Je);
            println!("Pending: {:?}", m.pending());
        }
    }
}
```

- [ ] **Step 2: Write PyO3 lib.rs**

```rust
// src/lib.rs
//! tdgl-viewer-rust: Auto-discovery viewer for per-Je TDGL HDF5 files.
//!
//! Provides both a Rust CLI and Python bindings via PyO3.

use pyo3::prelude::*;

pub mod dataset;
pub mod iv_curve;
pub mod manifest;
pub mod scanner;
pub mod timeline;

/// Python-accessible scanner for watching run directories.
#[pyclass]
pub struct PyScanner {
    inner: scanner::Scanner,
}

#[pymethods]
impl PyScanner {
    #[new]
    fn new(run_dir: &str) -> PyResult<Self> {
        let inner = scanner::Scanner::new(std::path::Path::new(run_dir))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyScanner { inner })
    }

    /// Get the list of discovered Je values.
    fn je_values(&self) -> Vec<f64> {
        self.inner.je_values()
    }

    /// Get number of completed Je files.
    fn count(&self) -> usize {
        self.inner.count()
    }
}

/// Python-accessible I-V curve.
#[pyclass]
pub struct PyIVCurve {
    je: Vec<f64>,
    voltage: Vec<f64>,
    resistance: Vec<f64>,
}

#[pymethods]
impl PyIVCurve {
    /// Compute I-V curve from all Je files in a run directory.
    #[staticmethod]
    fn compute(run_dir: &str) -> PyResult<Self> {
        let sc = scanner::Scanner::new(std::path::Path::new(run_dir))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let iv = iv_curve::IVCurve::compute(&sc)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyIVCurve {
            je: iv.points.iter().map(|p| p.je_applied).collect(),
            voltage: iv.points.iter().map(|p| p.voltage).collect(),
            resistance: iv.points.iter().map(|p| p.resistance).collect(),
        })
    }

    fn je(&self) -> Vec<f64> {
        self.je.clone()
    }

    fn voltage(&self) -> Vec<f64> {
        self.voltage.clone()
    }

    fn resistance(&self) -> Vec<f64> {
        self.resistance.clone()
    }
}

/// Python module entry point.
#[pymodule]
fn tdgl_viewer_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyScanner>()?;
    m.add_class::<PyIVCurve>()?;
    Ok(())
}
```

- [ ] **Step 3: Verify compilation**

```bash
cd tdgl-viewer-rust && cargo check
```

Expected: Compiles without errors

- [ ] **Step 4: Build and test CLI**

```bash
cd tdgl-viewer-rust && cargo build --release
./target/release/tdgl-viewer --help
```

Expected: CLI help text showing `watch`, `iv`, `info` subcommands

- [ ] **Step 5: Commit**

```bash
cd tdgl-viewer-rust
git add src/main.rs src/lib.rs
git commit -m "feat: add CLI and PyO3 bindings for viewer

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 16: Push tdgl-viewer-rust to GitHub

- [ ] **Step 1: Push all changes**

```bash
cd tdgl-viewer-rust && git push origin main
```

Expected: All commits pushed to fangrh/tdgl-viewer-rust

---

## Phase 5: Prefect Workflows

### Task 17: Pydantic Configuration Models

**Files:**
- Create: `src/prefect_tdgl/config.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_config.py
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
        cfg = DeviceConfig(
            type="rectangle",
            length=500e-9,
            width=200e-9,
            thickness=10e-9,
        )
        assert cfg.type == "rectangle"
        assert cfg.length == 500e-9

    def test_missing_required_field(self):
        with pytest.raises(ValidationError):
            DeviceConfig(type="rectangle")


class TestScanConfig:
    def test_current_sweep(self):
        cfg = ScanConfig(
            type="current_sweep",
            Je_values=[0.5e6, 1.0e6, 1.5e6, 2.0e6],
        )
        assert len(cfg.Je_values) == 4

    def test_je_values_must_be_positive(self):
        with pytest.raises(ValidationError):
            ScanConfig(
                type="current_sweep",
                Je_values=[-1.0e6],
            )


class TestSimulationConfig:
    def test_full_config(self):
        cfg = SimulationConfig(
            device=DeviceConfig(
                type="rectangle",
                length=500e-9,
                width=200e-9,
                thickness=10e-9,
            ),
            scan=ScanConfig(
                type="current_sweep",
                Je_values=[1.0e6, 2.0e6],
            ),
            solver=SolverOptions(
                solver="py-tdgl",
                time_steps=10000,
                dt=0.01,
            ),
        )
        assert cfg.solver.solver == "py-tdgl"
        assert cfg.run_name is None  # auto-generated
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd /mnt/c/Users/photo/Photonics_Group/Ruihuan/prefect-tdgl
python -m pytest tests/test_config.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'prefect_tdgl.config'`

- [ ] **Step 3: Write the implementation**

```python
# src/prefect_tdgl/config.py
"""Pydantic configuration models for prefect-tdgl simulations."""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class DeviceConfig(BaseModel):
    """Device geometry configuration."""
    type: Literal["rectangle"] = "rectangle"
    length: float = Field(..., gt=0, description="Device length in meters")
    width: float = Field(..., gt=0, description="Device width in meters")
    thickness: float = Field(..., gt=0, description="Film thickness in meters")
    # Optional material properties
    london_lambda: Optional[float] = Field(None, description="London penetration depth")
    coherence_length: Optional[float] = Field(None, description="Coherence length")


class ScanConfig(BaseModel):
    """Je scan configuration."""
    type: Literal["current_sweep"] = "current_sweep"
    Je_values: list[float] = Field(..., min_length=1, description="List of Je values to sweep")

    @field_validator("Je_values")
    @classmethod
    def je_values_must_be_positive(cls, v: list[float]) -> list[float]:
        for je in v:
            if je <= 0:
                raise ValueError(f"Je values must be positive, got {je}")
        return v


class SolverOptions(BaseModel):
    """Solver-specific options."""
    solver: Literal["py-tdgl", "cpp-tdgl"] = "py-tdgl"
    time_steps: int = Field(10000, gt=0, description="Number of time steps per Je")
    dt: float = Field(0.01, gt=0, description="Time step size")
    adaptive: bool = Field(False, description="Use adaptive time stepping")
    mesh_points: int = Field(5000, gt=0, description="Number of mesh points")


class SimulationConfig(BaseModel):
    """Top-level simulation configuration."""
    device: DeviceConfig
    scan: ScanConfig
    solver: SolverOptions = Field(default_factory=SolverOptions)
    run_name: Optional[str] = Field(None, description="Run name (auto-generated if None)")
    output_dir: str = Field("data", description="Base output directory")

    def get_run_id(self) -> str:
        """Generate a unique run ID."""
        if self.run_name:
            return self.run_name
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{timestamp}_{self.device.type}"
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd /mnt/c/Users/photo/Photonics_Group/Ruihuan/prefect-tdgl
python -m pytest tests/test_config.py -v
```

Expected: All tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/prefect_tdgl/config.py tests/test_config.py
git commit -m "feat: add Pydantic configuration models

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 18: Manifest and Run Directory Utilities

**Files:**
- Create: `src/prefect_tdgl/utils.py`
- Create: `tests/test_utils.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_utils.py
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
            base_dir=tmp_path,
            run_id="test_run",
            scan_type="current_sweep",
            je_values=[1.0e6, 2.0e6],
            solver="py-tdgl",
            time_steps=100,
            dt=0.01,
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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
python -m pytest tests/test_utils.py -v
```

Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write the implementation**

```python
# src/prefect_tdgl/utils.py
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
    """Create a run directory with initial manifest.json.

    Args:
        base_dir: Base output directory.
        run_id: Unique run identifier.
        scan_type: Type of scan (e.g., "current_sweep").
        je_values: List of Je values to sweep.
        solver: Solver name.
        time_steps: Number of time steps per Je.
        dt: Time step size.

    Returns:
        Path to the created run directory.
    """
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
    """Load manifest.json from a run directory.

    Args:
        run_dir: Path to the run directory.

    Returns:
        Parsed manifest dictionary.
    """
    manifest_path = Path(run_dir) / "manifest.json"
    return json.loads(manifest_path.read_text())


def update_manifest(
    run_dir: Path,
    completed_je: float | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    """Update manifest.json with new completion or status info.

    Args:
        run_dir: Path to the run directory.
        completed_je: Je value that just completed (added to completed list).
        status: New status string.

    Returns:
        Updated manifest dictionary.
    """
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
    """Get Je values not yet completed in a run.

    Args:
        run_dir: Path to the run directory.

    Returns:
        List of pending Je values.
    """
    manifest = load_manifest(run_dir)
    completed = set(manifest["scan"]["completed"])
    return [je for je in manifest["scan"]["Je_values"] if je not in completed]
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/test_utils.py -v
```

Expected: All 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/prefect_tdgl/utils.py tests/test_utils.py
git commit -m "feat: add manifest and run directory utilities

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 19: Build Device Task

**Files:**
- Create: `src/prefect_tdgl/tasks/__init__.py`
- Create: `src/prefect_tdgl/tasks/build_device.py`

- [ ] **Step 1: Write the build_device task**

```python
# src/prefect_tdgl/tasks/__init__.py
"""Prefect tasks for TDGL simulation."""
```

```python
# src/prefect_tdgl/tasks/build_device.py
"""Prefect task: build device mesh and create run directory."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from prefect import task

from prefect_tdgl.config import SimulationConfig
from prefect_tdgl.utils import create_run_directory


@task(name="build_device", retries=1)
def build_device(config: SimulationConfig) -> tuple[str, Path]:
    """Build the device mesh and create the run directory.

    Args:
        config: Full simulation configuration.

    Returns:
        Tuple of (run_id, run_dir_path).
    """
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

    # TODO: Build mesh using tdgl Device API and save mesh.h5
    # This will be implemented when integrating with py-tdgl
    # For now, the run directory and manifest are created.

    return run_id, run_dir
```

- [ ] **Step 2: Commit**

```bash
git add src/prefect_tdgl/tasks/
git commit -m "feat: add build_device Prefect task

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 20: Simulate Je Task

**Files:**
- Create: `src/prefect_tdgl/tasks/simulate.py`
- Create: `src/prefect_tdgl/tasks/postprocess.py`

- [ ] **Step 1: Write the simulate_je task**

```python
# src/prefect_tdgl/tasks/simulate.py
"""Prefect task: simulate a single Je value."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from prefect import get_run_logger, task

from prefect_tdgl.utils import update_manifest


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
    """Run a single Je simulation step.

    For py-tdgl: calls the tdgl solver Python API.
    For cpp-tdgl: invokes the tdgl_solve executable via subprocess.

    Args:
        run_id: Unique run identifier.
        run_dir: Path to the run directory.
        je_value: Applied current density.
        initial_state: Psi from previous Je (None for first Je).
        solver: "py-tdgl" or "cpp-tdgl".
        time_steps: Number of time steps.
        dt: Time step size.

    Returns:
        Final state (psi) for the next Je step.
    """
    logger = get_run_logger()
    logger.info(f"Starting Je={je_value:.2e} with {solver}")

    # Update manifest to show we're running this Je
    update_manifest(run_dir, status="running")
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
    # Import tdgl package (available via submodule install)
    from tdgl.solution.je_writer import save_je_result
    from tdgl.solution.je_reader import load_final_state

    # TODO: Integrate with actual tdgl solver API
    # For now, create placeholder that demonstrates the data flow

    # The actual implementation will:
    # 1. Create a tdgl Device and SolverOptions
    # 2. Set the terminal current to je_value
    # 3. Set initial_state if provided
    # 4. Run the solver
    # 5. Save result via save_je_result()

    # Placeholder: generate dummy data
    n_sites = 1000
    n_times = time_steps
    psi = np.random.randn(n_times, n_sites) + 1j * np.random.randn(n_times, n_sites)
    if initial_state is not None:
        psi[0] = initial_state

    va = np.random.randn(n_times, n_sites, 2)
    save_je_result(
        run_dir=run_dir,
        je_value=je_value,
        psi=psi,
        vector_potential=va,
        superfluid_velocity=va,
        electric_field=va,
        current=va,
        run_id=run_id,
        solver="py-tdgl",
        completed_steps=n_times,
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
        # Save initial state to temp file for cpp-tdgl to read
        state_path = run_dir / f"_initial_state_{je_value:.2e}.h5"
        # TODO: save initial_state to state_path
        cmd.extend(["--initial-state", str(state_path)])

    result = subprocess.run(cmd, capture_output=True, text=True, check=True)

    # Load the final state from the output file
    result_path = run_dir / f"result_Je_{je_value:.2e}.h5"
    return load_final_state(result_path)
```

- [ ] **Step 2: Write the postprocess task**

```python
# src/prefect_tdgl/tasks/postprocess.py
"""Prefect task: post-process simulation results."""
from __future__ import annotations

from pathlib import Path

from prefect import get_run_logger, task

from prefect_tdgl.utils import update_manifest


@task(name="postprocess")
def postprocess(run_dir: Path) -> dict:
    """Post-process completed simulation run.

    Args:
        run_dir: Path to the run directory.

    Returns:
        Summary dictionary with run statistics.
    """
    from prefect_tdgl.utils import load_manifest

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

    # Update manifest to mark run as completed
    update_manifest(run_dir, status="completed")

    logger.info(f"Run {manifest['run_id']}: {completed_je}/{total_je} Je completed")
    return summary
```

- [ ] **Step 3: Commit**

```bash
git add src/prefect_tdgl/tasks/simulate.py src/prefect_tdgl/tasks/postprocess.py
git commit -m "feat: add simulate_je and postprocess Prefect tasks

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 21: Prefect Workflows

**Files:**
- Create: `src/prefect_tdgl/workflows/__init__.py`
- Create: `src/prefect_tdgl/workflows/py_tdgl_flow.py`
- Create: `src/prefect_tdgl/workflows/cpp_tdgl_flow.py`

- [ ] **Step 1: Write the py-tdgl flow**

```python
# src/prefect_tdgl/workflows/__init__.py
"""Prefect workflows for TDGL simulations."""
```

```python
# src/prefect_tdgl/workflows/py_tdgl_flow.py
"""Prefect flow: py-tdgl serial Je sweep with checkpoint/resume."""
from __future__ import annotations

from pathlib import Path

from prefect import flow, get_run_logger

from prefect_tdgl.config import SimulationConfig
from prefect_tdgl.tasks.build_device import build_device
from prefect_tdgl.tasks.simulate import simulate_je
from prefect_tdgl.tasks.postprocess import postprocess
from prefect_tdgl.utils import get_pending_je_values, load_manifest


@flow(name="py-tdgl Je sweep")
def py_tdgl_sweep(config: SimulationConfig) -> dict:
    """Run a serial Je sweep using py-tdgl.

    Each Je value's initial state comes from the previous Je's
    final state. Supports checkpoint/resume: if a run directory
    already exists with partial results, only pending Je values
    are simulated.

    Args:
        config: Full simulation configuration.

    Returns:
        Run summary dictionary.
    """
    logger = get_run_logger()

    # Build device and create run directory
    run_id, run_dir = build_device(config)

    # Check for existing results (resume support)
    pending_je = get_pending_je_values(run_dir)
    if len(pending_je) < len(config.scan.Je_values):
        logger.info(
            f"Resuming run {run_id}: "
            f"{len(config.scan.Je_values) - len(pending_je)} already completed, "
            f"{len(pending_je)} remaining"
        )

    # Load final state from last completed Je (if resuming)
    initial_state = None
    manifest = load_manifest(run_dir)
    if manifest["scan"]["completed"]:
        last_je = manifest["scan"]["completed"][-1]
        from tdgl.solution.je_reader import load_final_state

        last_result = run_dir / f"result_Je_{last_je:.2e}.h5"
        if last_result.exists():
            initial_state = load_final_state(last_result)

    # Serial Je sweep
    for je_value in pending_je:
        initial_state = simulate_je(
            run_id=run_id,
            run_dir=run_dir,
            je_value=je_value,
            initial_state=initial_state,
            solver="py-tdgl",
            time_steps=config.solver.time_steps,
            dt=config.solver.dt,
        )

    # Post-process
    summary = postprocess(run_dir)
    return summary
```

- [ ] **Step 2: Write the cpp-tdgl flow**

```python
# src/prefect_tdgl/workflows/cpp_tdgl_flow.py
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
    """Run a serial Je sweep using cpp-tdgl.

    Identical logic to py_tdgl_sweep but invokes the cpp-tdgl solver.

    Args:
        config: Full simulation configuration.

    Returns:
        Run summary dictionary.
    """
    logger = get_run_logger()

    # Ensure cpp-tdgl solver is selected
    if config.solver.solver != "cpp-tdgl":
        config.solver.solver = "cpp-tdgl"

    # Build device and create run directory
    run_id, run_dir = build_device(config)

    # Check for existing results (resume support)
    pending_je = get_pending_je_values(run_dir)
    if len(pending_je) < len(config.scan.Je_values):
        logger.info(
            f"Resuming run {run_id}: "
            f"{len(config.scan.Je_values) - len(pending_je)} already completed, "
            f"{len(pending_je)} remaining"
        )

    # Load final state from last completed Je (if resuming)
    initial_state = None
    manifest = load_manifest(run_dir)
    if manifest["scan"]["completed"]:
        last_je = manifest["scan"]["completed"][-1]
        from tdgl.solution.je_reader import load_final_state

        last_result = run_dir / f"result_Je_{last_je:.2e}.h5"
        if last_result.exists():
            initial_state = load_final_state(last_result)

    # Serial Je sweep
    for je_value in pending_je:
        initial_state = simulate_je(
            run_id=run_id,
            run_dir=run_dir,
            je_value=je_value,
            initial_state=initial_state,
            solver="cpp-tdgl",
            time_steps=config.solver.time_steps,
            dt=config.solver.dt,
        )

    # Post-process
    summary = postprocess(run_dir)
    return summary
```

- [ ] **Step 3: Commit**

```bash
git add src/prefect_tdgl/workflows/
git commit -m "feat: add py-tdgl and cpp-tdgl Prefect sweep workflows

Both workflows support checkpoint/resume by checking manifest.json.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Phase 6: Integration and Finalization

### Task 22: End-to-End Integration Test

**Files:**
- Create: `tests/test_workflows.py`

- [ ] **Step 1: Write integration test**

```python
# tests/test_workflows.py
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
    """Test the py-tdgl workflow end-to-end with placeholder solver."""

    def test_creates_run_directory_with_manifest(self, tmp_path):
        """A workflow run should create a run dir with valid manifest."""
        from prefect_tdgl.tasks.build_device import build_device

        config = SimulationConfig(
            device=DeviceConfig(
                type="rectangle", length=500e-9, width=200e-9, thickness=10e-9,
            ),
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
            run_id="test_sim",
            run_dir=run_dir,
            je_value=1.0e6,
            initial_state=None,
            solver="py-tdgl",
            time_steps=5,
            dt=0.01,
        )

        result_file = run_dir / "result_Je_1.00e+06.h5"
        assert result_file.exists()
        with h5py.File(result_file, "r") as f:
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

        # Simulate first Je already completed
        update_manifest(run_dir, completed_je=1.0e6, status="running")

        pending = get_pending_je_values(run_dir)
        assert pending == [2.0e6, 3.0e6]
```

- [ ] **Step 2: Run integration tests**

```bash
python -m pytest tests/test_workflows.py -v
```

Expected: All 3 tests PASS

- [ ] **Step 3: Commit**

```bash
git add tests/test_workflows.py
git commit -m "test: add integration tests for workflow tasks

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 23: Run Full Test Suite and Finalize

- [ ] **Step 1: Install project and run all tests**

```bash
cd /mnt/c/Users/photo/Photonics_Group/Ruihuan/prefect-tdgl
pip install -e ".[dev]"
python -m pytest tests/ -v --tb=short
```

Expected: All tests PASS

- [ ] **Step 2: Update submodule refs in main repo**

```bash
cd /mnt/c/Users/photo/Photonics_Group/Ruihuan/prefect-tdgl
git add py-tdgl cpp-tdgl tdgl-viewer-rust
git commit -m "Update submodule refs after initial implementation

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

- [ ] **Step 3: Push main repo to GitHub**

```bash
# Create main repo on GitHub if not already done
gh repo create fangrh/prefect-tdgl --public --description "Prefect-orchestrated TDGL simulation platform" --source=. --push
```

Expected: Main repo pushed to fangrh/prefect-tdgl

---

## Summary

| Phase | Tasks | Description |
|-------|-------|-------------|
| Phase 1 | 1–3 | GitHub repos, project structure, git submodules |
| Phase 2 | 4–6 | py-tdgl per-Je writer/reader, push changes |
| Phase 3 | 7–9 | cpp-tdgl standalone build, CLI, push changes |
| Phase 4 | 10–16 | tdgl-viewer-rust (manifest, dataset, scanner, I-V, timeline, CLI, PyO3) |
| Phase 5 | 17–21 | Prefect config, utils, tasks, workflows |
| Phase 6 | 22–23 | Integration tests, finalize, push |

**Total: 23 tasks, ~46 steps**
