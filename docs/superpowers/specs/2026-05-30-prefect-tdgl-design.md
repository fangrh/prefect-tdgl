# Prefect-TDGL Design Spec

**Date**: 2026-05-30
**Status**: Approved
**Approach**: File-system-driven simulation orchestration

## 1. Overview

prefect-tdgl is a Prefect-based workflow platform for TDGL (Time-Dependent Ginzburg-Landau) superconductor simulations. It orchestrates serial Je (current density) sweeps using py-tdgl and cpp-tdgl solvers, with incremental HDF5 output per Je value and a Rust-based viewer that auto-discovers new results.

### Goals

- Fork py-tdgl from fangrh/py-tdgl (original repo, new branch) and extract cpp-tdgl from kubeflow-tdgl as independent repos
- Modify py-tdgl to save one HDF5 file per Je value (instead of monolithic output)
- Create tdgl-viewer-rust: a Rust CLI + PyO3 viewer that auto-detects new Je files and enables smooth cross-Je playback
- Use Prefect for hybrid workflow orchestration (local + remote deployment)
- Manage all sub-projects as git submodules under prefect-tdgl

### Non-Goals

- Cloud-native object storage (MinIO) integration (handled by kubeflow-tdgl)
- Thermal coupling features (not carried over from previous fork)
- Real-time visualization UI (viewer is CLI/library only)

## 2. Project Structure

```
fangrh/prefect-tdgl              # Main repository (GitHub)
├── .gitmodules
├── py-tdgl/                      # git submodule -> fangrh/py-tdgl (fork)
├── cpp-tdgl/                     # git submodule -> fangrh/cpp-tdgl (new)
├── tdgl-viewer-rust/             # git submodule -> fangrh/tdgl-viewer-rust (new)
├── src/
│   └── prefect_tdgl/
│       ├── __init__.py
│       ├── workflows/
│       │   ├── __init__.py
│       │   ├── py_tdgl_flow.py   # Prefect flow: py-tdgl Je sweep
│       │   └── cpp_tdgl_flow.py  # Prefect flow: cpp-tdgl Je sweep
│       ├── tasks/
│       │   ├── __init__.py
│       │   ├── build_device.py   # Device/mesh construction
│       │   ├── simulate.py       # Single-step simulation task
│       │   └── postprocess.py    # Post-processing task
│       ├── config.py             # Pydantic configuration models
│       └── utils.py
├── tests/
├── data/                         # .gitignore'd, local simulation data
├── docs/
├── pyproject.toml
└── README.md
```

### Submodule Repositories

| Submodule | Source | GitHub Repository | Description |
|-----------|--------|-------------------|-------------|
| py-tdgl | Fork fangrh/py-tdgl original repo, new branch | fangrh/py-tdgl | Modified data saving per-Je |
| cpp-tdgl | Extracted from kubeflow-tdgl/cpp-tdgl | fangrh/cpp-tdgl | New independent repository |
| tdgl-viewer-rust | New Rust project | fangrh/tdgl-viewer-rust | CLI + PyO3 viewer |

## 3. Data Format and File Organization

### File Layout

A complete simulation run occupies one directory:

```
data/{run_id}/
├── manifest.json                 # Run-level metadata (device, mesh, scan config)
├── mesh.h5                       # Shared mesh data (stored once)
├── result_Je_0.5e+06.h5          # Je = 0.5x10^6 simulation result
├── result_Je_1.0e+06.h5          # Je = 1.0x10^6
├── result_Je_1.5e+06.h5          # Je = 1.5x10^6
└── ...
```

### manifest.json Schema

```json
{
  "run_id": "20260530_rect_001",
  "created_at": "2026-05-30T10:00:00Z",
  "device": {
    "type": "rectangle",
    "length": 500e-9,
    "width": 200e-9,
    "thickness": 10e-9
  },
  "material": {},
  "mesh": {
    "file": "mesh.h5",
    "num_sites": 12345
  },
  "scan": {
    "type": "current_sweep",
    "Je_values": [0.5e6, 1.0e6, 1.5e6, 2.0e6],
    "completed": [0.5e6, 1.0e6],
    "current_Je": 1.5e6,
    "status": "running"
  },
  "simulation": {
    "solver": "py-tdgl",
    "time_steps": 10000,
    "dt": 0.01
  }
}
```

### Single-Je HDF5 File Structure

```hdf5
result_Je_1.0e+06.h5
├── attrs:
│   ├── Je = 1.0e6
│   ├── run_id = "20260530_rect_001"
│   ├── completed_steps = 10000
│   └── solver = "py-tdgl"
├── /psi                   # Complex order parameter (N_times x N_sites)
├── /vector_potential      # Vector potential (N_times x N_sites x 2)
├── /superfluid_velocity   # Superfluid velocity (N_times x N_sites x 2)
├── /electric_field        # Electric field (N_times x N_sites x 2)
└── /current               # Total current density (N_times x N_sites x 2)
```

### Key Design Decisions

1. **Mesh stored once** (`mesh.h5`), not duplicated per Je file
2. **manifest.json updated in real time**: completed list and status updated after each Je
3. **File naming**: `result_Je_{:.2e}.h5` format for correct lexical sorting
4. **HDF5 attrs self-describing**: each file carries Je value, run_id, solver info
5. **Atomic writes**: write to `.tmp` file first, then rename to final path to prevent corruption

### Viewer Auto-Discovery

tdgl-viewer-rust uses filesystem watch (`notify` crate) on `data/{run_id}/`:
- New `.h5` file appears -> parse attrs for Je value -> update I-V curve
- manifest.json updated -> refresh scan progress
- Cross-Je playback: load time steps sorted by Je value for continuous playback

## 4. Prefect Workflow Design

### Core Flow

```
┌─────────────┐     ┌──────────────┐     ┌──────────────────┐     ┌─────────────┐
│ build_device │────>│ simulate_Je1 │────>│ simulate_Je2     │────>│ simulate_JeN │
│  (task)      │     │   (task)     │     │   (task)         │     │   (task)     │
└─────────────┘     └──────────────┘     └──────────────────┘     └─────────────┘
      │                    │                      │                       │
      v                    v                      v                       v
  manifest.json    result_Je1.h5          result_Je2.h5          result_JeN.h5
    mesh.h5        manifest.updated       manifest.updated       manifest.updated
```

### Flow: `py_tdgl_flow.py`

```python
@flow(name="py-tdgl Je sweep")
def py_tdgl_sweep(config: SimulationConfig):
    # 1. Build device and mesh
    run_id, mesh_data = build_device(config)

    # 2. Serial Je sweep (each Je depends on previous final state)
    previous_state = None  # initial state
    for Je in config.scan.Je_values:
        previous_state = simulate_je(
            run_id=run_id,
            Je=Je,
            mesh=mesh_data,
            initial_state=previous_state,  # previous Je's final state
            config=config,
        )
```

### Flow: `cpp_tdgl_flow.py`

Same structure as py-tdgl flow but invokes cpp-tdgl executable via subprocess instead of Python API.

### Task Definitions

| Task | Input | Output | Description |
|------|-------|--------|-------------|
| `build_device` | SimulationConfig | (run_id, mesh) | Create run directory, manifest.json, mesh.h5 |
| `simulate_je` | run_id, Je, mesh, initial_state, config | final_state | Run one simulation step, save result_Je_*.h5, update manifest |
| `postprocess` | run_id | report | Optional: aggregate I-V data, generate report |

### Key Features

1. **Auto-retry**: Prefect `@task(retries=3)` handles transient failures
2. **Caching**: `@task(cache_key_fn=...)` avoids redundant computation
3. **Hybrid execution**:
   - Local: `prefect run` direct execution
   - Remote: Prefect server/cloud scheduling with remote workers
4. **State passing**: `initial_state` passed as task return value in memory, persisted to HDF5
5. **Resume from checkpoint**: On flow start, check manifest.json `completed` list, skip done Je values

## 5. Sub-Project Modifications

### 5.1 py-tdgl Modifications

Forked from fangrh/py-tdgl original repo (new branch, no thermal coupling).

| Change | Description |
|--------|-------------|
| Per-Je save API | New `save_je_result(run_dir, Je, data)` function, saves HDF5 per design |
| Final state loader | New `load_final_state(h5_path)` function, reads last Je's final state as initial condition |
| Callback interface | Optional completion callback for Prefect task integration |
| Backward compatible | New interfaces are extensions, existing API unchanged |

### 5.2 cpp-tdgl Modifications

Extracted from kubeflow-tdgl/cpp-tdgl/ as independent repository.

| Change | Description |
|--------|-------------|
| Output format alignment | HDF5 output structure matches py-tdgl format (same dataset names and attrs) |
| CLI interface | Accept run directory, Je value, initial state file path as arguments |
| External mesh loading | Load mesh from standalone mesh.h5 instead of rebuilding |
| Build system | CMakeLists.txt adjusted for standalone project build |

### 5.3 tdgl-viewer-rust Design

New Rust project with CLI + PyO3 bindings.

```
tdgl-viewer-rust/
├── Cargo.toml              # Dependencies: hdf5, notify, clap, pyo3
├── src/
│   ├── main.rs             # CLI entry point (clap)
│   ├── lib.rs              # PyO3 exports
│   ├── scanner.rs          # Directory scanning + file watch
│   ├── dataset.rs          # HDF5 data loading
│   ├── iv_curve.rs         # I-V curve calculation
│   └── timeline.rs         # Cross-Je timeline composition
└── pyproject.toml          # maturin build
```

**Core capabilities:**
- `scanner`: Monitor directory changes, discover new Je files
- `dataset`: Load single Je HDF5 data
- `iv_curve`: Compute I-V curve from all completed Je files
- `timeline`: Compose time steps sorted by Je for continuous playback
- CLI: `tdgl-viewer watch data/{run_id}/` for real-time monitoring
- Python API: `from tdgl_viewer import Scanner` for programmatic use

## 6. Error Handling

| Scenario | Handling |
|----------|----------|
| Single Je simulation crash | Prefect `retries=3`, mark Je as `failed` in manifest after exhaustion |
| Flow interrupted mid-run | On restart, check manifest.completed, skip done Je values, resume from checkpoint |
| HDF5 file corruption | Atomic writes (write to `.tmp`, then rename) prevent partial writes |
| manifest update conflict | Single-writer pattern (only Prefect task writes manifest), no concurrency |

## 7. Testing Strategy

| Level | Content | Tools |
|-------|---------|-------|
| py-tdgl unit tests | save_je_result / load_final_state data correctness | pytest + h5py |
| cpp-tdgl unit tests | HDF5 output format consistency with py-tdgl | Catch2 + HDF5 |
| tdgl-viewer tests | Directory scanning, I-V calculation, timeline composition | Rust test + cargo test |
| Integration tests | Full Prefect flow end-to-end (small mesh) | pytest + prefect test harness |
| Cross-solver tests | py-tdgl and cpp-tdgl output format compatibility | Verify same HDF5 structure |

## 8. Build and Deployment

### Local Development

```bash
# Install py-tdgl in editable mode
pip install -e ./py-tdgl

# Build cpp-tdgl
cd cpp-tdgl && mkdir build && cd build && cmake .. && make

# Build tdgl-viewer-rust
cd tdgl-viewer-rust && maturin develop

# Run workflow
prefect run src/prefect_tdgl/workflows/py_tdgl_flow.py
```

### Prefect Server Mode (Team Sharing)

```bash
prefect deploy --all  # Deploy to Prefect server
```

### Prefect Cloud Mode (Remote Workers)

- Prefect Cloud manages scheduling
- Workers run on local machines or remote servers
- Data synchronized via rsync/sync to remote storage
