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