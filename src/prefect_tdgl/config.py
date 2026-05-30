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
        if self.run_name:
            return self.run_name
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{timestamp}_{self.device.type}"
