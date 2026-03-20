"""
restart.py — Save and load HDF5 checkpoints.

A checkpoint stores everything needed to resume the time loop exactly:
  - Solver scalars: t, step, dt
  - Temperature field: T_values (numpy array)
  - Provenance: config_path, mesh_dx (verified on load against rebuilt mesh)

h5py is only imported when a checkpoint is actually saved or loaded, so the
solver runs without h5py if restart is disabled.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def save_checkpoint(
    path: Path,
    *,
    t: float,
    step: int,
    dt: float,
    T_values: np.ndarray,
    config_path: Path,
    mesh_dx: np.ndarray,
) -> None:
    """Write solver state to an HDF5 file."""
    try:
        import h5py
    except ImportError:
        sys.exit("Checkpointing requires h5py.  Install it with: pip install h5py")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(path, "w") as f:
        f.attrs["t"]           = t
        f.attrs["step"]        = step
        f.attrs["dt"]          = dt
        f.attrs["config_path"] = str(Path(config_path).resolve())
        f.create_dataset("T_values", data=T_values)
        f.create_dataset("mesh_dx",  data=mesh_dx)


def load_checkpoint(path: Path) -> dict:
    """
    Load a checkpoint.  Returns a dict with keys:
        t, step, dt         — solver state scalars
        T_values, mesh_dx   — numpy arrays
        config_path         — string
    """
    try:
        import h5py
    except ImportError:
        sys.exit("Loading a checkpoint requires h5py.  Install it with: pip install h5py")

    path = Path(path)
    if not path.exists():
        sys.exit(f"Checkpoint file not found: '{path}'")

    with h5py.File(path, "r") as f:
        return {
            "t":           float(f.attrs["t"]),
            "step":        int(f.attrs["step"]),
            "dt":          float(f.attrs["dt"]),
            "config_path": str(f.attrs["config_path"]),
            "T_values":    f["T_values"][:].copy(),
            "mesh_dx":     f["mesh_dx"][:].copy(),
        }


def verify_checkpoint_mesh(ckpt: dict, mesh_dx: np.ndarray) -> None:
    """
    Raise if the saved mesh does not match the mesh built from the current config.
    Call this after load_checkpoint and before using T_values.
    """
    saved = ckpt["mesh_dx"]
    if len(saved) != len(mesh_dx) or not np.allclose(saved, mesh_dx, rtol=1e-10):
        raise ValueError(
            "Mesh in checkpoint does not match the current geometry config.\n"
            f"  Checkpoint cells : {len(saved)}\n"
            f"  Current    cells : {len(mesh_dx)}\n"
            "  Edit the geometry to match the checkpoint, or start a fresh run."
        )
