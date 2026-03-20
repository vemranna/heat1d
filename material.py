"""
material.py — Assemble and update FiPy CellVariable / FaceVariable fields
              for temperature-dependent material properties.

The three fields (rho_cp, k, Q) are held as FiPy variables so the equation
object can reference them directly.  update() writes new values in-place so
the equation sees the updated properties without rebuilding the equation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import fipy

from functions import make_scalar_function
from mesh import MeshData
from schema import SimulationInput


@dataclass
class _LayerFuncs:
    """Callables for one material's properties, all f(T) -> float."""
    rho: Callable[[float], float]
    cp:  Callable[[float], float]
    k:   Callable[[float], float]
    Q:   Callable[[float], float]


@dataclass
class MaterialFields:
    """FiPy variables that enter the heat equation, plus update() method."""
    rho_cp: fipy.CellVariable   # ρ·Cp  [J/m³·K]  — cell-centred
    k:      fipy.FaceVariable   # thermal conductivity [W/m·K] — face-centred
    Q:      fipy.CellVariable   # volumetric heat generation [W/m³] — cell-centred

    # Private — kept off the public interface
    _mesh_data:   MeshData              = field(repr=False)
    _layer_funcs: list[_LayerFuncs]     = field(repr=False)
    _cell_vols:   np.ndarray            = field(repr=False)  # cached cell volumes

    def update(self, T_values: np.ndarray) -> None:
        """
        Recompute all fields from the current array of cell temperatures.
        Called once per nonlinear (Picard) iteration.
        """
        n = len(T_values)
        rho_cp_arr = np.empty(n)
        k_cells    = np.empty(n)
        Q_arr      = np.empty(n)

        layer_id = self._mesh_data.cell_layer_id
        for i, T in enumerate(T_values):
            fn = self._layer_funcs[layer_id[i]]
            rho_cp_arr[i] = fn.rho(T) * fn.cp(T)
            k_cells[i]    = fn.k(T)
            Q_arr[i]      = fn.Q(T)

        self.rho_cp.value = rho_cp_arr
        self.k.value      = _k_face(k_cells, self._mesh_data, self._cell_vols)
        self.Q.value      = Q_arr


def make_material_fields(
    mesh_data: MeshData,
    config: SimulationInput,
) -> MaterialFields:
    """Build a MaterialFields object.  Fields are initialised to 1 (rho_cp, k) / 0 (Q)."""
    mesh = mesh_data.mesh

    layer_funcs: list[_LayerFuncs] = []
    for layer in config.geometry.layers:
        mat = config.materials[layer.material]
        layer_funcs.append(
            _LayerFuncs(
                rho=make_scalar_function(mat.density),
                cp =make_scalar_function(mat.specific_heat),
                k  =make_scalar_function(mat.thermal_conductivity),
                Q  =make_scalar_function(mat.volumetric_heat_generation),
            )
        )

    cell_vols = np.asarray(mesh.cellVolumes, dtype=float)

    return MaterialFields(
        rho_cp=fipy.CellVariable(mesh=mesh, value=1.0, name="rho_cp"),
        k     =fipy.FaceVariable(mesh=mesh, value=1.0, name="k"),
        Q     =fipy.CellVariable(mesh=mesh, value=0.0, name="Q"),
        _mesh_data  =mesh_data,
        _layer_funcs=layer_funcs,
        _cell_vols  =cell_vols,
    )


# ---------------------------------------------------------------------------
# Face conductivity computation
# ---------------------------------------------------------------------------

def _k_face(k_cells: np.ndarray, md: MeshData, cell_vols: np.ndarray) -> np.ndarray:
    """
    Compute the face-centred effective conductivity array from cell values.

    Internal faces: distance-weighted harmonic mean of adjacent cells.
    Interface faces with contact resistance R [m²·K/W]: the harmonic mean
      is replaced by  d_face / (d_left/k_left + R + d_right/k_right)
      where d_left/d_right are the half-widths of the adjacent cells.
      This folds R into the FiPy diffusion coefficient so no special
      treatment is needed inside the equation.
    Boundary faces: nearest cell value (used only for Dirichlet BCs;
      the value does not matter for natural/zero-flux boundaries).
    """
    n = len(k_cells)
    k_face = np.empty(n + 1, dtype=float)

    # Boundary faces
    k_face[0] = k_cells[0]
    k_face[n] = k_cells[-1]

    # Internal faces — distance-weighted harmonic mean
    d_left  = cell_vols[:-1] / 2.0
    d_right = cell_vols[1:]  / 2.0
    d_face  = d_left + d_right
    k_face[1:n] = d_face / (d_left / k_cells[:-1] + d_right / k_cells[1:])

    # Override interface faces with contact resistance correction
    for face_idx, R in zip(md.interface_face_indices, md.contact_resistances):
        if R > 0.0:
            c_l = face_idx - 1
            c_r = face_idx
            d_l = cell_vols[c_l] / 2.0
            d_r = cell_vols[c_r] / 2.0
            d   = d_l + d_r
            R_total = d_l / k_cells[c_l] + R + d_r / k_cells[c_r]
            k_face[face_idx] = d / R_total

    return k_face
