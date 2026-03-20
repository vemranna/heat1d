"""
boundary.py — Apply boundary conditions at each nonlinear iteration.

Strategy
--------
Dirichlet (temperature) BCs are applied as FiPy constraints on T
(T.constrain), which modifies the linear system directly.

All other BC types (flux, convection, radiation, adiabatic, combined,
scheduled) are applied as explicit source terms added to the boundary
cell via the bc_source CellVariable.  For a left-side flux q_in [W/m²]:

    bc_source[0] += q_in / cell_volume[0]          [W/m³]

and similarly for the right side.  This keeps the FiPy equation
unchanged between time steps; only bc_source values are updated.

Because bc_source is evaluated explicitly (lagged one nonlinear
iteration), the Picard loop drives it to convergence.

Sign convention for q_in
------------------------
Positive = heat entering the domain.
  Left face:  q_in = +q  means heat flows in the +x direction into domain.
  Right face: q_in = +q  means heat flows in the -x direction into domain.
"""

from __future__ import annotations

import numpy as np
import fipy

from functions import make_scalar_function
from schema import BoundaryConditions

SIGMA = 5.67e-8   # Stefan-Boltzmann constant [W/m²·K⁴]


class BoundaryHandler:
    """Manages left and right boundary conditions for one simulation."""

    def __init__(
        self,
        mesh: fipy.Grid1D,
        bc_config: BoundaryConditions,
        T: fipy.CellVariable,
    ) -> None:
        self.mesh        = mesh
        self.left_spec   = bc_config.left
        self.right_spec  = bc_config.right
        self.T           = T

        # Source term added to boundary cells [W/m³].  Enters the equation as
        #   TransientTerm == DiffusionTerm + Q + bc_source
        self.bc_source = fipy.CellVariable(mesh=mesh, value=0.0, name="bc_source")

        # Pre-build callables for every time-varying BC parameter once at init.
        self._left_funcs  = _build_funcs_tree(bc_config.left)
        self._right_funcs = _build_funcs_tree(bc_config.right)

        self._cell_vols = np.asarray(mesh.cellVolumes, dtype=float)

    def update(self, t: float) -> None:
        """
        Recompute bc_source and Dirichlet constraints for time t.
        Must be called at the start of every nonlinear iteration.
        """
        # Clear previous state
        self.bc_source.value[:] = 0.0
        # faceConstraints is created lazily by FiPy on the first call to
        # constrain(); clear in-place so the list object stays alive.
        if hasattr(self.T, 'faceConstraints'):
            self.T.faceConstraints[:] = []

        T_vals = np.asarray(self.T.value, dtype=float)

        _dispatch(
            self.left_spec, self._left_funcs, t,
            T_cell   = T_vals[0],
            cell_vol = self._cell_vols[0],
            src      = self.bc_source.value,
            cell_idx = 0,
            T_var    = self.T,
            face     = self.mesh.facesLeft,
        )
        _dispatch(
            self.right_spec, self._right_funcs, t,
            T_cell   = T_vals[-1],
            cell_vol = self._cell_vols[-1],
            src      = self.bc_source.value,
            cell_idx = -1,
            T_var    = self.T,
            face     = self.mesh.facesRight,
        )

    def boundary_fluxes(self, t: float, q_faces: np.ndarray) -> tuple[float, float]:
        """
        Return physically accurate heat fluxes entering the domain at each boundary
        [W/m²], positive = into domain.

        For Dirichlet BCs the flux is read from q_faces (FiPy computed it using
        the constraint).  For source-term BCs it is reconstructed from bc_source.
        """
        src  = np.asarray(self.bc_source.value, dtype=float)
        vols = self._cell_vols

        # Left:  q_in = q_x at face 0  (Dirichlet)  OR  bc_source contribution
        q_in_left  = float(q_faces[0])  + float(src[0])  * float(vols[0])
        # Right: q_in = -(q_x at face n)  OR  bc_source contribution
        #        Note: bc_source already encodes the sign (positive = into domain)
        q_in_right = -float(q_faces[-1]) + float(src[-1]) * float(vols[-1])

        return q_in_left, q_in_right


# ---------------------------------------------------------------------------
# Internal helpers — dispatch table pattern avoids a class hierarchy
# ---------------------------------------------------------------------------

def _dispatch(bc_spec, funcs, t: float, *, T_cell, cell_vol, src, cell_idx, T_var, face):
    """Apply one BC (resolved from scheduled if necessary) to src or T constraint."""

    # Resolve scheduled BCs to the active sub-BC for this time
    if bc_spec.type == "scheduled":
        for i, entry in enumerate(bc_spec.schedule):
            if entry.until == "end" or t <= float(entry.until):
                _dispatch(
                    entry.bc, funcs[i], t,
                    T_cell=T_cell, cell_vol=cell_vol, src=src,
                    cell_idx=cell_idx, T_var=T_var, face=face,
                )
                return
        # Past last timed entry — use final 'end' entry
        _dispatch(
            bc_spec.schedule[-1].bc, funcs[-1], t,
            T_cell=T_cell, cell_vol=cell_vol, src=src,
            cell_idx=cell_idx, T_var=T_var, face=face,
        )
        return

    if bc_spec.type == "adiabatic":
        return   # natural BC (zero flux) — do nothing

    if bc_spec.type == "temperature":
        T_wall = funcs["value"](t)
        T_var.constrain(T_wall, face)
        return

    if bc_spec.type == "flux":
        # User specifies q_in [W/m²], positive = into domain
        q_in = funcs["value"](t)
        src[cell_idx] += q_in / cell_vol
        return

    if bc_spec.type == "convection":
        h      = funcs["htc"](t)
        T_bulk = funcs["T_bulk"](t)
        q_in   = h * (T_bulk - T_cell)
        src[cell_idx] += q_in / cell_vol
        return

    if bc_spec.type == "radiation":
        eps   = float(bc_spec.emissivity)
        sigma = float(bc_spec.stefan_boltzmann)
        T_env = funcs["T_environment"](t)
        q_in  = eps * sigma * (T_env**4 - T_cell**4)
        src[cell_idx] += q_in / cell_vol
        return

    if bc_spec.type == "combined":
        for sub_bc, sub_funcs in zip(bc_spec.components, funcs["components"]):
            _dispatch(
                sub_bc, sub_funcs, t,
                T_cell=T_cell, cell_vol=cell_vol, src=src,
                cell_idx=cell_idx, T_var=T_var, face=face,
            )
        return

    raise ValueError(f"Unhandled BC type: '{bc_spec.type}'")


def _build_funcs_tree(bc_spec):
    """
    Pre-build callables that mirror the BC spec structure.

    For a scheduled BC this returns a list (one entry per schedule entry).
    For any other BC this returns a dict of callables keyed by parameter name.
    The structure matches what _dispatch expects for the `funcs` argument.
    """
    if bc_spec.type == "scheduled":
        return [_build_funcs_tree(entry.bc) for entry in bc_spec.schedule]

    if bc_spec.type == "adiabatic":
        return {}

    if bc_spec.type == "temperature":
        return {"value": make_scalar_function(bc_spec.value)}

    if bc_spec.type == "flux":
        return {"value": make_scalar_function(bc_spec.value)}

    if bc_spec.type == "convection":
        return {
            "htc":    make_scalar_function(bc_spec.htc),
            "T_bulk": make_scalar_function(bc_spec.T_bulk),
        }

    if bc_spec.type == "radiation":
        return {"T_environment": make_scalar_function(bc_spec.T_environment)}

    if bc_spec.type == "combined":
        return {"components": [_build_funcs_tree(sub) for sub in bc_spec.components]}

    raise ValueError(f"Unknown BC type: '{bc_spec.type}'")
