"""
solver.py — Time-stepping loop.

Assembly order:
  1. Build mesh and material fields.
  2. Set initial condition (uniform, polynomial, piecewise, or restart).
  3. Build FiPy equation — one object, reused every step.
  4. Build boundary handler and output handler.
  5. March in time: for each step run the Picard (nonlinear) inner loop,
     adapt dt, and write outputs.

FiPy equation (1D, per unit area):

    d(rho_cp * T)/dt = d/dx(k * dT/dx) + Q + bc_source

where bc_source carries convection, radiation, and prescribed-flux BCs
as explicit cell-centred source terms [W/m³].  Dirichlet BCs are applied
via T.constrain() inside boundary.py before each solve.
"""

from __future__ import annotations

import sys
import time as wall_clock
from pathlib import Path

import numpy as np
import fipy

from schema import SimulationInput
from mesh import build_mesh
from material import make_material_fields
from boundary import BoundaryHandler
from output import OutputHandler
from functions import make_scalar_function


def run(config: SimulationInput, config_path: Path | None = None) -> None:
    """
    Main entry point called from main.py.

    config_path is only needed for checkpoint provenance; loader.py should
    pass the resolved YAML path through if available.
    """
    print("Building mesh …")
    md   = build_mesh(config.geometry)
    mesh = md.mesh
    n    = mesh.numberOfCells
    print(f"  {n} cells, {len(md.interface_face_indices)} interface(s)")

    # ------------------------------------------------------------------ #
    # Initial condition
    # ------------------------------------------------------------------ #
    T = fipy.CellVariable(mesh=mesh, value=0.0, name="T", hasOld=True)
    x_cells = np.asarray(mesh.cellCenters.value[0], dtype=float)

    ic = config.initial_conditions
    t0, step0, dt0 = 0.0, 0, float(config.solution.time.dt_initial)

    if ic.type == "restart":
        from restart import load_checkpoint, verify_checkpoint_mesh
        ckpt = load_checkpoint(Path(ic.file))
        verify_checkpoint_mesh(ckpt, np.asarray(mesh.dx, dtype=float))
        T_init = ckpt["T_values"]
        t0     = ckpt["t"]
        step0  = ckpt["step"]
        dt0    = ckpt["dt"]
        print(f"  Restarting from '{ic.file}' at t={t0:.6g} s, step={step0}")
    elif ic.type == "uniform":
        T_init = np.full(n, float(ic.value))
    elif ic.type == "polynomial":
        fn     = make_scalar_function(ic)
        T_init = np.array([fn(x) for x in x_cells])
    elif ic.type == "piecewise":
        fn     = make_scalar_function(ic)
        T_init = np.array([fn(x) for x in x_cells])
    else:
        sys.exit(f"Unknown initial condition type: '{ic.type}'")

    T.value = T_init
    T.updateOld()

    # ------------------------------------------------------------------ #
    # Material fields and equation
    # ------------------------------------------------------------------ #
    print("Building material fields …")
    fields = make_material_fields(md, config)
    fields.update(np.asarray(T.value, dtype=float))

    bc_handler = BoundaryHandler(mesh, config.boundary_conditions, T)

    # Build the equation once — FiPy holds references to the field objects so
    # update() changes inside MaterialFields / BoundaryHandler are seen automatically.
    eq = (
        fipy.TransientTerm(coeff=fields.rho_cp)
        == fipy.DiffusionTerm(coeff=fields.k)
        + fields.Q
        + bc_handler.bc_source
    )

    # ------------------------------------------------------------------ #
    # Solver
    # ------------------------------------------------------------------ #
    nl    = config.solution.nonlinear
    tc    = config.solution.time
    adapt = tc.adaptive

    solver_cls = _get_fipy_solver(config.solution.solver)

    print("Building output handler …")
    out = OutputHandler(config.outputs, md, T)

    # ------------------------------------------------------------------ #
    # Time loop
    # ------------------------------------------------------------------ #
    t    = t0
    step = step0
    dt   = dt0

    print(f"Starting time integration  (t0={t0:.6g} s) …\n")
    wall_start = wall_clock.perf_counter()

    # Write step 0 outputs
    bc_handler.update(t)
    q_faces    = np.asarray((-fields.k * T.faceGrad).value[0], dtype=float)
    q_in_left, q_in_right = bc_handler.boundary_fluxes(t, q_faces)
    out.write(t, step, fields, q_in_left, q_in_right)
    out.write_checkpoint(t, step, dt, config_path or Path("."))

    while not _done(t, step, tc):
        # Clip dt to not overshoot total time
        if tc.total is not None:
            dt = min(dt, tc.total - t)
        if dt <= 0.0:
            break

        T_start = np.asarray(T.value, dtype=float).copy()

        # ---- Picard (nonlinear) inner loop --------------------------------
        T_iter = T_start.copy()

        for inner in range(nl.max_iterations):
            fields.update(T_iter)
            bc_handler.update(t + dt)

            eq.solve(var=T, dt=dt, solver=solver_cls)
            T_new = np.asarray(T.value, dtype=float)

            # Residual on the temperature update
            change = T_new - T_iter
            if nl.tolerance_norm == "L2":
                residual = float(np.linalg.norm(change))
                ref      = float(np.linalg.norm(T_iter)) if nl.tolerance_type == "relative" else 1.0
            elif nl.tolerance_norm == "Linf":
                residual = float(np.max(np.abs(change)))
                ref      = float(np.max(np.abs(T_iter))) if nl.tolerance_type == "relative" else 1.0
            else:  # L1
                residual = float(np.sum(np.abs(change)))
                ref      = float(np.sum(np.abs(T_iter))) if nl.tolerance_type == "relative" else 1.0

            ref = max(ref, 1.0e-15)   # guard against near-zero reference

            # Under-relax: blend new solution with previous iterate
            alpha  = float(nl.under_relaxation)
            T_iter = alpha * T_new + (1.0 - alpha) * T_iter
            T.value = T_iter

            if residual / ref < float(nl.tolerance):
                break
        else:
            print(
                f"  Warning: nonlinear loop did not converge at step {step+1}, "
                f"t={t+dt:.6g} s  (residual={residual/ref:.3e})"
            )

        # ---- Accept step --------------------------------------------------
        T.updateOld()
        t    += dt
        step += 1

        # ---- Adaptive time step -------------------------------------------
        if adapt.enabled:
            dT_max = float(np.max(np.abs(T_iter - T_start)))
            if dT_max > 0.0:
                dt_new = dt * adapt.safety_factor * adapt.target_dT_per_step / dT_max
                dt = float(np.clip(dt_new, tc.dt_min, tc.dt_max))

        # ---- Outputs -------------------------------------------------------
        q_faces    = np.asarray((-fields.k * T.faceGrad).value[0], dtype=float)
        q_in_left, q_in_right = bc_handler.boundary_fluxes(t, q_faces)
        out.write(t, step, fields, q_in_left, q_in_right)
        out.write_checkpoint(t, step, dt, config_path or Path("."))

        # ---- Progress report (every 100 steps or at end) ------------------
        if step % 100 == 0 or _done(t, step, tc):
            elapsed = wall_clock.perf_counter() - wall_start
            T_min   = float(T.value.min())
            T_max   = float(T.value.max())
            print(
                f"  step {step:6d}  t={t:.4e} s  dt={dt:.3e} s  "
                f"T=[{T_min:.2f}, {T_max:.2f}] K  "
                f"wall={elapsed:.1f} s"
            )

    elapsed = wall_clock.perf_counter() - wall_start
    print(f"\nDone.  {step} steps, t_final={t:.6g} s, wall time={elapsed:.2f} s")
    print(f"Results written to '{config.outputs.directory}'")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _done(t: float, step: int, tc) -> bool:
    """Return True when the termination criterion is met."""
    if tc.total is not None and t >= tc.total - 1.0e-12 * tc.total:
        return True
    if tc.max_steps is not None and step >= tc.max_steps:
        return True
    return False


def _get_fipy_solver(solver_cfg):
    """Return a FiPy solver instance from the config."""
    name = solver_cfg.type
    tol  = float(solver_cfg.tolerance)
    try:
        cls = getattr(fipy, name)
    except AttributeError:
        sys.exit(
            f"Unknown FiPy solver '{name}'.  "
            "Choose from: LinearLUSolver, LinearPCGSolver, LinearGMRESSolver"
        )
    # LU solver does not accept a tolerance; iterative solvers do
    if name == "LinearLUSolver":
        return cls()
    return cls(tolerance=tol)
