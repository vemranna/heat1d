"""
output.py — Write all solver outputs.

Each writer is a plain function.  OutputHandler.write() checks which outputs
are due at the current (t, step) and calls the appropriate writer.

TSV files use tab separators and a single header row starting with '#'.
Files are opened in append mode so partial results survive a crash.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import fipy

from schema import (
    Outputs,
    NodeHistoryOutput,
    SpatialProfileOutput,
    EnergyBalanceOutput,
    TecplotOutput,
    CheckpointOutput,
    OutputInterval,
)

if TYPE_CHECKING:
    from material import MaterialFields
    from mesh import MeshData


class OutputHandler:
    """Decides what to write at each (t, step) and delegates to writers."""

    def __init__(
        self,
        config: Outputs,
        mesh_data: MeshData,
        T: fipy.CellVariable,
    ) -> None:
        self.cfg       = config
        self.mesh_data = mesh_data
        self.T         = T

        out_dir = Path(config.directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir = out_dir

        # Build the list of (x, label) points for node history once
        if config.node_history.enabled:
            self._history_nodes = _resolve_history_nodes(
                config.node_history, mesh_data
            )
            hist_path = out_dir / config.node_history.file
            _write_node_history_header(hist_path, self._history_nodes)

        if config.energy_balance.enabled:
            eb_path = out_dir / config.energy_balance.file
            _write_energy_balance_header(eb_path)

        if config.tecplot.enabled:
            self._tecplot_path = out_dir / config.tecplot.file

        # Counters for rolling checkpoint
        self._checkpoint_files: list[Path] = []

        # Track which at_times have been written for spatial profiles
        self._profile_times_done: set[float] = set()
        self._profile_counter = 0

    def write(
        self,
        t: float,
        step: int,
        fields: "MaterialFields",
        q_in_left: float,
        q_in_right: float,
    ) -> None:
        """Call all enabled writers whose trigger fires at (t, step)."""
        cfg = self.cfg
        T_arr = np.asarray(self.T.value, dtype=float)
        mesh  = self.mesh_data.mesh
        x_cells = np.asarray(mesh.cellCenters.value[0], dtype=float)

        # Heat flux at faces [W/m²]:  q = -k * dT/dx
        k_face  = np.asarray(fields.k.value, dtype=float)
        T_face  = np.asarray(self.T.faceValue.value, dtype=float)
        dx_face = np.asarray(mesh.faceDistanceToCellCenter[0], dtype=float).sum(axis=0) \
                  if hasattr(mesh.faceDistanceToCellCenter, '__len__') else None
        # Simpler and correct for Grid1D: use the FiPy face gradient directly
        q_faces = np.asarray((-fields.k * self.T.faceGrad).value[0], dtype=float)

        # ----- node history -----
        if cfg.node_history.enabled and _is_due(cfg.node_history.interval, t, step):
            _write_node_history_row(
                self.out_dir / cfg.node_history.file,
                t, T_arr, q_faces, self._history_nodes, self.mesh_data,
            )

        # ----- spatial profiles -----
        if cfg.spatial_profiles.enabled:
            due = False
            sp = cfg.spatial_profiles
            if sp.at_times is not None:
                for t_target in sp.at_times:
                    if t_target not in self._profile_times_done and t >= t_target:
                        due = True
                        self._profile_times_done.add(t_target)
            elif sp.every_n_steps is not None and step % sp.every_n_steps == 0:
                due = True
            elif sp.every_dt is not None:
                # Use step as a proxy — handler could track last-written time instead
                due = (step == 0) or (t % sp.every_dt < _dt_tol(t))

            if due:
                self._profile_counter += 1
                fname = f"{sp.file_prefix}{self._profile_counter:05d}.tsv"
                _write_spatial_profile(self.out_dir / fname, t, x_cells, T_arr, q_faces)

        # ----- energy balance -----
        if cfg.energy_balance.enabled and _is_due(cfg.energy_balance.interval, t, step):
            rho_cp = np.asarray(fields.rho_cp.value, dtype=float)
            vols   = np.asarray(mesh.cellVolumes, dtype=float)
            # dU/dt approximated here as Q_in (stored outside in solver via dT/dt)
            # We write what we have: Q_in, Q_out, Q_generated, residual
            Q_gen  = float(np.dot(np.asarray(fields.Q.value, dtype=float), vols))
            _write_energy_balance_row(
                self.out_dir / cfg.energy_balance.file,
                t, q_in_left, q_in_right, Q_gen,
            )

        # ----- Tecplot -----
        if cfg.tecplot.enabled and _is_due(cfg.tecplot.interval, t, step):
            _write_tecplot_zone(
                self.out_dir / cfg.tecplot.file,
                t, x_cells, T_arr, q_faces,
            )

    def write_checkpoint(
        self,
        t: float,
        step: int,
        dt: float,
        config_path: Path,
    ) -> None:
        """Write an HDF5 checkpoint and prune old ones."""
        cfg = self.cfg.checkpoint
        if not cfg.enabled:
            return
        if not _is_due(cfg.interval, t, step):
            return

        from restart import save_checkpoint

        ckpt_dir = Path(cfg.directory)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"checkpoint_{step:06d}.hdf5"
        T_arr     = np.asarray(self.T.value, dtype=float)
        mesh      = self.mesh_data.mesh

        save_checkpoint(
            ckpt_path,
            t=t, step=step, dt=dt,
            T_values=T_arr,
            config_path=config_path,
            mesh_dx=np.asarray(mesh.dx, dtype=float),
        )

        self._checkpoint_files.append(ckpt_path)
        # Rolling window: remove oldest files beyond keep_last_n
        keep = cfg.keep_last_n
        while len(self._checkpoint_files) > keep:
            old = self._checkpoint_files.pop(0)
            try:
                old.unlink()
            except FileNotFoundError:
                pass


# ---------------------------------------------------------------------------
# Node history
# ---------------------------------------------------------------------------

def _resolve_history_nodes(
    cfg: NodeHistoryOutput,
    md: MeshData,
) -> list[tuple[int, str]]:
    """
    Return list of (cell_index, label) for every history node,
    in the order: user-specified nodes, interfaces, boundaries.
    """
    mesh    = md.mesh
    x_cells = np.asarray(mesh.cellCenters.value[0], dtype=float)
    nodes: list[tuple[int, str]] = []

    # User-specified points — snap to nearest cell
    for ns in cfg.nodes:
        idx = int(np.argmin(np.abs(x_cells - ns.x)))
        nodes.append((idx, ns.label))

    if cfg.include_interfaces:
        for fi in md.interface_face_indices:
            # fi is the face index; the cell just left of it is fi-1
            # Report as the average of the two adjacent cells
            idx = fi - 1
            x_face = float(np.asarray(mesh.faceCenters.value[0], dtype=float)[fi])
            nodes.append((idx, f"interface_x{x_face:.4g}"))

    if cfg.include_boundaries:
        nodes.insert(0, (0, "left_boundary"))
        nodes.append((len(x_cells) - 1, "right_boundary"))

    # Deduplicate while preserving order
    seen: set[int] = set()
    unique = []
    for idx, label in nodes:
        if idx not in seen:
            seen.add(idx)
            unique.append((idx, label))
    return unique


def _write_node_history_header(path: Path, nodes: list[tuple[int, str]]) -> None:
    if path.exists():
        return   # already has data (restart scenario)
    labels = "\t".join(f"T_{label}" for _, label in nodes)
    fluxes = "\t".join(f"q_{label}" for _, label in nodes)
    with open(path, "w") as fh:
        fh.write(f"# t_s\t{labels}\t{fluxes}\n")


def _write_node_history_row(
    path: Path,
    t: float,
    T_arr: np.ndarray,
    q_faces: np.ndarray,
    nodes: list[tuple[int, str]],
    md: MeshData,
) -> None:
    T_vals = [T_arr[idx] for idx, _ in nodes]
    # For flux at cell idx, use average of left and right face fluxes
    q_vals = [(q_faces[idx] + q_faces[idx + 1]) / 2.0 for idx, _ in nodes]
    row = [f"{t:.6e}"] + [f"{v:.6e}" for v in T_vals] + [f"{v:.6e}" for v in q_vals]
    with open(path, "a") as fh:
        fh.write("\t".join(row) + "\n")


# ---------------------------------------------------------------------------
# Spatial profiles
# ---------------------------------------------------------------------------

def _write_spatial_profile(
    path: Path,
    t: float,
    x_cells: np.ndarray,
    T_arr: np.ndarray,
    q_faces: np.ndarray,
) -> None:
    # q at cell centres: average of left and right face values
    n = len(x_cells)
    q_cells = (q_faces[:n] + q_faces[1:]) / 2.0

    with open(path, "w") as fh:
        fh.write(f"# Spatial profile at t = {t:.6e} s\n")
        fh.write("# x_m\tT_K\tq_W_m2\n")
        for x, T, q in zip(x_cells, T_arr, q_cells):
            fh.write(f"{x:.6e}\t{T:.6e}\t{q:.6e}\n")


# ---------------------------------------------------------------------------
# Energy balance
# ---------------------------------------------------------------------------

def _write_energy_balance_header(path: Path) -> None:
    if path.exists():
        return
    with open(path, "w") as fh:
        fh.write("# t_s\tQ_in_left_W\tQ_in_right_W\tQ_gen_W\tbalance_residual_W\n")


def _write_energy_balance_row(
    path: Path,
    t: float,
    q_in_left: float,
    q_in_right: float,
    Q_gen: float,
) -> None:
    # residual = Q_in_left + Q_in_right + Q_gen  (should equal dU/dt, reported externally)
    residual = q_in_left + q_in_right + Q_gen
    with open(path, "a") as fh:
        fh.write(
            f"{t:.6e}\t{q_in_left:.6e}\t{q_in_right:.6e}\t{Q_gen:.6e}\t{residual:.6e}\n"
        )


# ---------------------------------------------------------------------------
# Tecplot ASCII
# ---------------------------------------------------------------------------

def _write_tecplot_zone(
    path: Path,
    t: float,
    x_cells: np.ndarray,
    T_arr: np.ndarray,
    q_faces: np.ndarray,
) -> None:
    n = len(x_cells)
    q_cells = (q_faces[:n] + q_faces[1:]) / 2.0

    mode = "a" if path.exists() else "w"
    with open(path, mode) as fh:
        if mode == "w":
            fh.write('TITLE = "heat1d solution"\n')
            fh.write('VARIABLES = "x [m]" "T [K]" "q [W/m2]"\n')
        fh.write(f'ZONE T="t={t:.6e} s" I={n} F=POINT\n')
        for x, T, q in zip(x_cells, T_arr, q_cells):
            fh.write(f"{x:.6e}  {T:.6e}  {q:.6e}\n")


# ---------------------------------------------------------------------------
# Trigger helpers
# ---------------------------------------------------------------------------

def _is_due(interval: OutputInterval, t: float, step: int) -> bool:
    if interval.type == "every_step":
        return True
    if interval.type == "every_n_steps":
        return step % interval.n == 0
    if interval.type == "every_dt":
        return (step == 0) or (t % interval.dt < _dt_tol(t))
    return False


def _dt_tol(t: float) -> float:
    """Generous absolute tolerance for modulo comparisons of floating-point times."""
    return max(1.0e-9, abs(t) * 1.0e-9)
