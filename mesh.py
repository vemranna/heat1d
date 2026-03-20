"""
mesh.py — Build the FiPy mesh from the geometry configuration.

Returns a MeshData dataclass that carries the mesh plus the derived
information (cell-to-layer mapping, interface face indices, contact
resistances) used by material.py and output.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import fipy

from schema import Geometry


@dataclass
class MeshData:
    mesh: fipy.Grid1D
    # Integer array, length n_cells: which layer (0-based) each cell belongs to
    cell_layer_id: np.ndarray
    # Global face index of each internal interface, in left-to-right order.
    # Face n_cells_left separates the last cell of layer i from the first of layer i+1.
    interface_face_indices: list[int]
    # Contact resistance [m²·K/W] for each interface, same order as above.
    contact_resistances: list[float]


def build_mesh(geometry: Geometry) -> MeshData:
    """Construct a Grid1D from layer specs and return MeshData."""
    # Build per-layer dx arrays
    layer_dx: list[np.ndarray] = [_layer_dx(layer) for layer in geometry.layers]

    all_dx = np.concatenate(layer_dx)
    mesh = fipy.Grid1D(dx=all_dx)

    # Map each cell to its layer index
    cell_layer_id = np.empty(len(all_dx), dtype=int)
    offset = 0
    for layer_idx, dx_arr in enumerate(layer_dx):
        n = len(dx_arr)
        cell_layer_id[offset : offset + n] = layer_idx
        offset += n

    # Interface face indices: cumulative cell count at each layer boundary
    interface_face_indices: list[int] = []
    cumulative = 0
    for dx_arr in layer_dx[:-1]:
        cumulative += len(dx_arr)
        interface_face_indices.append(cumulative)

    # Match contact resistances to interfaces by layer-name pairs
    contact_map: dict[tuple[str, str], float] = {}
    for iface in geometry.interfaces:
        a, b = iface.between
        contact_map[(a, b)] = iface.resistance
        contact_map[(b, a)] = iface.resistance   # accept either order

    contact_resistances: list[float] = []
    for i in range(len(geometry.layers) - 1):
        name_l = geometry.layers[i].name
        name_r = geometry.layers[i + 1].name
        R = contact_map.get((name_l, name_r), 0.0)
        contact_resistances.append(R)

    return MeshData(
        mesh=mesh,
        cell_layer_id=cell_layer_id,
        interface_face_indices=interface_face_indices,
        contact_resistances=contact_resistances,
    )


def _layer_dx(layer) -> np.ndarray:
    """Return the dx array (m) for a single layer."""
    if layer.dx_list is not None:
        return np.array(layer.dx_list, dtype=float)

    n = layer.nodes
    L = float(layer.thickness)

    if layer.grading is not None and layer.grading != 1.0:
        g = float(layer.grading)
        # Geometric series: dx[i] = dx0 * g^i,  sum_{i=0}^{n-1} dx[i] = L
        # => dx0 = L * (g - 1) / (g^n - 1)
        dx0 = L * (g - 1.0) / (g**n - 1.0)
        return dx0 * g ** np.arange(n, dtype=float)

    return np.full(n, L / n, dtype=float)
