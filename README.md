# heat1d — 1D Transient Heat Conduction Solver

FiPy-based solver for 1D transient heat conduction through multiple material
zones with temperature-dependent properties and general boundary conditions.

## Quick start

```bash
pip install fipy pydantic "ruamel.yaml" numpy scipy h5py
python main.py input.yaml
python main.py input.yaml --validate-only   # check input without solving
```

## Input file

See `input_template.yaml` for a fully annotated example covering all features.

Key sections:

| Section | Purpose |
|---|---|
| `geometry.layers` | Layer order (left → right), thickness, mesh |
| `geometry.interfaces` | Contact resistance between adjacent layers |
| `materials` | ρ, Cp, k, Q as constant / polynomial / piecewise functions |
| `initial_conditions` | Uniform, polynomial, piecewise, or restart from HDF5 |
| `boundary_conditions` | left and right: temperature, flux, convection, radiation, combined, scheduled, adiabatic |
| `solution.time` | Total time or max steps, dt, adaptive stepping |
| `solution.nonlinear` | Picard iteration settings for T-dependent properties |
| `outputs` | Node history TSV, spatial profiles, energy balance, Tecplot, HDF5 checkpoints |

### Scalar functions

Any property or BC parameter that varies with temperature or time is specified
as a `type:` block:

```yaml
thermal_conductivity:
  type: constant
  value: 15.0

specific_heat:
  type: polynomial
  coefficients: [450.0, 0.20]   # Cp = 450 + 0.20*T

thermal_conductivity:
  type: piecewise
  file: k_vs_T.tsv              # path relative to the YAML file
  x_col: 1                      # 1-based column index (gnuplot style) or column name
  y_col: 2
  interpolation: linear         # linear | cubic | nearest
  extrapolation: clamp          # clamp | error | warn+clamp
```

TSV files may have comment lines starting with `#`.  If the first non-comment
line contains non-numeric tokens it is treated as a column-name header:

```
# steel 304 thermal conductivity
T_K     k_W_mK
300.0   15.1
500.0   17.3
1000.0  20.8
```

Columns can then be referenced by name (`x_col: T_K`) or by 1-based index
(`x_col: 1`).  If there is no header, only integer indices are accepted.

## Module layout

```
heat1d/
├── main.py       — entry point (argparse)
├── schema.py     — Pydantic v2 input models; validates the YAML
├── loader.py     — YAML → SimulationInput; resolves all file paths
├── functions.py  — ScalarFunction → Callable[[float], float]
├── mesh.py       — FiPy Grid1D + layer/interface metadata
├── material.py   — FiPy CellVariable/FaceVariable fields; update(T)
├── boundary.py   — BC dispatch; Dirichlet constraints + source terms
├── solver.py     — time-stepping loop (Picard + adaptive dt)
├── output.py     — TSV, Tecplot, energy balance writers
└── restart.py    — HDF5 checkpoint save/load
```

## Boundary condition types

| Type | Description |
|---|---|
| `temperature` | Dirichlet — prescribed wall temperature T(t) |
| `flux` | Neumann — prescribed heat flux q(t) [W/m²], positive = into domain |
| `convection` | Robin — q = h(t) · (T_bulk(t) − T_wall) |
| `radiation` | q = ε·σ·(T_env(t)⁴ − T_wall⁴) |
| `adiabatic` | Zero flux (natural BC) |
| `combined` | Sum of any of the above |
| `scheduled` | Switch BC type at specified times |

## Outputs

All output files are written to `outputs.directory` (created if absent).

| Output | Format | Content |
|---|---|---|
| `node_history` | TSV, one row per step | T and q at user-specified nodes, interfaces, boundaries |
| `spatial_profiles` | Numbered TSV files | Full T(x) and q(x) snapshots |
| `energy_balance` | TSV | Q_in_left, Q_in_right, Q_generated per step |
| `tecplot` | ASCII `.dat` | One ZONE per snapshot |
| `checkpoint` | HDF5 | Rolling window of restart files |

## Restart

Set `initial_conditions.type: restart` and point `file:` at an HDF5
checkpoint.  The solver verifies that the mesh matches before proceeding.

## Notes on the energy balance output

The `bc_source` term (convection, radiation, flux) is evaluated explicitly at
the temperature from the previous nonlinear iteration.  This introduces O(dt)
temporal truncation error in the accumulated Q_in — typically a few percent
over long runs.  The balance residual in the energy balance file reflects this
and is expected to be non-zero.  It is *not* an indication of a bug; the FiPy
linear system itself is conservative to floating-point precision (verified at
each step by the Picard residual).
