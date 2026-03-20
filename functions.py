"""
functions.py — Convert ScalarFunction specs into plain Python callables.

Every material property, BC parameter, and IC defined in the YAML is
turned into a callable with signature:

    f(x: float) -> float

where x is the relevant physical quantity (T, t, or position in space).
The caller decides what physical quantity to pass; this module is agnostic.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.interpolate import interp1d


def make_scalar_function(spec) -> Callable[[float], float]:
    """Return a callable for any ScalarFunction spec from schema.py."""
    if spec.type == "constant":
        v = float(spec.value)
        return lambda _: v

    if spec.type == "polynomial":
        coeffs = [float(c) for c in spec.coefficients]
        # Horner's method for numerical stability
        def poly(x: float) -> float:
            result = 0.0
            for c in reversed(coeffs):
                result = result * x + c
            return result
        return poly

    if spec.type == "piecewise":
        return _make_piecewise(spec)

    raise ValueError(f"Unknown scalar function type: '{spec.type}'")


# ---------------------------------------------------------------------------
# Piecewise (tabulated) functions
# ---------------------------------------------------------------------------

def _make_piecewise(spec) -> Callable[[float], float]:
    x_arr, y_arr = _load_tsv_xy(Path(spec.file), spec.x_col, spec.y_col)

    if len(x_arr) < 2:
        raise ValueError(
            f"Piecewise function in '{spec.file}' needs at least 2 data points."
        )

    interpolator = interp1d(
        x_arr, y_arr,
        kind=spec.interpolation,
        bounds_error=False,
        # fill_value used only as a fallback; our wrapper handles clamping/errors
        fill_value=(y_arr[0], y_arr[-1]),
    )

    x_min = float(x_arr[0])
    x_max = float(x_arr[-1])
    extrap = spec.extrapolation
    src = str(spec.file)  # for error messages

    def f(x: float) -> float:
        x = float(x)
        if x < x_min or x > x_max:
            if extrap == "error":
                raise ValueError(
                    f"Value {x:.6g} is outside tabulated range "
                    f"[{x_min:.6g}, {x_max:.6g}] in '{src}'"
                )
            if extrap == "warn+clamp":
                warnings.warn(
                    f"Value {x:.6g} is outside [{x_min:.6g}, {x_max:.6g}] "
                    f"in '{src}' — clamping to boundary."
                )
            # 'clamp': interp1d fill_value already returns the boundary value
        return float(interpolator(x))

    return f


def _load_tsv_xy(
    path: Path,
    x_col: int | str,
    y_col: int | str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load two columns from a whitespace/tab-separated file.

    x_col, y_col: 1-based integer column index (gnuplot style) or column
                  name string (requires a header row in the file).

    Comment lines start with '#'.  If the first non-comment line contains
    non-numeric tokens it is treated as a header row; otherwise the file
    has no header and only integer column indices are accepted.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: '{path}'")

    first_line, header_lineno = _first_data_line(path)
    has_header = not _all_numeric(first_line.split())

    if has_header:
        # Read column names from the first non-comment line ourselves, then
        # tell genfromtxt to skip past it so it only sees numeric data rows.
        #
        # We deliberately avoid names=True here because genfromtxt strips '#'
        # from comment-prefixed lines and would use the first comment as the
        # header — e.g. "# T_K  k" would become ("T_K", "k"), ignoring the
        # real header line that follows.
        col_names = tuple(first_line.split())
        data = np.genfromtxt(
            path,
            comments="#",
            skip_header=header_lineno + 1,  # skip comment block + header line
            dtype=float,
        )
        if data.ndim == 1:
            data = data.reshape(1, -1)

        x_key = _resolve_col(x_col, col_names, path)
        y_key = _resolve_col(y_col, col_names, path)
        xi = col_names.index(x_key)
        yi = col_names.index(y_key)
        return data[:, xi].copy(), data[:, yi].copy()

    else:
        # No header — only integer indices are valid
        if isinstance(x_col, str) or isinstance(y_col, str):
            raise ValueError(
                f"Column name(s) specified but '{path}' has no header row. "
                "Use 1-based integer column indices instead."
            )
        data = np.genfromtxt(path, comments="#", dtype=float)
        if data.ndim == 1:          # single data row → shape (n_cols,)
            data = data.reshape(1, -1)
        return data[:, x_col - 1].copy(), data[:, y_col - 1].copy()


def _resolve_col(col_spec: int | str, names: tuple, path: Path) -> str:
    """Return the column name string for an int index or name spec."""
    if isinstance(col_spec, int):
        if col_spec < 1 or col_spec > len(names):
            raise ValueError(
                f"Column index {col_spec} is out of range for '{path}' "
                f"(file has {len(names)} columns)."
            )
        return names[col_spec - 1]
    # String name
    if col_spec not in names:
        raise ValueError(
            f"Column '{col_spec}' not found in '{path}'. "
            f"Available columns: {names}"
        )
    return col_spec


def _first_data_line(path: Path) -> tuple[str, int]:
    """
    Return (line_content, line_number_0based) for the first non-empty,
    non-comment line.  line_number is used to compute skip_header.
    """
    with open(path) as fh:
        for lineno, line in enumerate(fh):
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                return stripped, lineno
    raise ValueError(f"No data found in '{path}'.")


def _all_numeric(tokens: list[str]) -> bool:
    """Return True if every token can be parsed as a float."""
    if not tokens:
        return False
    for t in tokens:
        try:
            float(t)
        except ValueError:
            return False
    return True
