"""
loader.py — Load and validate the YAML input file.

All 'file:' values in the YAML are resolved relative to the YAML file's
own directory so that input files are self-contained and portable.
"""

import sys
from pathlib import Path

import ruamel.yaml

from schema import SimulationInput


def load(yaml_path: Path) -> tuple[SimulationInput, Path]:
    """
    Read, resolve paths, and validate a YAML input file.

    Returns (config, resolved_yaml_path) so the caller can pass the path
    to the solver for checkpoint provenance.
    """
    yaml_path = Path(yaml_path).resolve()

    ryaml = ruamel.yaml.YAML()
    with open(yaml_path) as fh:
        raw = ryaml.load(fh)

    _resolve_file_paths(raw, yaml_path.parent)

    try:
        return SimulationInput.model_validate(raw), yaml_path
    except Exception as exc:
        sys.exit(f"\nInput validation error in '{yaml_path}':\n{exc}")


def _resolve_file_paths(obj, base: Path) -> None:
    """Recursively resolve every 'file:' string value relative to base."""
    if isinstance(obj, dict):
        if "file" in obj and isinstance(obj["file"], str):
            obj["file"] = str(base / obj["file"])
        for v in obj.values():
            _resolve_file_paths(v, base)
    elif isinstance(obj, list):
        for item in obj:
            _resolve_file_paths(item, base)
