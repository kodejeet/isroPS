"""Model checkpoint and file path resolution utilities.

Ensures configured model and weights paths do not depend on hardcoded machine-specific
absolute paths and resolve cleanly whether run from the project root, tests directory,
or an external working directory.
"""

from __future__ import annotations

import os
from pathlib import Path


def get_project_root() -> Path:
    """Return the absolute path to the project root directory.

    Infers the project root from the location of this source file
    (src/lunar_correspondence/paths.py -> root).
    """
    return Path(__file__).resolve().parents[2]


def resolve_model_path(
    path: str | None,
    default_relative: str,
    env_var: str | None = None,
) -> str:
    """Resolve model weights path robustly across environments.

    Resolution precedence:
    1. Environment variable if set and non-empty.
    2. Explicit path passed in configuration.
    3. Default relative path if neither is provided.

    File lookup order:
    - If path is absolute and exists -> return as-is.
    - If path exists relative to current working directory -> return absolute path.
    - If path exists relative to the project root -> return absolute path.
    - Fallback: return resolved path relative to project root or cwd.
    """
    candidate = None
    if env_var:
        val = os.environ.get(env_var)
        if val and val.strip():
            candidate = val.strip()

    if candidate is None and path is not None and str(path).strip():
        candidate = str(path).strip()

    if candidate is None:
        candidate = default_relative

    cand_path = Path(candidate)

    if cand_path.is_absolute():
        return str(cand_path)

    cwd_path = Path.cwd() / cand_path
    if cwd_path.exists():
        return str(cwd_path.resolve())

    root_path = get_project_root() / cand_path
    if root_path.exists():
        return str(root_path.resolve())

    return str(root_path.resolve())
