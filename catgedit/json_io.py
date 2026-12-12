"""Atomic JSON writes shared by the post-edit stages.

catgedit/validate.py and evaluate_edits.py rewrite the same per-group
JSON files; writing to a temp file and os.replace-ing it means a killed process
never leaves a half-written file behind.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def atomic_write_json(path: str | os.PathLike, obj: Any, *, indent: int = 2, cls=None) -> None:
    """Serialize *obj* to *path* atomically (temp file + os.replace)."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent, cls=cls)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# Fields evaluate_edits adds to each results entry. A catgedit.validate
# re-run keeps them, unless the structure flipped valid -> invalid (then null).
PRESERVED_FIELDS = (
    "e_adslab", "e_slab", "e_adsorbate_ref", "e_ads",
    "converged_adslab", "converged_slab", "steps_adslab", "steps_slab",
    "energy_error", "target_energy", "success",
)
