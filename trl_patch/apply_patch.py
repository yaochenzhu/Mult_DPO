"""Install MultDPO into an already-installed trl package.

This script:
  1. Locates the installed `trl` package.
  2. Copies `multdpo_trainer.py` into `trl/trainer/`.
  3. Idempotently registers `MultDPOTrainer` and `MultDPOConfig` in
     `trl/trainer/__init__.py` and `trl/__init__.py`.

Usage:
    python apply_patch.py
"""
from __future__ import annotations

import importlib
import re
import shutil
import sys
from pathlib import Path


def locate_trl_root() -> Path:
    spec = importlib.util.find_spec("trl")
    if spec is None or spec.submodule_search_locations is None:
        raise SystemExit(
            "trl is not installed. Run `pip install trl==0.25.1` first."
        )
    return Path(list(spec.submodule_search_locations)[0])


def copy_trainer(trl_root: Path) -> None:
    here = Path(__file__).resolve().parent
    src = here / "multdpo_trainer.py"
    dst = trl_root / "trainer" / "multdpo_trainer.py"
    shutil.copy2(src, dst)
    print(f"copied {src.name} -> {dst}")


def insert_once(text: str, anchor: str, addition: str) -> str:
    """Insert `addition` after `anchor` if not already present."""
    if addition.strip() in text:
        return text
    return text.replace(anchor, anchor + addition, 1)


def patch_trainer_init(trl_root: Path) -> None:
    p = trl_root / "trainer" / "__init__.py"
    text = p.read_text()
    # Add the multdpo entry to _import_structure
    text = insert_once(
        text,
        '_import_structure = {',
        '\n    "multdpo_trainer": ["MultDPOTrainer", "MultDPOConfig"],',
    )
    # Add the explicit TYPE_CHECKING-style re-export
    if "from .multdpo_trainer import" not in text:
        text = re.sub(
            r"(\nfrom \.dpo_trainer import DPOTrainer\n)",
            r"\1from .multdpo_trainer import MultDPOConfig, MultDPOTrainer\n",
            text,
            count=1,
        )
    p.write_text(text)
    print(f"patched {p}")


def patch_root_init(trl_root: Path) -> None:
    p = trl_root / "__init__.py"
    text = p.read_text()
    # Add names to top-level _import_structure (under any "trainer" list if present,
    # else under the trainer-related block).
    if '"MultDPOTrainer"' not in text:
        # Insert near DPOTrainer reference if possible
        text = re.sub(
            r'("DPOTrainer",)',
            r'\1\n        "MultDPOTrainer",\n        "MultDPOConfig",',
            text,
            count=1,
        )
    # Add TYPE_CHECKING re-exports
    if "MultDPOTrainer," not in text or "from .trainer import" not in text:
        text = re.sub(
            r"(from \.trainer import \([^)]*DPOTrainer,?)",
            r"\1\n        MultDPOConfig,\n        MultDPOTrainer,",
            text,
            count=1,
        )
    p.write_text(text)
    print(f"patched {p}")


def main() -> int:
    trl_root = locate_trl_root()
    print(f"trl installed at: {trl_root}")
    copy_trainer(trl_root)
    patch_trainer_init(trl_root)
    patch_root_init(trl_root)
    print()
    print("Verifying import...")
    importlib.invalidate_caches()
    # Force re-import
    for k in list(sys.modules):
        if k.startswith("trl"):
            sys.modules.pop(k, None)
    from trl import MultDPOConfig, MultDPOTrainer  # noqa: F401
    print("  OK: `from trl import MultDPOConfig, MultDPOTrainer` works")
    return 0


if __name__ == "__main__":
    sys.exit(main())
